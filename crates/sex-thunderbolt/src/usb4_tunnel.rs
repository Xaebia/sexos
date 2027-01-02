// SPDX-License-Identifier: GPL-3.0-only
//! USB4 / Thunderbolt 4 software Connection Manager (`#![no_std]` + `alloc`).
//!
//! Manages USB4 router topologies addressed by [`RouterRouteString`], enforces
//! Collar DMA security policy ([`SecurityLevel`]) to prevent Thunderclap DMA
//! attacks while the screen is locked or before explicit user/key approval,
//! allocates per-tunnel HopIDs via an O(1) 2048-bit bitset, tracks 40 Gbps /
//! 80 Gbps link bandwidth budgets in O(1) per tunnel kind across concurrent
//! PCIe, USB3, DisplayPort, and Host-to-Host tunnels, and tears down affected
//! tunnels cleanly on hot-unplug.

use alloc::collections::BTreeMap;
use alloc::vec::Vec;

use crate::icm::route_depth_swar;

/// Maximum router depth supported by USB4 (root = 0, up to 6 downstream hops).
pub const MAX_ROUTER_DEPTH: u8 = 6;
/// Maximum port number encodable in a single USB4 route-string byte (1..=63).
pub const MAX_PORT_NUMBER: u8 = 63;
/// First dynamically allocatable USB4 HopID (0..=7 are reserved by the USB4 spec).
pub const FIRST_DYNAMIC_HOP_ID: u16 = 8;
/// Maximum 11-bit USB4 HopID.
pub const MAX_HOP_ID: u16 = 2047;

/// Number of `u64` words in the 2048-bit HopID allocation bitset (`32 * 64 = 2048`).
const HOP_BITSET_WORDS: usize = (MAX_HOP_ID as usize + 1) / 64;
/// Low 8 bits reserved for spec-reserved HopIDs `0..=7`.
const RESERVED_HOP_MASK: u64 = (1u64 << FIRST_DYNAMIC_HOP_ID) - 1;
/// Mask selecting bytes 6..7 (depth > 6) and upper 2 bits of bytes 0..5 (port > 63).
const INVALID_ROUTE_BITS: u64 = 0xFFFF_C0C0_C0C0_C0C0;

/// 64-bit USB4 Route String identifying a router in the fabric.
///
/// The root host router has route string `0`. Each downstream hop appends one
/// non-zero port byte (`1..=63`) in the next least-significant byte slot
/// (`byte 0` = depth 1, `byte 1` = depth 2, …, `byte 5` = depth 6).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct RouterRouteString(u64);

impl RouterRouteString {
    /// The host root router (`0x0`).
    pub const fn root() -> Self {
        Self(0)
    }

    /// Construct from a raw 64-bit route string.
    pub const fn from_raw(raw: u64) -> Self {
        Self(raw)
    }

    /// Return the underlying 64-bit route string.
    pub const fn raw(self) -> u64 {
        self.0
    }

    /// Build a route string from a slice of downstream port hops (1..=63).
    pub fn from_ports(ports: &[u8]) -> Result<Self, TunnelError> {
        if ports.len() > MAX_ROUTER_DEPTH as usize {
            return Err(TunnelError::RouteDepthExceeded);
        }
        let mut raw = 0u64;
        for (idx, &port) in ports.iter().enumerate() {
            if port == 0 || port > MAX_PORT_NUMBER {
                return Err(TunnelError::InvalidPort(port));
            }
            raw |= (port as u64) << (idx * 8);
        }
        Ok(Self(raw))
    }

    /// O(1) SWAR validation returning the router depth (`0..=6`) iff the route
    /// string is structurally well-formed.
    #[inline(always)]
    const fn validated_depth(self) -> Option<u8> {
        if (self.0 & INVALID_ROUTE_BITS) != 0 {
            return None;
        }
        let d = route_depth_swar(self.0);
        // Because bytes 6..7 are zero, d <= 6 and d * 8 <= 48 < 64.
        if (self.0 >> (d * 8)) != 0 {
            return None;
        }
        Some(d as u8)
    }

    #[cold]
    const fn classify_invalid(self) -> TunnelError {
        let mut ended = false;
        let mut idx = 0u8;
        while idx < 8 {
            let port = ((self.0 >> (idx * 8)) & 0xff) as u8;
            if port == 0 {
                ended = true;
            } else {
                if ended {
                    return TunnelError::InvalidPort(0);
                }
                if idx >= MAX_ROUTER_DEPTH {
                    return TunnelError::RouteDepthExceeded;
                }
                if port > MAX_PORT_NUMBER {
                    return TunnelError::InvalidPort(port);
                }
            }
            idx += 1;
        }
        TunnelError::InvalidPort(0)
    }

    /// Validate that this route string has contiguous non-zero ports in `1..=63`
    /// and depth `<= MAX_ROUTER_DEPTH` with all higher bytes zero.
    #[inline]
    pub const fn validate(self) -> Result<(), TunnelError> {
        if self.validated_depth().is_some() {
            Ok(())
        } else {
            Err(self.classify_invalid())
        }
    }

    /// True when this route string is structurally well-formed.
    #[inline(always)]
    pub const fn is_valid(self) -> bool {
        self.validated_depth().is_some()
    }

    /// Depth of this router in the topology (`0` for root, `1..=6` for downstream).
    #[inline(always)]
    pub const fn depth(self) -> u8 {
        let d = route_depth_swar(self.0);
        if d < MAX_ROUTER_DEPTH as u32 {
            d as u8
        } else {
            MAX_ROUTER_DEPTH
        }
    }

    /// Return the child router reachable through `port` (1..=63).
    #[inline]
    pub const fn child(self, port: u8) -> Result<Self, TunnelError> {
        let Some(d) = self.validated_depth() else {
            return Err(self.classify_invalid());
        };
        if port == 0 || port > MAX_PORT_NUMBER {
            return Err(TunnelError::InvalidPort(port));
        }
        if d >= MAX_ROUTER_DEPTH {
            return Err(TunnelError::RouteDepthExceeded);
        }
        Ok(Self(self.0 | ((port as u64) << (d * 8))))
    }

    /// Return the immediate upstream parent router, or `None` for the root router.
    #[inline]
    pub const fn parent(self) -> Option<Self> {
        let Some(d) = self.validated_depth() else {
            return None;
        };
        if d == 0 {
            return None;
        }
        let shift = (d - 1) * 8;
        let mask = !(0xffu64 << shift);
        Some(Self(self.0 & mask))
    }

    /// True if `self` is equal to `ancestor` or sits downstream of `ancestor`.
    #[inline]
    pub const fn is_self_or_descendant_of(self, ancestor: Self) -> bool {
        let (Some(sd), Some(ad)) = (self.validated_depth(), ancestor.validated_depth()) else {
            return false;
        };
        if ad == 0 {
            return true;
        }
        if sd < ad {
            return false;
        }
        let mask = (1u64 << (ad * 8)) - 1;
        (self.0 & mask) == ancestor.0
    }
}

/// Protocol carried inside a USB4 / Thunderbolt 4 tunnel.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum TunnelKind {
    /// PCI Express tunnel (DMA-capable — guarded by Collar security policy).
    Pcie,
    /// USB 3.x enhanced SuperSpeed tunnel.
    Usb3,
    /// DisplayPort isochronous video tunnel.
    DisplayPort,
    /// Inter-Domain (Thunderbolt Networking / Host-to-Host) tunnel.
    HostToHost,
}

impl TunnelKind {
    #[inline(always)]
    const fn as_index(self) -> usize {
        match self {
            Self::Pcie => 0,
            Self::Usb3 => 1,
            Self::DisplayPort => 2,
            Self::HostToHost => 3,
        }
    }
}

/// Collar DMA security policy enforced by the USB4 Connection Manager.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SecurityLevel {
    /// SL1: PCIe tunnels require explicit Collar user approval while unlocked.
    UserApproval,
    /// SL2: PCIe tunnels require Collar user approval plus verified 32-byte device key.
    SecureConnect,
    /// SL3: DisplayPort (and non-DMA USB3) only; PCIe & Host-to-Host tunneling are blocked.
    DpOnly,
}

/// USB4 / Thunderbolt 4 link speed profile determining total link bandwidth budget.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LinkBandwidth {
    /// USB4 Gen3x2 / Thunderbolt 4 (40 Gbps = 40,000 Mbps).
    Gbps40,
    /// USB4 v2 Gen4x2 / Thunderbolt 5 (80 Gbps = 80,000 Mbps).
    Gbps80,
}

impl LinkBandwidth {
    /// Total link bandwidth capacity in Mbps.
    pub const fn capacity_mbps(self) -> u32 {
        match self {
            Self::Gbps40 => 40_000,
            Self::Gbps80 => 80_000,
        }
    }
}

/// Metadata for a connected USB4 router in the fabric.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RouterInfo {
    pub route: RouterRouteString,
    pub vendor_id: u16,
    pub device_id: u16,
    pub uuid: [u8; 16],
    pub collar_approved: bool,
    pub key_verified: bool,
}

/// Unique identifier for an established USB4 tunnel.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TunnelId(pub u32);

/// An active USB4 tunnel with allocated HopIDs and reserved bandwidth.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Tunnel {
    pub id: TunnelId,
    pub route: RouterRouteString,
    pub kind: TunnelKind,
    pub ingress_hop_id: u16,
    pub egress_hop_id: u16,
    pub bandwidth_mbps: u32,
}

/// Summary returned when a router is hot-unplugged and its subtree is torn down.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HotUnplugReport {
    pub removed_routers: Vec<RouterRouteString>,
    pub torn_down_tunnels: Vec<TunnelId>,
    pub freed_hop_ids: Vec<u16>,
    pub reclaimed_bandwidth_mbps: u32,
}

/// Errors returned by [`Usb4ConnectionManager`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TunnelError {
    /// Port number was 0 or exceeded [`MAX_PORT_NUMBER`].
    InvalidPort(u8),
    /// Route string exceeded [`MAX_ROUTER_DEPTH`].
    RouteDepthExceeded,
    /// Router is not currently attached to the fabric.
    RouterNotFound(RouterRouteString),
    /// Router is already attached at this route string.
    RouterAlreadyAttached(RouterRouteString),
    /// Upstream parent router must be attached before attaching a child.
    ParentNotAttached(RouterRouteString),
    /// Screen is locked; Collar blocks DMA approval and new PCIe tunnels (Thunderclap defense).
    ScreenLocked,
    /// Collar user approval has not been granted for this router.
    CollarApprovalRequired(RouterRouteString),
    /// SecureConnect key challenge-response has not been verified for this router.
    SecureConnectKeyRequired(RouterRouteString),
    /// Tunnel kind is prohibited by the active [`SecurityLevel`] (e.g., `DpOnly`).
    DisabledBySecurityLevel {
        level: SecurityLevel,
        kind: TunnelKind,
    },
    /// Requested bandwidth must be greater than zero.
    ZeroBandwidth,
    /// Link bandwidth budget would be exceeded.
    InsufficientBandwidth {
        requested_mbps: u32,
        available_mbps: u32,
        capacity_mbps: u32,
    },
    /// No free HopIDs remain in the 8..=2047 range.
    HopIdExhausted,
    /// Tunnel ID does not exist.
    TunnelNotFound(TunnelId),
    /// Supplied 32-byte SecureConnect key did not match the expected device key.
    InvalidDeviceKey,
}

/// Constant-time 32-byte key equality using 4 word-wide XOR-OR folds.
#[inline]
fn ct_eq_32(a: &[u8; 32], b: &[u8; 32]) -> bool {
    let w0 = u64::from_le_bytes([a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7]])
        ^ u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]);
    let w1 = u64::from_le_bytes([a[8], a[9], a[10], a[11], a[12], a[13], a[14], a[15]])
        ^ u64::from_le_bytes([b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15]]);
    let w2 = u64::from_le_bytes([a[16], a[17], a[18], a[19], a[20], a[21], a[22], a[23]])
        ^ u64::from_le_bytes([b[16], b[17], b[18], b[19], b[20], b[21], b[22], b[23]]);
    let w3 = u64::from_le_bytes([a[24], a[25], a[26], a[27], a[28], a[29], a[30], a[31]])
        ^ u64::from_le_bytes([b[24], b[25], b[26], b[27], b[28], b[29], b[30], b[31]]);
    (w0 | w1 | w2 | w3) == 0
}

/// Software USB4 / Thunderbolt 4 Connection Manager.
#[derive(Clone, Debug)]
pub struct Usb4ConnectionManager {
    security_level: SecurityLevel,
    link_bandwidth: LinkBandwidth,
    screen_locked: bool,
    routers: BTreeMap<RouterRouteString, RouterInfo>,
    trusted_keys: BTreeMap<[u8; 16], [u8; 32]>,
    tunnels: BTreeMap<TunnelId, Tunnel>,
    /// 2048-bit HopID allocation bitset (bit `h` = 1 iff HopID `h` is reserved or in use).
    hop_bitset: [u64; HOP_BITSET_WORDS],
    allocated_hop_count: u16,
    first_free_hop_word: u8,
    next_tunnel_id: u32,
    allocated_bandwidth_mbps: u32,
    bandwidth_by_kind: [u32; 4],
}

impl Usb4ConnectionManager {
    /// Create a new USB4 Connection Manager with the given Collar security level and link speed.
    pub fn new(security_level: SecurityLevel, link_bandwidth: LinkBandwidth) -> Self {
        let mut hop_bitset = [0u64; HOP_BITSET_WORDS];
        hop_bitset[0] = RESERVED_HOP_MASK;
        Self {
            security_level,
            link_bandwidth,
            screen_locked: false,
            routers: BTreeMap::new(),
            trusted_keys: BTreeMap::new(),
            tunnels: BTreeMap::new(),
            hop_bitset,
            allocated_hop_count: 0,
            first_free_hop_word: 0,
            next_tunnel_id: 1,
            allocated_bandwidth_mbps: 0,
            bandwidth_by_kind: [0; 4],
        }
    }

    /// Active Collar security level.
    pub const fn security_level(&self) -> SecurityLevel {
        self.security_level
    }

    /// Active link bandwidth profile (40 Gbps or 80 Gbps).
    pub const fn link_bandwidth(&self) -> LinkBandwidth {
        self.link_bandwidth
    }

    /// Total link bandwidth capacity in Mbps.
    pub const fn total_bandwidth_mbps(&self) -> u32 {
        self.link_bandwidth.capacity_mbps()
    }

    /// Currently allocated bandwidth across all active tunnels in Mbps.
    pub const fn allocated_bandwidth_mbps(&self) -> u32 {
        self.allocated_bandwidth_mbps
    }

    /// Remaining unallocated link bandwidth in Mbps.
    pub const fn available_bandwidth_mbps(&self) -> u32 {
        self.link_bandwidth
            .capacity_mbps()
            .saturating_sub(self.allocated_bandwidth_mbps)
    }

    /// Bandwidth currently allocated to a specific [`TunnelKind`] in Mbps (O(1)).
    #[inline]
    pub const fn bandwidth_by_kind(&self, kind: TunnelKind) -> u32 {
        self.bandwidth_by_kind[kind.as_index()]
    }

    /// Update the screen-lock state reported by Collar.
    ///
    /// While locked, no new PCIe tunnels can be established and no routers can
    /// be granted Collar DMA approval (Thunderclap DMA protection).
    pub fn set_screen_locked(&mut self, locked: bool) {
        self.screen_locked = locked;
    }

    /// True when the session screen is locked.
    pub const fn is_screen_locked(&self) -> bool {
        self.screen_locked
    }

    /// Register a trusted 32-byte key for a device UUID (used by [`SecurityLevel::SecureConnect`]).
    pub fn register_trusted_key(&mut self, uuid: [u8; 16], key: [u8; 32]) {
        self.trusted_keys.insert(uuid, key);
    }

    /// Attach a downstream router to the USB4 fabric.
    ///
    /// Newly attached routers always start unapproved (`collar_approved = false`,
    /// `key_verified = false`) so hot-swapping a device never inherits prior DMA trust.
    pub fn attach_router(
        &mut self,
        route: RouterRouteString,
        vendor_id: u16,
        device_id: u16,
        uuid: [u8; 16],
    ) -> Result<(), TunnelError> {
        route.validate()?;
        if route == RouterRouteString::root() {
            return Err(TunnelError::InvalidPort(0));
        }
        if self.routers.contains_key(&route) {
            return Err(TunnelError::RouterAlreadyAttached(route));
        }
        if let Some(parent) = route.parent() {
            if parent != RouterRouteString::root() && !self.routers.contains_key(&parent) {
                return Err(TunnelError::ParentNotAttached(parent));
            }
        }
        self.routers.insert(
            route,
            RouterInfo {
                route,
                vendor_id,
                device_id,
                uuid,
                collar_approved: false,
                key_verified: false,
            },
        );
        Ok(())
    }

    /// Inspect an attached router.
    #[inline]
    pub fn router(&self, route: RouterRouteString) -> Option<&RouterInfo> {
        self.routers.get(&route)
    }

    /// Grant Collar DMA approval for an attached router.
    ///
    /// Fails with [`TunnelError::ScreenLocked`] if the screen is locked.
    pub fn approve_router_dma(&mut self, route: RouterRouteString) -> Result<(), TunnelError> {
        if self.screen_locked {
            return Err(TunnelError::ScreenLocked);
        }
        let router = self
            .routers
            .get_mut(&route)
            .ok_or(TunnelError::RouterNotFound(route))?;
        router.collar_approved = true;
        Ok(())
    }

    /// Verify a router's 32-byte key for [`SecurityLevel::SecureConnect`].
    ///
    /// Fails with [`TunnelError::ScreenLocked`] if the screen is locked, or
    /// [`TunnelError::InvalidDeviceKey`] if the key does not match the registered key.
    pub fn verify_secure_connect_key(
        &mut self,
        route: RouterRouteString,
        presented_key: &[u8; 32],
    ) -> Result<(), TunnelError> {
        if self.screen_locked {
            return Err(TunnelError::ScreenLocked);
        }
        let router = self
            .routers
            .get_mut(&route)
            .ok_or(TunnelError::RouterNotFound(route))?;
        let expected = self
            .trusted_keys
            .get(&router.uuid)
            .ok_or(TunnelError::InvalidDeviceKey)?;
        if !ct_eq_32(expected, presented_key) {
            return Err(TunnelError::InvalidDeviceKey);
        }
        router.key_verified = true;
        Ok(())
    }

    /// Establish a USB4 tunnel to `route` with the requested `kind` and `bandwidth_mbps`.
    ///
    /// Enforces Collar DMA security before creating PCIe tunnels, checks link
    /// bandwidth capacity, and allocates a pair of unique HopIDs (`>= 8`) in O(1).
    pub fn open_tunnel(
        &mut self,
        route: RouterRouteString,
        kind: TunnelKind,
        bandwidth_mbps: u32,
    ) -> Result<Tunnel, TunnelError> {
        if bandwidth_mbps == 0 {
            return Err(TunnelError::ZeroBandwidth);
        }
        let router = self
            .routers
            .get(&route)
            .ok_or(TunnelError::RouterNotFound(route))?;

        // Enforce Collar DMA security policy.
        match (self.security_level, kind) {
            (SecurityLevel::DpOnly, TunnelKind::Pcie | TunnelKind::HostToHost) => {
                return Err(TunnelError::DisabledBySecurityLevel {
                    level: self.security_level,
                    kind,
                });
            }
            (SecurityLevel::UserApproval, TunnelKind::Pcie) => {
                if self.screen_locked {
                    return Err(TunnelError::ScreenLocked);
                }
                if !router.collar_approved {
                    return Err(TunnelError::CollarApprovalRequired(route));
                }
            }
            (SecurityLevel::SecureConnect, TunnelKind::Pcie) => {
                if self.screen_locked {
                    return Err(TunnelError::ScreenLocked);
                }
                if !router.collar_approved {
                    return Err(TunnelError::CollarApprovalRequired(route));
                }
                if !router.key_verified {
                    return Err(TunnelError::SecureConnectKeyRequired(route));
                }
            }
            _ => {}
        }

        // Enforce link bandwidth budget.
        let available = self.available_bandwidth_mbps();
        if bandwidth_mbps > available {
            return Err(TunnelError::InsufficientBandwidth {
                requested_mbps: bandwidth_mbps,
                available_mbps: available,
                capacity_mbps: self.total_bandwidth_mbps(),
            });
        }

        // Allocate ingress and egress HopIDs in O(1) via bitset.
        let ingress_hop_id = self.alloc_hop_id()?;
        let egress_hop_id = match self.alloc_hop_id() {
            Ok(h) => h,
            Err(e) => {
                self.free_hop_id(ingress_hop_id);
                return Err(e);
            }
        };

        // Allocate a unique non-zero TunnelId (collision-free across u32 wraparound).
        let mut cand = self.next_tunnel_id.max(1);
        while self.tunnels.contains_key(&TunnelId(cand)) {
            cand = cand.wrapping_add(1).max(1);
        }
        let id = TunnelId(cand);
        self.next_tunnel_id = cand.wrapping_add(1).max(1);

        let tunnel = Tunnel {
            id,
            route,
            kind,
            ingress_hop_id,
            egress_hop_id,
            bandwidth_mbps,
        };
        self.allocated_bandwidth_mbps = self
            .allocated_bandwidth_mbps
            .saturating_add(bandwidth_mbps);
        let kidx = kind.as_index();
        self.bandwidth_by_kind[kidx] = self.bandwidth_by_kind[kidx].saturating_add(bandwidth_mbps);
        self.tunnels.insert(id, tunnel.clone());
        Ok(tunnel)
    }

    /// Close a single active tunnel, freeing its HopIDs and reclaiming its bandwidth.
    pub fn close_tunnel(&mut self, id: TunnelId) -> Result<Tunnel, TunnelError> {
        let tunnel = self
            .tunnels
            .remove(&id)
            .ok_or(TunnelError::TunnelNotFound(id))?;
        self.allocated_bandwidth_mbps = self
            .allocated_bandwidth_mbps
            .saturating_sub(tunnel.bandwidth_mbps);
        let kidx = tunnel.kind.as_index();
        self.bandwidth_by_kind[kidx] = self.bandwidth_by_kind[kidx].saturating_sub(tunnel.bandwidth_mbps);
        self.free_hop_id(tunnel.ingress_hop_id);
        self.free_hop_id(tunnel.egress_hop_id);
        Ok(tunnel)
    }

    /// Hot-unplug `route` and all downstream routers in its subtree.
    ///
    /// Tears down every active tunnel targeting any removed router, frees their
    /// HopIDs, reclaims all reserved bandwidth, and clears router DMA approval.
    pub fn hot_unplug(&mut self, route: RouterRouteString) -> Result<HotUnplugReport, TunnelError> {
        if !self.routers.contains_key(&route) {
            return Err(TunnelError::RouterNotFound(route));
        }

        // `route` is attached (therefore valid and depth 1..=6); every attached router
        // is valid, so subtree membership reduces to one masked equality check.
        let ad = route.depth();
        let ancestor_mask = (1u64 << (ad * 8)) - 1;
        let target_raw = route.raw();

        // Collect the router and all descendants, deepest first.
        let mut removed_routers: Vec<RouterRouteString> = self
            .routers
            .keys()
            .copied()
            .filter(|r| (r.raw() & ancestor_mask) == target_raw)
            .collect();
        removed_routers.sort_unstable_by(|a, b| b.depth().cmp(&a.depth()).then_with(|| a.cmp(b)));

        for r in &removed_routers {
            self.routers.remove(r);
        }

        // Tear down all tunnels terminating on any removed router.
        let affected_ids: Vec<TunnelId> = self
            .tunnels
            .values()
            .filter(|t| (t.route.raw() & ancestor_mask) == target_raw)
            .map(|t| t.id)
            .collect();

        let mut torn_down_tunnels = Vec::with_capacity(affected_ids.len());
        let mut freed_hop_ids = Vec::with_capacity(affected_ids.len() * 2);
        let mut reclaimed_bandwidth_mbps = 0u32;

        for id in affected_ids {
            if let Some(t) = self.tunnels.remove(&id) {
                self.allocated_bandwidth_mbps = self
                    .allocated_bandwidth_mbps
                    .saturating_sub(t.bandwidth_mbps);
                let kidx = t.kind.as_index();
                self.bandwidth_by_kind[kidx] =
                    self.bandwidth_by_kind[kidx].saturating_sub(t.bandwidth_mbps);
                reclaimed_bandwidth_mbps = reclaimed_bandwidth_mbps.saturating_add(t.bandwidth_mbps);
                self.free_hop_id(t.ingress_hop_id);
                self.free_hop_id(t.egress_hop_id);
                freed_hop_ids.push(t.ingress_hop_id);
                freed_hop_ids.push(t.egress_hop_id);
                torn_down_tunnels.push(id);
            }
        }

        Ok(HotUnplugReport {
            removed_routers,
            torn_down_tunnels,
            freed_hop_ids,
            reclaimed_bandwidth_mbps,
        })
    }

    /// Number of currently active tunnels.
    #[inline]
    pub fn active_tunnel_count(&self) -> usize {
        self.tunnels.len()
    }

    /// Number of currently attached routers.
    #[inline]
    pub fn attached_router_count(&self) -> usize {
        self.routers.len()
    }

    /// Look up an active tunnel by ID.
    #[inline]
    pub fn tunnel(&self, id: TunnelId) -> Option<&Tunnel> {
        self.tunnels.get(&id)
    }

    /// Number of HopIDs currently in use (O(1)).
    #[inline]
    pub const fn allocated_hop_id_count(&self) -> usize {
        self.allocated_hop_count as usize
    }

    #[inline]
    fn alloc_hop_id(&mut self) -> Result<u16, TunnelError> {
        let start = self.first_free_hop_word as usize;
        for w in start..HOP_BITSET_WORDS {
            let free = !self.hop_bitset[w];
            if free != 0 {
                let bit = free.trailing_zeros();
                self.hop_bitset[w] |= 1u64 << bit;
                self.allocated_hop_count += 1;
                if self.hop_bitset[w] == u64::MAX {
                    self.first_free_hop_word = (w + 1).min(HOP_BITSET_WORDS) as u8;
                } else {
                    self.first_free_hop_word = w as u8;
                }
                return Ok((w as u16) * 64 + bit as u16);
            }
        }
        self.first_free_hop_word = HOP_BITSET_WORDS as u8;
        Err(TunnelError::HopIdExhausted)
    }

    #[inline]
    fn free_hop_id(&mut self, hop_id: u16) {
        if hop_id < FIRST_DYNAMIC_HOP_ID || hop_id > MAX_HOP_ID {
            return;
        }
        let w = (hop_id as usize) >> 6;
        let mask = 1u64 << (hop_id & 63);
        if (self.hop_bitset[w] & mask) != 0 {
            self.hop_bitset[w] &= !mask;
            self.allocated_hop_count = self.allocated_hop_count.saturating_sub(1);
            if (w as u8) < self.first_free_hop_word {
                self.first_free_hop_word = w as u8;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const DOCK_UUID: [u8; 16] = [0x11; 16];
    const NVME_UUID: [u8; 16] = [0x22; 16];
    const TRUSTED_KEY: [u8; 32] = [0xAB; 32];
    const WRONG_KEY: [u8; 32] = [0xCD; 32];

    #[test]
    fn route_string_hierarchy_and_descendants() {
        let root = RouterRouteString::root();
        assert_eq!(root.depth(), 0);
        assert_eq!(root.parent(), None);

        let dock = root.child(1).unwrap();
        assert_eq!(dock.depth(), 1);
        assert_eq!(dock.parent(), Some(root));

        let nvme = dock.child(3).unwrap();
        assert_eq!(nvme.depth(), 2);
        assert_eq!(nvme.parent(), Some(dock));
        assert!(nvme.is_self_or_descendant_of(dock));
        assert!(nvme.is_self_or_descendant_of(root));
        assert!(!dock.is_self_or_descendant_of(nvme));

        let other = RouterRouteString::from_ports(&[2, 3]).unwrap();
        assert!(!other.is_self_or_descendant_of(dock));
        assert_eq!(RouterRouteString::from_ports(&[0]), Err(TunnelError::InvalidPort(0)));
        assert_eq!(
            RouterRouteString::from_ports(&[1, 2, 3, 4, 5, 6, 7]),
            Err(TunnelError::RouteDepthExceeded)
        );
    }

    #[test]
    fn thunderclap_pcie_denied_until_collar_approval_and_unlock() {
        let mut cm = Usb4ConnectionManager::new(SecurityLevel::UserApproval, LinkBandwidth::Gbps40);
        let dock = RouterRouteString::from_ports(&[1]).unwrap();
        cm.attach_router(dock, 0x8086, 0x15EF, DOCK_UUID).unwrap();

        // 1. Unapproved router cannot open a PCIe tunnel (prevents DMA attack).
        assert_eq!(
            cm.open_tunnel(dock, TunnelKind::Pcie, 16_000),
            Err(TunnelError::CollarApprovalRequired(dock))
        );

        // Non-DMA DisplayPort and USB3 tunnels still work without PCIe approval.
        let dp = cm.open_tunnel(dock, TunnelKind::DisplayPort, 12_000).unwrap();
        assert_eq!(dp.kind, TunnelKind::DisplayPort);

        // 2. While screen is locked, Collar refuses both approval and PCIe tunnel setup.
        cm.set_screen_locked(true);
        assert_eq!(cm.approve_router_dma(dock), Err(TunnelError::ScreenLocked));
        assert_eq!(
            cm.open_tunnel(dock, TunnelKind::Pcie, 16_000),
            Err(TunnelError::ScreenLocked)
        );

        // 3. Unlock screen -> approve via Collar -> PCIe tunnel succeeds.
        cm.set_screen_locked(false);
        cm.approve_router_dma(dock).unwrap();
        let pcie = cm.open_tunnel(dock, TunnelKind::Pcie, 16_000).unwrap();
        assert_eq!(pcie.kind, TunnelKind::Pcie);
        assert!(pcie.ingress_hop_id >= FIRST_DYNAMIC_HOP_ID);
        assert_ne!(pcie.ingress_hop_id, pcie.egress_hop_id);
        assert_eq!(cm.allocated_bandwidth_mbps(), 28_000);

        // 4. Locking the screen later blocks any NEW PCIe tunnel even on an approved router.
        cm.set_screen_locked(true);
        assert_eq!(
            cm.open_tunnel(dock, TunnelKind::Pcie, 4_000),
            Err(TunnelError::ScreenLocked)
        );
    }

    #[test]
    fn secure_connect_and_dp_only_policies() {
        // SecureConnect requires both Collar approval AND verified 32-byte key.
        let mut sc = Usb4ConnectionManager::new(SecurityLevel::SecureConnect, LinkBandwidth::Gbps40);
        let dock = RouterRouteString::from_ports(&[1]).unwrap();
        sc.register_trusted_key(DOCK_UUID, TRUSTED_KEY);
        sc.attach_router(dock, 0x8086, 0x15EF, DOCK_UUID).unwrap();

        sc.approve_router_dma(dock).unwrap();
        assert_eq!(
            sc.open_tunnel(dock, TunnelKind::Pcie, 10_000),
            Err(TunnelError::SecureConnectKeyRequired(dock))
        );
        assert_eq!(
            sc.verify_secure_connect_key(dock, &WRONG_KEY),
            Err(TunnelError::InvalidDeviceKey)
        );
        sc.verify_secure_connect_key(dock, &TRUSTED_KEY).unwrap();
        assert!(sc.open_tunnel(dock, TunnelKind::Pcie, 10_000).is_ok());

        // DpOnly blocks PCIe and HostToHost outright, allows DisplayPort.
        let mut dp_only = Usb4ConnectionManager::new(SecurityLevel::DpOnly, LinkBandwidth::Gbps40);
        dp_only.attach_router(dock, 0x8086, 0x15EF, DOCK_UUID).unwrap();
        assert_eq!(
            dp_only.open_tunnel(dock, TunnelKind::Pcie, 8_000),
            Err(TunnelError::DisabledBySecurityLevel {
                level: SecurityLevel::DpOnly,
                kind: TunnelKind::Pcie,
            })
        );
        assert_eq!(
            dp_only.open_tunnel(dock, TunnelKind::HostToHost, 4_000),
            Err(TunnelError::DisabledBySecurityLevel {
                level: SecurityLevel::DpOnly,
                kind: TunnelKind::HostToHost,
            })
        );
        assert!(dp_only.open_tunnel(dock, TunnelKind::DisplayPort, 18_000).is_ok());
    }

    #[test]
    fn bandwidth_accounting_40g_and_80g_with_hot_unplug_teardown() {
        // 40 Gbps budget across concurrent PCIe + USB3 + DP tunnels.
        let mut cm40 = Usb4ConnectionManager::new(SecurityLevel::UserApproval, LinkBandwidth::Gbps40);
        let dock = RouterRouteString::from_ports(&[1]).unwrap();
        let nvme = dock.child(2).unwrap();
        cm40.attach_router(dock, 0x8086, 0x15EF, DOCK_UUID).unwrap();
        cm40.attach_router(nvme, 0x144D, 0xA80A, NVME_UUID).unwrap();
        cm40.approve_router_dma(dock).unwrap();
        cm40.approve_router_dma(nvme).unwrap();

        let t_dp = cm40.open_tunnel(dock, TunnelKind::DisplayPort, 18_000).unwrap();
        let t_usb = cm40.open_tunnel(dock, TunnelKind::Usb3, 10_000).unwrap();
        let t_pcie = cm40.open_tunnel(nvme, TunnelKind::Pcie, 10_000).unwrap();
        assert_eq!(cm40.allocated_bandwidth_mbps(), 38_000);
        assert_eq!(cm40.available_bandwidth_mbps(), 2_000);
        assert_eq!(cm40.bandwidth_by_kind(TunnelKind::DisplayPort), 18_000);
        assert_eq!(cm40.bandwidth_by_kind(TunnelKind::Usb3), 10_000);
        assert_eq!(cm40.bandwidth_by_kind(TunnelKind::Pcie), 10_000);
        assert_eq!(cm40.allocated_hop_id_count(), 6);

        // Requesting 5,000 Mbps exceeds remaining 2,000 Mbps on 40 Gbps link.
        assert_eq!(
            cm40.open_tunnel(dock, TunnelKind::HostToHost, 5_000),
            Err(TunnelError::InsufficientBandwidth {
                requested_mbps: 5_000,
                available_mbps: 2_000,
                capacity_mbps: 40_000,
            })
        );

        // Hot-unplugging the dock tears down BOTH the dock and its child NVMe enclosure.
        let report = cm40.hot_unplug(dock).unwrap();
        assert_eq!(report.removed_routers, alloc::vec![nvme, dock]);
        assert_eq!(report.torn_down_tunnels.len(), 3);
        assert!(report.torn_down_tunnels.contains(&t_dp.id));
        assert!(report.torn_down_tunnels.contains(&t_usb.id));
        assert!(report.torn_down_tunnels.contains(&t_pcie.id));
        assert_eq!(report.freed_hop_ids.len(), 6);
        assert_eq!(report.reclaimed_bandwidth_mbps, 38_000);
        assert_eq!(cm40.allocated_bandwidth_mbps(), 0);
        assert_eq!(cm40.available_bandwidth_mbps(), 40_000);
        assert_eq!(cm40.active_tunnel_count(), 0);
        assert_eq!(cm40.allocated_hop_id_count(), 0);

        // Re-attaching on the same route starts unapproved again (no inherited trust).
        cm40.attach_router(dock, 0x8086, 0x15EF, DOCK_UUID).unwrap();
        assert_eq!(
            cm40.open_tunnel(dock, TunnelKind::Pcie, 8_000),
            Err(TunnelError::CollarApprovalRequired(dock))
        );

        // 80 Gbps USB4 v2 link comfortably accommodates high-bandwidth concurrent workloads.
        let mut cm80 = Usb4ConnectionManager::new(SecurityLevel::UserApproval, LinkBandwidth::Gbps80);
        cm80.attach_router(dock, 0x8086, 0x5781, DOCK_UUID).unwrap();
        cm80.approve_router_dma(dock).unwrap();
        cm80.open_tunnel(dock, TunnelKind::DisplayPort, 36_000).unwrap();
        cm80.open_tunnel(dock, TunnelKind::Pcie, 32_000).unwrap();
        cm80.open_tunnel(dock, TunnelKind::Usb3, 10_000).unwrap();
        assert_eq!(cm80.allocated_bandwidth_mbps(), 78_000);
        assert_eq!(cm80.available_bandwidth_mbps(), 2_000);
        assert_eq!(
            cm80.open_tunnel(dock, TunnelKind::HostToHost, 4_000),
            Err(TunnelError::InsufficientBandwidth {
                requested_mbps: 4_000,
                available_mbps: 2_000,
                capacity_mbps: 80_000,
            })
        );
    }

    #[test]
    fn hop_ids_are_recycled_on_close_and_parent_order_enforced() {
        let mut cm = Usb4ConnectionManager::new(SecurityLevel::UserApproval, LinkBandwidth::Gbps40);
        let dock = RouterRouteString::from_ports(&[1]).unwrap();
        let child = dock.child(4).unwrap();

        // Attaching a child before its parent router fails.
        assert_eq!(
            cm.attach_router(child, 0x144D, 0xA80A, NVME_UUID),
            Err(TunnelError::ParentNotAttached(dock))
        );
        cm.attach_router(dock, 0x8086, 0x15EF, DOCK_UUID).unwrap();
        cm.attach_router(child, 0x144D, 0xA80A, NVME_UUID).unwrap();

        assert_eq!(
            cm.open_tunnel(dock, TunnelKind::Usb3, 0),
            Err(TunnelError::ZeroBandwidth)
        );

        let t1 = cm.open_tunnel(dock, TunnelKind::Usb3, 5_000).unwrap();
        assert_eq!(t1.ingress_hop_id, 8);
        assert_eq!(t1.egress_hop_id, 9);

        cm.close_tunnel(t1.id).unwrap();
        assert_eq!(cm.allocated_hop_id_count(), 0);

        // Next tunnel recycles HopIDs 8 and 9.
        let t2 = cm.open_tunnel(child, TunnelKind::DisplayPort, 10_000).unwrap();
        assert_eq!(t2.ingress_hop_id, 8);
        assert_eq!(t2.egress_hop_id, 9);
    }

    #[test]
    fn malformed_raw_route_strings_and_root_attachment_are_rejected() {
        let mut cm = Usb4ConnectionManager::new(SecurityLevel::UserApproval, LinkBandwidth::Gbps40);
        // Root router cannot be attached as a downstream router.
        assert_eq!(
            cm.attach_router(RouterRouteString::root(), 0x8086, 0x15EF, DOCK_UUID),
            Err(TunnelError::InvalidPort(0))
        );
        // Non-contiguous gap (byte 1 = 0, byte 2 = 2).
        let gap = RouterRouteString::from_raw(0x0002_0001);
        assert!(!gap.is_valid());
        assert_eq!(gap.child(3), Err(TunnelError::InvalidPort(0)));
        assert!(!gap.is_self_or_descendant_of(RouterRouteString::from_ports(&[1]).unwrap()));
        assert_eq!(
            cm.attach_router(gap, 0x8086, 0x15EF, DOCK_UUID),
            Err(TunnelError::InvalidPort(0))
        );
        // Port number > 63.
        let bad_port = RouterRouteString::from_raw(0x40);
        assert_eq!(
            cm.attach_router(bad_port, 0x8086, 0x15EF, DOCK_UUID),
            Err(TunnelError::InvalidPort(0x40))
        );
        // Depth > 6 (7 hops).
        let too_deep = RouterRouteString::from_raw(0x07_06_05_04_03_02_01);
        assert_eq!(
            cm.attach_router(too_deep, 0x8086, 0x15EF, DOCK_UUID),
            Err(TunnelError::RouteDepthExceeded)
        );
    }
}
