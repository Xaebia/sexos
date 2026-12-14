// SPDX-License-Identifier: GPL-3.0-only
#![forbid(unsafe_code)]

//! X9 2-Node Cross-Laptop Cluster Mesh & Live Cutover Coordinator.
//!
//! Pure `#![no_std]` + `alloc` protocol and state-machine primitives shared
//! between SexOS user/kernel services and host bridges across the
//! **Alienware x17** (NVIDIA RTX 3070) and **AMD TUF A14** (32 GiB Radeon 8060S):
//!
//! - [`X9MeshSession`]: `X9MS` v1 wire codec (36-byte header + 32-byte HMAC-SHA256 tag),
//!   64-bit sliding [`AntiReplayWindow`], and O(1) generation-indexed capability
//!   revocation ([`CapabilityTable`]).
//! - [`RemoteServiceKind`] & [`ServiceProxyRouter`]: capability-gated proxy
//!   routing across [`ClusterNode::AlienwareX17`] and [`ClusterNode::AmdTufA14`].
//! - [`LiveCutoverSession`]: `SXMG` v1 (48-byte header) iterative dirty-page
//!   pre-copy live migration with a `DEFAULT_MAX_CUTOVER_US = 15_000` (<= 15 ms)
//!   stop-and-copy SLA and automatic [`CutoverPhase::AbortedSourceLive`] rollback
//!   on timeout.

use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use crate::auth::{ct_eq_32, hmac_sha256, Sha256};

// ---------------------------------------------------------------------------
// Wire Constants
// ---------------------------------------------------------------------------

/// 4-byte wire magic for X9 cluster mesh packets (`"X9MS"`).
pub const X9MS_MAGIC: [u8; 4] = *b"X9MS";
/// Current `X9MS` wire format version.
pub const X9MS_VERSION: u16 = 1;
/// Fixed `X9MS` v1 binary header length in bytes.
pub const X9MS_HEADER_LEN: usize = 36;
/// Trailing HMAC-SHA256 authentication tag length in bytes.
pub const X9MS_MAC_LEN: usize = 32;
/// Minimum encoded `X9MS` packet length (`36B header + 32B MAC`).
pub const X9MS_OVERHEAD: usize = X9MS_HEADER_LEN + X9MS_MAC_LEN;
/// Maximum `X9MS` payload size (4 MiB).
pub const X9MS_MAX_PAYLOAD: usize = 4 * 1024 * 1024;

/// 4-byte wire magic for SexOS live migration cutover frames (`"SXMG"`).
pub const SXMG_MAGIC: [u8; 4] = *b"SXMG";
/// Current `SXMG` wire format version.
pub const SXMG_VERSION: u16 = 1;
/// Fixed `SXMG` v1 binary header length in bytes.
pub const SXMG_HEADER_LEN: usize = 48;

/// Default maximum stop-and-copy cutover duration in microseconds (15 ms SLA).
pub const DEFAULT_MAX_CUTOVER_US: u32 = 15_000;
/// Default memory page size in bytes (4 KiB).
pub const DEFAULT_PAGE_SIZE: u32 = 4096;
/// Default maximum iterative pre-copy rounds before cutover decision.
pub const DEFAULT_MAX_PRECOPY_ROUNDS: u32 = 16;
/// Default dirty-page convergence threshold for entering stop-and-copy.
pub const DEFAULT_CONVERGENCE_PAGES: u32 = 64;

/// Size of the sliding anti-replay window in packets.
pub const REPLAY_WINDOW_BITS: u64 = 64;
/// Maximum number of slots in an O(1) [`CapabilityTable`].
pub const MAX_CAP_SLOTS: usize = 4096;

const CAP_SLOT_MASK: u32 = 0x0FFF;
const CAP_GEN_SHIFT: u32 = 12;
const MAX_CAP_GEN: u32 = 0x000F_FFFF;

const X9MS_MAC_DOMAIN: &[u8] = b"x9.mesh.v1|";
const X9MS_KDF_DOMAIN: &[u8] = b"x9.mesh.kdf.v1|";

/// `X9MS` header flag: payload is confidentiality-protected at transport layer.
pub const X9MS_FLAG_ENCRYPTED: u8 = 1 << 0;
/// `X9MS` header flag: payload is compressed.
pub const X9MS_FLAG_COMPRESSED: u8 = 1 << 1;
/// `X9MS` header flag: priority / low-latency control path.
pub const X9MS_FLAG_URGENT: u8 = 1 << 2;
/// `X9MS` header flag: receiver must acknowledge packet.
pub const X9MS_FLAG_ACK_REQUIRED: u8 = 1 << 3;

// ---------------------------------------------------------------------------
// Cluster Nodes & Hardware Profiles
// ---------------------------------------------------------------------------

/// Physical nodes participating in the 2-node X9 cross-laptop cluster.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ClusterNode {
    /// Alienware x17: NVIDIA RTX 3070 (8 GiB VRAM) + 240 Hz display.
    AlienwareX17 = 1,
    /// ASUS TUF A14: AMD Strix Halo Radeon 8060S (32 GiB unified memory).
    AmdTufA14 = 2,
}

impl ClusterNode {
    /// Decodes a wire byte into a [`ClusterNode`].
    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            1 => Some(Self::AlienwareX17),
            2 => Some(Self::AmdTufA14),
            _ => None,
        }
    }

    /// Returns the stable human-readable node identifier.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::AlienwareX17 => "alienware-x17",
            Self::AmdTufA14 => "amd-tuf-a14",
        }
    }

    /// Returns the other node in the 2-node X9 cluster.
    pub fn peer(self) -> Self {
        match self {
            Self::AlienwareX17 => Self::AmdTufA14,
            Self::AmdTufA14 => Self::AlienwareX17,
        }
    }

    fn index(self) -> usize {
        match self {
            Self::AlienwareX17 => 0,
            Self::AmdTufA14 => 1,
        }
    }
}

/// Capabilities and live telemetry profile for a cluster node.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NodeHardwareProfile {
    pub node: ClusterNode,
    pub gpu_name: &'static str,
    pub gpu_memory_mib: u32,
    pub unified_memory: bool,
    pub display_hz: u16,
    pub hosted_services_mask: u8,
    pub online: bool,
    pub rtt_us: u32,
    pub load_pct: u8,
}

impl NodeHardwareProfile {
    /// Default hardware profile for the Alienware x17 (RTX 3070, 8 GiB VRAM, 240 Hz).
    pub fn alienware_x17() -> Self {
        Self {
            node: ClusterNode::AlienwareX17,
            gpu_name: "NVIDIA GeForce RTX 3070 Laptop GPU",
            gpu_memory_mib: 8 * 1024,
            unified_memory: false,
            display_hz: 240,
            hosted_services_mask: RemoteServiceKind::SexFilesDir.bit()
                | RemoteServiceKind::SomaCraftHub.bit()
                | RemoteServiceKind::GpuComputeRtx.bit()
                | RemoteServiceKind::ZebraLlm.bit()
                | RemoteServiceKind::WebGpu240Hz.bit(),
            online: true,
            rtt_us: 250,
            load_pct: 15,
        }
    }

    /// Default hardware profile for the AMD TUF A14 (32 GiB Radeon 8060S unified memory).
    pub fn amd_tuf_a14() -> Self {
        Self {
            node: ClusterNode::AmdTufA14,
            gpu_name: "AMD Radeon 8060S (Strix Halo 32 GiB Unified)",
            gpu_memory_mib: 32 * 1024,
            unified_memory: true,
            display_hz: 165,
            hosted_services_mask: RemoteServiceKind::SexFilesDir.bit()
                | RemoteServiceKind::SomaCraftHub.bit()
                | RemoteServiceKind::GpuComputeRadeon.bit()
                | RemoteServiceKind::ZebraLlm.bit()
                | RemoteServiceKind::WebGpu240Hz.bit(),
            online: true,
            rtt_us: 250,
            load_pct: 15,
        }
    }

    /// Returns `true` if this node advertises support for `service`.
    pub fn hosts_service(&self, service: RemoteServiceKind) -> bool {
        (self.hosted_services_mask & service.bit()) != 0
    }
}

// ---------------------------------------------------------------------------
// Remote Services & Capability Rights
// ---------------------------------------------------------------------------

/// Capability-proxied services routed across the 2-node X9 cluster.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum RemoteServiceKind {
    SexFilesDir = 1,
    SomaCraftHub = 2,
    GpuComputeRadeon = 3,
    GpuComputeRtx = 4,
    ZebraLlm = 5,
    WebGpu240Hz = 6,
}

impl RemoteServiceKind {
    /// Decodes a wire byte into a [`RemoteServiceKind`].
    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            1 => Some(Self::SexFilesDir),
            2 => Some(Self::SomaCraftHub),
            3 => Some(Self::GpuComputeRadeon),
            4 => Some(Self::GpuComputeRtx),
            5 => Some(Self::ZebraLlm),
            6 => Some(Self::WebGpu240Hz),
            _ => None,
        }
    }

    /// Returns the canonical service identifier string.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::SexFilesDir => "sexfiles-dir",
            Self::SomaCraftHub => "soma-craft-hub",
            Self::GpuComputeRadeon => "gpu-compute-radeon",
            Self::GpuComputeRtx => "gpu-compute-rtx",
            Self::ZebraLlm => "zebra-llm",
            Self::WebGpu240Hz => "webgpu-240hz",
        }
    }

    /// Single-bit service mask inside [`NodeHardwareProfile::hosted_services_mask`].
    pub const fn bit(self) -> u8 {
        1u8 << ((self as u8) - 1)
    }

    /// Returns the hardware-preferred home node for `self`.
    pub const fn preferred_node(self) -> ClusterNode {
        match self {
            Self::GpuComputeRadeon | Self::ZebraLlm | Self::SomaCraftHub => ClusterNode::AmdTufA14,
            Self::GpuComputeRtx | Self::WebGpu240Hz => ClusterNode::AlienwareX17,
            Self::SexFilesDir => ClusterNode::AmdTufA14,
        }
    }

    /// Returns `true` when this service is strictly pinned to one GPU vendor node.
    pub const fn is_vendor_pinned(self) -> bool {
        matches!(self, Self::GpuComputeRadeon | Self::GpuComputeRtx)
    }
}

/// Bitmask of capability rights checked before routing or invoking a service.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ServiceRights(u8);

impl ServiceRights {
    pub const NONE: Self = Self(0);
    pub const READ: Self = Self(1 << 0);
    pub const WRITE: Self = Self(1 << 1);
    pub const EXECUTE: Self = Self(1 << 2);
    pub const STREAM: Self = Self(1 << 3);
    pub const MIGRATE: Self = Self(1 << 4);
    pub const ALL: Self = Self(0b0001_1111);

    /// Parses a raw byte, rejecting unknown reserved permission bits.
    pub const fn from_u8(bits: u8) -> Option<Self> {
        if bits & !Self::ALL.0 != 0 {
            None
        } else {
            Some(Self(bits))
        }
    }

    /// Returns the raw permission bitmask.
    pub const fn bits(self) -> u8 {
        self.0
    }

    /// Combines two permission sets.
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// Returns `true` if `self` grants every bit requested in `need`.
    pub const fn contains(self, need: Self) -> bool {
        (self.0 & need.0) == need.0
    }
}

// ---------------------------------------------------------------------------
// 64-Bit Sliding Anti-Replay Window
// ---------------------------------------------------------------------------

/// Errors reported by [`AntiReplayWindow`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReplayError {
    /// Sequence number was already accepted within the 64-packet window.
    Duplicate,
    /// Sequence number fell behind `highest_seq - 63`.
    TooOld,
}

/// Constant-memory 64-bit sliding anti-replay window (RFC 6479 style).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AntiReplayWindow {
    highest_seq: u64,
    bitmap: u64,
    initialized: bool,
}

impl Default for AntiReplayWindow {
    fn default() -> Self {
        Self::new()
    }
}

impl AntiReplayWindow {
    /// Creates an empty 64-packet sliding window.
    pub const fn new() -> Self {
        Self {
            highest_seq: 0,
            bitmap: 0,
            initialized: false,
        }
    }

    /// Checks whether `seq` would be accepted without mutating window state.
    ///
    /// Callers must verify packet authentication tags before calling [`Self::accept`]
    /// so unauthenticated packets cannot advance the window.
    pub fn check(&self, seq: u64) -> Result<(), ReplayError> {
        if !self.initialized {
            return Ok(());
        }
        if seq > self.highest_seq {
            return Ok(());
        }
        let diff = self.highest_seq - seq;
        if diff >= REPLAY_WINDOW_BITS {
            return Err(ReplayError::TooOld);
        }
        if ((self.bitmap >> diff) & 1) != 0 {
            return Err(ReplayError::Duplicate);
        }
        Ok(())
    }

    /// Records `seq` as accepted, advancing the sliding window if `seq > highest_seq`.
    pub fn accept(&mut self, seq: u64) -> Result<(), ReplayError> {
        self.check(seq)?;
        if !self.initialized {
            self.highest_seq = seq;
            self.bitmap = 1;
            self.initialized = true;
            return Ok(());
        }
        if seq > self.highest_seq {
            let shift = seq - self.highest_seq;
            if shift >= REPLAY_WINDOW_BITS {
                self.bitmap = 1;
            } else {
                self.bitmap = (self.bitmap << shift) | 1;
            }
            self.highest_seq = seq;
        } else {
            let diff = self.highest_seq - seq;
            self.bitmap |= 1u64 << diff;
        }
        Ok(())
    }

    /// Returns the highest sequence number accepted so far, if any.
    pub const fn highest_seq(&self) -> Option<u64> {
        if self.initialized {
            Some(self.highest_seq)
        } else {
            None
        }
    }

    /// Returns the raw 64-bit seen-packet bitmap relative to `highest_seq`.
    pub const fn bitmap(&self) -> u64 {
        self.bitmap
    }
}

// ---------------------------------------------------------------------------
// O(1) Generation-Indexed Capability Table & Revocation
// ---------------------------------------------------------------------------

/// Target node constraint attached to a capability grant.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NodeConstraint {
    Any,
    Only(ClusterNode),
}

impl NodeConstraint {
    /// Returns `true` if `node` satisfies this constraint.
    pub const fn allows(self, node: ClusterNode) -> bool {
        match self {
            Self::Any => true,
            Self::Only(allowed) => (allowed as u8) == (node as u8),
        }
    }
}

/// Capability grant stored in an O(1) slot of [`CapabilityTable`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CapabilityGrant {
    pub service: RemoteServiceKind,
    pub rights: ServiceRights,
    pub target: NodeConstraint,
    pub path_prefix: String,
    pub expires_at_us: Option<u64>,
}

/// Errors returned by capability validation, minting, or routing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CapError {
    InvalidCapId,
    UnknownCapability,
    Revoked,
    Expired,
    ServiceMismatch,
    InsufficientRights,
    TargetNodeDenied,
    PathDenied,
    InvalidPath,
    CapacityExhausted,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct CapSlot {
    generation: u32,
    active: bool,
    revoked: bool,
    grant: Option<CapabilityGrant>,
}

impl CapSlot {
    const fn empty() -> Self {
        Self {
            generation: 0,
            active: false,
            revoked: false,
            grant: None,
        }
    }
}

/// O(1) capability store and revocation table backed by generation-tagged slots.
///
/// Each `cap_id` encodes `(generation << 12) | slot_index`, allowing mint, lookup,
/// verification, and revocation in strict O(1) time without hashing or linear scans.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CapabilityTable {
    slots: Vec<CapSlot>,
    free_list: Vec<u16>,
    active_count: usize,
}

impl CapabilityTable {
    /// Creates an empty [`CapabilityTable`].
    pub fn new() -> Self {
        Self::default()
    }

    fn decode_cap_id(cap_id: u32) -> Result<(usize, u32), CapError> {
        if cap_id == 0 {
            return Err(CapError::InvalidCapId);
        }
        let slot_idx = (cap_id & CAP_SLOT_MASK) as usize;
        let generation = cap_id >> CAP_GEN_SHIFT;
        if slot_idx >= MAX_CAP_SLOTS || generation == 0 || generation > MAX_CAP_GEN {
            return Err(CapError::InvalidCapId);
        }
        Ok((slot_idx, generation))
    }

    fn encode_cap_id(slot_idx: usize, generation: u32) -> u32 {
        ((generation & MAX_CAP_GEN) << CAP_GEN_SHIFT) | ((slot_idx as u32) & CAP_SLOT_MASK)
    }

    /// Mints a new capability grant and returns its generation-tagged `cap_id` in O(1).
    pub fn mint(&mut self, mut grant: CapabilityGrant) -> Result<u32, CapError> {
        if !grant.path_prefix.is_empty() {
            grant.path_prefix = clean_cluster_path(&grant.path_prefix).ok_or(CapError::InvalidPath)?;
        }

        while let Some(idx) = self.free_list.pop() {
            let slot_idx = idx as usize;
            let slot = &mut self.slots[slot_idx];
            if slot.active {
                continue;
            }
            // Generations advance monotonically so superseded cap_ids always fail as Revoked.
            let next_gen = slot.generation + 1;
            slot.generation = next_gen;
            slot.active = true;
            slot.revoked = false;
            slot.grant = Some(grant);
            self.active_count += 1;
            return Ok(Self::encode_cap_id(slot_idx, next_gen));
        }

        if self.slots.len() >= MAX_CAP_SLOTS {
            return Err(CapError::CapacityExhausted);
        }
        let slot_idx = self.slots.len();
        let generation = 1u32;
        self.slots.push(CapSlot {
            generation,
            active: true,
            revoked: false,
            grant: Some(grant),
        });
        self.active_count += 1;
        Ok(Self::encode_cap_id(slot_idx, generation))
    }

    /// Installs a peer-minted `cap_id` into its exact slot in O(1) time.
    ///
    /// Rejects already-revoked or superseded capability generations.
    pub fn install(&mut self, cap_id: u32, mut grant: CapabilityGrant) -> Result<(), CapError> {
        let (slot_idx, generation) = Self::decode_cap_id(cap_id)?;
        if !grant.path_prefix.is_empty() {
            grant.path_prefix = clean_cluster_path(&grant.path_prefix).ok_or(CapError::InvalidPath)?;
        }
        if slot_idx >= self.slots.len() {
            self.slots.resize_with(slot_idx + 1, CapSlot::empty);
        }
        let slot = &mut self.slots[slot_idx];
        if generation < slot.generation {
            return Err(CapError::Revoked);
        }
        if generation == slot.generation && slot.revoked {
            return Err(CapError::Revoked);
        }
        if slot.active {
            // Do not overwrite another live capability on the same slot index.
            return Err(CapError::CapacityExhausted);
        }
        slot.generation = generation;
        slot.active = true;
        slot.revoked = false;
        slot.grant = Some(grant);
        self.active_count += 1;
        Ok(())
    }

    /// Revokes `cap_id` in strict O(1) time.
    ///
    /// Returns `Ok(true)` if `cap_id` transitioned from live to revoked, `Ok(false)`
    /// if it was already revoked or superseded, or `Err(CapError::InvalidCapId)` if malformed.
    pub fn revoke(&mut self, cap_id: u32) -> Result<bool, CapError> {
        let (slot_idx, generation) = Self::decode_cap_id(cap_id)?;
        if slot_idx >= self.slots.len() {
            // Record a pre-emptive tombstone so a delayed packet for this ID fails closed.
            self.slots.resize_with(slot_idx + 1, CapSlot::empty);
            self.slots[slot_idx] = CapSlot {
                generation,
                active: false,
                revoked: true,
                grant: None,
            };
            return Ok(true);
        }

        let slot = &mut self.slots[slot_idx];
        if generation < slot.generation {
            // Old capability was already superseded; never touch the newer generation.
            return Ok(false);
        }
        if generation > slot.generation {
            // Pre-emptive revocation of a newer peer-minted generation.
            if slot.active {
                self.active_count = self.active_count.saturating_sub(1);
            }
            slot.generation = generation;
            slot.active = false;
            slot.revoked = true;
            slot.grant = None;
            return Ok(true);
        }

        if slot.revoked && !slot.active {
            return Ok(false);
        }
        let was_active = slot.active;
        slot.active = false;
        slot.revoked = true;
        slot.grant = None;
        if was_active {
            self.active_count = self.active_count.saturating_sub(1);
            if slot.generation < MAX_CAP_GEN {
                self.free_list.push(slot_idx as u16);
            }
        }
        Ok(was_active)
    }

    /// Returns `true` in O(1) if `cap_id` has been revoked or superseded.
    pub fn is_revoked(&self, cap_id: u32) -> bool {
        let Ok((slot_idx, generation)) = Self::decode_cap_id(cap_id) else {
            return false;
        };
        let Some(slot) = self.slots.get(slot_idx) else {
            return false;
        };
        if slot.generation == 0 {
            return false;
        }
        generation < slot.generation || (generation == slot.generation && slot.revoked)
    }

    fn lookup_live_slot(&self, cap_id: u32, now_us: u64) -> Result<&CapabilityGrant, CapError> {
        let (slot_idx, generation) = Self::decode_cap_id(cap_id)?;
        let slot = self.slots.get(slot_idx).ok_or(CapError::UnknownCapability)?;
        if slot.generation == 0 || generation > slot.generation {
            return Err(CapError::UnknownCapability);
        }
        if generation < slot.generation || slot.revoked {
            return Err(CapError::Revoked);
        }
        if !slot.active {
            return Err(CapError::UnknownCapability);
        }
        let grant = slot.grant.as_ref().ok_or(CapError::UnknownCapability)?;
        if let Some(exp) = grant.expires_at_us {
            if now_us > exp {
                return Err(CapError::Expired);
            }
        }
        Ok(grant)
    }

    /// Transport-level O(1) capability check (service, expiry, and target node; path is
    /// checked by the service handler or [`ServiceProxyRouter`]).
    pub fn verify_transport(
        &self,
        cap_id: u32,
        service: RemoteServiceKind,
        target_node: ClusterNode,
        now_us: u64,
    ) -> Result<&CapabilityGrant, CapError> {
        let grant = self.lookup_live_slot(cap_id, now_us)?;
        if grant.service != service {
            return Err(CapError::ServiceMismatch);
        }
        if !grant.target.allows(target_node) {
            return Err(CapError::TargetNodeDenied);
        }
        Ok(grant)
    }

    /// Looks up and validates `cap_id` against service, rights, expiry, and path in O(1).
    pub fn verify_grant(
        &self,
        cap_id: u32,
        service: RemoteServiceKind,
        need_rights: ServiceRights,
        resource_path: Option<&str>,
        now_us: u64,
    ) -> Result<&CapabilityGrant, CapError> {
        let grant = self.lookup_live_slot(cap_id, now_us)?;
        if grant.service != service {
            return Err(CapError::ServiceMismatch);
        }
        if !grant.rights.contains(need_rights) {
            return Err(CapError::InsufficientRights);
        }
        if !grant.path_prefix.is_empty() {
            let raw_path = resource_path.ok_or(CapError::PathDenied)?;
            let normalized = clean_cluster_path(raw_path).ok_or(CapError::InvalidPath)?;
            if !within_path_prefix(&normalized, &grant.path_prefix) {
                return Err(CapError::PathDenied);
            }
        }
        Ok(grant)
    }

    /// Full O(1) capability check including target node constraint.
    pub fn verify(
        &self,
        cap_id: u32,
        service: RemoteServiceKind,
        need_rights: ServiceRights,
        target_node: ClusterNode,
        resource_path: Option<&str>,
        now_us: u64,
    ) -> Result<&CapabilityGrant, CapError> {
        let grant = self.verify_grant(cap_id, service, need_rights, resource_path, now_us)?;
        if !grant.target.allows(target_node) {
            return Err(CapError::TargetNodeDenied);
        }
        Ok(grant)
    }

    /// Number of currently live, unrevoked capabilities.
    pub const fn active_count(&self) -> usize {
        self.active_count
    }
}

/// Normalizes an absolute cluster path and rejects traversal (`..`) or NUL bytes.
pub fn clean_cluster_path(path: &str) -> Option<String> {
    if path.is_empty() || path.contains('\0') {
        return None;
    }
    let mut parts: Vec<&str> = Vec::new();
    for seg in path.split('/') {
        match seg {
            "" | "." => {}
            ".." => return None,
            s => parts.push(s),
        }
    }
    let mut out = String::from("/");
    for (idx, seg) in parts.iter().enumerate() {
        if idx > 0 {
            out.push('/');
        }
        out.push_str(seg);
    }
    Some(out)
}

fn within_path_prefix(path: &str, prefix: &str) -> bool {
    prefix == "/"
        || path == prefix
        || (path.starts_with(prefix) && path.as_bytes().get(prefix.len()) == Some(&b'/'))
}

// ---------------------------------------------------------------------------
// X9MS v1 Wire Header & Authenticated Mesh Session
// ---------------------------------------------------------------------------

/// `X9MS` v1 packet categories.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MeshPacketKind {
    Handshake = 1,
    CapInvoke = 2,
    CapReply = 3,
    CapRevoke = 4,
    Heartbeat = 5,
    CutoverControl = 6,
    CutoverPageBatch = 7,
}

impl MeshPacketKind {
    /// Decodes a wire byte into a [`MeshPacketKind`].
    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            1 => Some(Self::Handshake),
            2 => Some(Self::CapInvoke),
            3 => Some(Self::CapReply),
            4 => Some(Self::CapRevoke),
            5 => Some(Self::Heartbeat),
            6 => Some(Self::CutoverControl),
            7 => Some(Self::CutoverPageBatch),
            _ => None,
        }
    }
}

/// Decoded `X9MS` v1 36-byte fixed wire header.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct X9MsHeader {
    pub version: u16,
    pub kind: MeshPacketKind,
    pub flags: u8,
    pub session_id: u64,
    pub seq: u64,
    pub cap_id: u32,
    pub src_node: ClusterNode,
    pub dst_node: ClusterNode,
    pub service: Option<RemoteServiceKind>,
    pub reserved: u8,
    pub payload_len: u32,
}

impl X9MsHeader {
    /// Encodes the 36-byte `X9MS` v1 header in little-endian wire order.
    pub fn encode(&self, out: &mut [u8; X9MS_HEADER_LEN]) {
        out[0..4].copy_from_slice(&X9MS_MAGIC);
        out[4..6].copy_from_slice(&self.version.to_le_bytes());
        out[6] = self.kind as u8;
        out[7] = self.flags;
        out[8..16].copy_from_slice(&self.session_id.to_le_bytes());
        out[16..24].copy_from_slice(&self.seq.to_le_bytes());
        out[24..28].copy_from_slice(&self.cap_id.to_le_bytes());
        out[28] = self.src_node as u8;
        out[29] = self.dst_node as u8;
        out[30] = self.service.map_or(0, |s| s as u8);
        out[31] = self.reserved;
        out[32..36].copy_from_slice(&self.payload_len.to_le_bytes());
    }

    /// Serializes the header into a 36-byte array.
    pub fn to_bytes(&self) -> [u8; X9MS_HEADER_LEN] {
        let mut buf = [0u8; X9MS_HEADER_LEN];
        self.encode(&mut buf);
        buf
    }

    /// Parses and validates a 36-byte `X9MS` v1 header slice.
    pub fn decode(bytes: &[u8]) -> Result<Self, MeshError> {
        if bytes.len() < X9MS_HEADER_LEN {
            return Err(MeshError::Truncated);
        }
        if bytes[0..4] != X9MS_MAGIC {
            return Err(MeshError::BadMagic);
        }
        let version = u16::from_le_bytes([bytes[4], bytes[5]]);
        if version != X9MS_VERSION {
            return Err(MeshError::UnsupportedVersion(version));
        }
        let kind = MeshPacketKind::from_u8(bytes[6]).ok_or(MeshError::UnknownPacketKind(bytes[6]))?;
        let flags = bytes[7];
        let session_id = u64::from_le_bytes([
            bytes[8], bytes[9], bytes[10], bytes[11], bytes[12], bytes[13], bytes[14], bytes[15],
        ]);
        let seq = u64::from_le_bytes([
            bytes[16], bytes[17], bytes[18], bytes[19], bytes[20], bytes[21], bytes[22], bytes[23],
        ]);
        let cap_id = u32::from_le_bytes([bytes[24], bytes[25], bytes[26], bytes[27]]);
        let src_node = ClusterNode::from_u8(bytes[28]).ok_or(MeshError::UnknownNode(bytes[28]))?;
        let dst_node = ClusterNode::from_u8(bytes[29]).ok_or(MeshError::UnknownNode(bytes[29]))?;
        let service = match bytes[30] {
            0 => None,
            raw => Some(
                RemoteServiceKind::from_u8(raw).ok_or(MeshError::UnknownService(raw))?,
            ),
        };
        let reserved = bytes[31];
        let payload_len = u32::from_le_bytes([bytes[32], bytes[33], bytes[34], bytes[35]]);
        if (payload_len as usize) > X9MS_MAX_PAYLOAD {
            return Err(MeshError::PayloadTooLarge(payload_len));
        }
        Ok(Self {
            version,
            kind,
            flags,
            session_id,
            seq,
            cap_id,
            src_node,
            dst_node,
            service,
            reserved,
            payload_len,
        })
    }
}

/// Errors produced by [`X9MeshSession`] packet sealing, verification, and capability checks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MeshError {
    Truncated,
    BadMagic,
    UnsupportedVersion(u16),
    UnknownPacketKind(u8),
    UnknownNode(u8),
    UnknownService(u8),
    PayloadTooLarge(u32),
    LengthMismatch,
    SessionMismatch,
    PeerMismatch,
    BadMac,
    Replay(ReplayError),
    Capability(CapError),
    MissingServiceForInvoke,
    SeqExhausted,
}

impl From<ReplayError> for MeshError {
    fn from(err: ReplayError) -> Self {
        Self::Replay(err)
    }
}

impl From<CapError> for MeshError {
    fn from(err: CapError) -> Self {
        Self::Capability(err)
    }
}

/// Derives a 32-byte `X9MS` v1 session key from a pre-shared key, both nonces, and `session_id`.
pub fn derive_mesh_session_key(
    psk: &[u8],
    client_nonce: &[u8; 32],
    server_nonce: &[u8; 32],
    session_id: u64,
) -> [u8; 32] {
    let mut material = [0u8; 87];
    let mut at = 0usize;
    material[at..at + X9MS_KDF_DOMAIN.len()].copy_from_slice(X9MS_KDF_DOMAIN);
    at += X9MS_KDF_DOMAIN.len();
    material[at..at + 32].copy_from_slice(client_nonce);
    at += 32;
    material[at..at + 32].copy_from_slice(server_nonce);
    at += 32;
    material[at..at + 8].copy_from_slice(&session_id.to_le_bytes());
    at += 8;
    hmac_sha256(psk, &material[..at])
}

/// Authenticated 2-node X9 cluster mesh session (`X9MS` v1).
#[derive(Clone, Debug)]
pub struct X9MeshSession {
    session_id: u64,
    local_node: ClusterNode,
    peer_node: ClusterNode,
    session_key: [u8; 32],
    tx_seq: u64,
    replay_window: AntiReplayWindow,
    caps: CapabilityTable,
    max_payload: usize,
}

impl X9MeshSession {
    /// Creates an authenticated mesh session between `local_node` and `local_node.peer()`.
    pub fn new(session_id: u64, local_node: ClusterNode, session_key: [u8; 32]) -> Self {
        Self {
            session_id,
            local_node,
            peer_node: local_node.peer(),
            session_key,
            tx_seq: 1,
            replay_window: AntiReplayWindow::new(),
            caps: CapabilityTable::new(),
            max_payload: X9MS_MAX_PAYLOAD,
        }
    }

    /// Returns the session identifier.
    pub const fn session_id(&self) -> u64 {
        self.session_id
    }

    /// Returns the local cluster node.
    pub const fn local_node(&self) -> ClusterNode {
        self.local_node
    }

    /// Returns the remote peer node.
    pub const fn peer_node(&self) -> ClusterNode {
        self.peer_node
    }

    /// Returns the next outbound sequence number.
    pub const fn next_tx_seq(&self) -> u64 {
        self.tx_seq
    }

    /// Provides read access to the 64-bit sliding anti-replay window.
    pub const fn replay_window(&self) -> &AntiReplayWindow {
        &self.replay_window
    }

    /// Provides read access to the O(1) capability table.
    pub const fn caps(&self) -> &CapabilityTable {
        &self.caps
    }

    /// Provides mutable access to the O(1) capability table.
    pub fn caps_mut(&mut self) -> &mut CapabilityTable {
        &mut self.caps
    }

    /// Mints a capability in the session's O(1) table.
    pub fn mint_capability(&mut self, grant: CapabilityGrant) -> Result<u32, CapError> {
        self.caps.mint(grant)
    }

    /// Installs a peer-issued capability into the session's O(1) table.
    pub fn install_capability(&mut self, cap_id: u32, grant: CapabilityGrant) -> Result<(), CapError> {
        self.caps.install(cap_id, grant)
    }

    /// Revokes `cap_id` in strict O(1) time.
    pub fn revoke_capability(&mut self, cap_id: u32) -> Result<bool, CapError> {
        self.caps.revoke(cap_id)
    }

    fn compute_mac(&self, header_and_payload: &[u8]) -> [u8; X9MS_MAC_LEN] {
        // Pre-hash domain + frame prefix into HMAC inner input via single contiguous buffer
        // or two-step key-hashed digest when needed; using SHA-256 domain-prefixed message
        // keeps stack usage bounded without copying multi-megabyte payloads.
        let mut inner_hasher = Sha256::new();
        let mut k_block = [0u8; 64];
        k_block[..32].copy_from_slice(&self.session_key);
        let mut ipad = [0x36u8; 64];
        let mut opad = [0x5cu8; 64];
        for i in 0..64 {
            ipad[i] ^= k_block[i];
            opad[i] ^= k_block[i];
        }
        inner_hasher.update(&ipad);
        inner_hasher.update(X9MS_MAC_DOMAIN);
        inner_hasher.update(header_and_payload);
        let inner = inner_hasher.finalize();

        let mut outer_hasher = Sha256::new();
        outer_hasher.update(&opad);
        outer_hasher.update(&inner);
        outer_hasher.finalize()
    }

    /// Seals an `X9MS` v1 packet (`36B header + payload + 32B MAC tag`).
    pub fn seal_packet(
        &mut self,
        kind: MeshPacketKind,
        flags: u8,
        cap_id: u32,
        service: Option<RemoteServiceKind>,
        payload: &[u8],
    ) -> Result<Vec<u8>, MeshError> {
        if payload.len() > self.max_payload {
            return Err(MeshError::PayloadTooLarge(payload.len() as u32));
        }
        if self.tx_seq == u64::MAX {
            return Err(MeshError::SeqExhausted);
        }
        let seq = self.tx_seq;
        self.tx_seq += 1;

        let header = X9MsHeader {
            version: X9MS_VERSION,
            kind,
            flags,
            session_id: self.session_id,
            seq,
            cap_id,
            src_node: self.local_node,
            dst_node: self.peer_node,
            service,
            reserved: 0,
            payload_len: payload.len() as u32,
        };

        let mut out = Vec::with_capacity(X9MS_OVERHEAD + payload.len());
        out.extend_from_slice(&header.to_bytes());
        out.extend_from_slice(payload);
        let mac = self.compute_mac(&out);
        out.extend_from_slice(&mac);
        Ok(out)
    }

    /// Convenience helper to seal an authenticated `CapInvoke` packet for `service`.
    pub fn seal_cap_invoke(
        &mut self,
        cap_id: u32,
        service: RemoteServiceKind,
        payload: &[u8],
    ) -> Result<Vec<u8>, MeshError> {
        self.seal_packet(
            MeshPacketKind::CapInvoke,
            X9MS_FLAG_ACK_REQUIRED,
            cap_id,
            Some(service),
            payload,
        )
    }

    /// Seals a `CapRevoke` notification frame for O(1) peer-side revocation.
    pub fn seal_cap_revoke(&mut self, cap_id: u32) -> Result<Vec<u8>, MeshError> {
        self.seal_packet(
            MeshPacketKind::CapRevoke,
            X9MS_FLAG_URGENT | X9MS_FLAG_ACK_REQUIRED,
            cap_id,
            None,
            &cap_id.to_le_bytes(),
        )
    }

    /// Seals an `SXMG` v1 live-cutover header + optional page payload inside an `X9MS` packet.
    pub fn seal_cutover_frame(
        &mut self,
        sxmg: &SxmgHeader,
        page_payload: &[u8],
    ) -> Result<Vec<u8>, MeshError> {
        let kind = if page_payload.is_empty() {
            MeshPacketKind::CutoverControl
        } else {
            MeshPacketKind::CutoverPageBatch
        };
        let mut framed = Vec::with_capacity(SXMG_HEADER_LEN + page_payload.len());
        framed.extend_from_slice(&sxmg.to_bytes());
        framed.extend_from_slice(page_payload);
        self.seal_packet(kind, X9MS_FLAG_URGENT, 0, None, &framed)
    }

    /// Decodes an `SXMG` v1 header and page payload extracted from a cutover `X9MS` packet.
    pub fn decode_cutover_frame(payload: &[u8]) -> Result<(SxmgHeader, &[u8]), CutoverError> {
        let hdr = SxmgHeader::decode(payload)?;
        let end = SXMG_HEADER_LEN + (hdr.payload_len as usize);
        if payload.len() < end {
            return Err(CutoverError::Truncated);
        }
        Ok((hdr, &payload[SXMG_HEADER_LEN..end]))
    }

    /// Verifies and opens an inbound `X9MS` v1 packet.
    ///
    /// Enforces header framing, constant-time 32B MAC verification, 64-bit sliding
    /// anti-replay protection, and O(1) capability checks (`CapInvoke`) or O(1)
    /// capability revocation (`CapRevoke`).
    pub fn open_packet(
        &mut self,
        packet: &[u8],
        now_us: u64,
    ) -> Result<(X9MsHeader, Vec<u8>), MeshError> {
        if packet.len() < X9MS_OVERHEAD {
            return Err(MeshError::Truncated);
        }
        let header = X9MsHeader::decode(&packet[..X9MS_HEADER_LEN])?;
        if header.session_id != self.session_id {
            return Err(MeshError::SessionMismatch);
        }
        if header.src_node != self.peer_node || header.dst_node != self.local_node {
            return Err(MeshError::PeerMismatch);
        }
        let plen = header.payload_len as usize;
        if plen > self.max_payload {
            return Err(MeshError::PayloadTooLarge(header.payload_len));
        }
        if packet.len() != X9MS_OVERHEAD + plen {
            return Err(MeshError::LengthMismatch);
        }

        // Check replay window read-only before MAC, then mutate only after MAC passes.
        self.replay_window.check(header.seq)?;

        let signed_len = X9MS_HEADER_LEN + plen;
        let expected_mac = self.compute_mac(&packet[..signed_len]);
        let mut got_mac = [0u8; X9MS_MAC_LEN];
        got_mac.copy_from_slice(&packet[signed_len..signed_len + X9MS_MAC_LEN]);
        if !ct_eq_32(&expected_mac, &got_mac) {
            return Err(MeshError::BadMac);
        }

        self.replay_window.accept(header.seq)?;

        match header.kind {
            MeshPacketKind::CapInvoke => {
                let svc = header.service.ok_or(MeshError::MissingServiceForInvoke)?;
                self.caps
                    .verify_transport(header.cap_id, svc, self.local_node, now_us)?;
            }
            MeshPacketKind::CapRevoke => {
                if header.cap_id != 0 {
                    let _ = self.caps.revoke(header.cap_id)?;
                }
            }
            _ => {}
        }

        Ok((header, packet[X9MS_HEADER_LEN..signed_len].to_vec()))
    }
}

// ---------------------------------------------------------------------------
// Capability Proxy Routing (Alienware x17 <-> AMD TUF A14)
// ---------------------------------------------------------------------------

/// Input request for [`ServiceProxyRouter::route`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ServiceProxyRequest {
    pub cap_id: u32,
    pub service: RemoteServiceKind,
    pub required_rights: ServiceRights,
    pub target_hint: Option<ClusterNode>,
    pub memory_need_mib: u32,
    pub resource_path: Option<String>,
}

/// Deterministic routing decision returned by [`ServiceProxyRouter::route`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProxyRouteDecision {
    pub target_node: ClusterNode,
    pub is_remote: bool,
    pub service: RemoteServiceKind,
    pub cap_id: u32,
}

/// Errors returned by [`ServiceProxyRouter::route`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProxyError {
    Capability(CapError),
    NodeOffline(ClusterNode),
    ServiceUnsupportedOnNode(RemoteServiceKind, ClusterNode),
    InsufficientGpuMemory {
        requested_mib: u32,
        available_mib: u32,
    },
    NoEligibleNode,
}

impl From<CapError> for ProxyError {
    fn from(err: CapError) -> Self {
        Self::Capability(err)
    }
}

/// Capability-enforced proxy router between Alienware x17 and AMD TUF A14.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ServiceProxyRouter {
    local_node: ClusterNode,
    profiles: [NodeHardwareProfile; 2],
}

impl ServiceProxyRouter {
    /// Creates a router anchored on `local_node` with default x17 and TUF A14 profiles.
    pub fn new(local_node: ClusterNode) -> Self {
        Self {
            local_node,
            profiles: [
                NodeHardwareProfile::alienware_x17(),
                NodeHardwareProfile::amd_tuf_a14(),
            ],
        }
    }

    /// Returns the local cluster node.
    pub const fn local_node(&self) -> ClusterNode {
        self.local_node
    }

    /// Returns the hardware profile for `node`.
    pub fn profile(&self, node: ClusterNode) -> &NodeHardwareProfile {
        &self.profiles[node.index()]
    }

    /// Returns a mutable reference to the hardware profile for `node`.
    pub fn profile_mut(&mut self, node: ClusterNode) -> &mut NodeHardwareProfile {
        &mut self.profiles[node.index()]
    }

    /// Updates online availability for `node`.
    pub fn set_online(&mut self, node: ClusterNode, online: bool) {
        self.profiles[node.index()].online = online;
    }

    /// Updates live RTT and utilization metrics for `node`.
    pub fn set_metrics(&mut self, node: ClusterNode, rtt_us: u32, load_pct: u8) {
        let p = &mut self.profiles[node.index()];
        p.rtt_us = rtt_us;
        p.load_pct = load_pct.min(100);
    }

    fn check_node_candidate(
        &self,
        node: ClusterNode,
        service: RemoteServiceKind,
        memory_need_mib: u32,
        constraint: NodeConstraint,
    ) -> Result<(), ProxyError> {
        if !constraint.allows(node) {
            return Err(ProxyError::Capability(CapError::TargetNodeDenied));
        }
        let prof = self.profile(node);
        if !prof.online {
            return Err(ProxyError::NodeOffline(node));
        }
        if !prof.hosts_service(service) {
            return Err(ProxyError::ServiceUnsupportedOnNode(service, node));
        }
        if memory_need_mib > prof.gpu_memory_mib {
            return Err(ProxyError::InsufficientGpuMemory {
                requested_mib: memory_need_mib,
                available_mib: prof.gpu_memory_mib,
            });
        }
        Ok(())
    }

    /// Routes `req` after checking O(1) capability permissions and hardware affinity.
    pub fn route(
        &self,
        caps: &CapabilityTable,
        req: &ServiceProxyRequest,
        now_us: u64,
    ) -> Result<ProxyRouteDecision, ProxyError> {
        let grant = caps.verify_grant(
            req.cap_id,
            req.service,
            req.required_rights,
            req.resource_path.as_deref(),
            now_us,
        )?;

        if let Some(hint) = req.target_hint {
            self.check_node_candidate(hint, req.service, req.memory_need_mib, grant.target)?;
            return Ok(ProxyRouteDecision {
                target_node: hint,
                is_remote: hint != self.local_node,
                service: req.service,
                cap_id: req.cap_id,
            });
        }

        // Ordered candidate preference list per service & hardware profile.
        let candidates: [ClusterNode; 2] = match req.service {
            RemoteServiceKind::GpuComputeRadeon => [ClusterNode::AmdTufA14, ClusterNode::AmdTufA14],
            RemoteServiceKind::GpuComputeRtx => [ClusterNode::AlienwareX17, ClusterNode::AlienwareX17],
            RemoteServiceKind::ZebraLlm => {
                // Prefer TUF A14 (32 GiB unified Radeon 8060S), unless TUF A14 is heavily
                // loaded (>= 95%) and x17 is idle (< 80%) and the model fits in 8 GiB VRAM.
                let tuf = self.profile(ClusterNode::AmdTufA14);
                let x17 = self.profile(ClusterNode::AlienwareX17);
                if tuf.online
                    && tuf.load_pct >= 95
                    && x17.online
                    && x17.load_pct < 80
                    && req.memory_need_mib <= x17.gpu_memory_mib
                {
                    [ClusterNode::AlienwareX17, ClusterNode::AmdTufA14]
                } else {
                    [ClusterNode::AmdTufA14, ClusterNode::AlienwareX17]
                }
            }
            RemoteServiceKind::WebGpu240Hz => {
                [ClusterNode::AlienwareX17, ClusterNode::AmdTufA14]
            }
            RemoteServiceKind::SomaCraftHub => {
                [ClusterNode::AmdTufA14, ClusterNode::AlienwareX17]
            }
            RemoteServiceKind::SexFilesDir => {
                [self.local_node, self.local_node.peer()]
            }
        };

        let mut last_err = ProxyError::NoEligibleNode;
        for (i, &cand) in candidates.iter().enumerate() {
            if i == 1 && cand == candidates[0] {
                break;
            }
            match self.check_node_candidate(cand, req.service, req.memory_need_mib, grant.target) {
                Ok(()) => {
                    return Ok(ProxyRouteDecision {
                        target_node: cand,
                        is_remote: cand != self.local_node,
                        service: req.service,
                        cap_id: req.cap_id,
                    });
                }
                Err(e) => last_err = e,
            }
        }
        Err(last_err)
    }
}

// ---------------------------------------------------------------------------
// Live Cutover Session & SXMG v1 48B Header
// ---------------------------------------------------------------------------

/// `SXMG` v1 live migration cutover phases.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CutoverPhase {
    Idle = 0,
    PreCopy = 1,
    StopAndCopy = 2,
    CommittedTargetLive = 3,
    AbortedSourceLive = 4,
}

impl CutoverPhase {
    /// Decodes a wire byte into a [`CutoverPhase`].
    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Idle),
            1 => Some(Self::PreCopy),
            2 => Some(Self::StopAndCopy),
            3 => Some(Self::CommittedTargetLive),
            4 => Some(Self::AbortedSourceLive),
            _ => None,
        }
    }
}

/// `SXMG` v1 control/data message types.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CutoverMsgKind {
    BeginMigration = 1,
    PreCopyRound = 2,
    PreCopyAck = 3,
    QuiesceAndSwitch = 4,
    TargetReady = 5,
    CutoverCommit = 6,
    AbortRollback = 7,
}

impl CutoverMsgKind {
    /// Decodes a wire byte into a [`CutoverMsgKind`].
    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            1 => Some(Self::BeginMigration),
            2 => Some(Self::PreCopyRound),
            3 => Some(Self::PreCopyAck),
            4 => Some(Self::QuiesceAndSwitch),
            5 => Some(Self::TargetReady),
            6 => Some(Self::CutoverCommit),
            7 => Some(Self::AbortRollback),
            _ => None,
        }
    }
}

/// Reason a [`LiveCutoverSession`] aborted and kept the source node live.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CutoverAbortReason {
    CutoverTimeout { elapsed_us: u64, budget_us: u32 },
    IncompleteFinalCopy { copied: u32, required: u32 },
    MaxRoundsWithoutConvergence { rounds: u32, dirty_pages: u32 },
    PeerDisconnected,
    ChecksumMismatch,
    ManualAbort,
}

/// Errors produced by [`LiveCutoverSession`] or [`SxmgHeader`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CutoverError {
    Truncated,
    BadMagic,
    UnsupportedVersion(u16),
    UnknownMsgKind(u8),
    UnknownPhase(u8),
    UnknownNode(u8),
    InvalidConfig,
    PageOutOfRange(u32),
    InvalidPhase(CutoverPhase),
    NoPreCopyRoundsRun,
}

/// Decoded `SXMG` v1 48-byte live migration header.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SxmgHeader {
    pub version: u16,
    pub msg_kind: CutoverMsgKind,
    pub phase: CutoverPhase,
    pub migration_id: u64,
    pub round: u32,
    pub page_size: u32,
    pub dirty_page_count: u32,
    pub max_cutover_us: u32,
    pub elapsed_cutover_us: u64,
    pub payload_len: u32,
    pub src_node: ClusterNode,
    pub dst_node: ClusterNode,
    pub flags: u16,
}

impl SxmgHeader {
    /// Encodes the 48-byte `SXMG` v1 header in little-endian wire order.
    pub fn encode(&self, out: &mut [u8; SXMG_HEADER_LEN]) {
        out[0..4].copy_from_slice(&SXMG_MAGIC);
        out[4..6].copy_from_slice(&self.version.to_le_bytes());
        out[6] = self.msg_kind as u8;
        out[7] = self.phase as u8;
        out[8..16].copy_from_slice(&self.migration_id.to_le_bytes());
        out[16..20].copy_from_slice(&self.round.to_le_bytes());
        out[20..24].copy_from_slice(&self.page_size.to_le_bytes());
        out[24..28].copy_from_slice(&self.dirty_page_count.to_le_bytes());
        out[28..32].copy_from_slice(&self.max_cutover_us.to_le_bytes());
        out[32..40].copy_from_slice(&self.elapsed_cutover_us.to_le_bytes());
        out[40..44].copy_from_slice(&self.payload_len.to_le_bytes());
        out[44] = self.src_node as u8;
        out[45] = self.dst_node as u8;
        out[46..48].copy_from_slice(&self.flags.to_le_bytes());
    }

    /// Serializes the header into a 48-byte array.
    pub fn to_bytes(&self) -> [u8; SXMG_HEADER_LEN] {
        let mut out = [0u8; SXMG_HEADER_LEN];
        self.encode(&mut out);
        out
    }

    /// Parses and validates a 48-byte `SXMG` v1 header slice.
    pub fn decode(bytes: &[u8]) -> Result<Self, CutoverError> {
        if bytes.len() < SXMG_HEADER_LEN {
            return Err(CutoverError::Truncated);
        }
        if bytes[0..4] != SXMG_MAGIC {
            return Err(CutoverError::BadMagic);
        }
        let version = u16::from_le_bytes([bytes[4], bytes[5]]);
        if version != SXMG_VERSION {
            return Err(CutoverError::UnsupportedVersion(version));
        }
        let msg_kind =
            CutoverMsgKind::from_u8(bytes[6]).ok_or(CutoverError::UnknownMsgKind(bytes[6]))?;
        let phase = CutoverPhase::from_u8(bytes[7]).ok_or(CutoverError::UnknownPhase(bytes[7]))?;
        let migration_id = u64::from_le_bytes([
            bytes[8], bytes[9], bytes[10], bytes[11], bytes[12], bytes[13], bytes[14], bytes[15],
        ]);
        let round = u32::from_le_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]);
        let page_size = u32::from_le_bytes([bytes[20], bytes[21], bytes[22], bytes[23]]);
        let dirty_page_count = u32::from_le_bytes([bytes[24], bytes[25], bytes[26], bytes[27]]);
        let max_cutover_us = u32::from_le_bytes([bytes[28], bytes[29], bytes[30], bytes[31]]);
        let elapsed_cutover_us = u64::from_le_bytes([
            bytes[32], bytes[33], bytes[34], bytes[35], bytes[36], bytes[37], bytes[38], bytes[39],
        ]);
        let payload_len = u32::from_le_bytes([bytes[40], bytes[41], bytes[42], bytes[43]]);
        let src_node = ClusterNode::from_u8(bytes[44]).ok_or(CutoverError::UnknownNode(bytes[44]))?;
        let dst_node = ClusterNode::from_u8(bytes[45]).ok_or(CutoverError::UnknownNode(bytes[45]))?;
        let flags = u16::from_le_bytes([bytes[46], bytes[47]]);
        Ok(Self {
            version,
            msg_kind,
            phase,
            migration_id,
            round,
            page_size,
            dirty_page_count,
            max_cutover_us,
            elapsed_cutover_us,
            payload_len,
            src_node,
            dst_node,
            flags,
        })
    }
}

/// Per-round statistics recorded during iterative dirty-page pre-copy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PreCopyRoundStats {
    pub round: u32,
    pub copied_pages: u32,
    pub newly_dirtied_pages: u32,
    pub remaining_dirty_pages: u32,
    pub estimated_cutover_us: u64,
    pub ready_for_cutover: bool,
}

/// Terminal result of a [`LiveCutoverSession`] cutover attempt.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CutoverOutcome {
    CommittedTargetLive {
        elapsed_us: u64,
        total_pages_transferred: u64,
    },
    AbortedSourceLive {
        elapsed_us: u64,
        reason: CutoverAbortReason,
    },
}

/// Coordinator for iterative dirty-page pre-copy live migration with <= 15 ms SLA.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LiveCutoverSession {
    migration_id: u64,
    src_node: ClusterNode,
    dst_node: ClusterNode,
    phase: CutoverPhase,
    total_pages: u32,
    page_size: u32,
    dirty_bitmap: Vec<u64>,
    round: u32,
    max_precopy_rounds: u32,
    convergence_threshold_pages: u32,
    max_cutover_us: u32,
    estimated_page_tx_us: u32,
    cutover_started_us: Option<u64>,
    cutover_elapsed_us: u64,
    pages_transferred_total: u64,
    round_history: Vec<PreCopyRoundStats>,
    abort_reason: Option<CutoverAbortReason>,
    source_live: bool,
    target_live: bool,
}

impl LiveCutoverSession {
    /// Creates a live cutover coordinator in [`CutoverPhase::PreCopy`] with all
    /// `total_pages` marked dirty and `max_cutover_us = DEFAULT_MAX_CUTOVER_US` (15 ms).
    pub fn new(
        migration_id: u64,
        src_node: ClusterNode,
        dst_node: ClusterNode,
        total_pages: u32,
        page_size: u32,
    ) -> Result<Self, CutoverError> {
        if src_node == dst_node || total_pages == 0 || page_size == 0 || !page_size.is_power_of_two()
        {
            return Err(CutoverError::InvalidConfig);
        }
        let words = ((total_pages as usize) + 63) / 64;
        let mut dirty_bitmap = vec![u64::MAX; words];
        let rem = (total_pages as usize) % 64;
        if rem != 0 {
            if let Some(last) = dirty_bitmap.last_mut() {
                *last = (1u64 << rem) - 1;
            }
        }
        Ok(Self {
            migration_id,
            src_node,
            dst_node,
            phase: CutoverPhase::PreCopy,
            total_pages,
            page_size,
            dirty_bitmap,
            round: 0,
            max_precopy_rounds: DEFAULT_MAX_PRECOPY_ROUNDS,
            convergence_threshold_pages: DEFAULT_CONVERGENCE_PAGES,
            max_cutover_us: DEFAULT_MAX_CUTOVER_US,
            estimated_page_tx_us: 100,
            cutover_started_us: None,
            cutover_elapsed_us: 0,
            pages_transferred_total: 0,
            round_history: Vec::new(),
            abort_reason: None,
            source_live: true,
            target_live: false,
        })
    }

    /// Overrides the cutover SLA budget in microseconds (default `15_000`).
    pub fn with_max_cutover_us(mut self, max_cutover_us: u32) -> Result<Self, CutoverError> {
        if max_cutover_us == 0 {
            return Err(CutoverError::InvalidConfig);
        }
        self.max_cutover_us = max_cutover_us;
        Ok(self)
    }

    /// Configures pre-copy convergence parameters.
    pub fn with_precopy_limits(
        mut self,
        max_rounds: u32,
        convergence_threshold_pages: u32,
        estimated_page_tx_us: u32,
    ) -> Result<Self, CutoverError> {
        if max_rounds == 0 {
            return Err(CutoverError::InvalidConfig);
        }
        self.max_precopy_rounds = max_rounds;
        self.convergence_threshold_pages = convergence_threshold_pages;
        self.estimated_page_tx_us = estimated_page_tx_us;
        Ok(self)
    }

    /// Current migration phase.
    pub const fn phase(&self) -> CutoverPhase {
        self.phase
    }

    /// Configured cutover SLA budget in microseconds.
    pub const fn max_cutover_us(&self) -> u32 {
        self.max_cutover_us
    }

    /// Returns `true` when the source node is actively serving workload traffic.
    pub const fn is_source_live(&self) -> bool {
        self.source_live
    }

    /// Returns `true` once cutover committed and the target node is live.
    pub const fn is_target_live(&self) -> bool {
        self.target_live
    }

    /// Number of pre-copy rounds completed so far.
    pub const fn round(&self) -> u32 {
        self.round
    }

    /// Total pages transferred across pre-copy and stop-and-copy.
    pub const fn pages_transferred_total(&self) -> u64 {
        self.pages_transferred_total
    }

    /// Elapsed stop-and-copy cutover time in microseconds.
    pub const fn cutover_elapsed_us(&self) -> u64 {
        self.cutover_elapsed_us
    }

    /// Reason the migration aborted, if in [`CutoverPhase::AbortedSourceLive`].
    pub const fn abort_reason(&self) -> Option<CutoverAbortReason> {
        self.abort_reason
    }

    /// History of all executed pre-copy rounds.
    pub fn round_history(&self) -> &[PreCopyRoundStats] {
        &self.round_history
    }

    /// Returns the number of currently dirty pages in O(total_pages / 64).
    pub fn dirty_page_count(&self) -> u32 {
        self.dirty_bitmap.iter().map(|w| w.count_ones()).sum()
    }

    /// Collects the sorted list of currently dirty page indices.
    pub fn dirty_pages(&self) -> Vec<u32> {
        let mut out = Vec::new();
        for (word_idx, &word) in self.dirty_bitmap.iter().enumerate() {
            let mut w = word;
            while w != 0 {
                let bit = w.trailing_zeros();
                let page_idx = (word_idx as u32) * 64 + bit;
                if page_idx < self.total_pages {
                    out.push(page_idx);
                }
                w &= w - 1;
            }
        }
        out
    }

    /// Marks `page_idx` dirty on the live source workload.
    pub fn mark_dirty(&mut self, page_idx: u32) -> Result<(), CutoverError> {
        if page_idx >= self.total_pages {
            return Err(CutoverError::PageOutOfRange(page_idx));
        }
        let word = (page_idx / 64) as usize;
        let bit = page_idx % 64;
        self.dirty_bitmap[word] |= 1u64 << bit;
        Ok(())
    }

    fn clear_all_dirty(&mut self) {
        for w in &mut self.dirty_bitmap {
            *w = 0;
        }
    }

    fn rollback_source_live(&mut self, reason: CutoverAbortReason, elapsed_us: u64) {
        self.phase = CutoverPhase::AbortedSourceLive;
        self.source_live = true;
        self.target_live = false;
        self.cutover_elapsed_us = elapsed_us;
        self.abort_reason = Some(reason);
    }

    /// Executes one iterative dirty-page pre-copy round while the source stays live.
    ///
    /// Copies all currently dirty pages, then records `newly_dirtied` pages touched
    /// during the transfer window. Returns per-round convergence metrics.
    pub fn run_precopy_round(
        &mut self,
        newly_dirtied: &[u32],
    ) -> Result<PreCopyRoundStats, CutoverError> {
        if self.phase != CutoverPhase::PreCopy {
            return Err(CutoverError::InvalidPhase(self.phase));
        }
        for &p in newly_dirtied {
            if p >= self.total_pages {
                return Err(CutoverError::PageOutOfRange(p));
            }
        }

        let copied_pages = self.dirty_page_count();
        self.clear_all_dirty();
        self.pages_transferred_total += copied_pages as u64;
        self.round += 1;

        for &p in newly_dirtied {
            let word = (p / 64) as usize;
            let bit = p % 64;
            self.dirty_bitmap[word] |= 1u64 << bit;
        }

        let remaining_dirty = self.dirty_page_count();
        let estimated_cutover_us = (remaining_dirty as u64) * (self.estimated_page_tx_us as u64);
        let ready_for_cutover = remaining_dirty <= self.convergence_threshold_pages
            && estimated_cutover_us <= (self.max_cutover_us as u64);

        let stats = PreCopyRoundStats {
            round: self.round,
            copied_pages,
            newly_dirtied_pages: remaining_dirty,
            remaining_dirty_pages: remaining_dirty,
            estimated_cutover_us,
            ready_for_cutover,
        };
        self.round_history.push(stats);
        Ok(stats)
    }

    /// Quiesces the source and enters the timed [`CutoverPhase::StopAndCopy`] window.
    pub fn begin_cutover(&mut self, now_us: u64) -> Result<SxmgHeader, CutoverError> {
        if self.phase != CutoverPhase::PreCopy {
            return Err(CutoverError::InvalidPhase(self.phase));
        }
        if self.round == 0 {
            return Err(CutoverError::NoPreCopyRoundsRun);
        }
        self.phase = CutoverPhase::StopAndCopy;
        self.source_live = false;
        self.cutover_started_us = Some(now_us);
        self.cutover_elapsed_us = 0;
        Ok(self.build_header(
            CutoverMsgKind::QuiesceAndSwitch,
            self.dirty_page_count(),
            0,
        ))
    }

    /// Checks whether the active [`CutoverPhase::StopAndCopy`] window is still within SLA.
    ///
    /// If `elapsed_us > self.max_cutover_us`, automatically rolls back to
    /// [`CutoverPhase::AbortedSourceLive`] with `source_live == true`.
    pub fn poll_sla(&mut self, now_us: u64) -> Result<u64, CutoverError> {
        if self.phase != CutoverPhase::StopAndCopy {
            return Err(CutoverError::InvalidPhase(self.phase));
        }
        let started = self.cutover_started_us.unwrap_or(now_us);
        let elapsed_us = now_us.saturating_sub(started);
        self.cutover_elapsed_us = elapsed_us;
        if now_us < started || elapsed_us > (self.max_cutover_us as u64) {
            self.rollback_source_live(
                CutoverAbortReason::CutoverTimeout {
                    elapsed_us,
                    budget_us: self.max_cutover_us,
                },
                elapsed_us,
            );
        }
        Ok(elapsed_us)
    }

    /// Attempts to finalize stop-and-copy at `now_us`.
    ///
    /// Commits [`CutoverPhase::CommittedTargetLive`] only if `elapsed_us <= max_cutover_us`
    /// and all remaining dirty pages were copied; otherwise automatically rolls back to
    /// [`CutoverPhase::AbortedSourceLive`] with `source_live == true`.
    pub fn complete_cutover(
        &mut self,
        final_dirty_copied: u32,
        now_us: u64,
    ) -> Result<CutoverOutcome, CutoverError> {
        if self.phase != CutoverPhase::StopAndCopy {
            return Err(CutoverError::InvalidPhase(self.phase));
        }
        let started = self.cutover_started_us.unwrap_or(now_us);
        let elapsed_us = now_us.saturating_sub(started);

        if now_us < started || elapsed_us > (self.max_cutover_us as u64) {
            let reason = CutoverAbortReason::CutoverTimeout {
                elapsed_us,
                budget_us: self.max_cutover_us,
            };
            self.rollback_source_live(reason, elapsed_us);
            return Ok(CutoverOutcome::AbortedSourceLive { elapsed_us, reason });
        }

        let remaining = self.dirty_page_count();
        if final_dirty_copied < remaining {
            let reason = CutoverAbortReason::IncompleteFinalCopy {
                copied: final_dirty_copied,
                required: remaining,
            };
            self.rollback_source_live(reason, elapsed_us);
            return Ok(CutoverOutcome::AbortedSourceLive { elapsed_us, reason });
        }

        self.clear_all_dirty();
        self.pages_transferred_total += final_dirty_copied as u64;
        self.cutover_elapsed_us = elapsed_us;
        self.phase = CutoverPhase::CommittedTargetLive;
        self.source_live = false;
        self.target_live = true;
        Ok(CutoverOutcome::CommittedTargetLive {
            elapsed_us,
            total_pages_transferred: self.pages_transferred_total,
        })
    }

    /// Manually aborts an in-flight migration and guarantees the source remains live.
    pub fn abort(&mut self, reason: CutoverAbortReason) -> Result<SxmgHeader, CutoverError> {
        match self.phase {
            CutoverPhase::Idle | CutoverPhase::PreCopy | CutoverPhase::StopAndCopy => {
                self.rollback_source_live(reason, self.cutover_elapsed_us);
                Ok(self.build_header(
                    CutoverMsgKind::AbortRollback,
                    self.dirty_page_count(),
                    0,
                ))
            }
            other => Err(CutoverError::InvalidPhase(other)),
        }
    }

    /// Builds an `SXMG` v1 48-byte wire header reflecting current session state.
    pub fn build_header(
        &self,
        msg_kind: CutoverMsgKind,
        dirty_page_count: u32,
        payload_len: u32,
    ) -> SxmgHeader {
        SxmgHeader {
            version: SXMG_VERSION,
            msg_kind,
            phase: self.phase,
            migration_id: self.migration_id,
            round: self.round,
            page_size: self.page_size,
            dirty_page_count,
            max_cutover_us: self.max_cutover_us,
            elapsed_cutover_us: self.cutover_elapsed_us,
            payload_len,
            src_node: self.src_node,
            dst_node: self.dst_node,
            flags: 0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::string::String;
    use alloc::vec;

    fn test_grant(service: RemoteServiceKind, rights: ServiceRights) -> CapabilityGrant {
        CapabilityGrant {
            service,
            rights,
            target: NodeConstraint::Any,
            path_prefix: String::new(),
            expires_at_us: None,
        }
    }

    #[test]
    fn x9ms_header_is_36b_and_roundtrips() {
        let hdr = X9MsHeader {
            version: X9MS_VERSION,
            kind: MeshPacketKind::CapInvoke,
            flags: X9MS_FLAG_ENCRYPTED | X9MS_FLAG_ACK_REQUIRED,
            session_id: 0x0102_0304_0506_0708,
            seq: 42,
            cap_id: 0x0001_0007,
            src_node: ClusterNode::AlienwareX17,
            dst_node: ClusterNode::AmdTufA14,
            service: Some(RemoteServiceKind::ZebraLlm),
            reserved: 0,
            payload_len: 128,
        };
        let bytes = hdr.to_bytes();
        assert_eq!(bytes.len(), 36);
        assert_eq!(&bytes[0..4], b"X9MS");
        let decoded = X9MsHeader::decode(&bytes).unwrap();
        assert_eq!(decoded, hdr);

        assert_eq!(X9MsHeader::decode(&bytes[..35]), Err(MeshError::Truncated));
        let mut bad_magic = bytes;
        bad_magic[0] = b'Z';
        assert_eq!(X9MsHeader::decode(&bad_magic), Err(MeshError::BadMagic));
        let mut bad_ver = bytes;
        bad_ver[4..6].copy_from_slice(&2u16.to_le_bytes());
        assert_eq!(
            X9MsHeader::decode(&bad_ver),
            Err(MeshError::UnsupportedVersion(2))
        );
        let mut bad_node = bytes;
        bad_node[28] = 99;
        assert_eq!(X9MsHeader::decode(&bad_node), Err(MeshError::UnknownNode(99)));
    }

    #[test]
    fn anti_replay_window_64bit_sliding_and_bounds() {
        let mut win = AntiReplayWindow::new();
        assert_eq!(win.highest_seq(), None);

        // seq == 0 supported on fresh window.
        assert_eq!(win.accept(0), Ok(()));
        assert_eq!(win.accept(0), Err(ReplayError::Duplicate));

        // Jump to 63: both 0 and 63 remain inside 64-packet window.
        assert_eq!(win.accept(63), Ok(()));
        assert_eq!(win.accept(0), Err(ReplayError::Duplicate));
        assert_eq!(win.accept(1), Ok(()));
        assert_eq!(win.accept(1), Err(ReplayError::Duplicate));

        // Advance to 64: seq 0 falls out of 64-bit window, seq 2 still valid.
        assert_eq!(win.accept(64), Ok(()));
        assert_eq!(win.accept(0), Err(ReplayError::TooOld));
        assert_eq!(win.accept(2), Ok(()));
        assert_eq!(win.accept(2), Err(ReplayError::Duplicate));

        // Large jump resets window cleanly.
        assert_eq!(win.accept(1000), Ok(()));
        assert_eq!(win.accept(936), Err(ReplayError::TooOld));
        assert_eq!(win.accept(937), Ok(()));
        assert_eq!(win.highest_seq(), Some(1000));
    }

    #[test]
    fn mesh_session_mac_tamper_does_not_advance_replay_window() {
        let key = derive_mesh_session_key(
            b"x17-tuf-cluster-psk",
            &[0x11; 32],
            &[0x22; 32],
            9001,
        );
        let mut x17 = X9MeshSession::new(9001, ClusterNode::AlienwareX17, key);
        let mut tuf = X9MeshSession::new(9001, ClusterNode::AmdTufA14, key);

        let cap_id = tuf
            .mint_capability(test_grant(
                RemoteServiceKind::ZebraLlm,
                ServiceRights::EXECUTE.union(ServiceRights::STREAM),
            ))
            .unwrap();

        let pkt = x17
            .seal_cap_invoke(cap_id, RemoteServiceKind::ZebraLlm, b"prompt=hello")
            .unwrap();
        assert_eq!(pkt.len(), X9MS_HEADER_LEN + b"prompt=hello".len() + X9MS_MAC_LEN);

        // Tamper with payload: MAC must fail and seq=1 must NOT be consumed.
        let mut tampered_payload = pkt.clone();
        tampered_payload[X9MS_HEADER_LEN] ^= 0xFF;
        assert_eq!(tuf.open_packet(&tampered_payload, 100), Err(MeshError::BadMac));
        assert_eq!(tuf.replay_window().highest_seq(), None);

        // Tamper with header flags: MAC must fail.
        let mut tampered_hdr = pkt.clone();
        tampered_hdr[7] ^= 0x01;
        assert_eq!(tuf.open_packet(&tampered_hdr, 100), Err(MeshError::BadMac));

        // Authentic packet still accepted cleanly.
        let (hdr, body) = tuf.open_packet(&pkt, 100).unwrap();
        assert_eq!(hdr.seq, 1);
        assert_eq!(hdr.cap_id, cap_id);
        assert_eq!(body, b"prompt=hello");

        // Replaying the exact packet fails with ReplayError::Duplicate.
        assert_eq!(
            tuf.open_packet(&pkt, 101),
            Err(MeshError::Replay(ReplayError::Duplicate))
        );
    }

    #[test]
    fn capability_o1_revocation_wire_and_slot_generation_safety() {
        let key = [0xA5; 32];
        let mut x17 = X9MeshSession::new(77, ClusterNode::AlienwareX17, key);
        let mut tuf = X9MeshSession::new(77, ClusterNode::AmdTufA14, key);

        let cap1 = tuf
            .mint_capability(test_grant(
                RemoteServiceKind::SomaCraftHub,
                ServiceRights::READ,
            ))
            .unwrap();
        let pkt1 = x17
            .seal_cap_invoke(cap1, RemoteServiceKind::SomaCraftHub, b"sync-epoch")
            .unwrap();
        assert!(tuf.open_packet(&pkt1, 500).is_ok());

        // Revoke cap1 over the wire via X9MS CapRevoke.
        let revoke_pkt = x17.seal_cap_revoke(cap1).unwrap();
        let (rev_hdr, _) = tuf.open_packet(&revoke_pkt, 501).unwrap();
        assert_eq!(rev_hdr.kind, MeshPacketKind::CapRevoke);
        assert!(tuf.caps().is_revoked(cap1));

        // Subsequent CapInvoke using cap1 fails closed with Revoked.
        let pkt2 = x17
            .seal_cap_invoke(cap1, RemoteServiceKind::SomaCraftHub, b"sync-again")
            .unwrap();
        assert_eq!(
            tuf.open_packet(&pkt2, 502),
            Err(MeshError::Capability(CapError::Revoked))
        );

        // Reuse slot 0 for cap2: old cap1 must stay Revoked, stale revoke(cap1) must NOT revoke cap2.
        let cap2 = tuf
            .mint_capability(test_grant(
                RemoteServiceKind::SomaCraftHub,
                ServiceRights::READ,
            ))
            .unwrap();
        assert_ne!(cap1, cap2);
        assert!(tuf.caps().is_revoked(cap1));
        assert!(!tuf.caps().is_revoked(cap2));
        assert_eq!(tuf.revoke_capability(cap1), Ok(false));
        assert!(!tuf.caps().is_revoked(cap2));

        let pkt3 = x17
            .seal_cap_invoke(cap2, RemoteServiceKind::SomaCraftHub, b"epoch-2")
            .unwrap();
        assert!(tuf.open_packet(&pkt3, 503).is_ok());
    }

    #[test]
    fn capability_path_prefix_expiry_and_preemptive_tombstone() {
        let mut table = CapabilityTable::new();
        let cap = table
            .mint(CapabilityGrant {
                service: RemoteServiceKind::SexFilesDir,
                rights: ServiceRights::READ.union(ServiceRights::WRITE),
                target: NodeConstraint::Only(ClusterNode::AmdTufA14),
                path_prefix: String::from("/share/zebra/"),
                expires_at_us: Some(1_000),
            })
            .unwrap();

        assert!(table
            .verify(
                cap,
                RemoteServiceKind::SexFilesDir,
                ServiceRights::READ,
                ClusterNode::AmdTufA14,
                Some("/share/zebra/model.gguf"),
                1_000,
            )
            .is_ok());

        // Prefix boundary attack (`/share/zebra2`) and traversal (`/share/zebra/../etc`) denied.
        assert_eq!(
            table.verify(
                cap,
                RemoteServiceKind::SexFilesDir,
                ServiceRights::READ,
                ClusterNode::AmdTufA14,
                Some("/share/zebra2/model.gguf"),
                500,
            ),
            Err(CapError::PathDenied)
        );
        assert_eq!(
            table.verify(
                cap,
                RemoteServiceKind::SexFilesDir,
                ServiceRights::READ,
                ClusterNode::AmdTufA14,
                Some("/share/zebra/../secret"),
                500,
            ),
            Err(CapError::InvalidPath)
        );
        // Wrong node denied.
        assert_eq!(
            table.verify(
                cap,
                RemoteServiceKind::SexFilesDir,
                ServiceRights::READ,
                ClusterNode::AlienwareX17,
                Some("/share/zebra/model.gguf"),
                500,
            ),
            Err(CapError::TargetNodeDenied)
        );
        // Expired after 1_000 us.
        assert_eq!(
            table.verify(
                cap,
                RemoteServiceKind::SexFilesDir,
                ServiceRights::READ,
                ClusterNode::AmdTufA14,
                Some("/share/zebra/model.gguf"),
                1_001,
            ),
            Err(CapError::Expired)
        );

        // Pre-emptive revocation tombstone for a peer slot prevents later installation.
        let peer_cap_id = (3u32 << 12) | 42u32;
        assert_eq!(table.revoke(peer_cap_id), Ok(true));
        assert!(table.is_revoked(peer_cap_id));
        assert_eq!(
            table.install(
                peer_cap_id,
                test_grant(RemoteServiceKind::WebGpu240Hz, ServiceRights::STREAM)
            ),
            Err(CapError::Revoked)
        );
    }

    #[test]
    fn proxy_routing_across_x17_and_tuf_a14_all_six_services() {
        let mut table = CapabilityTable::new();
        let mut router = ServiceProxyRouter::new(ClusterNode::AlienwareX17);

        let c_files = table
            .mint(CapabilityGrant {
                service: RemoteServiceKind::SexFilesDir,
                rights: ServiceRights::READ,
                target: NodeConstraint::Any,
                path_prefix: String::from("/share/assets"),
                expires_at_us: None,
            })
            .unwrap();
        let c_soma = table
            .mint(test_grant(RemoteServiceKind::SomaCraftHub, ServiceRights::READ))
            .unwrap();
        let c_radeon = table
            .mint(test_grant(
                RemoteServiceKind::GpuComputeRadeon,
                ServiceRights::EXECUTE,
            ))
            .unwrap();
        let c_rtx = table
            .mint(test_grant(
                RemoteServiceKind::GpuComputeRtx,
                ServiceRights::EXECUTE,
            ))
            .unwrap();
        let c_zebra = table
            .mint(test_grant(
                RemoteServiceKind::ZebraLlm,
                ServiceRights::EXECUTE.union(ServiceRights::STREAM),
            ))
            .unwrap();
        let c_webgpu = table
            .mint(test_grant(RemoteServiceKind::WebGpu240Hz, ServiceRights::STREAM))
            .unwrap();

        // 1. GpuComputeRadeon -> strictly AMD TUF A14 (remote from x17).
        let d_rad = router
            .route(
                &table,
                &ServiceProxyRequest {
                    cap_id: c_radeon,
                    service: RemoteServiceKind::GpuComputeRadeon,
                    required_rights: ServiceRights::EXECUTE,
                    target_hint: None,
                    memory_need_mib: 16 * 1024,
                    resource_path: None,
                },
                0,
            )
            .unwrap();
        assert_eq!(d_rad.target_node, ClusterNode::AmdTufA14);
        assert!(d_rad.is_remote);

        // 2. GpuComputeRtx -> strictly Alienware x17 (local).
        let d_rtx = router
            .route(
                &table,
                &ServiceProxyRequest {
                    cap_id: c_rtx,
                    service: RemoteServiceKind::GpuComputeRtx,
                    required_rights: ServiceRights::EXECUTE,
                    target_hint: None,
                    memory_need_mib: 6 * 1024,
                    resource_path: None,
                },
                0,
            )
            .unwrap();
        assert_eq!(d_rtx.target_node, ClusterNode::AlienwareX17);
        assert!(!d_rtx.is_remote);

        // 3. SomaCraftHub -> AMD TUF A14 unified memory primary.
        let d_soma = router
            .route(
                &table,
                &ServiceProxyRequest {
                    cap_id: c_soma,
                    service: RemoteServiceKind::SomaCraftHub,
                    required_rights: ServiceRights::READ,
                    target_hint: None,
                    memory_need_mib: 0,
                    resource_path: None,
                },
                0,
            )
            .unwrap();
        assert_eq!(d_soma.target_node, ClusterNode::AmdTufA14);

        // 4. WebGpu240Hz -> Alienware x17 240 Hz panel.
        let d_webgpu = router
            .route(
                &table,
                &ServiceProxyRequest {
                    cap_id: c_webgpu,
                    service: RemoteServiceKind::WebGpu240Hz,
                    required_rights: ServiceRights::STREAM,
                    target_hint: None,
                    memory_need_mib: 512,
                    resource_path: None,
                },
                0,
            )
            .unwrap();
        assert_eq!(d_webgpu.target_node, ClusterNode::AlienwareX17);

        // 5. SexFilesDir -> local by default, remote when hinted to TUF A14.
        let d_files = router
            .route(
                &table,
                &ServiceProxyRequest {
                    cap_id: c_files,
                    service: RemoteServiceKind::SexFilesDir,
                    required_rights: ServiceRights::READ,
                    target_hint: Some(ClusterNode::AmdTufA14),
                    memory_need_mib: 0,
                    resource_path: Some(String::from("/share/assets/scene.sex")),
                },
                0,
            )
            .unwrap();
        assert_eq!(d_files.target_node, ClusterNode::AmdTufA14);
        assert!(d_files.is_remote);

        // 6. ZebraLlm 20 GiB model routes to TUF A14; if TUF A14 goes offline, 20 GiB fails on x17 (8 GiB),
        //    whereas a 4 GiB model cleanly fails over to x17 RTX 3070!
        let d_zebra_big = router
            .route(
                &table,
                &ServiceProxyRequest {
                    cap_id: c_zebra,
                    service: RemoteServiceKind::ZebraLlm,
                    required_rights: ServiceRights::EXECUTE,
                    target_hint: None,
                    memory_need_mib: 20 * 1024,
                    resource_path: None,
                },
                0,
            )
            .unwrap();
        assert_eq!(d_zebra_big.target_node, ClusterNode::AmdTufA14);

        router.set_online(ClusterNode::AmdTufA14, false);
        assert_eq!(
            router.route(
                &table,
                &ServiceProxyRequest {
                    cap_id: c_zebra,
                    service: RemoteServiceKind::ZebraLlm,
                    required_rights: ServiceRights::EXECUTE,
                    target_hint: None,
                    memory_need_mib: 20 * 1024,
                    resource_path: None,
                },
                0,
            ),
            Err(ProxyError::InsufficientGpuMemory {
                requested_mib: 20 * 1024,
                available_mib: 8 * 1024,
            })
        );
        let d_zebra_small = router
            .route(
                &table,
                &ServiceProxyRequest {
                    cap_id: c_zebra,
                    service: RemoteServiceKind::ZebraLlm,
                    required_rights: ServiceRights::EXECUTE,
                    target_hint: None,
                    memory_need_mib: 4 * 1024,
                    resource_path: None,
                },
                0,
            )
            .unwrap();
        assert_eq!(d_zebra_small.target_node, ClusterNode::AlienwareX17);
        assert!(!d_zebra_small.is_remote);

        // GpuComputeRadeon must fail closed when TUF A14 is offline (never routes to RTX 3070).
        assert_eq!(
            router.route(
                &table,
                &ServiceProxyRequest {
                    cap_id: c_radeon,
                    service: RemoteServiceKind::GpuComputeRadeon,
                    required_rights: ServiceRights::EXECUTE,
                    target_hint: None,
                    memory_need_mib: 1024,
                    resource_path: None,
                },
                0,
            ),
            Err(ProxyError::NodeOffline(ClusterNode::AmdTufA14))
        );
    }

    #[test]
    fn sxmg_header_is_48b_and_roundtrips() {
        let hdr = SxmgHeader {
            version: SXMG_VERSION,
            msg_kind: CutoverMsgKind::QuiesceAndSwitch,
            phase: CutoverPhase::StopAndCopy,
            migration_id: 0xDEAD_BEEF_CAFE_BABE,
            round: 3,
            page_size: DEFAULT_PAGE_SIZE,
            dirty_page_count: 16,
            max_cutover_us: DEFAULT_MAX_CUTOVER_US,
            elapsed_cutover_us: 4_250,
            payload_len: 65_536,
            src_node: ClusterNode::AlienwareX17,
            dst_node: ClusterNode::AmdTufA14,
            flags: 0x0003,
        };
        let bytes = hdr.to_bytes();
        assert_eq!(bytes.len(), 48);
        assert_eq!(&bytes[0..4], b"SXMG");
        assert_eq!(SxmgHeader::decode(&bytes).unwrap(), hdr);

        assert_eq!(SxmgHeader::decode(&bytes[..47]), Err(CutoverError::Truncated));
        let mut bad = bytes;
        bad[1] = b'Z';
        assert_eq!(SxmgHeader::decode(&bad), Err(CutoverError::BadMagic));
    }

    #[test]
    fn live_cutover_precopy_convergence_and_15ms_sla_commit() {
        assert_eq!(DEFAULT_MAX_CUTOVER_US, 15_000);
        let mut mig = LiveCutoverSession::new(
            101,
            ClusterNode::AlienwareX17,
            ClusterNode::AmdTufA14,
            256,
            DEFAULT_PAGE_SIZE,
        )
        .unwrap()
        .with_precopy_limits(8, 16, 100)
        .unwrap();

        assert_eq!(mig.phase(), CutoverPhase::PreCopy);
        assert!(mig.is_source_live());
        assert!(!mig.is_target_live());
        assert_eq!(mig.dirty_page_count(), 256);

        // Round 1: copies all 256 pages, 40 dirtied during transfer -> not yet <= 16.
        let r1_dirty: Vec<u32> = (0..40).collect();
        let r1 = mig.run_precopy_round(&r1_dirty).unwrap();
        assert_eq!(r1.round, 1);
        assert_eq!(r1.copied_pages, 256);
        assert_eq!(r1.remaining_dirty_pages, 40);
        assert!(!r1.ready_for_cutover);

        // Round 2: copies 40 pages, 8 dirtied -> converges (8 <= 16, est 800 us <= 15_000 us).
        let r2_dirty: Vec<u32> = vec![1, 5, 9, 13, 17, 21, 25, 29];
        let r2 = mig.run_precopy_round(&r2_dirty).unwrap();
        assert_eq!(r2.round, 2);
        assert_eq!(r2.copied_pages, 40);
        assert_eq!(r2.remaining_dirty_pages, 8);
        assert!(r2.ready_for_cutover);
        assert_eq!(mig.dirty_pages(), r2_dirty);

        // Quiesce source at t = 1_000_000 us; complete exactly at 15_000 us SLA boundary.
        let hdr = mig.begin_cutover(1_000_000).unwrap();
        assert_eq!(hdr.msg_kind, CutoverMsgKind::QuiesceAndSwitch);
        assert_eq!(hdr.phase, CutoverPhase::StopAndCopy);
        assert!(!mig.is_source_live());

        let outcome = mig.complete_cutover(8, 1_015_000).unwrap();
        assert_eq!(
            outcome,
            CutoverOutcome::CommittedTargetLive {
                elapsed_us: 15_000,
                total_pages_transferred: 256 + 40 + 8,
            }
        );
        assert_eq!(mig.phase(), CutoverPhase::CommittedTargetLive);
        assert!(!mig.is_source_live());
        assert!(mig.is_target_live());
        assert_eq!(mig.dirty_page_count(), 0);
    }

    #[test]
    fn live_cutover_timeout_triggers_automatic_aborted_source_live_rollback() {
        let mut mig = LiveCutoverSession::new(
            202,
            ClusterNode::AmdTufA14,
            ClusterNode::AlienwareX17,
            128,
            DEFAULT_PAGE_SIZE,
        )
        .unwrap();

        let _ = mig.run_precopy_round(&[3, 7, 11]).unwrap();
        mig.begin_cutover(500_000).unwrap();
        assert!(!mig.is_source_live());

        // 15_001 us exceeds DEFAULT_MAX_CUTOVER_US (15_000) -> automatic rollback!
        let outcome = mig.complete_cutover(3, 515_001).unwrap();
        assert_eq!(
            outcome,
            CutoverOutcome::AbortedSourceLive {
                elapsed_us: 15_001,
                reason: CutoverAbortReason::CutoverTimeout {
                    elapsed_us: 15_001,
                    budget_us: DEFAULT_MAX_CUTOVER_US,
                },
            }
        );
        assert_eq!(mig.phase(), CutoverPhase::AbortedSourceLive);
        assert!(mig.is_source_live());
        assert!(!mig.is_target_live());

        // Terminal AbortedSourceLive state rejects subsequent cutover or precopy calls.
        assert_eq!(
            mig.complete_cutover(3, 515_002),
            Err(CutoverError::InvalidPhase(CutoverPhase::AbortedSourceLive))
        );
        assert_eq!(
            mig.run_precopy_round(&[]),
            Err(CutoverError::InvalidPhase(CutoverPhase::AbortedSourceLive))
        );

        // Verify poll_sla also triggers automatic rollback on timeout.
        let mut mig2 = LiveCutoverSession::new(
            203,
            ClusterNode::AlienwareX17,
            ClusterNode::AmdTufA14,
            64,
            DEFAULT_PAGE_SIZE,
        )
        .unwrap();
        mig2.run_precopy_round(&[0]).unwrap();
        mig2.begin_cutover(10_000).unwrap();
        assert_eq!(mig2.poll_sla(20_000), Ok(10_000));
        assert_eq!(mig2.phase(), CutoverPhase::StopAndCopy);
        assert_eq!(mig2.poll_sla(25_001), Ok(15_001));
        assert_eq!(mig2.phase(), CutoverPhase::AbortedSourceLive);
        assert!(mig2.is_source_live());
        assert!(!mig2.is_target_live());
    }

    #[test]
    fn live_cutover_incomplete_final_copy_rolls_back_source_live() {
        let mut mig = LiveCutoverSession::new(
            303,
            ClusterNode::AlienwareX17,
            ClusterNode::AmdTufA14,
            64,
            DEFAULT_PAGE_SIZE,
        )
        .unwrap();
        mig.run_precopy_round(&[0, 1, 2, 3]).unwrap();
        mig.begin_cutover(1_000).unwrap();
        let outcome = mig.complete_cutover(2, 5_000).unwrap();
        assert_eq!(
            outcome,
            CutoverOutcome::AbortedSourceLive {
                elapsed_us: 4_000,
                reason: CutoverAbortReason::IncompleteFinalCopy {
                    copied: 2,
                    required: 4,
                },
            }
        );
        assert_eq!(mig.phase(), CutoverPhase::AbortedSourceLive);
        assert!(mig.is_source_live());
        assert!(!mig.is_target_live());
    }

    #[test]
    fn install_freelist_safety_and_cutover_over_x9ms_transport() {
        let mut tbl = CapabilityTable::new();
        let c1 = tbl
            .mint(test_grant(RemoteServiceKind::SexFilesDir, ServiceRights::READ))
            .unwrap();
        assert_eq!(tbl.revoke(c1), Ok(true));

        // Install gen=2 at slot 0 while slot 0 was in free_list; next mint must skip slot 0.
        let installed_id = (2u32 << 12) | (c1 & 0x0FFF);
        tbl.install(
            installed_id,
            CapabilityGrant {
                service: RemoteServiceKind::SexFilesDir,
                rights: ServiceRights::READ,
                target: NodeConstraint::Any,
                path_prefix: String::from("/share/models"),
                expires_at_us: None,
            },
        )
        .unwrap();
        let c_other = tbl
            .mint(test_grant(RemoteServiceKind::WebGpu240Hz, ServiceRights::STREAM))
            .unwrap();
        assert_ne!(c_other & 0x0FFF, installed_id & 0x0FFF);
        assert_eq!(tbl.active_count(), 2);

        // Transport open_packet accepts path-scoped SexFilesDir CapInvoke, while router checks path.
        let key = [0x5Au8; 32];
        let mut x17 = X9MeshSession::new(55, ClusterNode::AlienwareX17, key);
        let mut tuf = X9MeshSession::new(55, ClusterNode::AmdTufA14, key);
        tuf.install_capability(
            installed_id,
            CapabilityGrant {
                service: RemoteServiceKind::SexFilesDir,
                rights: ServiceRights::READ,
                target: NodeConstraint::Any,
                path_prefix: String::from("/share/models"),
                expires_at_us: None,
            },
        )
        .unwrap();
        let invoke = x17
            .seal_cap_invoke(installed_id, RemoteServiceKind::SexFilesDir, b"/share/models/a.bin")
            .unwrap();
        let (_, body) = tuf.open_packet(&invoke, 10).unwrap();
        assert_eq!(body, b"/share/models/a.bin");

        // Encapsulate SXMG v1 48B header + page batch inside authenticated X9MS packet.
        let mig = LiveCutoverSession::new(
            777,
            ClusterNode::AlienwareX17,
            ClusterNode::AmdTufA14,
            16,
            DEFAULT_PAGE_SIZE,
        )
        .unwrap();
        let page_bytes = [0xCDu8; 64];
        let sxmg = mig.build_header(
            CutoverMsgKind::PreCopyRound,
            1,
            page_bytes.len() as u32,
        );
        let wire = x17.seal_cutover_frame(&sxmg, &page_bytes).unwrap();
        let (mesh_hdr, mesh_payload) = tuf.open_packet(&wire, 20).unwrap();
        assert_eq!(mesh_hdr.kind, MeshPacketKind::CutoverPageBatch);
        let (decoded_sxmg, decoded_pages) = X9MeshSession::decode_cutover_frame(&mesh_payload).unwrap();
        assert_eq!(decoded_sxmg, sxmg);
        assert_eq!(decoded_pages, &page_bytes);
    }
}
