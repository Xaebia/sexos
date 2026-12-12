// SPDX-License-Identifier: GPL-3.0-only
//! 2-Node X9 Cluster Sync over `X9MS` v1 frames and `hash://blake3:` `.craft` deltas.
//!
//! Coordinates between:
//! - [`ClusterNode::AlienwareX17`]: NVIDIA RTX 3070 (8 GiB VRAM) fast drafting & isolated verifiers.
//! - [`ClusterNode::AmdTufA14`]: AMD Radeon 8060S (32 GiB unified memory, 0 copy) primary 24B-32B brain
//!   and canonical SOMA `.craft` epoch hub.

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use crate::crypto::{blake3_hash, ct_eq_32, format_hash_uri, hmac_sha256, parse_hash_uri, Sha256};
use crate::error::SomaDaemonError;
use crate::staging::SomaReceipt;

/// 4-byte wire magic for X9 cluster mesh frames (`"X9MS"`).
pub const X9MS_MAGIC: [u8; 4] = *b"X9MS";
/// Current `X9MS` protocol version.
pub const X9MS_VERSION: u16 = 1;
/// Fixed 36-byte `X9MS` v1 header length.
pub const X9MS_HEADER_LEN: usize = 36;
/// Trailing 32-byte HMAC-SHA256 tag length.
pub const X9MS_MAC_LEN: usize = 32;
/// Minimum packet size (`36B header + 32B MAC`).
pub const X9MS_OVERHEAD: usize = X9MS_HEADER_LEN + X9MS_MAC_LEN;
/// Maximum payload per `X9MS` frame (4 MiB).
pub const X9MS_MAX_PAYLOAD: usize = 4 * 1024 * 1024;
/// Sliding anti-replay window width in packets.
pub const REPLAY_WINDOW_BITS: u64 = 64;

const X9MS_MAC_DOMAIN: &[u8] = b"x9.mesh.v1|";
const X9MS_KDF_DOMAIN: &[u8] = b"x9.mesh.kdf.v1|";

/// `X9MS` urgent / low-latency control path flag.
pub const X9MS_FLAG_URGENT: u8 = 1 << 2;
/// `X9MS` acknowledgement required flag.
pub const X9MS_FLAG_ACK_REQUIRED: u8 = 1 << 3;

/// Physical nodes in the 2-node SexOS X9 cluster.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum ClusterNode {
    /// Alienware x17: RTX 3070 (8 GiB VRAM) fast speculative drafting & verifiers.
    AlienwareX17 = 1,
    /// AMD TUF A14: Strix Halo Radeon 8060S (32 GiB unified memory) primary 24B-32B brain.
    AmdTufA14 = 2,
}

impl ClusterNode {
    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            1 => Some(Self::AlienwareX17),
            2 => Some(Self::AmdTufA14),
            _ => None,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::AlienwareX17 => "alienware-x17",
            Self::AmdTufA14 => "amd-tuf-a14",
        }
    }

    pub const fn peer(self) -> Self {
        match self {
            Self::AlienwareX17 => Self::AmdTufA14,
            Self::AmdTufA14 => Self::AlienwareX17,
        }
    }

    pub const fn default_role(self) -> NodeRole {
        match self {
            Self::AlienwareX17 => NodeRole::FastDraftAndVerifier,
            Self::AmdTufA14 => NodeRole::PrimaryBrain24B32B,
        }
    }
}

/// Hardware workload specialization of a cluster node.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NodeRole {
    /// Alienware x17 RTX 3070: fast draft tokens & isolated verifier compartment checks.
    FastDraftAndVerifier,
    /// AMD TUF A14 32 GiB unified: primary 24B-32B brain & canonical `.craft` epoch hub.
    PrimaryBrain24B32B,
}

impl NodeRole {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::FastDraftAndVerifier => "fast-draft-verifier-rtx3070",
            Self::PrimaryBrain24B32B => "primary-brain-24b-32b-unified",
        }
    }
}

/// `X9MS` service identifiers matching `tether-proto::x9_cluster::RemoteServiceKind`.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum X9ServiceKind {
    SomaCraftHub = 2,
    GpuComputeRadeon = 3,
    GpuComputeRtx = 4,
    ZebraLlm = 5,
}

impl X9ServiceKind {
    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            2 => Some(Self::SomaCraftHub),
            3 => Some(Self::GpuComputeRadeon),
            4 => Some(Self::GpuComputeRtx),
            5 => Some(Self::ZebraLlm),
            _ => None,
        }
    }
}

/// `X9MS` packet kind matching `tether-proto::x9_cluster::MeshPacketKind`.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum X9PacketKind {
    Handshake = 1,
    CapInvoke = 2,
    CapReply = 3,
    CapRevoke = 4,
    Heartbeat = 5,
}

impl X9PacketKind {
    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            1 => Some(Self::Handshake),
            2 => Some(Self::CapInvoke),
            3 => Some(Self::CapReply),
            4 => Some(Self::CapRevoke),
            5 => Some(Self::Heartbeat),
            _ => None,
        }
    }
}

/// Fixed 36-byte `X9MS` v1 binary header.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct X9MsHeader {
    pub version: u16,
    pub kind: X9PacketKind,
    pub flags: u8,
    pub session_id: u64,
    pub seq: u64,
    pub cap_id: u32,
    pub src_node: ClusterNode,
    pub dst_node: ClusterNode,
    pub service: Option<X9ServiceKind>,
    pub reserved: u8,
    pub payload_len: u32,
}

impl X9MsHeader {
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

    pub fn decode(bytes: &[u8]) -> Result<Self, SomaDaemonError> {
        if bytes.len() < X9MS_HEADER_LEN {
            return Err(SomaDaemonError::ClusterSyncError(String::from(
                "X9MS header truncated",
            )));
        }
        if bytes[0..4] != X9MS_MAGIC {
            return Err(SomaDaemonError::ClusterSyncError(String::from(
                "invalid X9MS magic",
            )));
        }
        let version = u16::from_le_bytes([bytes[4], bytes[5]]);
        if version != X9MS_VERSION {
            return Err(SomaDaemonError::ClusterSyncError(format!(
                "unsupported X9MS version {version}"
            )));
        }
        let kind = X9PacketKind::from_u8(bytes[6]).ok_or_else(|| {
            SomaDaemonError::ClusterSyncError(format!("unknown X9MS kind {}", bytes[6]))
        })?;
        let flags = bytes[7];
        let session_id = u64::from_le_bytes([
            bytes[8], bytes[9], bytes[10], bytes[11], bytes[12], bytes[13], bytes[14], bytes[15],
        ]);
        let seq = u64::from_le_bytes([
            bytes[16], bytes[17], bytes[18], bytes[19], bytes[20], bytes[21], bytes[22], bytes[23],
        ]);
        let cap_id = u32::from_le_bytes([bytes[24], bytes[25], bytes[26], bytes[27]]);
        let src_node = ClusterNode::from_u8(bytes[28]).ok_or_else(|| {
            SomaDaemonError::ClusterSyncError(format!("unknown src_node {}", bytes[28]))
        })?;
        let dst_node = ClusterNode::from_u8(bytes[29]).ok_or_else(|| {
            SomaDaemonError::ClusterSyncError(format!("unknown dst_node {}", bytes[29]))
        })?;
        let service = if bytes[30] == 0 {
            None
        } else {
            Some(X9ServiceKind::from_u8(bytes[30]).ok_or_else(|| {
                SomaDaemonError::ClusterSyncError(format!("unknown service {}", bytes[30]))
            })?)
        };
        let reserved = bytes[31];
        let payload_len = u32::from_le_bytes([bytes[32], bytes[33], bytes[34], bytes[35]]);
        if payload_len as usize > X9MS_MAX_PAYLOAD {
            return Err(SomaDaemonError::ClusterSyncError(format!(
                "X9MS payload_len {payload_len} exceeds max {X9MS_MAX_PAYLOAD}"
            )));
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

/// 64-bit sliding anti-replay window (checked read-only before MAC, advanced only after auth).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct AntiReplayWindow {
    highest_seq: u64,
    bitmap: u64,
    initialized: bool,
}

impl AntiReplayWindow {
    pub const fn new() -> Self {
        Self {
            highest_seq: 0,
            bitmap: 0,
            initialized: false,
        }
    }

    pub fn check(&self, seq: u64) -> Result<(), SomaDaemonError> {
        if !self.initialized || seq > self.highest_seq {
            return Ok(());
        }
        let diff = self.highest_seq - seq;
        if diff >= REPLAY_WINDOW_BITS {
            return Err(SomaDaemonError::ClusterSyncError(format!(
                "X9MS seq {seq} too old (highest {})",
                self.highest_seq
            )));
        }
        if ((self.bitmap >> diff) & 1) != 0 {
            return Err(SomaDaemonError::ClusterSyncError(format!(
                "X9MS duplicate seq {seq}"
            )));
        }
        Ok(())
    }

    pub fn accept(&mut self, seq: u64) -> Result<(), SomaDaemonError> {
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
}

/// SOMA `.craft` delta synchronization messages carried inside `X9MS` v1 frames.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CraftSyncMessage {
    /// Announces node role, active epoch, base model hash, and mounted `.craft` hashes.
    AnnounceEpoch {
        node: ClusterNode,
        role: NodeRole,
        epoch_id: u64,
        base_hash_uri: String,
        active_craft_hashes: Vec<String>,
        free_memory_mib: u32,
    },
    /// Requests transfer of a specific `.craft` delta identified by `hash://blake3:...`.
    RequestCraftDelta {
        craft_id: String,
        hash_uri: String,
    },
    /// Pushes a `.craft` delta blob (`hash://blake3:...` verified) plus optional `soma.receipt/0.1`.
    PushCraftDelta {
        craft_id: String,
        version: String,
        hash_uri: String,
        base_hash_uri: String,
        exclusive_group: Option<String>,
        delta_bytes: Vec<u8>,
        receipt_json: Option<String>,
    },
    /// Acknowledges receipt & verification status of a pushed `.craft` delta.
    AckCraftDelta {
        craft_id: String,
        hash_uri: String,
        accepted: bool,
        detail: String,
    },
    /// Fast speculative draft or verifier handoff between `AlienwareX17` and `AmdTufA14`.
    DraftDispatch {
        request_id: u64,
        draft_node: ClusterNode,
        brain_node: ClusterNode,
        prompt_hash_uri: String,
        draft_tokens: Vec<u8>,
    },
}

const SYNC_TAG_ANNOUNCE: u8 = 1;
const SYNC_TAG_REQUEST_DELTA: u8 = 2;
const SYNC_TAG_PUSH_DELTA: u8 = 3;
const SYNC_TAG_ACK_DELTA: u8 = 4;
const SYNC_TAG_DRAFT_DISPATCH: u8 = 5;

impl CraftSyncMessage {
    /// Encodes the SOMA cluster sync message into compact binary wire bytes.
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::new();
        match self {
            Self::AnnounceEpoch {
                node,
                role,
                epoch_id,
                base_hash_uri,
                active_craft_hashes,
                free_memory_mib,
            } => {
                out.push(SYNC_TAG_ANNOUNCE);
                out.push(*node as u8);
                out.push(match role {
                    NodeRole::FastDraftAndVerifier => 1,
                    NodeRole::PrimaryBrain24B32B => 2,
                });
                out.extend_from_slice(&epoch_id.to_le_bytes());
                out.extend_from_slice(&free_memory_mib.to_le_bytes());
                push_str_u16(&mut out, base_hash_uri);
                out.extend_from_slice(&(active_craft_hashes.len() as u16).to_le_bytes());
                for h in active_craft_hashes {
                    push_str_u16(&mut out, h);
                }
            }
            Self::RequestCraftDelta { craft_id, hash_uri } => {
                out.push(SYNC_TAG_REQUEST_DELTA);
                push_str_u16(&mut out, craft_id);
                push_str_u16(&mut out, hash_uri);
            }
            Self::PushCraftDelta {
                craft_id,
                version,
                hash_uri,
                base_hash_uri,
                exclusive_group,
                delta_bytes,
                receipt_json,
            } => {
                out.push(SYNC_TAG_PUSH_DELTA);
                push_str_u16(&mut out, craft_id);
                push_str_u16(&mut out, version);
                push_str_u16(&mut out, hash_uri);
                push_str_u16(&mut out, base_hash_uri);
                match exclusive_group {
                    Some(g) => {
                        out.push(1);
                        push_str_u16(&mut out, g);
                    }
                    None => out.push(0),
                }
                out.extend_from_slice(&(delta_bytes.len() as u32).to_le_bytes());
                out.extend_from_slice(delta_bytes);
                match receipt_json {
                    Some(rj) => {
                        out.push(1);
                        out.extend_from_slice(&(rj.len() as u32).to_le_bytes());
                        out.extend_from_slice(rj.as_bytes());
                    }
                    None => out.push(0),
                }
            }
            Self::AckCraftDelta {
                craft_id,
                hash_uri,
                accepted,
                detail,
            } => {
                out.push(SYNC_TAG_ACK_DELTA);
                push_str_u16(&mut out, craft_id);
                push_str_u16(&mut out, hash_uri);
                out.push(u8::from(*accepted));
                push_str_u16(&mut out, detail);
            }
            Self::DraftDispatch {
                request_id,
                draft_node,
                brain_node,
                prompt_hash_uri,
                draft_tokens,
            } => {
                out.push(SYNC_TAG_DRAFT_DISPATCH);
                out.extend_from_slice(&request_id.to_le_bytes());
                out.push(*draft_node as u8);
                out.push(*brain_node as u8);
                push_str_u16(&mut out, prompt_hash_uri);
                out.extend_from_slice(&(draft_tokens.len() as u32).to_le_bytes());
                out.extend_from_slice(draft_tokens);
            }
        }
        out
    }

    /// Decodes a SOMA cluster sync message from `bytes`.
    pub fn decode(bytes: &[u8]) -> Result<Self, SomaDaemonError> {
        let mut cursor = Cursor::new(bytes);
        let tag = cursor.take_u8()?;
        match tag {
            SYNC_TAG_ANNOUNCE => {
                let node = ClusterNode::from_u8(cursor.take_u8()?).ok_or_else(|| {
                    SomaDaemonError::ClusterSyncError(String::from("invalid cluster node"))
                })?;
                let role = match cursor.take_u8()? {
                    1 => NodeRole::FastDraftAndVerifier,
                    2 => NodeRole::PrimaryBrain24B32B,
                    other => {
                        return Err(SomaDaemonError::ClusterSyncError(format!(
                            "invalid node role {other}"
                        )))
                    }
                };
                let epoch_id = cursor.take_u64()?;
                let free_memory_mib = cursor.take_u32()?;
                let base_hash_uri = cursor.take_str_u16()?;
                let _ = parse_hash_uri(&base_hash_uri)?;
                let count = cursor.take_u16()? as usize;
                let mut active_craft_hashes = Vec::with_capacity(count.min(64));
                for _ in 0..count {
                    let h = cursor.take_str_u16()?;
                    let _ = parse_hash_uri(&h)?;
                    active_craft_hashes.push(h);
                }
                Ok(Self::AnnounceEpoch {
                    node,
                    role,
                    epoch_id,
                    base_hash_uri,
                    active_craft_hashes,
                    free_memory_mib,
                })
            }
            SYNC_TAG_REQUEST_DELTA => {
                let craft_id = cursor.take_str_u16()?;
                let hash_uri = cursor.take_str_u16()?;
                let _ = parse_hash_uri(&hash_uri)?;
                Ok(Self::RequestCraftDelta { craft_id, hash_uri })
            }
            SYNC_TAG_PUSH_DELTA => {
                let craft_id = cursor.take_str_u16()?;
                let version = cursor.take_str_u16()?;
                let hash_uri = cursor.take_str_u16()?;
                let _ = parse_hash_uri(&hash_uri)?;
                let base_hash_uri = cursor.take_str_u16()?;
                let _ = parse_hash_uri(&base_hash_uri)?;
                let exclusive_group = match cursor.take_u8()? {
                    0 => None,
                    1 => Some(cursor.take_str_u16()?),
                    _ => {
                        return Err(SomaDaemonError::ClusterSyncError(String::from(
                            "invalid exclusive_group flag",
                        )))
                    }
                };
                let delta_len = cursor.take_u32()? as usize;
                let delta_bytes = cursor.take_bytes(delta_len)?.to_vec();
                let receipt_json = match cursor.take_u8()? {
                    0 => None,
                    1 => {
                        let rlen = cursor.take_u32()? as usize;
                        let rbytes = cursor.take_bytes(rlen)?;
                        let rstr = core::str::from_utf8(rbytes).map_err(|_| {
                            SomaDaemonError::ClusterSyncError(String::from("non-utf8 receipt"))
                        })?;
                        Some(String::from(rstr))
                    }
                    _ => {
                        return Err(SomaDaemonError::ClusterSyncError(String::from(
                            "invalid receipt flag",
                        )))
                    }
                };
                Ok(Self::PushCraftDelta {
                    craft_id,
                    version,
                    hash_uri,
                    base_hash_uri,
                    exclusive_group,
                    delta_bytes,
                    receipt_json,
                })
            }
            SYNC_TAG_ACK_DELTA => {
                let craft_id = cursor.take_str_u16()?;
                let hash_uri = cursor.take_str_u16()?;
                let _ = parse_hash_uri(&hash_uri)?;
                let accepted = cursor.take_u8()? != 0;
                let detail = cursor.take_str_u16()?;
                Ok(Self::AckCraftDelta {
                    craft_id,
                    hash_uri,
                    accepted,
                    detail,
                })
            }
            SYNC_TAG_DRAFT_DISPATCH => {
                let request_id = cursor.take_u64()?;
                let draft_node = ClusterNode::from_u8(cursor.take_u8()?).ok_or_else(|| {
                    SomaDaemonError::ClusterSyncError(String::from("invalid draft_node"))
                })?;
                let brain_node = ClusterNode::from_u8(cursor.take_u8()?).ok_or_else(|| {
                    SomaDaemonError::ClusterSyncError(String::from("invalid brain_node"))
                })?;
                let prompt_hash_uri = cursor.take_str_u16()?;
                let _ = parse_hash_uri(&prompt_hash_uri)?;
                let tok_len = cursor.take_u32()? as usize;
                let draft_tokens = cursor.take_bytes(tok_len)?.to_vec();
                Ok(Self::DraftDispatch {
                    request_id,
                    draft_node,
                    brain_node,
                    prompt_hash_uri,
                    draft_tokens,
                })
            }
            other => Err(SomaDaemonError::ClusterSyncError(format!(
                "unknown CraftSyncMessage tag {other}"
            ))),
        }
    }
}

/// Telemetry & state snapshot for a cluster peer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PeerClusterState {
    pub node: ClusterNode,
    pub role: NodeRole,
    pub epoch_id: u64,
    pub base_hash_uri: String,
    pub craft_hashes: Vec<String>,
    pub free_memory_mib: u32,
    pub online: bool,
}

/// Authenticated 2-node X9 cluster sync engine (`AlienwareX17` <-> `AmdTufA14`) over `X9MS` v1.
pub struct ClusterSyncEngine {
    local_node: ClusterNode,
    session_id: u64,
    session_key: [u8; 32],
    tx_seq: u64,
    rx_replay: AntiReplayWindow,
    cap_id: u32,
    peer_state: Option<PeerClusterState>,
    received_deltas: BTreeMap<String, (Vec<u8>, Option<SomaReceipt>)>,
    frames_sent: u64,
    frames_received: u64,
}

impl ClusterSyncEngine {
    /// Derives an `X9MS` v1 session key and initializes the 2-node sync engine.
    pub fn new(local_node: ClusterNode, session_id: u64, cluster_secret: &[u8], cap_id: u32) -> Self {
        let mut h = Sha256::new();
        h.update(X9MS_KDF_DOMAIN);
        h.update(&session_id.to_le_bytes());
        h.update(cluster_secret);
        let session_key = h.finalize();
        Self {
            local_node,
            session_id,
            session_key,
            tx_seq: 1,
            rx_replay: AntiReplayWindow::new(),
            cap_id,
            peer_state: None,
            received_deltas: BTreeMap::new(),
            frames_sent: 0,
            frames_received: 0,
        }
    }

    pub fn local_node(&self) -> ClusterNode {
        self.local_node
    }

    pub fn peer_node(&self) -> ClusterNode {
        self.local_node.peer()
    }

    pub fn session_id(&self) -> u64 {
        self.session_id
    }

    pub fn peer_state(&self) -> Option<&PeerClusterState> {
        self.peer_state.as_ref()
    }

    pub fn frames_sent(&self) -> u64 {
        self.frames_sent
    }

    pub fn frames_received(&self) -> u64 {
        self.frames_received
    }

    pub fn stored_delta(&self, hash_uri: &str) -> Option<&(Vec<u8>, Option<SomaReceipt>)> {
        self.received_deltas.get(hash_uri)
    }

    /// Recommends which node executes a workload (`draft_verifier` vs `primary_24b_32b`).
    pub const fn route_workload(heavy_brain_24b_32b: bool) -> ClusterNode {
        if heavy_brain_24b_32b {
            ClusterNode::AmdTufA14
        } else {
            ClusterNode::AlienwareX17
        }
    }

    /// Seals a [`CraftSyncMessage`] inside an authenticated `X9MS` v1 wire packet
    /// (`36B header + payload + 32B HMAC-SHA256 tag`).
    pub fn seal_message(
        &mut self,
        kind: X9PacketKind,
        flags: u8,
        msg: &CraftSyncMessage,
    ) -> Result<Vec<u8>, SomaDaemonError> {
        let payload = msg.encode();
        if payload.len() > X9MS_MAX_PAYLOAD {
            return Err(SomaDaemonError::ClusterSyncError(String::from(
                "X9MS payload exceeds max size",
            )));
        }
        let seq = self.tx_seq;
        self.tx_seq = self.tx_seq.wrapping_add(1);
        let header = X9MsHeader {
            version: X9MS_VERSION,
            kind,
            flags,
            session_id: self.session_id,
            seq,
            cap_id: self.cap_id,
            src_node: self.local_node,
            dst_node: self.local_node.peer(),
            service: Some(X9ServiceKind::SomaCraftHub),
            reserved: 0,
            payload_len: payload.len() as u32,
        };
        let mut hdr_bytes = [0u8; X9MS_HEADER_LEN];
        header.encode(&mut hdr_bytes);

        let mut mac_input = Vec::with_capacity(X9MS_MAC_DOMAIN.len() + X9MS_HEADER_LEN + payload.len());
        mac_input.extend_from_slice(X9MS_MAC_DOMAIN);
        mac_input.extend_from_slice(&hdr_bytes);
        mac_input.extend_from_slice(&payload);
        let tag = hmac_sha256(&self.session_key, &mac_input);

        let mut packet = Vec::with_capacity(X9MS_OVERHEAD + payload.len());
        packet.extend_from_slice(&hdr_bytes);
        packet.extend_from_slice(&payload);
        packet.extend_from_slice(&tag);
        self.frames_sent += 1;
        Ok(packet)
    }

    /// Verifies an incoming `X9MS` v1 packet (header, destination, replay check, HMAC-SHA256 tag),
    /// advances the 64-bit sliding replay window, and decodes the [`CraftSyncMessage`].
    pub fn open_message(&mut self, packet: &[u8]) -> Result<(X9MsHeader, CraftSyncMessage), SomaDaemonError> {
        if packet.len() < X9MS_OVERHEAD {
            return Err(SomaDaemonError::ClusterSyncError(String::from(
                "X9MS packet shorter than 68-byte overhead",
            )));
        }
        let hdr = X9MsHeader::decode(&packet[..X9MS_HEADER_LEN])?;
        if hdr.session_id != self.session_id {
            return Err(SomaDaemonError::ClusterSyncError(format!(
                "X9MS session_id mismatch: got {}, expected {}",
                hdr.session_id, self.session_id
            )));
        }
        if hdr.dst_node != self.local_node {
            return Err(SomaDaemonError::ClusterSyncError(format!(
                "X9MS packet addressed to {}, expected {}",
                hdr.dst_node.as_str(),
                self.local_node.as_str()
            )));
        }
        let expected_len = X9MS_OVERHEAD + hdr.payload_len as usize;
        if packet.len() != expected_len {
            return Err(SomaDaemonError::ClusterSyncError(format!(
                "X9MS length mismatch: packet {}, expected {}",
                packet.len(),
                expected_len
            )));
        }

        // Read-only anti-replay check first, then verify MAC BEFORE mutating window.
        self.rx_replay.check(hdr.seq)?;

        let payload = &packet[X9MS_HEADER_LEN..X9MS_HEADER_LEN + hdr.payload_len as usize];
        let mut mac_input = Vec::with_capacity(X9MS_MAC_DOMAIN.len() + X9MS_HEADER_LEN + payload.len());
        mac_input.extend_from_slice(X9MS_MAC_DOMAIN);
        mac_input.extend_from_slice(&packet[..X9MS_HEADER_LEN]);
        mac_input.extend_from_slice(payload);
        let expected_tag = hmac_sha256(&self.session_key, &mac_input);
        let mut actual_tag = [0u8; X9MS_MAC_LEN];
        actual_tag.copy_from_slice(&packet[X9MS_HEADER_LEN + hdr.payload_len as usize..]);
        if !ct_eq_32(&expected_tag, &actual_tag) {
            return Err(SomaDaemonError::ClusterSyncError(String::from(
                "X9MS HMAC-SHA256 authentication failed",
            )));
        }

        self.rx_replay.accept(hdr.seq)?;
        self.frames_received += 1;

        let msg = CraftSyncMessage::decode(payload)?;
        self.process_decoded(&msg)?;
        Ok((hdr, msg))
    }

    fn process_decoded(&mut self, msg: &CraftSyncMessage) -> Result<(), SomaDaemonError> {
        match msg {
            CraftSyncMessage::AnnounceEpoch {
                node,
                role,
                epoch_id,
                base_hash_uri,
                active_craft_hashes,
                free_memory_mib,
            } => {
                self.peer_state = Some(PeerClusterState {
                    node: *node,
                    role: *role,
                    epoch_id: *epoch_id,
                    base_hash_uri: base_hash_uri.clone(),
                    craft_hashes: active_craft_hashes.clone(),
                    free_memory_mib: *free_memory_mib,
                    online: true,
                });
            }
            CraftSyncMessage::PushCraftDelta {
                craft_id,
                hash_uri,
                delta_bytes,
                receipt_json,
                ..
            } => {
                let expected = parse_hash_uri(hash_uri)?;
                let actual = blake3_hash(delta_bytes);
                if actual != expected {
                    return Err(SomaDaemonError::InvalidHashUri(format!(
                        "X9MS PushCraftDelta '{craft_id}' BLAKE3 mismatch: declared {hash_uri}, actual {}",
                        format_hash_uri(&actual)
                    )));
                }
                let canonical = format_hash_uri(&actual);
                let parsed_receipt = match receipt_json {
                    Some(json) => Some(SomaReceipt::from_json(json)?),
                    None => None,
                };
                self.received_deltas
                    .insert(canonical, (delta_bytes.clone(), parsed_receipt));
            }
            CraftSyncMessage::RequestCraftDelta { .. }
            | CraftSyncMessage::AckCraftDelta { .. }
            | CraftSyncMessage::DraftDispatch { .. } => {}
        }
        Ok(())
    }
}

fn push_str_u16(out: &mut Vec<u8>, s: &str) {
    let bytes = s.as_bytes();
    let len = bytes.len().min(u16::MAX as usize) as u16;
    out.extend_from_slice(&len.to_le_bytes());
    out.extend_from_slice(&bytes[..len as usize]);
}

struct Cursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn take_bytes(&mut self, n: usize) -> Result<&'a [u8], SomaDaemonError> {
        let end = self.pos.checked_add(n).ok_or_else(|| {
            SomaDaemonError::ClusterSyncError(String::from("cursor overflow"))
        })?;
        if end > self.buf.len() {
            return Err(SomaDaemonError::ClusterSyncError(String::from(
                "truncated X9MS CraftSyncMessage",
            )));
        }
        let slice = &self.buf[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn take_u8(&mut self) -> Result<u8, SomaDaemonError> {
        Ok(self.take_bytes(1)?[0])
    }

    fn take_u16(&mut self) -> Result<u16, SomaDaemonError> {
        let b = self.take_bytes(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    fn take_u32(&mut self) -> Result<u32, SomaDaemonError> {
        let b = self.take_bytes(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn take_u64(&mut self) -> Result<u64, SomaDaemonError> {
        let b = self.take_bytes(8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn take_str_u16(&mut self) -> Result<String, SomaDaemonError> {
        let len = self.take_u16()? as usize;
        let b = self.take_bytes(len)?;
        let s = core::str::from_utf8(b).map_err(|_| {
            SomaDaemonError::ClusterSyncError(String::from("non-utf8 string in X9MS payload"))
        })?;
        Ok(String::from(s))
    }
}
