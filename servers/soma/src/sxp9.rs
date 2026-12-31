// SPDX-License-Identifier: GPL-3.0-only
//! `SXP9` IPC frame codec and typed request/response protocol for `SomaDaemon`.
//!
//! Supports zero-dependency `#![no_std]` + `alloc` binary framing (`SXP9` v1)
//! for all ten daemon RPCs: `Infer`, `EpochStatus`, `StageCraft`,
//! `VerifyAndFlip`, `Rollback`, `ClusterSync`, `EngramInsert`, `EngramQuery`,
//! `CraftCompose`, and `JepaDispatch`.

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use crate::cluster::ClusterNode;
use crate::error::SomaDaemonError;
use crate::spectral_craft::{SKILL_CODE_BYTES, SKILL_M};

/// 4-byte `SXP9` IPC wire magic.
pub const SXP9_MAGIC: [u8; 4] = *b"SXP9";
/// Current `SXP9` protocol version.
pub const SXP9_VERSION: u16 = 1;
/// Fixed 20-byte `SXP9` frame header (`magic[4] | version u16 | op u8 | flags u8 | req_id u64 | payload_len u32`).
pub const SXP9_HEADER_LEN: usize = 20;
/// Maximum `SXP9` IPC payload size (8 MiB).
pub const SXP9_MAX_PAYLOAD: usize = 8 * 1024 * 1024;

/// `SXP9` frame flag indicating an error response.
pub const SXP9_FLAG_ERROR: u8 = 1 << 0;

/// Canonical `SXP9` daemon IPC operations.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sxp9Op {
    Infer = 1,
    EpochStatus = 2,
    StageCraft = 3,
    VerifyAndFlip = 4,
    Rollback = 5,
    ClusterSync = 6,
    EngramInsert = 7,
    EngramQuery = 8,
    CraftCompose = 9,
    JepaDispatch = 10,
}

impl Sxp9Op {
    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            1 => Some(Self::Infer),
            2 => Some(Self::EpochStatus),
            3 => Some(Self::StageCraft),
            4 => Some(Self::VerifyAndFlip),
            5 => Some(Self::Rollback),
            6 => Some(Self::ClusterSync),
            7 => Some(Self::EngramInsert),
            8 => Some(Self::EngramQuery),
            9 => Some(Self::CraftCompose),
            10 => Some(Self::JepaDispatch),
            _ => None,
        }
    }
}

/// Machine-readable error codes returned on `SXP9` IPC errors.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sxp9ErrorCode {
    ProtocolError = 1,
    PkuViolation = 2,
    ReadOnlyBaseWeights = 3,
    CompartmentPolicyViolation = 4,
    InvalidReceipt = 5,
    CraftConflict = 6,
    NotFound = 7,
    EpochTransitionFailed = 8,
    ClusterSyncError = 9,
    InvalidHashUri = 10,
    ThermalOrActivityDenied = 11,
}

impl Sxp9ErrorCode {
    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            1 => Some(Self::ProtocolError),
            2 => Some(Self::PkuViolation),
            3 => Some(Self::ReadOnlyBaseWeights),
            4 => Some(Self::CompartmentPolicyViolation),
            5 => Some(Self::InvalidReceipt),
            6 => Some(Self::CraftConflict),
            7 => Some(Self::NotFound),
            8 => Some(Self::EpochTransitionFailed),
            9 => Some(Self::ClusterSyncError),
            10 => Some(Self::InvalidHashUri),
            11 => Some(Self::ThermalOrActivityDenied),
            _ => None,
        }
    }

    pub fn from_daemon_error(err: &SomaDaemonError) -> Self {
        match err {
            SomaDaemonError::Sxp9ProtocolError(_) => Self::ProtocolError,
            SomaDaemonError::PkuViolation(_) => Self::PkuViolation,
            SomaDaemonError::ReadOnlyBaseWeights(_) => Self::ReadOnlyBaseWeights,
            SomaDaemonError::CompartmentPolicyViolation(_) => Self::CompartmentPolicyViolation,
            SomaDaemonError::InvalidReceipt(_) => Self::InvalidReceipt,
            SomaDaemonError::CraftConflict(_) => Self::CraftConflict,
            SomaDaemonError::NotFound(_) => Self::NotFound,
            SomaDaemonError::EpochTransitionFailed(_) => Self::EpochTransitionFailed,
            SomaDaemonError::ClusterSyncError(_) => Self::ClusterSyncError,
            SomaDaemonError::InvalidHashUri(_) => Self::InvalidHashUri,
            SomaDaemonError::ThermalOrActivityDenied(_) => Self::ThermalOrActivityDenied,
        }
    }
}

/// Sub-action for `Sxp9Request::ClusterSync`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ClusterSyncAction {
    /// Emit an authenticated `X9MS` v1 `AnnounceEpoch` frame to the peer laptop.
    AnnounceToPeer,
    /// Emit an authenticated `X9MS` v1 `PushCraftDelta` frame for an active or staged craft.
    PushCraftToPeer { craft_id: String },
    /// Emit an authenticated `X9MS` v1 `RequestCraftDelta` frame for a `hash://blake3:` URI.
    RequestDeltaFromPeer { craft_id: String, hash_uri: String },
    /// Verify and ingest an inbound `X9MS` v1 packet received from the peer laptop.
    ReceiveX9MsFrame { packet: Vec<u8> },
}

/// Typed `SXP9` IPC request dispatched by [`crate::SomaDaemon`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Sxp9Request {
    Infer {
        request_id: u64,
        prompt: String,
        max_tokens: u16,
        latency_budget_us: u32,
        prefer_draft_offload: bool,
    },
    EpochStatus {
        request_id: u64,
    },
    StageCraft {
        request_id: u64,
        craft_id: String,
        version: String,
        hash_uri: String,
        exclusive_group: Option<String>,
        delta_bytes: Vec<u8>,
        request_net: bool,
        request_identity_write: bool,
        request_writable_base: bool,
    },
    VerifyAndFlip {
        request_id: u64,
        craft_id: String,
        expected_hash_uri: String,
        receipt_json: Option<String>,
        reason: String,
        flip_latency_ns: u64,
        timestamp_ms: u64,
        replace_same_id: bool,
    },
    Rollback {
        request_id: u64,
        target_epoch_id: Option<u64>,
        reason: String,
        flip_latency_ns: u64,
        timestamp_ms: u64,
    },
    ClusterSync {
        request_id: u64,
        action: ClusterSyncAction,
    },
    /// Bind UTF-8 `cue|value[|trap]` into `SomaDaemon`'s live `HolographicEngramBank`.
    EngramInsert {
        request_id: u64,
        payload: String,
    },
    /// Query UTF-8 `cue|cand1,cand2,...` returning best candidate and Q16.16 score.
    EngramQuery {
        request_id: u64,
        payload: String,
    },
    /// Compose an 8-byte `SkillCode` (12-scalar delta) through `SpectralCraftBank` + `ContinuumMemorySystem`.
    CraftCompose {
        request_id: u64,
        craft_name: String,
        skill_code: [u8; SKILL_CODE_BYTES],
        surprise_q16: u32,
    },
    /// Dispatch a raw 64-byte `SurpriseEvent` through `JepaBusDispatcher` + `HomeostasisGuard`.
    JepaDispatch {
        request_id: u64,
        event_bytes: [u8; 64],
    },
}

impl Sxp9Request {
    pub const fn op(&self) -> Sxp9Op {
        match self {
            Self::Infer { .. } => Sxp9Op::Infer,
            Self::EpochStatus { .. } => Sxp9Op::EpochStatus,
            Self::StageCraft { .. } => Sxp9Op::StageCraft,
            Self::VerifyAndFlip { .. } => Sxp9Op::VerifyAndFlip,
            Self::Rollback { .. } => Sxp9Op::Rollback,
            Self::ClusterSync { .. } => Sxp9Op::ClusterSync,
            Self::EngramInsert { .. } => Sxp9Op::EngramInsert,
            Self::EngramQuery { .. } => Sxp9Op::EngramQuery,
            Self::CraftCompose { .. } => Sxp9Op::CraftCompose,
            Self::JepaDispatch { .. } => Sxp9Op::JepaDispatch,
        }
    }

    pub const fn request_id(&self) -> u64 {
        match self {
            Self::Infer { request_id, .. }
            | Self::EpochStatus { request_id }
            | Self::StageCraft { request_id, .. }
            | Self::VerifyAndFlip { request_id, .. }
            | Self::Rollback { request_id, .. }
            | Self::ClusterSync { request_id, .. }
            | Self::EngramInsert { request_id, .. }
            | Self::EngramQuery { request_id, .. }
            | Self::CraftCompose { request_id, .. }
            | Self::JepaDispatch { request_id, .. } => *request_id,
        }
    }

    /// Encodes the request into a raw `SXP9` v1 binary IPC frame.
    pub fn encode_frame(&self) -> Vec<u8> {
        let mut payload = Vec::new();
        match self {
            Self::Infer {
                prompt,
                max_tokens,
                latency_budget_us,
                prefer_draft_offload,
                ..
            } => {
                push_str_u32(&mut payload, prompt);
                payload.extend_from_slice(&max_tokens.to_le_bytes());
                payload.extend_from_slice(&latency_budget_us.to_le_bytes());
                payload.push(u8::from(*prefer_draft_offload));
            }
            Self::EpochStatus { .. } => {}
            Self::StageCraft {
                craft_id,
                version,
                hash_uri,
                exclusive_group,
                delta_bytes,
                request_net,
                request_identity_write,
                request_writable_base,
                ..
            } => {
                push_str_u16(&mut payload, craft_id);
                push_str_u16(&mut payload, version);
                push_str_u16(&mut payload, hash_uri);
                push_opt_str_u16(&mut payload, exclusive_group.as_deref());
                payload.extend_from_slice(&(delta_bytes.len() as u32).to_le_bytes());
                payload.extend_from_slice(delta_bytes);
                payload.push(u8::from(*request_net));
                payload.push(u8::from(*request_identity_write));
                payload.push(u8::from(*request_writable_base));
            }
            Self::VerifyAndFlip {
                craft_id,
                expected_hash_uri,
                receipt_json,
                reason,
                flip_latency_ns,
                timestamp_ms,
                replace_same_id,
                ..
            } => {
                push_str_u16(&mut payload, craft_id);
                push_str_u16(&mut payload, expected_hash_uri);
                push_opt_str_u32(&mut payload, receipt_json.as_deref());
                push_str_u16(&mut payload, reason);
                payload.extend_from_slice(&flip_latency_ns.to_le_bytes());
                payload.extend_from_slice(&timestamp_ms.to_le_bytes());
                payload.push(u8::from(*replace_same_id));
            }
            Self::Rollback {
                target_epoch_id,
                reason,
                flip_latency_ns,
                timestamp_ms,
                ..
            } => {
                match target_epoch_id {
                    Some(eid) => {
                        payload.push(1);
                        payload.extend_from_slice(&eid.to_le_bytes());
                    }
                    None => payload.push(0),
                }
                push_str_u16(&mut payload, reason);
                payload.extend_from_slice(&flip_latency_ns.to_le_bytes());
                payload.extend_from_slice(&timestamp_ms.to_le_bytes());
            }
            Self::ClusterSync { action, .. } => match action {
                ClusterSyncAction::AnnounceToPeer => payload.push(1),
                ClusterSyncAction::PushCraftToPeer { craft_id } => {
                    payload.push(2);
                    push_str_u16(&mut payload, craft_id);
                }
                ClusterSyncAction::RequestDeltaFromPeer { craft_id, hash_uri } => {
                    payload.push(3);
                    push_str_u16(&mut payload, craft_id);
                    push_str_u16(&mut payload, hash_uri);
                }
                ClusterSyncAction::ReceiveX9MsFrame { packet } => {
                    payload.push(4);
                    payload.extend_from_slice(&(packet.len() as u32).to_le_bytes());
                    payload.extend_from_slice(packet);
                }
            },
            Self::EngramInsert {
                payload: engram_payload,
                ..
            }
            | Self::EngramQuery {
                payload: engram_payload,
                ..
            } => {
                push_str_u32(&mut payload, engram_payload);
            }
            Self::CraftCompose {
                craft_name,
                skill_code,
                surprise_q16,
                ..
            } => {
                push_str_u16(&mut payload, craft_name);
                payload.extend_from_slice(skill_code);
                payload.extend_from_slice(&surprise_q16.to_le_bytes());
            }
            Self::JepaDispatch { event_bytes, .. } => {
                payload.extend_from_slice(event_bytes);
            }
        }
        wrap_frame(self.op(), 0, self.request_id(), &payload)
    }

    /// Decodes a raw `SXP9` v1 IPC request frame.
    pub fn decode_frame(frame: &[u8]) -> Result<Self, SomaDaemonError> {
        let (op, flags, request_id, payload) = unwrap_frame(frame)?;
        if (flags & SXP9_FLAG_ERROR) != 0 {
            return Err(SomaDaemonError::Sxp9ProtocolError(String::from(
                "request frame unexpectedly carried SXP9_FLAG_ERROR",
            )));
        }
        let mut c = Cursor::new(payload);
        let req = match op {
            Sxp9Op::Infer => {
                let prompt = c.take_str_u32()?;
                let max_tokens = c.take_u16()?;
                let latency_budget_us = c.take_u32()?;
                let prefer_draft_offload = c.take_u8()? != 0;
                Self::Infer {
                    request_id,
                    prompt,
                    max_tokens,
                    latency_budget_us,
                    prefer_draft_offload,
                }
            }
            Sxp9Op::EpochStatus => Self::EpochStatus { request_id },
            Sxp9Op::StageCraft => {
                let craft_id = c.take_str_u16()?;
                let version = c.take_str_u16()?;
                let hash_uri = c.take_str_u16()?;
                let exclusive_group = c.take_opt_str_u16()?;
                let dlen = c.take_u32()? as usize;
                let delta_bytes = c.take_bytes(dlen)?.to_vec();
                let request_net = c.take_u8()? != 0;
                let request_identity_write = c.take_u8()? != 0;
                let request_writable_base = c.take_u8()? != 0;
                Self::StageCraft {
                    request_id,
                    craft_id,
                    version,
                    hash_uri,
                    exclusive_group,
                    delta_bytes,
                    request_net,
                    request_identity_write,
                    request_writable_base,
                }
            }
            Sxp9Op::VerifyAndFlip => {
                let craft_id = c.take_str_u16()?;
                let expected_hash_uri = c.take_str_u16()?;
                let receipt_json = c.take_opt_str_u32()?;
                let reason = c.take_str_u16()?;
                let flip_latency_ns = c.take_u64()?;
                let timestamp_ms = c.take_u64()?;
                let replace_same_id = c.take_u8()? != 0;
                Self::VerifyAndFlip {
                    request_id,
                    craft_id,
                    expected_hash_uri,
                    receipt_json,
                    reason,
                    flip_latency_ns,
                    timestamp_ms,
                    replace_same_id,
                }
            }
            Sxp9Op::Rollback => {
                let target_epoch_id = match c.take_u8()? {
                    0 => None,
                    1 => Some(c.take_u64()?),
                    other => {
                        return Err(SomaDaemonError::Sxp9ProtocolError(format!(
                            "invalid rollback target tag {other}"
                        )))
                    }
                };
                let reason = c.take_str_u16()?;
                let flip_latency_ns = c.take_u64()?;
                let timestamp_ms = c.take_u64()?;
                Self::Rollback {
                    request_id,
                    target_epoch_id,
                    reason,
                    flip_latency_ns,
                    timestamp_ms,
                }
            }
            Sxp9Op::ClusterSync => {
                let action = match c.take_u8()? {
                    1 => ClusterSyncAction::AnnounceToPeer,
                    2 => ClusterSyncAction::PushCraftToPeer {
                        craft_id: c.take_str_u16()?,
                    },
                    3 => ClusterSyncAction::RequestDeltaFromPeer {
                        craft_id: c.take_str_u16()?,
                        hash_uri: c.take_str_u16()?,
                    },
                    4 => {
                        let plen = c.take_u32()? as usize;
                        ClusterSyncAction::ReceiveX9MsFrame {
                            packet: c.take_bytes(plen)?.to_vec(),
                        }
                    }
                    other => {
                        return Err(SomaDaemonError::Sxp9ProtocolError(format!(
                            "unknown ClusterSyncAction tag {other}"
                        )))
                    }
                };
                Self::ClusterSync { request_id, action }
            }
            Sxp9Op::EngramInsert => Self::EngramInsert {
                request_id,
                payload: c.take_str_u32()?,
            },
            Sxp9Op::EngramQuery => Self::EngramQuery {
                request_id,
                payload: c.take_str_u32()?,
            },
            Sxp9Op::CraftCompose => {
                let craft_name = c.take_str_u16()?;
                let raw_code = c.take_bytes(SKILL_CODE_BYTES)?;
                let mut skill_code = [0u8; SKILL_CODE_BYTES];
                skill_code.copy_from_slice(raw_code);
                let surprise_q16 = c.take_u32()?;
                Self::CraftCompose {
                    request_id,
                    craft_name,
                    skill_code,
                    surprise_q16,
                }
            }
            Sxp9Op::JepaDispatch => {
                let raw_ev = c.take_bytes(64)?;
                let mut event_bytes = [0u8; 64];
                event_bytes.copy_from_slice(raw_ev);
                Self::JepaDispatch {
                    request_id,
                    event_bytes,
                }
            }
        };
        if !c.is_exhausted() {
            return Err(SomaDaemonError::Sxp9ProtocolError(String::from(
                "trailing bytes in SXP9 request payload",
            )));
        }
        Ok(req)
    }
}

/// Typed `SXP9` IPC response emitted by [`crate::SomaDaemon`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Sxp9Response {
    InferOk {
        request_id: u64,
        epoch_id: u64,
        executed_on: ClusterNode,
        zero_copy_gpu: bool,
        active_craft_ids: Vec<String>,
        output: String,
        latency_us: u32,
    },
    EpochStatusOk {
        request_id: u64,
        epoch_id: u64,
        generation: u64,
        base_model_id: String,
        base_hash_uri: String,
        base_pku_key: u8,
        active_crafts: Vec<(String, String, String)>,
        staged_count: u32,
        total_cpu_gpu_copies: u64,
        nightly_running: bool,
    },
    StageCraftOk {
        request_id: u64,
        craft_id: String,
        hash_uri: String,
        staging_pku_key: u8,
        isolated_caps_mask: u32,
    },
    VerifyAndFlipOk {
        request_id: u64,
        new_epoch_id: u64,
        craft_id: String,
        receipt_hash_uri: String,
        flip_latency_ns: u64,
    },
    RollbackOk {
        request_id: u64,
        restored_epoch_id: u64,
        active_craft_count: u32,
    },
    ClusterSyncOk {
        request_id: u64,
        local_node: ClusterNode,
        peer_node: ClusterNode,
        outbound_x9ms_frame: Option<Vec<u8>>,
        ingested_hash_uri: Option<String>,
        peer_epoch_id: Option<u64>,
    },
    EngramInsertOk {
        request_id: u64,
        block_idx: u8,
        engram_count: u32,
    },
    EngramQueryOk {
        request_id: u64,
        best_candidate: Option<String>,
        score_q16: i32,
    },
    CraftComposeOk {
        request_id: u64,
        homeostasis_action: u8,
        output_q16: [i32; SKILL_M],
        skill_count: u32,
        cms_step: u64,
    },
    JepaDispatchOk {
        request_id: u64,
        outcome_tag: u8,
        domain: u16,
        route_port: u8,
        verifier_flags: u16,
        fault_bits: u8,
        priority: u8,
        homeostasis_action: u8,
        policy_epoch: u64,
    },
    Error {
        request_id: u64,
        op: Sxp9Op,
        code: Sxp9ErrorCode,
        message: String,
    },
}

impl Sxp9Response {
    pub const fn request_id(&self) -> u64 {
        match self {
            Self::InferOk { request_id, .. }
            | Self::EpochStatusOk { request_id, .. }
            | Self::StageCraftOk { request_id, .. }
            | Self::VerifyAndFlipOk { request_id, .. }
            | Self::RollbackOk { request_id, .. }
            | Self::ClusterSyncOk { request_id, .. }
            | Self::EngramInsertOk { request_id, .. }
            | Self::EngramQueryOk { request_id, .. }
            | Self::CraftComposeOk { request_id, .. }
            | Self::JepaDispatchOk { request_id, .. }
            | Self::Error { request_id, .. } => *request_id,
        }
    }

    pub const fn op(&self) -> Sxp9Op {
        match self {
            Self::InferOk { .. } => Sxp9Op::Infer,
            Self::EpochStatusOk { .. } => Sxp9Op::EpochStatus,
            Self::StageCraftOk { .. } => Sxp9Op::StageCraft,
            Self::VerifyAndFlipOk { .. } => Sxp9Op::VerifyAndFlip,
            Self::RollbackOk { .. } => Sxp9Op::Rollback,
            Self::ClusterSyncOk { .. } => Sxp9Op::ClusterSync,
            Self::EngramInsertOk { .. } => Sxp9Op::EngramInsert,
            Self::EngramQueryOk { .. } => Sxp9Op::EngramQuery,
            Self::CraftComposeOk { .. } => Sxp9Op::CraftCompose,
            Self::JepaDispatchOk { .. } => Sxp9Op::JepaDispatch,
            Self::Error { op, .. } => *op,
        }
    }

    /// Encodes the response into a raw `SXP9` v1 binary IPC frame.
    pub fn encode_frame(&self) -> Vec<u8> {
        let mut payload = Vec::new();
        let mut flags = 0u8;
        match self {
            Self::InferOk {
                epoch_id,
                executed_on,
                zero_copy_gpu,
                active_craft_ids,
                output,
                latency_us,
                ..
            } => {
                payload.extend_from_slice(&epoch_id.to_le_bytes());
                payload.push(*executed_on as u8);
                payload.push(u8::from(*zero_copy_gpu));
                payload.extend_from_slice(&(active_craft_ids.len() as u16).to_le_bytes());
                for id in active_craft_ids {
                    push_str_u16(&mut payload, id);
                }
                push_str_u32(&mut payload, output);
                payload.extend_from_slice(&latency_us.to_le_bytes());
            }
            Self::EpochStatusOk {
                epoch_id,
                generation,
                base_model_id,
                base_hash_uri,
                base_pku_key,
                active_crafts,
                staged_count,
                total_cpu_gpu_copies,
                nightly_running,
                ..
            } => {
                payload.extend_from_slice(&epoch_id.to_le_bytes());
                payload.extend_from_slice(&generation.to_le_bytes());
                push_str_u16(&mut payload, base_model_id);
                push_str_u16(&mut payload, base_hash_uri);
                payload.push(*base_pku_key);
                payload.extend_from_slice(&(active_crafts.len() as u16).to_le_bytes());
                for (cid, ver, huri) in active_crafts {
                    push_str_u16(&mut payload, cid);
                    push_str_u16(&mut payload, ver);
                    push_str_u16(&mut payload, huri);
                }
                payload.extend_from_slice(&staged_count.to_le_bytes());
                payload.extend_from_slice(&total_cpu_gpu_copies.to_le_bytes());
                payload.push(u8::from(*nightly_running));
            }
            Self::StageCraftOk {
                craft_id,
                hash_uri,
                staging_pku_key,
                isolated_caps_mask,
                ..
            } => {
                push_str_u16(&mut payload, craft_id);
                push_str_u16(&mut payload, hash_uri);
                payload.push(*staging_pku_key);
                payload.extend_from_slice(&isolated_caps_mask.to_le_bytes());
            }
            Self::VerifyAndFlipOk {
                new_epoch_id,
                craft_id,
                receipt_hash_uri,
                flip_latency_ns,
                ..
            } => {
                payload.extend_from_slice(&new_epoch_id.to_le_bytes());
                push_str_u16(&mut payload, craft_id);
                push_str_u16(&mut payload, receipt_hash_uri);
                payload.extend_from_slice(&flip_latency_ns.to_le_bytes());
            }
            Self::RollbackOk {
                restored_epoch_id,
                active_craft_count,
                ..
            } => {
                payload.extend_from_slice(&restored_epoch_id.to_le_bytes());
                payload.extend_from_slice(&active_craft_count.to_le_bytes());
            }
            Self::ClusterSyncOk {
                local_node,
                peer_node,
                outbound_x9ms_frame,
                ingested_hash_uri,
                peer_epoch_id,
                ..
            } => {
                payload.push(*local_node as u8);
                payload.push(*peer_node as u8);
                match outbound_x9ms_frame {
                    Some(pkt) => {
                        payload.push(1);
                        payload.extend_from_slice(&(pkt.len() as u32).to_le_bytes());
                        payload.extend_from_slice(pkt);
                    }
                    None => payload.push(0),
                }
                push_opt_str_u16(&mut payload, ingested_hash_uri.as_deref());
                match peer_epoch_id {
                    Some(eid) => {
                        payload.push(1);
                        payload.extend_from_slice(&eid.to_le_bytes());
                    }
                    None => payload.push(0),
                }
            }
            Self::EngramInsertOk {
                block_idx,
                engram_count,
                ..
            } => {
                payload.push(*block_idx);
                payload.extend_from_slice(&engram_count.to_le_bytes());
            }
            Self::EngramQueryOk {
                best_candidate,
                score_q16,
                ..
            } => {
                push_opt_str_u16(&mut payload, best_candidate.as_deref());
                payload.extend_from_slice(&score_q16.to_le_bytes());
            }
            Self::CraftComposeOk {
                homeostasis_action,
                output_q16,
                skill_count,
                cms_step,
                ..
            } => {
                payload.push(*homeostasis_action);
                for v in output_q16 {
                    payload.extend_from_slice(&v.to_le_bytes());
                }
                payload.extend_from_slice(&skill_count.to_le_bytes());
                payload.extend_from_slice(&cms_step.to_le_bytes());
            }
            Self::JepaDispatchOk {
                outcome_tag,
                domain,
                route_port,
                verifier_flags,
                fault_bits,
                priority,
                homeostasis_action,
                policy_epoch,
                ..
            } => {
                payload.push(*outcome_tag);
                payload.extend_from_slice(&domain.to_le_bytes());
                payload.push(*route_port);
                payload.extend_from_slice(&verifier_flags.to_le_bytes());
                payload.push(*fault_bits);
                payload.push(*priority);
                payload.push(*homeostasis_action);
                payload.extend_from_slice(&policy_epoch.to_le_bytes());
            }
            Self::Error { code, message, .. } => {
                flags |= SXP9_FLAG_ERROR;
                payload.push(*code as u8);
                push_str_u32(&mut payload, message);
            }
        }
        wrap_frame(self.op(), flags, self.request_id(), &payload)
    }

    /// Decodes a raw `SXP9` v1 IPC response frame.
    pub fn decode_frame(frame: &[u8]) -> Result<Self, SomaDaemonError> {
        let (op, flags, request_id, payload) = unwrap_frame(frame)?;
        let mut c = Cursor::new(payload);
        if (flags & SXP9_FLAG_ERROR) != 0 {
            let code_raw = c.take_u8()?;
            let code = Sxp9ErrorCode::from_u8(code_raw).ok_or_else(|| {
                SomaDaemonError::Sxp9ProtocolError(format!("unknown Sxp9ErrorCode {code_raw}"))
            })?;
            let message = c.take_str_u32()?;
            return Ok(Self::Error {
                request_id,
                op,
                code,
                message,
            });
        }
        let resp = match op {
            Sxp9Op::Infer => {
                let epoch_id = c.take_u64()?;
                let executed_on = ClusterNode::from_u8(c.take_u8()?).ok_or_else(|| {
                    SomaDaemonError::Sxp9ProtocolError(String::from("invalid ClusterNode"))
                })?;
                let zero_copy_gpu = c.take_u8()? != 0;
                let count = c.take_u16()? as usize;
                let mut active_craft_ids = Vec::with_capacity(count.min(64));
                for _ in 0..count {
                    active_craft_ids.push(c.take_str_u16()?);
                }
                let output = c.take_str_u32()?;
                let latency_us = c.take_u32()?;
                Self::InferOk {
                    request_id,
                    epoch_id,
                    executed_on,
                    zero_copy_gpu,
                    active_craft_ids,
                    output,
                    latency_us,
                }
            }
            Sxp9Op::EpochStatus => {
                let epoch_id = c.take_u64()?;
                let generation = c.take_u64()?;
                let base_model_id = c.take_str_u16()?;
                let base_hash_uri = c.take_str_u16()?;
                let base_pku_key = c.take_u8()?;
                let count = c.take_u16()? as usize;
                let mut active_crafts = Vec::with_capacity(count.min(64));
                for _ in 0..count {
                    active_crafts.push((
                        c.take_str_u16()?,
                        c.take_str_u16()?,
                        c.take_str_u16()?,
                    ));
                }
                let staged_count = c.take_u32()?;
                let total_cpu_gpu_copies = c.take_u64()?;
                let nightly_running = c.take_u8()? != 0;
                Self::EpochStatusOk {
                    request_id,
                    epoch_id,
                    generation,
                    base_model_id,
                    base_hash_uri,
                    base_pku_key,
                    active_crafts,
                    staged_count,
                    total_cpu_gpu_copies,
                    nightly_running,
                }
            }
            Sxp9Op::StageCraft => {
                let craft_id = c.take_str_u16()?;
                let hash_uri = c.take_str_u16()?;
                let staging_pku_key = c.take_u8()?;
                let isolated_caps_mask = c.take_u32()?;
                Self::StageCraftOk {
                    request_id,
                    craft_id,
                    hash_uri,
                    staging_pku_key,
                    isolated_caps_mask,
                }
            }
            Sxp9Op::VerifyAndFlip => {
                let new_epoch_id = c.take_u64()?;
                let craft_id = c.take_str_u16()?;
                let receipt_hash_uri = c.take_str_u16()?;
                let flip_latency_ns = c.take_u64()?;
                Self::VerifyAndFlipOk {
                    request_id,
                    new_epoch_id,
                    craft_id,
                    receipt_hash_uri,
                    flip_latency_ns,
                }
            }
            Sxp9Op::Rollback => {
                let restored_epoch_id = c.take_u64()?;
                let active_craft_count = c.take_u32()?;
                Self::RollbackOk {
                    request_id,
                    restored_epoch_id,
                    active_craft_count,
                }
            }
            Sxp9Op::ClusterSync => {
                let local_node = ClusterNode::from_u8(c.take_u8()?).ok_or_else(|| {
                    SomaDaemonError::Sxp9ProtocolError(String::from("invalid local_node"))
                })?;
                let peer_node = ClusterNode::from_u8(c.take_u8()?).ok_or_else(|| {
                    SomaDaemonError::Sxp9ProtocolError(String::from("invalid peer_node"))
                })?;
                let outbound_x9ms_frame = match c.take_u8()? {
                    0 => None,
                    1 => {
                        let len = c.take_u32()? as usize;
                        Some(c.take_bytes(len)?.to_vec())
                    }
                    _ => {
                        return Err(SomaDaemonError::Sxp9ProtocolError(String::from(
                            "invalid outbound_x9ms_frame tag",
                        )))
                    }
                };
                let ingested_hash_uri = c.take_opt_str_u16()?;
                let peer_epoch_id = match c.take_u8()? {
                    0 => None,
                    1 => Some(c.take_u64()?),
                    _ => {
                        return Err(SomaDaemonError::Sxp9ProtocolError(String::from(
                            "invalid peer_epoch_id tag",
                        )))
                    }
                };
                Self::ClusterSyncOk {
                    request_id,
                    local_node,
                    peer_node,
                    outbound_x9ms_frame,
                    ingested_hash_uri,
                    peer_epoch_id,
                }
            }
            Sxp9Op::EngramInsert => Self::EngramInsertOk {
                request_id,
                block_idx: c.take_u8()?,
                engram_count: c.take_u32()?,
            },
            Sxp9Op::EngramQuery => Self::EngramQueryOk {
                request_id,
                best_candidate: c.take_opt_str_u16()?,
                score_q16: c.take_u32()? as i32,
            },
            Sxp9Op::CraftCompose => {
                let homeostasis_action = c.take_u8()?;
                let mut output_q16 = [0i32; SKILL_M];
                for slot in &mut output_q16 {
                    *slot = c.take_u32()? as i32;
                }
                let skill_count = c.take_u32()?;
                let cms_step = c.take_u64()?;
                Self::CraftComposeOk {
                    request_id,
                    homeostasis_action,
                    output_q16,
                    skill_count,
                    cms_step,
                }
            }
            Sxp9Op::JepaDispatch => Self::JepaDispatchOk {
                request_id,
                outcome_tag: c.take_u8()?,
                domain: c.take_u16()?,
                route_port: c.take_u8()?,
                verifier_flags: c.take_u16()?,
                fault_bits: c.take_u8()?,
                priority: c.take_u8()?,
                homeostasis_action: c.take_u8()?,
                policy_epoch: c.take_u64()?,
            },
        };
        Ok(resp)
    }
}

fn wrap_frame(op: Sxp9Op, flags: u8, request_id: u64, payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(SXP9_HEADER_LEN + payload.len());
    out.extend_from_slice(&SXP9_MAGIC);
    out.extend_from_slice(&SXP9_VERSION.to_le_bytes());
    out.push(op as u8);
    out.push(flags);
    out.extend_from_slice(&request_id.to_le_bytes());
    out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    out.extend_from_slice(payload);
    out
}

fn unwrap_frame(frame: &[u8]) -> Result<(Sxp9Op, u8, u64, &[u8]), SomaDaemonError> {
    if frame.len() < SXP9_HEADER_LEN {
        return Err(SomaDaemonError::Sxp9ProtocolError(String::from(
            "SXP9 frame shorter than 20-byte header",
        )));
    }
    if frame[0..4] != SXP9_MAGIC {
        return Err(SomaDaemonError::Sxp9ProtocolError(String::from(
            "invalid SXP9 magic",
        )));
    }
    let version = u16::from_le_bytes([frame[4], frame[5]]);
    if version != SXP9_VERSION {
        return Err(SomaDaemonError::Sxp9ProtocolError(format!(
            "unsupported SXP9 version {version}"
        )));
    }
    let op = Sxp9Op::from_u8(frame[6]).ok_or_else(|| {
        SomaDaemonError::Sxp9ProtocolError(format!("unknown SXP9 op {}", frame[6]))
    })?;
    let flags = frame[7];
    let request_id = u64::from_le_bytes([
        frame[8], frame[9], frame[10], frame[11], frame[12], frame[13], frame[14], frame[15],
    ]);
    let payload_len = u32::from_le_bytes([frame[16], frame[17], frame[18], frame[19]]) as usize;
    if payload_len > SXP9_MAX_PAYLOAD {
        return Err(SomaDaemonError::Sxp9ProtocolError(format!(
            "SXP9 payload_len {payload_len} exceeds max {SXP9_MAX_PAYLOAD}"
        )));
    }
    if frame.len() != SXP9_HEADER_LEN + payload_len {
        return Err(SomaDaemonError::Sxp9ProtocolError(format!(
            "SXP9 frame length mismatch: got {}, expected {}",
            frame.len(),
            SXP9_HEADER_LEN + payload_len
        )));
    }
    Ok((op, flags, request_id, &frame[SXP9_HEADER_LEN..]))
}

fn push_str_u16(out: &mut Vec<u8>, s: &str) {
    let b = s.as_bytes();
    let len = b.len().min(u16::MAX as usize) as u16;
    out.extend_from_slice(&len.to_le_bytes());
    out.extend_from_slice(&b[..len as usize]);
}

fn push_str_u32(out: &mut Vec<u8>, s: &str) {
    let b = s.as_bytes();
    out.extend_from_slice(&(b.len() as u32).to_le_bytes());
    out.extend_from_slice(b);
}

fn push_opt_str_u16(out: &mut Vec<u8>, s: Option<&str>) {
    match s {
        Some(v) => {
            out.push(1);
            push_str_u16(out, v);
        }
        None => out.push(0),
    }
}

fn push_opt_str_u32(out: &mut Vec<u8>, s: Option<&str>) {
    match s {
        Some(v) => {
            out.push(1);
            push_str_u32(out, v);
        }
        None => out.push(0),
    }
}

struct Cursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn is_exhausted(&self) -> bool {
        self.pos == self.buf.len()
    }

    fn take_bytes(&mut self, n: usize) -> Result<&'a [u8], SomaDaemonError> {
        let end = self.pos.checked_add(n).ok_or_else(|| {
            SomaDaemonError::Sxp9ProtocolError(String::from("SXP9 cursor overflow"))
        })?;
        if end > self.buf.len() {
            return Err(SomaDaemonError::Sxp9ProtocolError(String::from(
                "truncated SXP9 payload",
            )));
        }
        let s = &self.buf[self.pos..end];
        self.pos = end;
        Ok(s)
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
            SomaDaemonError::Sxp9ProtocolError(String::from("non-utf8 string in SXP9 frame"))
        })?;
        Ok(String::from(s))
    }

    fn take_str_u32(&mut self) -> Result<String, SomaDaemonError> {
        let len = self.take_u32()? as usize;
        let b = self.take_bytes(len)?;
        let s = core::str::from_utf8(b).map_err(|_| {
            SomaDaemonError::Sxp9ProtocolError(String::from("non-utf8 string in SXP9 frame"))
        })?;
        Ok(String::from(s))
    }

    fn take_opt_str_u16(&mut self) -> Result<Option<String>, SomaDaemonError> {
        match self.take_u8()? {
            0 => Ok(None),
            1 => Ok(Some(self.take_str_u16()?)),
            _ => Err(SomaDaemonError::Sxp9ProtocolError(String::from(
                "invalid opt_str_u16 tag",
            ))),
        }
    }

    fn take_opt_str_u32(&mut self) -> Result<Option<String>, SomaDaemonError> {
        match self.take_u8()? {
            0 => Ok(None),
            1 => Ok(Some(self.take_str_u32()?)),
            _ => Err(SomaDaemonError::Sxp9ProtocolError(String::from(
                "invalid opt_str_u32 tag",
            ))),
        }
    }
}
