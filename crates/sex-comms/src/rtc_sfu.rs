// SPDX-License-Identifier: GPL-3.0-only
//! Multipass-authenticated E2EE WebRTC Video/Voice Room SFU.
//!
//! Features:
//! - Room lifecycle & E2EE SFrame key epoch tracking
//! - SDP offer/answer negotiation (validated with `sex-sdp`) & trickle ICE candidates
//! - Matrix VoIP (`m.call.*`) and MatrixRTC (`org.matrix.msc3401.call.member`) signaling helpers
//! - Simulcast track routing: 4K60 screen-share + camera + Opus audio with adaptive layer selection
//! - Participant mute, kick, and stage controls (`Host`, `Moderator`, `Speaker`, `Listener`, `Guest`)
//! - `sex-edge` STUN/TURN ephemeral credential minting (HMAC-SHA1 TURN REST API)
//! - 1-click Multipass Guest Pass links for zero-account browser guests

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec;
use alloc::vec::Vec;
use base64::engine::general_purpose::{STANDARD as B64_STD, URL_SAFE_NO_PAD};
use base64::Engine;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sex_rtc::Codec;
use sex_sdp::Session as SdpSession;
use sha1::Sha1;
use sha2::{Digest, Sha256};

const MAX_ROOM_ID_LEN: usize = 255;
const MAX_ID_LEN: usize = 255;
const MAX_TITLE_LEN: usize = 512;
const MAX_DISPLAY_NAME_LEN: usize = 256;
const MAX_SDP_LEN: usize = 131_072;
const MAX_CANDIDATE_LEN: usize = 2_048;
const MAX_TOKEN_LEN: usize = 256;

const HEX_LOWER: &[u8; 16] = b"0123456789abcdef";
const HEX_UPPER: &[u8; 16] = b"0123456789ABCDEF";
const BIT_AUDIO_MUTED: u8 = 1 << 0;
const BIT_VIDEO_MUTED: u8 = 1 << 1;

#[inline]
fn has_ascii_control(s: &str) -> bool {
    s.bytes().any(|b| b < 0x20 || b == 0x7f)
}

#[inline]
fn layer_idx(layer: SimulcastLayer) -> usize {
    match layer {
        SimulcastLayer::Low => 0,
        SimulcastLayer::Medium => 1,
        SimulcastLayer::High => 2,
        SimulcastLayer::Ultra4K60 => 3,
    }
}

/// Zero-panic RFC 2104 HMAC-SHA1 (block size 64, digest size 20).
fn hmac_sha1_bytes(key: &[u8], msg: &[u8]) -> [u8; 20] {
    let mut k_pad = [0u8; 64];
    if key.len() > 64 {
        let mut hk = Sha1::new();
        hk.update(key);
        k_pad[..20].copy_from_slice(&hk.finalize());
    } else {
        k_pad[..key.len()].copy_from_slice(key);
    }
    let mut ipad = [0x36u8; 64];
    let mut opad = [0x5cu8; 64];
    for i in 0..64 {
        ipad[i] ^= k_pad[i];
        opad[i] ^= k_pad[i];
    }
    let mut inner = Sha1::new();
    inner.update(ipad);
    inner.update(msg);
    let inner_digest = inner.finalize();

    let mut outer = Sha1::new();
    outer.update(opad);
    outer.update(inner_digest);
    outer.finalize().into()
}

/// Zero-panic RFC 2104 HMAC-SHA256 truncated to 16 bytes for Multipass guest passes.
fn hmac_sha256_guest(key: &[u8], pass_id: &str, room_id: &str, expires_at_ms: u64) -> [u8; 16] {
    let mut k_pad = [0u8; 64];
    if key.len() > 64 {
        let mut hk = Sha256::new();
        hk.update(key);
        k_pad[..32].copy_from_slice(&hk.finalize());
    } else {
        k_pad[..key.len()].copy_from_slice(key);
    }
    let mut ipad = [0x36u8; 64];
    let mut opad = [0x5cu8; 64];
    for i in 0..64 {
        ipad[i] ^= k_pad[i];
        opad[i] ^= k_pad[i];
    }
    let mut inner = Sha256::new();
    inner.update(ipad);
    inner.update(pass_id.as_bytes());
    inner.update(b":");
    inner.update(room_id.as_bytes());
    inner.update(b":");
    inner.update(expires_at_ms.to_le_bytes());
    let inner_digest = inner.finalize();

    let mut outer = Sha256::new();
    outer.update(opad);
    outer.update(inner_digest);
    let full = outer.finalize();
    let mut out = [0u8; 16];
    out.copy_from_slice(&full[..16]);
    out
}

#[inline]
fn push_hex_lower(out: &mut String, bytes: &[u8]) {
    let mut buf = [0u8; 32];
    let n = bytes.len().min(16);
    for i in 0..n {
        let b = bytes[i];
        buf[i * 2] = HEX_LOWER[(b >> 4) as usize];
        buf[i * 2 + 1] = HEX_LOWER[(b & 0x0f) as usize];
    }
    if let Ok(s) = core::str::from_utf8(&buf[..n * 2]) {
        out.push_str(s);
    }
}

#[inline]
fn push_u64_dec(out: &mut String, mut v: u64) {
    let mut buf = [0u8; 20];
    let mut idx = buf.len();
    if v == 0 {
        out.push('0');
        return;
    }
    while v > 0 {
        idx -= 1;
        buf[idx] = b'0' + (v % 10) as u8;
        v /= 10;
    }
    if let Ok(s) = core::str::from_utf8(&buf[idx..]) {
        out.push_str(s);
    }
}

#[derive(Clone, Copy)]
struct SubRouteEntry {
    layer: u8,
    paused: bool,
    bucket_pos: usize,
}

struct TrackRoute {
    ssrc: u32,
    kind: TrackKind,
    publisher_slot: u32,
    muted: bool,
    layers: [Vec<u32>; 4],
    sub_entries: Vec<Option<SubRouteEntry>>,
}

impl TrackRoute {
    fn new(ssrc: u32, kind: TrackKind, publisher_slot: u32, muted: bool) -> Self {
        Self {
            ssrc,
            kind,
            publisher_slot,
            muted,
            layers: [Vec::new(), Vec::new(), Vec::new(), Vec::new()],
            sub_entries: Vec::new(),
        }
    }

    fn remove_from_bucket(&mut self, slot: usize) {
        let Some(entry) = self.sub_entries.get_mut(slot).and_then(Option::take) else {
            return;
        };
        if entry.paused {
            return;
        }
        let bucket = &mut self.layers[entry.layer as usize];
        let pos = entry.bucket_pos;
        if pos < bucket.len() {
            bucket.swap_remove(pos);
            if pos < bucket.len() {
                let moved_slot = bucket[pos] as usize;
                if let Some(moved) = self
                    .sub_entries
                    .get_mut(moved_slot)
                    .and_then(Option::as_mut)
                {
                    moved.bucket_pos = pos;
                }
            }
        }
    }

    fn set_sub_layer(&mut self, slot: u32, new_layer: SimulcastLayer) {
        let s = slot as usize;
        if s >= self.sub_entries.len() {
            self.sub_entries.resize(s + 1, None);
        }
        let new_l = layer_idx(new_layer) as u8;
        if let Some(existing) = self.sub_entries[s] {
            if existing.layer == new_l {
                return;
            }
            if existing.paused {
                self.sub_entries[s] = Some(SubRouteEntry {
                    layer: new_l,
                    paused: true,
                    bucket_pos: usize::MAX,
                });
                return;
            }
            self.remove_from_bucket(s);
        }
        let bucket = &mut self.layers[new_l as usize];
        let pos = bucket.len();
        bucket.push(slot);
        self.sub_entries[s] = Some(SubRouteEntry {
            layer: new_l,
            paused: false,
            bucket_pos: pos,
        });
    }
}

/// Dense O(active_targets) per-room routing table synchronized with `RtcRoom`.
#[derive(Default)]
struct RoomRouteIndex {
    slots: Vec<Option<String>>,
    participant_flags: Vec<u8>,
    free_slots: Vec<u32>,
    id_to_slot: BTreeMap<String, u32>,
    tracks: BTreeMap<String, TrackRoute>,
}

impl RoomRouteIndex {
    fn add_participant(&mut self, participant_id: &str, audio_muted: bool, video_muted: bool) -> u32 {
        let flags = (u8::from(audio_muted) * BIT_AUDIO_MUTED)
            | (u8::from(video_muted) * BIT_VIDEO_MUTED);
        let slot = if let Some(reused) = self.free_slots.pop() {
            let idx = reused as usize;
            self.slots[idx] = Some(participant_id.to_string());
            self.participant_flags[idx] = flags;
            reused
        } else {
            let next = self.slots.len() as u32;
            self.slots.push(Some(participant_id.to_string()));
            self.participant_flags.push(flags);
            next
        };
        self.id_to_slot.insert(participant_id.to_string(), slot);
        slot
    }

    fn set_participant_muted(
        &mut self,
        participant_id: &str,
        audio_muted: Option<bool>,
        video_muted: Option<bool>,
    ) {
        if let Some(&slot) = self.id_to_slot.get(participant_id) {
            if let Some(flags) = self.participant_flags.get_mut(slot as usize) {
                if let Some(a) = audio_muted {
                    if a {
                        *flags |= BIT_AUDIO_MUTED;
                    } else {
                        *flags &= !BIT_AUDIO_MUTED;
                    }
                }
                if let Some(v) = video_muted {
                    if v {
                        *flags |= BIT_VIDEO_MUTED;
                    } else {
                        *flags &= !BIT_VIDEO_MUTED;
                    }
                }
            }
        }
    }

    fn remove_participant(&mut self, participant_id: &str) {
        let Some(slot) = self.id_to_slot.remove(participant_id) else {
            return;
        };
        let s = slot as usize;
        self.tracks.retain(|_, t| t.publisher_slot != slot);
        for trk in self.tracks.values_mut() {
            trk.remove_from_bucket(s);
        }
        if s < self.slots.len() {
            self.slots[s] = None;
            self.participant_flags[s] = 0;
            self.free_slots.push(slot);
        }
    }

    fn add_track(
        &mut self,
        track_id: &str,
        publisher_id: &str,
        kind: TrackKind,
        ssrc: u32,
        muted: bool,
        default_layer: SimulcastLayer,
    ) {
        let Some(&publisher_slot) = self.id_to_slot.get(publisher_id) else {
            return;
        };
        let mut route = TrackRoute::new(ssrc, kind, publisher_slot, muted);
        let l = layer_idx(default_layer) as u8;
        route.sub_entries.resize(self.slots.len(), None);
        let bucket = &mut route.layers[l as usize];
        bucket.reserve(self.id_to_slot.len().saturating_sub(1));
        for (idx, entry) in self.slots.iter().enumerate() {
            if entry.is_some() && idx as u32 != publisher_slot {
                let pos = bucket.len();
                bucket.push(idx as u32);
                route.sub_entries[idx] = Some(SubRouteEntry {
                    layer: l,
                    paused: false,
                    bucket_pos: pos,
                });
            }
        }
        self.tracks.insert(track_id.to_string(), route);
    }

    fn set_subscription(&mut self, subscriber_id: &str, track_id: &str, desired_layer: SimulcastLayer) {
        let Some(&slot) = self.id_to_slot.get(subscriber_id) else {
            return;
        };
        if let Some(trk) = self.tracks.get_mut(track_id) {
            trk.set_sub_layer(slot, desired_layer);
        }
    }

    #[inline]
    fn active_bucket(
        &self,
        track_id: &str,
        incoming_layer: SimulcastLayer,
    ) -> Result<Option<(u32, &[u32])>, RtcError> {
        let trk = self
            .tracks
            .get(track_id)
            .ok_or_else(|| RtcError::not_found("Track not found"))?;
        if trk.muted {
            return Ok(None);
        }
        if let Some(&flags) = self.participant_flags.get(trk.publisher_slot as usize) {
            if (trk.kind == TrackKind::MicrophoneOpus && (flags & BIT_AUDIO_MUTED) != 0)
                || (trk.kind == TrackKind::Camera && (flags & BIT_VIDEO_MUTED) != 0)
            {
                return Ok(None);
            }
        }
        Ok(Some((trk.ssrc, &trk.layers[layer_idx(incoming_layer)])))
    }
}

/// Errors returned by the RTC SFU.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RtcError {
    pub status: u16,
    pub code: String,
    pub message: String,
}

impl RtcError {
    pub fn new(status: u16, code: &str, message: impl Into<String>) -> Self {
        Self {
            status,
            code: code.to_string(),
            message: message.into(),
        }
    }
    pub fn not_found(msg: impl Into<String>) -> Self {
        Self::new(404, "RTC_NOT_FOUND", msg)
    }
    pub fn forbidden(msg: impl Into<String>) -> Self {
        Self::new(403, "RTC_FORBIDDEN", msg)
    }
    pub fn bad_request(msg: impl Into<String>) -> Self {
        Self::new(400, "RTC_BAD_REQUEST", msg)
    }
}

/// Configuration for the SFU and `sex-edge` STUN/TURN credential minting.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SfuConfig {
    pub sfu_id: String,
    pub public_base_url: String,
    /// `sex-edge` STUN/TURN host (e.g., `edge.sexos.local`).
    pub edge_turn_host: String,
    pub edge_turn_udp_port: u16,
    pub edge_turn_tls_port: u16,
    /// Shared secret for RFC 5389 / coturn REST ephemeral TURN credentials.
    pub turn_shared_secret: String,
    /// HMAC secret for signing 1-click Multipass Guest Pass tokens.
    pub guest_pass_secret: String,
    pub default_max_participants: usize,
}

impl Default for SfuConfig {
    fn default() -> Self {
        Self {
            sfu_id: "sfu-sex-comms-01".to_string(),
            public_base_url: "https://comms.sexos.local".to_string(),
            edge_turn_host: "edge.sexos.local".to_string(),
            edge_turn_udp_port: 3478,
            edge_turn_tls_port: 5349,
            turn_shared_secret: "sex-edge-turn-dev-secret-rotate-me".to_string(),
            guest_pass_secret: "sex-comms-guest-pass-secret-rotate-me".to_string(),
            default_max_participants: 64,
        }
    }
}

/// Ephemeral STUN/TURN ICE server configuration minted for a peer.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct IceServerConfig {
    pub urls: Vec<String>,
    pub username: String,
    pub credential: String,
    pub expires_at_secs: u64,
}

/// Participant stage & moderation role inside an SFU room.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ParticipantRole {
    Host,
    Moderator,
    Speaker,
    Listener,
    Guest,
}

impl ParticipantRole {
    pub fn can_moderate(self) -> bool {
        matches!(self, ParticipantRole::Host | ParticipantRole::Moderator)
    }

    pub fn can_publish_media(self) -> bool {
        !matches!(self, ParticipantRole::Listener)
    }
}

/// Media track kind routed by the SFU.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum TrackKind {
    Camera,
    ScreenShare4K60,
    MicrophoneOpus,
}

/// Simulcast spatial/temporal layer.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, PartialOrd, Ord)]
#[serde(rename_all = "snake_case")]
pub enum SimulcastLayer {
    /// 360p @ 15fps (~250 kbps, rid `q`)
    Low,
    /// 720p @ 30fps (~1200 kbps, rid `h`)
    Medium,
    /// 1080p @ 60fps (~3500 kbps, rid `f`)
    High,
    /// 2160p @ 60fps (~14000 kbps, rid `uhd`) — 4K60 screen-share
    Ultra4K60,
}

impl SimulcastLayer {
    pub fn rid(self) -> &'static str {
        match self {
            SimulcastLayer::Low => "q",
            SimulcastLayer::Medium => "h",
            SimulcastLayer::High => "f",
            SimulcastLayer::Ultra4K60 => "uhd",
        }
    }

    pub fn target_bitrate_kbps(self) -> u32 {
        match self {
            SimulcastLayer::Low => 250,
            SimulcastLayer::Medium => 1_200,
            SimulcastLayer::High => 3_500,
            SimulcastLayer::Ultra4K60 => 14_000,
        }
    }

    /// Pick the highest layer that fits within an available subscriber bitrate budget.
    pub fn for_bitrate_kbps(bitrate_kbps: u32, allow_4k60: bool) -> Self {
        if allow_4k60 && bitrate_kbps >= 12_000 {
            SimulcastLayer::Ultra4K60
        } else if bitrate_kbps >= 3_000 {
            SimulcastLayer::High
        } else if bitrate_kbps >= 1_000 {
            SimulcastLayer::Medium
        } else {
            SimulcastLayer::Low
        }
    }
}

/// Published media track on the SFU.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct MediaTrack {
    pub track_id: String,
    pub publisher_id: String,
    pub kind: TrackKind,
    pub codec: String,
    pub ssrc: u32,
    pub layers: Vec<SimulcastLayer>,
    pub muted: bool,
    pub e2ee_key_epoch: u32,
}

/// Subscription preference from a receiver to a publisher's track.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct TrackSubscription {
    pub subscriber_id: String,
    pub track_id: String,
    pub desired_layer: SimulcastLayer,
    pub paused: bool,
}

/// Trickle ICE candidate exchanged over signaling.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct IceCandidateMsg {
    pub candidate: String,
    pub sdp_mid: Option<String>,
    pub sdp_mline_index: Option<u16>,
}

/// Forwarding target returned by [`RtcSfu::route_media_packet`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ForwardTarget {
    pub subscriber_id: String,
    pub track_id: String,
    pub ssrc: u32,
    pub layer: SimulcastLayer,
}

/// Connected participant in an SFU room.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct RtcParticipant {
    pub participant_id: String,
    pub user_id: String,
    pub display_name: String,
    pub device_id: String,
    pub role: ParticipantRole,
    pub is_guest: bool,
    pub audio_muted: bool,
    pub video_muted: bool,
    pub screen_sharing: bool,
    pub hand_raised: bool,
    pub joined_at_ms: u64,
    pub last_offer_sdp: Option<String>,
    pub last_answer_sdp: Option<String>,
    pub ice_candidates: Vec<IceCandidateMsg>,
    pub negotiated_codecs: Vec<String>,
}

/// 1-Click Multipass Guest Pass record.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct GuestPass {
    pub pass_id: String,
    pub token: String,
    pub join_url: String,
    pub room_id: String,
    pub created_by: String,
    pub label: String,
    pub created_at_ms: u64,
    pub expires_at_ms: u64,
    pub max_uses: u32,
    pub uses: u32,
    pub revoked: bool,
}

/// Result returned when redeeming a 1-click Multipass Guest Pass.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct GuestJoinSession {
    pub room_id: String,
    pub call_id: String,
    pub participant_id: String,
    pub guest_user_id: String,
    pub guest_access_token: String,
    pub display_name: String,
    pub e2ee_key_epoch: u32,
    pub ice_servers: IceServerConfig,
}

/// An active E2EE WebRTC Video/Voice Room managed by the SFU.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RtcRoom {
    pub room_id: String,
    pub call_id: String,
    pub title: String,
    pub host_user_id: String,
    pub e2ee_enabled: bool,
    pub e2ee_key_epoch: u32,
    pub stage_mode: bool,
    pub max_participants: usize,
    pub created_at_ms: u64,
    pub participants: BTreeMap<String, RtcParticipant>,
    pub tracks: BTreeMap<String, MediaTrack>,
    pub subscriptions: Vec<TrackSubscription>,
}

/// SDP Answer response from the SFU.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SdpAnswerResponse {
    pub room_id: String,
    pub call_id: String,
    pub participant_id: String,
    pub sdp_type: String,
    pub sdp: String,
    pub negotiated_codecs: Vec<String>,
    pub e2ee_key_epoch: u32,
}

/// Multipass-authenticated E2EE WebRTC Video/Voice Room SFU engine.
pub struct RtcSfu {
    pub config: SfuConfig,
    rooms: BTreeMap<String, RtcRoom>,
    route_index: BTreeMap<String, RoomRouteIndex>,
    guest_passes: BTreeMap<String, GuestPass>,
    guest_tokens: BTreeMap<String, (String, String)>, // token -> (room_id, participant_id)
    nonce: u64,
}

impl RtcSfu {
    pub fn new(config: SfuConfig) -> Self {
        Self {
            config,
            rooms: BTreeMap::new(),
            route_index: BTreeMap::new(),
            guest_passes: BTreeMap::new(),
            guest_tokens: BTreeMap::new(),
            nonce: 1,
        }
    }

    /// Create a new E2EE WebRTC Video/Voice room bound to a Matrix `room_id`.
    pub fn create_room(
        &mut self,
        room_id: &str,
        title: &str,
        host_user_id: &str,
        e2ee_enabled: bool,
        stage_mode: bool,
        now_ms: u64,
    ) -> Result<&RtcRoom, RtcError> {
        if room_id.is_empty() || room_id.len() > MAX_ROOM_ID_LEN || has_ascii_control(room_id) {
            return Err(RtcError::bad_request("invalid room_id"));
        }
        if title.len() > MAX_TITLE_LEN || has_ascii_control(title) {
            return Err(RtcError::bad_request("invalid title"));
        }
        if host_user_id.len() > MAX_ID_LEN || has_ascii_control(host_user_id) {
            return Err(RtcError::bad_request("invalid host_user_id"));
        }
        if self.rooms.contains_key(room_id) {
            return self
                .rooms
                .get(room_id)
                .ok_or_else(|| RtcError::not_found("RTC room not found"));
        }
        let call_id = self.next_id("call");
        let room = RtcRoom {
            room_id: room_id.to_string(),
            call_id,
            title: title.to_string(),
            host_user_id: host_user_id.to_string(),
            e2ee_enabled,
            e2ee_key_epoch: 1,
            stage_mode,
            max_participants: self.config.default_max_participants,
            created_at_ms: now_ms,
            participants: BTreeMap::new(),
            tracks: BTreeMap::new(),
            subscriptions: Vec::new(),
        };
        let key = room_id.to_string();
        self.route_index
            .insert(key.clone(), RoomRouteIndex::default());
        Ok(self.rooms.entry(key).or_insert(room))
    }

    pub fn get_room(&self, room_id: &str) -> Option<&RtcRoom> {
        self.rooms.get(room_id)
    }

    pub fn list_rooms(&self) -> Vec<&RtcRoom> {
        self.rooms.values().collect()
    }

    pub fn end_room(&mut self, room_id: &str, actor_user_id: &str) -> Result<(), RtcError> {
        let room = self
            .rooms
            .get(room_id)
            .ok_or_else(|| RtcError::not_found("RTC room not found"))?;
        if room.host_user_id != actor_user_id {
            return Err(RtcError::forbidden("Only the room host can end the call"));
        }
        self.rooms.remove(room_id);
        self.route_index.remove(room_id);
        self.guest_passes.retain(|_, p| p.room_id != room_id);
        self.guest_tokens.retain(|_, (r, _)| r != room_id);
        Ok(())
    }

    /// Join an RTC room as an authenticated Multipass/Matrix user.
    pub fn join_room(
        &mut self,
        room_id: &str,
        user_id: &str,
        device_id: &str,
        display_name: &str,
        now_ms: u64,
    ) -> Result<(RtcParticipant, IceServerConfig), RtcError> {
        if user_id.is_empty() || user_id.len() > MAX_ID_LEN || has_ascii_control(user_id) {
            return Err(RtcError::bad_request("invalid user_id"));
        }
        if device_id.len() > MAX_ID_LEN || has_ascii_control(device_id) {
            return Err(RtcError::bad_request("invalid device_id"));
        }
        if display_name.len() > MAX_DISPLAY_NAME_LEN || has_ascii_control(display_name) {
            return Err(RtcError::bad_request("invalid display_name"));
        }
        let participant_id = self.next_id("peer");
        let ice = self.mint_ice_credentials(user_id, 3600, now_ms / 1000);

        let room = self
            .rooms
            .get_mut(room_id)
            .ok_or_else(|| RtcError::not_found("RTC room not found"))?;

        if room.participants.len() >= room.max_participants {
            return Err(RtcError::forbidden("RTC room is full"));
        }

        let role = if room.host_user_id == user_id {
            ParticipantRole::Host
        } else if room.stage_mode {
            ParticipantRole::Listener
        } else {
            ParticipantRole::Speaker
        };

        let muted = matches!(role, ParticipantRole::Listener);
        let participant = RtcParticipant {
            participant_id: participant_id.clone(),
            user_id: user_id.to_string(),
            display_name: display_name.to_string(),
            device_id: device_id.to_string(),
            role,
            is_guest: false,
            audio_muted: muted,
            video_muted: muted,
            screen_sharing: false,
            hand_raised: false,
            joined_at_ms: now_ms,
            last_offer_sdp: None,
            last_answer_sdp: None,
            ice_candidates: Vec::new(),
            negotiated_codecs: Vec::new(),
        };

        // Rotate E2EE SFrame key epoch when a new participant joins.
        if room.e2ee_enabled {
            room.e2ee_key_epoch = room.e2ee_key_epoch.saturating_add(1);
        }
        room.participants
            .insert(participant_id.clone(), participant.clone());
        self.route_index
            .entry(room_id.to_string())
            .or_default()
            .add_participant(&participant_id, muted, muted);
        Ok((participant, ice))
    }

    /// Process an SDP offer from a participant, validate it via `sex-sdp`, and synthesize
    /// an SFU JSEP SDP answer supporting Opus + VP8/VP9/H264 + simulcast.
    pub fn handle_sdp_offer(
        &mut self,
        room_id: &str,
        participant_id: &str,
        offer_sdp: &str,
    ) -> Result<SdpAnswerResponse, RtcError> {
        if offer_sdp.is_empty() || offer_sdp.len() > MAX_SDP_LEN {
            return Err(RtcError::bad_request("invalid SDP offer length"));
        }
        if has_ascii_control(&self.config.edge_turn_host) {
            return Err(RtcError::bad_request("invalid edge_turn_host"));
        }
        // Parse & validate SDP using `sex-sdp`.
        let parsed = SdpSession::parse(offer_sdp)
            .map_err(|e| RtcError::bad_request(format!("Invalid SDP offer: {e}")))?;

        let mut negotiated_codecs = Vec::with_capacity(4);
        let mut has_audio = false;
        let mut has_video = false;
        for m in &parsed.media {
            if m.kind == "audio" {
                has_audio = true;
                negotiated_codecs.push(Codec::Opus.name().to_string());
            } else if m.kind == "video" {
                has_video = true;
                negotiated_codecs.push(Codec::Vp8.name().to_string());
                negotiated_codecs.push(Codec::Vp9.name().to_string());
                negotiated_codecs.push(Codec::H264.name().to_string());
            }
        }
        if !has_audio && !has_video {
            return Err(RtcError::bad_request(
                "SDP offer must contain at least one audio or video media section",
            ));
        }

        let ufrag = self.next_id_compact("sfu");
        let pwd = self.next_pwd_compact();
        let fp_bytes = self.sfu_dtls_fingerprint_bytes(room_id, participant_id);
        let fp = core::str::from_utf8(&fp_bytes).unwrap_or("");

        let room = self
            .rooms
            .get_mut(room_id)
            .ok_or_else(|| RtcError::not_found("RTC room not found"))?;
        let call_id = room.call_id.clone();
        let epoch = room.e2ee_key_epoch;

        let answer_sdp = build_sfu_sdp_answer(
            &ufrag,
            &pwd,
            fp,
            has_audio,
            has_video,
            &self.config.edge_turn_host,
        );

        let peer = room
            .participants
            .get_mut(participant_id)
            .ok_or_else(|| RtcError::not_found("Participant not found in room"))?;
        peer.last_offer_sdp = Some(offer_sdp.to_string());
        peer.last_answer_sdp = Some(answer_sdp.clone());
        peer.negotiated_codecs = negotiated_codecs.clone();

        Ok(SdpAnswerResponse {
            room_id: room_id.to_string(),
            call_id,
            participant_id: participant_id.to_string(),
            sdp_type: "answer".to_string(),
            sdp: answer_sdp,
            negotiated_codecs,
            e2ee_key_epoch: epoch,
        })
    }

    /// Record a trickle ICE candidate for a participant.
    pub fn add_ice_candidate(
        &mut self,
        room_id: &str,
        participant_id: &str,
        candidate: IceCandidateMsg,
    ) -> Result<usize, RtcError> {
        if candidate.candidate.len() > MAX_CANDIDATE_LEN || has_ascii_control(&candidate.candidate)
        {
            return Err(RtcError::bad_request("invalid ICE candidate"));
        }
        let room = self
            .rooms
            .get_mut(room_id)
            .ok_or_else(|| RtcError::not_found("RTC room not found"))?;
        let peer = room
            .participants
            .get_mut(participant_id)
            .ok_or_else(|| RtcError::not_found("Participant not found"))?;
        peer.ice_candidates.push(candidate);
        Ok(peer.ice_candidates.len())
    }

    /// Build a MatrixRTC `org.matrix.msc3401.call.member` state event payload for a participant.
    pub fn build_msc3401_call_member_event(
        &self,
        room_id: &str,
        participant_id: &str,
        expires_ts_ms: u64,
    ) -> Result<Value, RtcError> {
        let room = self
            .rooms
            .get(room_id)
            .ok_or_else(|| RtcError::not_found("RTC room not found"))?;
        let peer = room
            .participants
            .get(participant_id)
            .ok_or_else(|| RtcError::not_found("Participant not found"))?;
        Ok(json!({
            "application": "m.call",
            "call_id": room.call_id,
            "scope": "m.room",
            "device_id": peer.device_id,
            "expires_ts": expires_ts_ms,
            "focus_active": {
                "type": "sex_comms_sfu",
                "focus_selection": "oldest_membership"
            },
            "foci_preferred": [
                {
                    "type": "sex_comms_sfu",
                    "sfu_id": self.config.sfu_id,
                    "sfu_service_url": format!("{}/_sex/rtc/v1", self.config.public_base_url)
                }
            ],
            "e2ee_key_epoch": room.e2ee_key_epoch
        }))
    }

    /// Build a classic Matrix VoIP `m.call.invite` event payload.
    pub fn build_m_call_invite(&self, room_id: &str, offer_sdp: &str, lifetime_ms: u64) -> Result<Value, RtcError> {
        let room = self
            .rooms
            .get(room_id)
            .ok_or_else(|| RtcError::not_found("RTC room not found"))?;
        Ok(json!({
            "call_id": room.call_id,
            "party_id": self.config.sfu_id,
            "version": "1",
            "lifetime": lifetime_ms,
            "offer": {
                "type": "offer",
                "sdp": offer_sdp
            }
        }))
    }

    /// Publish a simulcast media track (Camera, 4K60 Screen-Share, or Opus Audio).
    pub fn publish_track(
        &mut self,
        room_id: &str,
        publisher_id: &str,
        kind: TrackKind,
        ssrc: u32,
    ) -> Result<MediaTrack, RtcError> {
        let track_id = self.next_id("trk");
        let room = self
            .rooms
            .get_mut(room_id)
            .ok_or_else(|| RtcError::not_found("RTC room not found"))?;
        let peer = room
            .participants
            .get_mut(publisher_id)
            .ok_or_else(|| RtcError::not_found("Publisher not in room"))?;
        if !peer.role.can_publish_media() {
            return Err(RtcError::forbidden(
                "Listeners cannot publish media until promoted to stage",
            ));
        }

        let (codec, layers) = match kind {
            TrackKind::MicrophoneOpus => (Codec::Opus.name().to_string(), vec![SimulcastLayer::Low]),
            TrackKind::Camera => (
                Codec::Vp9.name().to_string(),
                vec![
                    SimulcastLayer::Low,
                    SimulcastLayer::Medium,
                    SimulcastLayer::High,
                ],
            ),
            TrackKind::ScreenShare4K60 => {
                peer.screen_sharing = true;
                (
                    "AV1".to_string(),
                    vec![
                        SimulcastLayer::Medium,
                        SimulcastLayer::High,
                        SimulcastLayer::Ultra4K60,
                    ],
                )
            }
        };

        let track = MediaTrack {
            track_id: track_id.clone(),
            publisher_id: publisher_id.to_string(),
            kind,
            codec,
            ssrc,
            layers,
            muted: false,
            e2ee_key_epoch: room.e2ee_key_epoch,
        };
        room.tracks.insert(track_id.clone(), track.clone());

        // Auto-subscribe all other participants at an appropriate default simulcast layer.
        let default_layer = match kind {
            TrackKind::ScreenShare4K60 => SimulcastLayer::Ultra4K60,
            TrackKind::Camera => SimulcastLayer::High,
            TrackKind::MicrophoneOpus => SimulcastLayer::Low,
        };
        let other_count = room.participants.len().saturating_sub(1);
        room.subscriptions.reserve(other_count);
        for pid in room.participants.keys() {
            if pid.as_str() != publisher_id {
                room.subscriptions.push(TrackSubscription {
                    subscriber_id: pid.clone(),
                    track_id: track_id.clone(),
                    desired_layer: default_layer,
                    paused: false,
                });
            }
        }
        self.route_index
            .entry(room_id.to_string())
            .or_default()
            .add_track(&track_id, publisher_id, kind, ssrc, false, default_layer);

        Ok(track)
    }

    /// Update a subscriber's desired simulcast layer (e.g., bandwidth adaptation).
    pub fn select_simulcast_layer(
        &mut self,
        room_id: &str,
        subscriber_id: &str,
        track_id: &str,
        desired_layer: SimulcastLayer,
    ) -> Result<(), RtcError> {
        let room = self
            .rooms
            .get_mut(room_id)
            .ok_or_else(|| RtcError::not_found("RTC room not found"))?;
        if let Some(sub) = room
            .subscriptions
            .iter_mut()
            .find(|s| s.subscriber_id == subscriber_id && s.track_id == track_id)
        {
            sub.desired_layer = desired_layer;
        } else {
            room.subscriptions.push(TrackSubscription {
                subscriber_id: subscriber_id.to_string(),
                track_id: track_id.to_string(),
                desired_layer,
                paused: false,
            });
        }
        if let Some(ridx) = self.route_index.get_mut(room_id) {
            ridx.set_subscription(subscriber_id, track_id, desired_layer);
        }
        Ok(())
    }

    /// Zero-allocation forwarding visitor over the dense per-(track, layer) subscriber bucket.
    pub fn visit_forward_targets(
        &self,
        room_id: &str,
        track_id: &str,
        incoming_layer: SimulcastLayer,
        mut on_target: impl FnMut(&str, u32, SimulcastLayer),
    ) -> Result<usize, RtcError> {
        let ridx = self
            .route_index
            .get(room_id)
            .ok_or_else(|| RtcError::not_found("RTC room not found"))?;
        let Some((ssrc, bucket)) = ridx.active_bucket(track_id, incoming_layer)? else {
            return Ok(0);
        };
        let mut count = 0usize;
        for &slot in bucket {
            if let Some(Some(sub_id)) = ridx.slots.get(slot as usize) {
                on_target(sub_id.as_str(), ssrc, incoming_layer);
                count += 1;
            }
        }
        Ok(count)
    }

    /// Compute forwarding targets for an incoming RTP/SFrame media packet on a simulcast layer.
    pub fn route_media_packet(
        &self,
        room_id: &str,
        track_id: &str,
        incoming_layer: SimulcastLayer,
    ) -> Result<Vec<ForwardTarget>, RtcError> {
        let ridx = self
            .route_index
            .get(room_id)
            .ok_or_else(|| RtcError::not_found("RTC room not found"))?;
        let Some((ssrc, bucket)) = ridx.active_bucket(track_id, incoming_layer)? else {
            return Ok(Vec::new());
        };
        let mut targets = Vec::with_capacity(bucket.len());
        for &slot in bucket {
            if let Some(Some(sub_id)) = ridx.slots.get(slot as usize) {
                targets.push(ForwardTarget {
                    subscriber_id: sub_id.clone(),
                    track_id: track_id.to_string(),
                    ssrc,
                    layer: incoming_layer,
                });
            }
        }
        Ok(targets)
    }

    /// Mute or unmute a participant (self or Host/Moderator).
    pub fn set_muted(
        &mut self,
        room_id: &str,
        actor_participant_id: &str,
        target_participant_id: &str,
        audio_muted: Option<bool>,
        video_muted: Option<bool>,
    ) -> Result<RtcParticipant, RtcError> {
        let room = self
            .rooms
            .get_mut(room_id)
            .ok_or_else(|| RtcError::not_found("RTC room not found"))?;
        let actor_role = room
            .participants
            .get(actor_participant_id)
            .ok_or_else(|| RtcError::forbidden("Actor is not in room"))?
            .role;
        if actor_participant_id != target_participant_id && !actor_role.can_moderate() {
            return Err(RtcError::forbidden(
                "Only host or moderators can mute other participants",
            ));
        }
        let target = room
            .participants
            .get_mut(target_participant_id)
            .ok_or_else(|| RtcError::not_found("Target participant not found"))?;
        if let Some(a) = audio_muted {
            target.audio_muted = a;
        }
        if let Some(v) = video_muted {
            target.video_muted = v;
        }
        let snapshot = target.clone();
        if let Some(ridx) = self.route_index.get_mut(room_id) {
            ridx.set_participant_muted(target_participant_id, audio_muted, video_muted);
        }
        Ok(snapshot)
    }

    /// Kick a participant from the room and rotate the E2EE key epoch for forward secrecy.
    pub fn kick_participant(
        &mut self,
        room_id: &str,
        actor_participant_id: &str,
        target_participant_id: &str,
    ) -> Result<u32, RtcError> {
        let room = self
            .rooms
            .get_mut(room_id)
            .ok_or_else(|| RtcError::not_found("RTC room not found"))?;
        let actor_role = room
            .participants
            .get(actor_participant_id)
            .ok_or_else(|| RtcError::forbidden("Actor is not in room"))?
            .role;
        if !actor_role.can_moderate() {
            return Err(RtcError::forbidden("Only host or moderators can kick"));
        }
        if room.participants.remove(target_participant_id).is_none() {
            return Err(RtcError::not_found("Target participant not found"));
        }
        room.tracks
            .retain(|_, t| t.publisher_id != target_participant_id);
        room.subscriptions
            .retain(|s| s.subscriber_id != target_participant_id);
        if room.e2ee_enabled {
            room.e2ee_key_epoch = room.e2ee_key_epoch.saturating_add(1);
        }
        let epoch = room.e2ee_key_epoch;
        if let Some(ridx) = self.route_index.get_mut(room_id) {
            ridx.remove_participant(target_participant_id);
        }
        self.guest_tokens
            .retain(|_, (r, p)| !(r == room_id && p == target_participant_id));
        Ok(epoch)
    }

    /// Promote/demote a participant's stage role (`Speaker` <-> `Listener`, `Moderator`).
    pub fn set_stage_role(
        &mut self,
        room_id: &str,
        actor_participant_id: &str,
        target_participant_id: &str,
        new_role: ParticipantRole,
    ) -> Result<RtcParticipant, RtcError> {
        let room = self
            .rooms
            .get_mut(room_id)
            .ok_or_else(|| RtcError::not_found("RTC room not found"))?;
        let actor_role = room
            .participants
            .get(actor_participant_id)
            .ok_or_else(|| RtcError::forbidden("Actor is not in room"))?
            .role;
        if !actor_role.can_moderate() {
            return Err(RtcError::forbidden(
                "Only host or moderators can change stage roles",
            ));
        }
        let target = room
            .participants
            .get_mut(target_participant_id)
            .ok_or_else(|| RtcError::not_found("Target participant not found"))?;
        target.role = new_role;
        let muted_both = matches!(new_role, ParticipantRole::Listener);
        if muted_both {
            target.audio_muted = true;
            target.video_muted = true;
        }
        let snapshot = target.clone();
        if muted_both {
            if let Some(ridx) = self.route_index.get_mut(room_id) {
                ridx.set_participant_muted(target_participant_id, Some(true), Some(true));
            }
        }
        Ok(snapshot)
    }

    /// Mint ephemeral `sex-edge` STUN/TURN credentials (RFC 5389 / coturn HMAC-SHA1 REST API).
    pub fn mint_ice_credentials(
        &self,
        user_id: &str,
        ttl_secs: u64,
        now_secs: u64,
    ) -> IceServerConfig {
        let expires = now_secs.saturating_add(ttl_secs.clamp(60, 86_400));
        let mut username = String::with_capacity(21 + user_id.len());
        push_u64_dec(&mut username, expires);
        username.push(':');
        username.push_str(user_id);

        let digest = hmac_sha1_bytes(self.config.turn_shared_secret.as_bytes(), username.as_bytes());
        let credential = B64_STD.encode(digest);

        let host = &self.config.edge_turn_host;
        let mut stun = String::with_capacity(11 + host.len());
        stun.push_str("stun:");
        stun.push_str(host);
        stun.push(':');
        push_u64_dec(&mut stun, self.config.edge_turn_udp_port as u64);

        let mut turn = String::with_capacity(25 + host.len());
        turn.push_str("turn:");
        turn.push_str(host);
        turn.push(':');
        push_u64_dec(&mut turn, self.config.edge_turn_udp_port as u64);
        turn.push_str("?transport=udp");

        let mut turns = String::with_capacity(26 + host.len());
        turns.push_str("turns:");
        turns.push_str(host);
        turns.push(':');
        push_u64_dec(&mut turns, self.config.edge_turn_tls_port as u64);
        turns.push_str("?transport=tcp");

        IceServerConfig {
            urls: vec![stun, turn, turns],
            username,
            credential,
            expires_at_secs: expires,
        }
    }

    /// Create a 1-click Multipass Guest Pass link for zero-account browser guests.
    pub fn create_guest_pass(
        &mut self,
        room_id: &str,
        created_by: &str,
        label: &str,
        ttl_secs: u64,
        max_uses: u32,
        now_ms: u64,
    ) -> Result<GuestPass, RtcError> {
        if !self.rooms.contains_key(room_id) {
            return Err(RtcError::not_found("RTC room not found"));
        }
        if label.len() > MAX_TITLE_LEN || has_ascii_control(label) {
            return Err(RtcError::bad_request("invalid guest pass label"));
        }
        let pass_id = self.next_id("gp");
        let expires_at_ms = now_ms.saturating_add(ttl_secs.clamp(60, 604_800) * 1000);
        let sig_bytes = hmac_sha256_guest(
            self.config.guest_pass_secret.as_bytes(),
            &pass_id,
            room_id,
            expires_at_ms,
        );
        let mut sig_b64 = [0u8; 22];
        let sig_len = URL_SAFE_NO_PAD
            .encode_slice(sig_bytes, &mut sig_b64)
            .unwrap_or(0);
        let sig_str = core::str::from_utf8(&sig_b64[..sig_len]).unwrap_or("");

        let mut token = String::with_capacity(10 + pass_id.len() + sig_str.len());
        token.push_str("mp_guest_");
        token.push_str(&pass_id);
        token.push('_');
        token.push_str(sig_str);

        let mut join_url = String::with_capacity(self.config.public_base_url.len() + 6 + token.len());
        join_url.push_str(&self.config.public_base_url);
        join_url.push_str("/join/");
        join_url.push_str(&token);

        let pass = GuestPass {
            pass_id,
            token: token.clone(),
            join_url,
            room_id: room_id.to_string(),
            created_by: created_by.to_string(),
            label: label.to_string(),
            created_at_ms: now_ms,
            expires_at_ms,
            max_uses: max_uses.max(1),
            uses: 0,
            revoked: false,
        };
        self.guest_passes.insert(token, pass.clone());
        Ok(pass)
    }

    /// Redeem a 1-click Multipass Guest Pass token and join the room as a browser guest.
    pub fn redeem_guest_pass(
        &mut self,
        token: &str,
        guest_display_name: &str,
        now_ms: u64,
    ) -> Result<GuestJoinSession, RtcError> {
        if token.is_empty() || token.len() > MAX_TOKEN_LEN || has_ascii_control(token) {
            return Err(RtcError::forbidden("Invalid guest pass"));
        }
        if guest_display_name.len() > MAX_DISPLAY_NAME_LEN || has_ascii_control(guest_display_name)
        {
            return Err(RtcError::bad_request("invalid guest display_name"));
        }
        let (pass_id, room_id, expires_at_ms) = {
            let pass = self
                .guest_passes
                .get(token)
                .ok_or_else(|| RtcError::forbidden("Invalid guest pass"))?;
            if pass.revoked {
                return Err(RtcError::forbidden("Guest pass has been revoked"));
            }
            if now_ms > pass.expires_at_ms {
                return Err(RtcError::forbidden("Guest pass has expired"));
            }
            if pass.uses >= pass.max_uses {
                return Err(RtcError::forbidden("Guest pass usage limit reached"));
            }
            (pass.pass_id.clone(), pass.room_id.clone(), pass.expires_at_ms)
        };

        // Verify HMAC signature in constant time without allocating `expected_token`.
        let expected_sig_bytes = hmac_sha256_guest(
            self.config.guest_pass_secret.as_bytes(),
            &pass_id,
            &room_id,
            expires_at_ms,
        );
        let mut expected_sig_b64 = [0u8; 22];
        let sig_len = URL_SAFE_NO_PAD
            .encode_slice(expected_sig_bytes, &mut expected_sig_b64)
            .unwrap_or(0);
        let Some(sig_part) = token
            .strip_prefix("mp_guest_")
            .and_then(|rest| rest.strip_prefix(pass_id.as_str()))
            .and_then(|rest| rest.strip_prefix('_'))
        else {
            return Err(RtcError::forbidden("Guest pass signature mismatch"));
        };
        if sig_len != 22
            || !crate::matrix::ct_eq(sig_part.as_bytes(), &expected_sig_b64[..sig_len])
        {
            return Err(RtcError::forbidden("Guest pass signature mismatch"));
        }

        // Check room existence and capacity BEFORE consuming a guest pass use.
        {
            let room = self
                .rooms
                .get(&room_id)
                .ok_or_else(|| RtcError::not_found("RTC room no longer active"))?;
            if room.participants.len() >= room.max_participants {
                return Err(RtcError::forbidden("RTC room is full"));
            }
        }

        let participant_id = self.next_id("guest");
        let mut guest_user_id = String::with_capacity(26 + participant_id.len());
        guest_user_id.push_str("@guest_");
        guest_user_id.push_str(&participant_id);
        guest_user_id.push_str(":guest.sexos.local");
        let guest_access_token = self.next_prefixed_id("gt_", "tok");
        let ice_servers = self.mint_ice_credentials(&guest_user_id, 3600, now_ms / 1000);

        let room = self
            .rooms
            .get_mut(&room_id)
            .ok_or_else(|| RtcError::not_found("RTC room no longer active"))?;
        if room.participants.len() >= room.max_participants {
            return Err(RtcError::forbidden("RTC room is full"));
        }

        if let Some(pass) = self.guest_passes.get_mut(token) {
            pass.uses = pass.uses.saturating_add(1);
        }

        let clean_name = if guest_display_name.trim().is_empty() {
            "Multipass Guest".to_string()
        } else {
            guest_display_name.trim().to_string()
        };

        let mut device_id = String::with_capacity(4 + participant_id.len());
        device_id.push_str("WEB_");
        for b in participant_id.bytes() {
            device_id.push(b.to_ascii_uppercase() as char);
        }

        let participant = RtcParticipant {
            participant_id: participant_id.clone(),
            user_id: guest_user_id.clone(),
            display_name: clean_name.clone(),
            device_id,
            role: ParticipantRole::Guest,
            is_guest: true,
            audio_muted: false,
            video_muted: false,
            screen_sharing: false,
            hand_raised: false,
            joined_at_ms: now_ms,
            last_offer_sdp: None,
            last_answer_sdp: None,
            ice_candidates: Vec::new(),
            negotiated_codecs: Vec::new(),
        };
        if room.e2ee_enabled {
            room.e2ee_key_epoch = room.e2ee_key_epoch.saturating_add(1);
        }
        let call_id = room.call_id.clone();
        let e2ee_key_epoch = room.e2ee_key_epoch;
        room.participants.insert(participant_id.clone(), participant);
        self.route_index
            .entry(room_id.clone())
            .or_default()
            .add_participant(&participant_id, false, false);
        self.guest_tokens.insert(
            guest_access_token.clone(),
            (room_id.clone(), participant_id.clone()),
        );

        Ok(GuestJoinSession {
            room_id,
            call_id,
            participant_id,
            guest_user_id,
            guest_access_token,
            display_name: clean_name,
            e2ee_key_epoch,
            ice_servers,
        })
    }

    pub fn lookup_guest_pass(&self, token: &str) -> Option<&GuestPass> {
        self.guest_passes.get(token)
    }

    pub fn resolve_guest_token(&self, token: &str) -> Option<(&str, &str)> {
        self.guest_tokens
            .get(token)
            .map(|(r, p)| (r.as_str(), p.as_str()))
    }

    // --- Internal helpers ---

    fn sfu_dtls_fingerprint_bytes(&self, room_id: &str, participant_id: &str) -> [u8; 95] {
        let mut h = Sha256::new();
        h.update(self.config.sfu_id.as_bytes());
        h.update(room_id.as_bytes());
        h.update(participant_id.as_bytes());
        let bytes = h.finalize();
        let mut out = [b':'; 95];
        for i in 0..32 {
            let b = bytes[i];
            out[i * 3] = HEX_UPPER[(b >> 4) as usize];
            out[i * 3 + 1] = HEX_UPPER[(b & 0x0f) as usize];
        }
        out
    }

    fn next_id(&mut self, prefix: &str) -> String {
        let n = self.nonce;
        self.nonce = self.nonce.wrapping_add(1);
        let mut h = Sha256::new();
        h.update(prefix.as_bytes());
        h.update(self.config.sfu_id.as_bytes());
        h.update(n.to_le_bytes());
        let digest = h.finalize();
        let mut out = String::with_capacity(prefix.len() + 1 + 10);
        out.push_str(prefix);
        out.push('_');
        push_hex_lower(&mut out, &digest[..5]);
        out
    }

    fn next_prefixed_id(&mut self, outer: &str, prefix: &str) -> String {
        let n = self.nonce;
        self.nonce = self.nonce.wrapping_add(1);
        let mut h = Sha256::new();
        h.update(prefix.as_bytes());
        h.update(self.config.sfu_id.as_bytes());
        h.update(n.to_le_bytes());
        let digest = h.finalize();
        let mut out = String::with_capacity(outer.len() + prefix.len() + 1 + 10);
        out.push_str(outer);
        out.push_str(prefix);
        out.push('_');
        push_hex_lower(&mut out, &digest[..5]);
        out
    }

    fn next_id_compact(&mut self, prefix: &str) -> String {
        let n = self.nonce;
        self.nonce = self.nonce.wrapping_add(1);
        let mut h = Sha256::new();
        h.update(prefix.as_bytes());
        h.update(self.config.sfu_id.as_bytes());
        h.update(n.to_le_bytes());
        let digest = h.finalize();
        let mut out = String::with_capacity(prefix.len() + 10);
        out.push_str(prefix);
        push_hex_lower(&mut out, &digest[..5]);
        out
    }

    fn next_pwd_compact(&mut self) -> String {
        let mut out = String::with_capacity(26);
        for prefix in ["pwd", "key"] {
            let n = self.nonce;
            self.nonce = self.nonce.wrapping_add(1);
            let mut h = Sha256::new();
            h.update(prefix.as_bytes());
            h.update(self.config.sfu_id.as_bytes());
            h.update(n.to_le_bytes());
            let digest = h.finalize();
            out.push_str(prefix);
            push_hex_lower(&mut out, &digest[..5]);
        }
        out
    }
}

fn build_sfu_sdp_answer(
    ufrag: &str,
    pwd: &str,
    fingerprint: &str,
    has_audio: bool,
    has_video: bool,
    edge_host: &str,
) -> String {
    let bundle = match (has_audio, has_video) {
        (true, true) => "0 1",
        (true, false) => "0",
        (false, true) => "1",
        (false, false) => "",
    };
    let mut s = String::with_capacity(1024 + edge_host.len());
    s.push_str(
        "v=0\r\n\
         o=sex-comms-sfu 1 2 IN IP4 0.0.0.0\r\n\
         s=sex-comms-sfu\r\n\
         t=0 0\r\n\
         a=group:BUNDLE ",
    );
    s.push_str(bundle);
    s.push_str(
        "\r\n\
         a=ice-options:trickle\r\n\
         a=msid-semantic: WMS *\r\n",
    );
    if has_audio {
        s.push_str(
            "m=audio 9 UDP/TLS/RTP/SAVPF 111\r\n\
             c=IN IP4 0.0.0.0\r\n\
             a=mid:0\r\n\
             a=sendrecv\r\n\
             a=rtcp-mux\r\n\
             a=ice-ufrag:",
        );
        s.push_str(ufrag);
        s.push_str("\r\na=ice-pwd:");
        s.push_str(pwd);
        s.push_str("\r\na=fingerprint:sha-256 ");
        s.push_str(fingerprint);
        s.push_str(
            "\r\na=setup:active\r\n\
             a=rtpmap:111 opus/48000/2\r\n\
             a=fmtp:111 minptime=10;useinbandfec=1\r\n\
             a=candidate:1 1 UDP 2122260223 ",
        );
        s.push_str(edge_host);
        s.push_str(" 3478 typ host\r\n");
    }
    if has_video {
        s.push_str(
            "m=video 9 UDP/TLS/RTP/SAVPF 96 98 100\r\n\
             c=IN IP4 0.0.0.0\r\n\
             a=mid:1\r\n\
             a=sendrecv\r\n\
             a=rtcp-mux\r\n\
             a=ice-ufrag:",
        );
        s.push_str(ufrag);
        s.push_str("\r\na=ice-pwd:");
        s.push_str(pwd);
        s.push_str("\r\na=fingerprint:sha-256 ");
        s.push_str(fingerprint);
        s.push_str(
            "\r\na=setup:active\r\n\
             a=rtpmap:96 VP8/90000\r\n\
             a=rtpmap:98 VP9/90000\r\n\
             a=rtpmap:100 H264/90000\r\n\
             a=rid:q recv\r\n\
             a=rid:h recv\r\n\
             a=rid:f recv\r\n\
             a=rid:uhd recv\r\n\
             a=simulcast:recv q;h;f;uhd\r\n",
        );
    }
    s
}
