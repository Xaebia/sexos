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
use hmac::{Hmac, Mac};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sex_rtc::Codec;
use sex_sdp::Session as SdpSession;
use sha1::Sha1;
use sha2::{Digest, Sha256};

type HmacSha1 = Hmac<Sha1>;
type HmacSha256 = Hmac<Sha256>;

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
    guest_passes: BTreeMap<String, GuestPass>,
    guest_tokens: BTreeMap<String, (String, String)>, // token -> (room_id, participant_id)
    nonce: u64,
}

impl RtcSfu {
    pub fn new(config: SfuConfig) -> Self {
        Self {
            config,
            rooms: BTreeMap::new(),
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
        if room_id.is_empty() {
            return Err(RtcError::bad_request("room_id is required"));
        }
        if self.rooms.contains_key(room_id) {
            return Ok(self.rooms.get(room_id).unwrap());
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
        self.rooms.insert(room_id.to_string(), room);
        Ok(self.rooms.get(room_id).unwrap())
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

        let participant = RtcParticipant {
            participant_id: participant_id.clone(),
            user_id: user_id.to_string(),
            display_name: display_name.to_string(),
            device_id: device_id.to_string(),
            role,
            is_guest: false,
            audio_muted: matches!(role, ParticipantRole::Listener),
            video_muted: matches!(role, ParticipantRole::Listener),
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
            .insert(participant_id, participant.clone());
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
        // Parse & validate SDP using `sex-sdp`.
        let parsed = SdpSession::parse(offer_sdp)
            .map_err(|e| RtcError::bad_request(format!("Invalid SDP offer: {e}")))?;

        let mut negotiated_codecs = Vec::new();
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

        let ufrag = self.next_id("sfu").replace('_', "");
        let pwd = format!("{}{}", self.next_id("pwd"), self.next_id("key")).replace('_', "");
        let fp = self.sfu_dtls_fingerprint(room_id, participant_id);

        let room = self
            .rooms
            .get_mut(room_id)
            .ok_or_else(|| RtcError::not_found("RTC room not found"))?;
        let call_id = room.call_id.clone();
        let epoch = room.e2ee_key_epoch;

        let answer_sdp = build_sfu_sdp_answer(
            &ufrag,
            &pwd,
            &fp,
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
        let other_ids: Vec<String> = room
            .participants
            .keys()
            .filter(|pid| pid.as_str() != publisher_id)
            .cloned()
            .collect();
        for sub_id in other_ids {
            room.subscriptions.push(TrackSubscription {
                subscriber_id: sub_id,
                track_id: track_id.clone(),
                desired_layer: default_layer,
                paused: false,
            });
        }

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
            Ok(())
        } else {
            room.subscriptions.push(TrackSubscription {
                subscriber_id: subscriber_id.to_string(),
                track_id: track_id.to_string(),
                desired_layer,
                paused: false,
            });
            Ok(())
        }
    }

    /// Compute forwarding targets for an incoming RTP/SFrame media packet on a simulcast layer.
    pub fn route_media_packet(
        &self,
        room_id: &str,
        track_id: &str,
        incoming_layer: SimulcastLayer,
    ) -> Result<Vec<ForwardTarget>, RtcError> {
        let room = self
            .rooms
            .get(room_id)
            .ok_or_else(|| RtcError::not_found("RTC room not found"))?;
        let track = room
            .tracks
            .get(track_id)
            .ok_or_else(|| RtcError::not_found("Track not found"))?;
        if track.muted {
            return Ok(Vec::new());
        }
        let publisher = room.participants.get(&track.publisher_id);
        if let Some(pub_peer) = publisher {
            if track.kind == TrackKind::MicrophoneOpus && pub_peer.audio_muted {
                return Ok(Vec::new());
            }
            if track.kind == TrackKind::Camera && pub_peer.video_muted {
                return Ok(Vec::new());
            }
        }

        let mut targets = Vec::new();
        for sub in &room.subscriptions {
            if sub.paused || sub.track_id != track_id {
                continue;
            }
            if sub.desired_layer == incoming_layer
                && room.participants.contains_key(&sub.subscriber_id)
            {
                targets.push(ForwardTarget {
                    subscriber_id: sub.subscriber_id.clone(),
                    track_id: track.track_id.clone(),
                    ssrc: track.ssrc,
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
        Ok(target.clone())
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
        Ok(room.e2ee_key_epoch)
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
        if matches!(new_role, ParticipantRole::Listener) {
            target.audio_muted = true;
            target.video_muted = true;
        }
        Ok(target.clone())
    }

    /// Mint ephemeral `sex-edge` STUN/TURN credentials (RFC 5389 / coturn HMAC-SHA1 REST API).
    pub fn mint_ice_credentials(
        &self,
        user_id: &str,
        ttl_secs: u64,
        now_secs: u64,
    ) -> IceServerConfig {
        let expires = now_secs.saturating_add(ttl_secs.clamp(60, 86_400));
        let username = format!("{expires}:{user_id}");
        let mut mac = HmacSha1::new_from_slice(self.config.turn_shared_secret.as_bytes())
            .expect("HMAC-SHA1 accepts any key size");
        mac.update(username.as_bytes());
        let credential = B64_STD.encode(mac.finalize().into_bytes());

        IceServerConfig {
            urls: vec![
                format!(
                    "stun:{}:{}",
                    self.config.edge_turn_host, self.config.edge_turn_udp_port
                ),
                format!(
                    "turn:{}:{}?transport=udp",
                    self.config.edge_turn_host, self.config.edge_turn_udp_port
                ),
                format!(
                    "turns:{}:{}?transport=tcp",
                    self.config.edge_turn_host, self.config.edge_turn_tls_port
                ),
            ],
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
        let pass_id = self.next_id("gp");
        let expires_at_ms = now_ms.saturating_add(ttl_secs.clamp(60, 604_800) * 1000);
        let sig = self.sign_guest_pass(&pass_id, room_id, expires_at_ms);
        let token = format!("mp_guest_{pass_id}_{sig}");
        let join_url = format!("{}/join/{token}", self.config.public_base_url);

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

        // Verify HMAC signature
        let expected_sig = self.sign_guest_pass(&pass_id, &room_id, expires_at_ms);
        let expected_token = format!("mp_guest_{pass_id}_{expected_sig}");
        if token != expected_token {
            return Err(RtcError::forbidden("Guest pass signature mismatch"));
        }

        if let Some(pass) = self.guest_passes.get_mut(token) {
            pass.uses += 1;
        }

        let participant_id = self.next_id("guest");
        let guest_user_id = format!("@guest_{}:guest.sexos.local", &participant_id);
        let guest_access_token = format!("gt_{}", self.next_id("tok"));
        let ice_servers = self.mint_ice_credentials(&guest_user_id, 3600, now_ms / 1000);

        let room = self
            .rooms
            .get_mut(&room_id)
            .ok_or_else(|| RtcError::not_found("RTC room no longer active"))?;
        if room.participants.len() >= room.max_participants {
            return Err(RtcError::forbidden("RTC room is full"));
        }

        let clean_name = if guest_display_name.trim().is_empty() {
            "Multipass Guest".to_string()
        } else {
            guest_display_name.trim().to_string()
        };

        let participant = RtcParticipant {
            participant_id: participant_id.clone(),
            user_id: guest_user_id.clone(),
            display_name: clean_name.clone(),
            device_id: format!("WEB_{}", participant_id.to_uppercase()),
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

    fn sign_guest_pass(&self, pass_id: &str, room_id: &str, expires_at_ms: u64) -> String {
        let mut mac = HmacSha256::new_from_slice(self.config.guest_pass_secret.as_bytes())
            .expect("HMAC-SHA256 accepts any key size");
        mac.update(pass_id.as_bytes());
        mac.update(b":");
        mac.update(room_id.as_bytes());
        mac.update(b":");
        mac.update(&expires_at_ms.to_le_bytes());
        URL_SAFE_NO_PAD.encode(&mac.finalize().into_bytes()[..16])
    }

    fn sfu_dtls_fingerprint(&self, room_id: &str, participant_id: &str) -> String {
        let mut h = Sha256::new();
        h.update(self.config.sfu_id.as_bytes());
        h.update(room_id.as_bytes());
        h.update(participant_id.as_bytes());
        let bytes = h.finalize();
        let mut parts = Vec::with_capacity(32);
        for b in bytes.iter() {
            parts.push(format!("{b:02X}"));
        }
        parts.join(":")
    }

    fn next_id(&mut self, prefix: &str) -> String {
        let n = self.nonce;
        self.nonce = self.nonce.wrapping_add(1);
        let mut h = Sha256::new();
        h.update(prefix.as_bytes());
        h.update(self.config.sfu_id.as_bytes());
        h.update(n.to_le_bytes());
        format!("{}_{}", prefix, &hex::encode(&h.finalize()[..5]))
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
    let mut mids = Vec::new();
    if has_audio {
        mids.push("0");
    }
    if has_video {
        mids.push("1");
    }
    let bundle = mids.join(" ");
    let mut s = format!(
        "v=0\r\n\
         o=sex-comms-sfu 1 2 IN IP4 0.0.0.0\r\n\
         s=sex-comms-sfu\r\n\
         t=0 0\r\n\
         a=group:BUNDLE {bundle}\r\n\
         a=ice-options:trickle\r\n\
         a=msid-semantic: WMS *\r\n"
    );
    if has_audio {
        s.push_str(&format!(
            "m=audio 9 UDP/TLS/RTP/SAVPF 111\r\n\
             c=IN IP4 0.0.0.0\r\n\
             a=mid:0\r\n\
             a=sendrecv\r\n\
             a=rtcp-mux\r\n\
             a=ice-ufrag:{ufrag}\r\n\
             a=ice-pwd:{pwd}\r\n\
             a=fingerprint:sha-256 {fingerprint}\r\n\
             a=setup:active\r\n\
             a=rtpmap:111 opus/48000/2\r\n\
             a=fmtp:111 minptime=10;useinbandfec=1\r\n\
             a=candidate:1 1 UDP 2122260223 {edge_host} 3478 typ host\r\n"
        ));
    }
    if has_video {
        s.push_str(&format!(
            "m=video 9 UDP/TLS/RTP/SAVPF 96 98 100\r\n\
             c=IN IP4 0.0.0.0\r\n\
             a=mid:1\r\n\
             a=sendrecv\r\n\
             a=rtcp-mux\r\n\
             a=ice-ufrag:{ufrag}\r\n\
             a=ice-pwd:{pwd}\r\n\
             a=fingerprint:sha-256 {fingerprint}\r\n\
             a=setup:active\r\n\
             a=rtpmap:96 VP8/90000\r\n\
             a=rtpmap:98 VP9/90000\r\n\
             a=rtpmap:100 H264/90000\r\n\
             a=rid:q recv\r\n\
             a=rid:h recv\r\n\
             a=rid:f recv\r\n\
             a=rid:uhd recv\r\n\
             a=simulcast:recv q;h;f;uhd\r\n"
        ));
    }
    s
}
