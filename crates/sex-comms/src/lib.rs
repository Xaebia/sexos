// SPDX-License-Identifier: GPL-3.0-only
//! `sex-comms` — SexOS Server Edition Engine 7.
//!
//! Native Rust Matrix Client-Server v1.11 + Federation Homeserver and
//! Multipass-authenticated E2EE WebRTC Video/Voice Room SFU (`#![no_std]` + `alloc`,
//! `#![forbid(unsafe_code)]`).

#![no_std]
#![forbid(unsafe_code)]

extern crate alloc;
#[cfg(test)]
extern crate std;

pub mod matrix;
pub mod rtc_sfu;
pub mod storage;
pub mod webui;

use alloc::collections::BTreeMap;
use alloc::string::{String, ToString};
use alloc::vec::Vec;
use serde_json::{json, Value};

use crate::matrix::{
    AuthSession, CreateRoomRequest, FederationTransaction, KeysClaimRequest, KeysQueryRequest,
    KeysUploadRequest, LoginRequest, MatrixConfig, MatrixCore, MatrixError,
};
use crate::rtc_sfu::{
    IceCandidateMsg, ParticipantRole, RtcError, RtcSfu, SfuConfig, SimulcastLayer, TrackKind,
};
use crate::storage::{CommsStorage, MemoryCommsStorage, PusherRecord};

/// Transport-agnostic HTTP request handled by [`CommsEngine::handle_http`].
#[derive(Debug, Clone)]
pub struct HttpRequest {
    pub method: String,
    pub path: String,
    pub query: BTreeMap<String, String>,
    pub headers: BTreeMap<String, String>,
    pub body: Vec<u8>,
}

impl HttpRequest {
    pub fn new(method: &str, path: &str) -> Self {
        Self {
            method: method.to_ascii_uppercase(),
            path: path.to_string(),
            query: BTreeMap::new(),
            headers: BTreeMap::new(),
            body: Vec::new(),
        }
    }

    pub fn with_bearer(mut self, token: &str) -> Self {
        self.headers
            .insert("authorization".to_string(), alloc::format!("Bearer {token}"));
        self
    }

    pub fn with_json(mut self, value: &Value) -> Self {
        self.body = serde_json::to_vec(value).unwrap_or_default();
        self.headers
            .insert("content-type".to_string(), "application/json".to_string());
        self
    }

    pub fn with_query(mut self, key: &str, val: &str) -> Self {
        self.query.insert(key.to_string(), val.to_string());
        self
    }

    pub fn bearer_token(&self) -> Option<&str> {
        for (k, v) in &self.headers {
            if k.eq_ignore_ascii_case("authorization") {
                if let Some(tok) = v.strip_prefix("Bearer ").or_else(|| v.strip_prefix("bearer ")) {
                    return Some(tok.trim());
                }
            }
        }
        self.query.get("access_token").map(|s| s.as_str())
    }
}

/// Transport-agnostic HTTP response produced by [`CommsEngine::handle_http`].
#[derive(Debug, Clone)]
pub struct HttpResponse {
    pub status: u16,
    pub content_type: &'static str,
    pub body: Vec<u8>,
}

impl HttpResponse {
    pub fn json(status: u16, value: &Value) -> Self {
        Self {
            status,
            content_type: "application/json; charset=utf-8",
            body: serde_json::to_vec(value).unwrap_or_else(|_| b"{}".to_vec()),
        }
    }

    pub fn html(status: u16, html: String) -> Self {
        Self {
            status,
            content_type: "text/html; charset=utf-8",
            body: html.into_bytes(),
        }
    }

    pub fn json_body(&self) -> Option<Value> {
        serde_json::from_slice(&self.body).ok()
    }

    pub fn text_body(&self) -> &str {
        core::str::from_utf8(&self.body).unwrap_or("")
    }
}

/// Unified Engine 7 (`sex-comms`) combining Matrix v1.11 + Federation + E2EE WebRTC SFU + WebUI.
pub struct CommsEngine<S: CommsStorage = MemoryCommsStorage> {
    pub matrix: MatrixCore<S>,
    pub rtc: RtcSfu,
}

impl CommsEngine<MemoryCommsStorage> {
    pub fn new_in_memory(server_name: &str, public_base_url: &str) -> Self {
        let matrix_cfg = MatrixConfig {
            server_name: server_name.to_string(),
            public_base_url: public_base_url.to_string(),
            ..MatrixConfig::default()
        };
        let sfu_cfg = SfuConfig {
            public_base_url: public_base_url.to_string(),
            ..SfuConfig::default()
        };
        Self {
            matrix: MatrixCore::new(matrix_cfg, MemoryCommsStorage::new()),
            rtc: RtcSfu::new(sfu_cfg),
        }
    }
}

impl<S: CommsStorage> CommsEngine<S> {
    pub fn with_storage(matrix_cfg: MatrixConfig, sfu_cfg: SfuConfig, storage: S) -> Self {
        Self {
            matrix: MatrixCore::new(matrix_cfg, storage),
            rtc: RtcSfu::new(sfu_cfg),
        }
    }

    /// Route an HTTP request across WebUI, Matrix Client-Server v1.11, Federation, and RTC SFU.
    pub fn handle_http(&mut self, req: &HttpRequest, now_ms: u64) -> HttpResponse {
        let method = req.method.as_str();
        let path = req.path.as_str();

        // Health & WebUI routes
        if method == "GET" && (path == "/" || path == "/index.html") {
            return HttpResponse::html(200, webui::render_comms_webui(&self.matrix.config.server_name));
        }
        if method == "GET" && path == "/healthz" {
            return HttpResponse::json(
                200,
                &json!({
                    "status": "ok",
                    "engine": "sex-comms",
                    "server_name": self.matrix.config.server_name,
                    "rtc_rooms": self.rtc.list_rooms().len()
                }),
            );
        }
        if method == "GET" {
            if let Some(token) = path.strip_prefix("/join/") {
                let decoded = percent_decode(token);
                let title = self
                    .rtc
                    .lookup_guest_pass(&decoded)
                    .and_then(|p| self.rtc.get_room(&p.room_id))
                    .map(|r| r.title.clone());
                return HttpResponse::html(
                    200,
                    webui::render_guest_join_page(
                        &self.matrix.config.server_name,
                        &decoded,
                        title.as_deref(),
                    ),
                );
            }
        }

        // Well-known & discovery
        if method == "GET" && path == "/.well-known/matrix/client" {
            return HttpResponse::json(200, &self.matrix.well_known_client());
        }
        if method == "GET" && path == "/.well-known/matrix/server" {
            return HttpResponse::json(200, &self.matrix.well_known_server());
        }
        if method == "GET" && path == "/_matrix/client/versions" {
            return HttpResponse::json(200, &self.matrix.client_versions());
        }
        if method == "GET" && path == "/_matrix/federation/v1/version" {
            return HttpResponse::json(200, &self.matrix.federation_version());
        }

        // Multipass Shibari SSO ticket minting
        if method == "POST" && path == "/_sex/multipass/v1/sso-token" {
            let body: Value = match serde_json::from_slice(&req.body) {
                Ok(v) => v,
                Err(_) => return matrix_err(MatrixError::bad_json("invalid JSON")),
            };
            let localpart = body
                .get("localpart")
                .and_then(|v| v.as_str())
                .unwrap_or("");
            let handle = body
                .get("multipass_handle")
                .and_then(|v| v.as_str())
                .unwrap_or(localpart);
            let display_name = body.get("display_name").and_then(|v| v.as_str());
            let ttl_ms = body.get("ttl_ms").and_then(|v| v.as_u64()).unwrap_or(300_000);
            return match self.matrix.create_multipass_sso_token(
                localpart,
                handle,
                display_name,
                ttl_ms,
                now_ms,
            ) {
                Ok(ticket) => HttpResponse::json(200, &serde_json::to_value(ticket).unwrap_or(json!({}))),
                Err(e) => matrix_err(e),
            };
        }

        // Matrix Auth endpoints
        if method == "GET" && path == "/_matrix/client/v3/login" {
            return HttpResponse::json(200, &self.matrix.login_flows());
        }
        if method == "POST" && path == "/_matrix/client/v3/login" {
            let login_req: LoginRequest = match serde_json::from_slice(&req.body) {
                Ok(v) => v,
                Err(_) => return matrix_err(MatrixError::bad_json("invalid login JSON")),
            };
            return match self.matrix.login(&login_req, now_ms) {
                Ok(res) => HttpResponse::json(200, &serde_json::to_value(res).unwrap_or(json!({}))),
                Err(e) => matrix_err(e),
            };
        }
        if method == "POST" && path == "/_matrix/client/v3/register" {
            let body: Value = match serde_json::from_slice(&req.body) {
                Ok(v) => v,
                Err(_) => return matrix_err(MatrixError::bad_json("invalid register JSON")),
            };
            let username = body.get("username").and_then(|v| v.as_str()).unwrap_or("");
            let password = body.get("password").and_then(|v| v.as_str());
            let display_name = body.get("display_name").and_then(|v| v.as_str());
            let multipass = body.get("multipass_handle").and_then(|v| v.as_str());
            return match self
                .matrix
                .register_user(username, password, display_name, multipass, now_ms)
            {
                Ok(res) => HttpResponse::json(200, &serde_json::to_value(res).unwrap_or(json!({}))),
                Err(e) => matrix_err(e),
            };
        }

        // Federation send
        if method == "PUT" {
            if let Some(txn_id) = path.strip_prefix("/_matrix/federation/v1/send/") {
                let txn: FederationTransaction = match serde_json::from_slice(&req.body) {
                    Ok(v) => v,
                    Err(_) => return matrix_err(MatrixError::bad_json("invalid federation txn")),
                };
                return match self
                    .matrix
                    .receive_federation_transaction(&percent_decode(txn_id), &txn)
                {
                    Ok(res) => HttpResponse::json(200, &res),
                    Err(e) => matrix_err(e),
                };
            }
        }

        // Guest pass redemption (no auth required)
        if method == "POST" && path == "/_sex/rtc/v1/guest/redeem" {
            let body: Value = match serde_json::from_slice(&req.body) {
                Ok(v) => v,
                Err(_) => return rtc_err(RtcError::bad_request("invalid JSON")),
            };
            let token = body.get("token").and_then(|v| v.as_str()).unwrap_or("");
            let display_name = body
                .get("display_name")
                .and_then(|v| v.as_str())
                .unwrap_or("Guest");
            return match self.rtc.redeem_guest_pass(token, display_name, now_ms) {
                Ok(gs) => HttpResponse::json(200, &serde_json::to_value(gs).unwrap_or(json!({}))),
                Err(e) => rtc_err(e),
            };
        }

        // Authenticated Matrix & RTC endpoints
        if path.starts_with("/_matrix/client/v3/") {
            let session = match self.require_auth(req) {
                Ok(s) => s,
                Err(resp) => return resp,
            };
            return self.route_matrix_authed(&session, req, now_ms);
        }

        if path.starts_with("/_sex/rtc/v1/") {
            return self.route_rtc(req, now_ms);
        }

        HttpResponse::json(
            404,
            &json!({ "errcode": "M_UNRECOGNIZED", "error": "Unrecognized request" }),
        )
    }

    fn require_auth(&self, req: &HttpRequest) -> Result<AuthSession, HttpResponse> {
        let token = req
            .bearer_token()
            .ok_or_else(|| matrix_err(MatrixError::unknown_token("Missing access token")))?;
        self.matrix.authenticate(token).map_err(matrix_err)
    }

    fn route_matrix_authed(
        &mut self,
        session: &AuthSession,
        req: &HttpRequest,
        now_ms: u64,
    ) -> HttpResponse {
        let method = req.method.as_str();
        let path = req.path.as_str();

        if method == "GET" && path == "/_matrix/client/v3/account/whoami" {
            return HttpResponse::json(
                200,
                &json!({
                    "user_id": session.user_id,
                    "device_id": session.device_id,
                    "is_guest": false
                }),
            );
        }
        if method == "POST" && path == "/_matrix/client/v3/logout" {
            return match self.matrix.logout(session) {
                Ok(()) => HttpResponse::json(200, &json!({})),
                Err(e) => matrix_err(e),
            };
        }
        if method == "POST" && path == "/_matrix/client/v3/createRoom" {
            let cr: CreateRoomRequest = serde_json::from_slice(&req.body).unwrap_or_default();
            return match self.matrix.create_room(session, &cr, now_ms) {
                Ok(room_id) => HttpResponse::json(200, &json!({ "room_id": room_id })),
                Err(e) => matrix_err(e),
            };
        }
        if method == "GET" && path == "/_matrix/client/v3/sync" {
            let since = req.query.get("since").map(|s| s.as_str());
            return match self.matrix.sync(session, since, now_ms) {
                Ok(val) => HttpResponse::json(200, &val),
                Err(e) => matrix_err(e),
            };
        }
        if method == "POST" && path == "/_matrix/client/v3/keys/upload" {
            let up: KeysUploadRequest = match serde_json::from_slice(&req.body) {
                Ok(v) => v,
                Err(_) => return matrix_err(MatrixError::bad_json("invalid keys/upload JSON")),
            };
            return match self.matrix.keys_upload(session, &up) {
                Ok(val) => HttpResponse::json(200, &val),
                Err(e) => matrix_err(e),
            };
        }
        if method == "POST" && path == "/_matrix/client/v3/keys/query" {
            let q: KeysQueryRequest = match serde_json::from_slice(&req.body) {
                Ok(v) => v,
                Err(_) => return matrix_err(MatrixError::bad_json("invalid keys/query JSON")),
            };
            return match self.matrix.keys_query(&q) {
                Ok(val) => HttpResponse::json(200, &val),
                Err(e) => matrix_err(e),
            };
        }
        if method == "POST" && path == "/_matrix/client/v3/keys/claim" {
            let c: KeysClaimRequest = match serde_json::from_slice(&req.body) {
                Ok(v) => v,
                Err(_) => return matrix_err(MatrixError::bad_json("invalid keys/claim JSON")),
            };
            return match self.matrix.keys_claim(&c) {
                Ok(val) => HttpResponse::json(200, &val),
                Err(e) => matrix_err(e),
            };
        }
        if method == "GET" && path == "/_matrix/client/v3/pushers" {
            return HttpResponse::json(200, &self.matrix.list_pushers(session));
        }
        if method == "POST" && path == "/_matrix/client/v3/pushers/set" {
            let body: Value = match serde_json::from_slice(&req.body) {
                Ok(v) => v,
                Err(_) => return matrix_err(MatrixError::bad_json("invalid pusher JSON")),
            };
            let pusher = PusherRecord {
                user_id: session.user_id.clone(),
                pushkey: body.get("pushkey").and_then(|v| v.as_str()).unwrap_or("").to_string(),
                kind: body.get("kind").and_then(|v| v.as_str()).unwrap_or("").to_string(),
                app_id: body.get("app_id").and_then(|v| v.as_str()).unwrap_or("").to_string(),
                app_display_name: body.get("app_display_name").and_then(|v| v.as_str()).unwrap_or("").to_string(),
                device_display_name: body.get("device_display_name").and_then(|v| v.as_str()).unwrap_or("").to_string(),
                lang: body.get("lang").and_then(|v| v.as_str()).unwrap_or("en").to_string(),
                data: body.get("data").cloned().unwrap_or(json!({})),
            };
            return match self.matrix.set_pusher(session, pusher) {
                Ok(()) => HttpResponse::json(200, &json!({})),
                Err(e) => matrix_err(e),
            };
        }

        // Room-scoped endpoints: /_matrix/client/v3/rooms/{roomId}/...
        if let Some(rest) = path.strip_prefix("/_matrix/client/v3/rooms/") {
            let segs: Vec<String> = rest.split('/').map(percent_decode).collect();
            if segs.len() >= 2 {
                let room_id = &segs[0];
                let action = segs[1].as_str();
                match (method, action, segs.len()) {
                    ("POST", "join", 2) => {
                        return match self.matrix.join_room(session, room_id, now_ms) {
                            Ok(rid) => HttpResponse::json(200, &json!({ "room_id": rid })),
                            Err(e) => matrix_err(e),
                        };
                    }
                    ("POST", "leave", 2) => {
                        return match self.matrix.leave_room(session, room_id, now_ms) {
                            Ok(()) => HttpResponse::json(200, &json!({})),
                            Err(e) => matrix_err(e),
                        };
                    }
                    ("POST", "invite", 2) => {
                        let body: Value = serde_json::from_slice(&req.body).unwrap_or(json!({}));
                        let user_id = body.get("user_id").and_then(|v| v.as_str()).unwrap_or("");
                        return match self.matrix.invite_user(session, room_id, user_id, now_ms) {
                            Ok(_) => HttpResponse::json(200, &json!({})),
                            Err(e) => matrix_err(e),
                        };
                    }
                    ("PUT", "send", 4) => {
                        let event_type = &segs[2];
                        let txn_id = &segs[3];
                        let content: Value = match serde_json::from_slice(&req.body) {
                            Ok(v) => v,
                            Err(_) => return matrix_err(MatrixError::bad_json("invalid event JSON")),
                        };
                        return match self
                            .matrix
                            .send_event(session, room_id, event_type, txn_id, content, now_ms)
                        {
                            Ok(ev) => HttpResponse::json(200, &json!({ "event_id": ev.event_id })),
                            Err(e) => matrix_err(e),
                        };
                    }
                    ("GET", "messages", 2) => {
                        let limit = req
                            .query
                            .get("limit")
                            .and_then(|l| l.parse::<usize>().ok())
                            .unwrap_or(50);
                        return match self.matrix.get_messages(session, room_id, limit) {
                            Ok(val) => HttpResponse::json(200, &val),
                            Err(e) => matrix_err(e),
                        };
                    }
                    ("PUT", "typing", 3) => {
                        let body: Value = serde_json::from_slice(&req.body).unwrap_or(json!({}));
                        let typing = body.get("typing").and_then(|v| v.as_bool()).unwrap_or(false);
                        let timeout = body.get("timeout").and_then(|v| v.as_u64()).unwrap_or(30_000);
                        return match self
                            .matrix
                            .set_typing(session, room_id, typing, timeout, now_ms)
                        {
                            Ok(()) => HttpResponse::json(200, &json!({})),
                            Err(e) => matrix_err(e),
                        };
                    }
                    ("POST", "receipt", 4) => {
                        let receipt_type = &segs[2];
                        let event_id = &segs[3];
                        return match self.matrix.send_receipt(
                            session,
                            room_id,
                            receipt_type,
                            event_id,
                            now_ms,
                        ) {
                            Ok(()) => HttpResponse::json(200, &json!({})),
                            Err(e) => matrix_err(e),
                        };
                    }
                    _ => {}
                }
            }
        }

        HttpResponse::json(
            404,
            &json!({ "errcode": "M_UNRECOGNIZED", "error": "Unrecognized Matrix endpoint" }),
        )
    }

    fn route_rtc(&mut self, req: &HttpRequest, now_ms: u64) -> HttpResponse {
        let method = req.method.as_str();
        let path = req.path.as_str();

        // Allow either Matrix Bearer token or Guest Pass access token.
        let token = match req.bearer_token() {
            Some(t) => t,
            None => return rtc_err(RtcError::forbidden("Missing Bearer token")),
        };
        let authed_matrix = self.matrix.authenticate(token).ok();
        let authed_guest = self
            .rtc
            .resolve_guest_token(token)
            .map(|(r, p)| (r.to_string(), p.to_string()));
        if authed_matrix.is_none() && authed_guest.is_none() {
            return rtc_err(RtcError::forbidden("Invalid Bearer token"));
        }

        if method == "GET" && path == "/_sex/rtc/v1/ice-credentials" {
            let uid = authed_matrix
                .as_ref()
                .map(|s| s.user_id.as_str())
                .unwrap_or("guest");
            let ice = self.rtc.mint_ice_credentials(uid, 3600, now_ms / 1000);
            return HttpResponse::json(200, &serde_json::to_value(ice).unwrap_or(json!({})));
        }

        if method == "GET" && path == "/_sex/rtc/v1/rooms" {
            let rooms: Vec<Value> = self
                .rtc
                .list_rooms()
                .into_iter()
                .map(|r| {
                    json!({
                        "room_id": r.room_id,
                        "call_id": r.call_id,
                        "title": r.title,
                        "e2ee_enabled": r.e2ee_enabled,
                        "e2ee_key_epoch": r.e2ee_key_epoch,
                        "participant_count": r.participants.len()
                    })
                })
                .collect();
            return HttpResponse::json(200, &json!({ "rooms": rooms }));
        }

        if method == "POST" && path == "/_sex/rtc/v1/rooms" {
            let session = match authed_matrix {
                Some(s) => s,
                None => return rtc_err(RtcError::forbidden("Guests cannot create rooms")),
            };
            let body: Value = serde_json::from_slice(&req.body).unwrap_or(json!({}));
            let room_id = body.get("room_id").and_then(|v| v.as_str()).unwrap_or("");
            let title = body.get("title").and_then(|v| v.as_str()).unwrap_or("Video Call");
            let e2ee = body.get("e2ee_enabled").and_then(|v| v.as_bool()).unwrap_or(true);
            let stage = body.get("stage_mode").and_then(|v| v.as_bool()).unwrap_or(false);
            return match self
                .rtc
                .create_room(room_id, title, &session.user_id, e2ee, stage, now_ms)
            {
                Ok(room) => HttpResponse::json(200, &serde_json::to_value(room).unwrap_or(json!({}))),
                Err(e) => rtc_err(e),
            };
        }

        if let Some(rest) = path.strip_prefix("/_sex/rtc/v1/rooms/") {
            let segs: Vec<String> = rest.split('/').map(percent_decode).collect();
            if segs.len() == 2 {
                let room_id = &segs[0];
                let action = segs[1].as_str();
                let body: Value = serde_json::from_slice(&req.body).unwrap_or(json!({}));
                match (method, action) {
                    ("POST", "join") => {
                        let session = match authed_matrix {
                            Some(s) => s,
                            None => return rtc_err(RtcError::forbidden("Use /guest/redeem for guests")),
                        };
                        let name = body
                            .get("display_name")
                            .and_then(|v| v.as_str())
                            .unwrap_or(&session.user_id);
                        return match self.rtc.join_room(
                            room_id,
                            &session.user_id,
                            &session.device_id,
                            name,
                            now_ms,
                        ) {
                            Ok((participant, ice_servers)) => HttpResponse::json(
                                200,
                                &json!({
                                    "participant": participant,
                                    "ice_servers": ice_servers
                                }),
                            ),
                            Err(e) => rtc_err(e),
                        };
                    }
                    ("POST", "offer") => {
                        let pid = body.get("participant_id").and_then(|v| v.as_str()).unwrap_or("");
                        let sdp = body.get("sdp").and_then(|v| v.as_str()).unwrap_or("");
                        return match self.rtc.handle_sdp_offer(room_id, pid, sdp) {
                            Ok(ans) => HttpResponse::json(200, &serde_json::to_value(ans).unwrap_or(json!({}))),
                            Err(e) => rtc_err(e),
                        };
                    }
                    ("POST", "candidate") => {
                        let pid = body.get("participant_id").and_then(|v| v.as_str()).unwrap_or("");
                        let cand = IceCandidateMsg {
                            candidate: body.get("candidate").and_then(|v| v.as_str()).unwrap_or("").to_string(),
                            sdp_mid: body.get("sdp_mid").and_then(|v| v.as_str()).map(ToString::to_string),
                            sdp_mline_index: body.get("sdp_mline_index").and_then(|v| v.as_u64()).map(|n| n as u16),
                        };
                        return match self.rtc.add_ice_candidate(room_id, pid, cand) {
                            Ok(count) => HttpResponse::json(200, &json!({ "candidates": count })),
                            Err(e) => rtc_err(e),
                        };
                    }
                    ("POST", "tracks") => {
                        let pid = body.get("participant_id").and_then(|v| v.as_str()).unwrap_or("");
                        let kind: TrackKind = match body.get("kind").and_then(|v| v.as_str()) {
                            Some("screen_share_4k60") => TrackKind::ScreenShare4K60,
                            Some("microphone_opus") => TrackKind::MicrophoneOpus,
                            _ => TrackKind::Camera,
                        };
                        let ssrc = body.get("ssrc").and_then(|v| v.as_u64()).unwrap_or(1001) as u32;
                        return match self.rtc.publish_track(room_id, pid, kind, ssrc) {
                            Ok(track) => HttpResponse::json(200, &serde_json::to_value(track).unwrap_or(json!({}))),
                            Err(e) => rtc_err(e),
                        };
                    }
                    ("POST", "layer") => {
                        let sub = body.get("subscriber_id").and_then(|v| v.as_str()).unwrap_or("");
                        let tid = body.get("track_id").and_then(|v| v.as_str()).unwrap_or("");
                        let layer = match body.get("layer").and_then(|v| v.as_str()) {
                            Some("low") => SimulcastLayer::Low,
                            Some("medium") => SimulcastLayer::Medium,
                            Some("ultra_4k60") => SimulcastLayer::Ultra4K60,
                            _ => SimulcastLayer::High,
                        };
                        return match self.rtc.select_simulcast_layer(room_id, sub, tid, layer) {
                            Ok(()) => HttpResponse::json(200, &json!({ "ok": true })),
                            Err(e) => rtc_err(e),
                        };
                    }
                    ("POST", "mute") => {
                        let actor = body.get("actor_id").and_then(|v| v.as_str()).unwrap_or("");
                        let target = body.get("target_id").and_then(|v| v.as_str()).unwrap_or(actor);
                        let audio = body.get("audio_muted").and_then(|v| v.as_bool());
                        let video = body.get("video_muted").and_then(|v| v.as_bool());
                        return match self.rtc.set_muted(room_id, actor, target, audio, video) {
                            Ok(p) => HttpResponse::json(200, &serde_json::to_value(p).unwrap_or(json!({}))),
                            Err(e) => rtc_err(e),
                        };
                    }
                    ("POST", "kick") => {
                        let actor = body.get("actor_id").and_then(|v| v.as_str()).unwrap_or("");
                        let target = body.get("target_id").and_then(|v| v.as_str()).unwrap_or("");
                        return match self.rtc.kick_participant(room_id, actor, target) {
                            Ok(epoch) => HttpResponse::json(200, &json!({ "e2ee_key_epoch": epoch })),
                            Err(e) => rtc_err(e),
                        };
                    }
                    ("POST", "stage") => {
                        let actor = body.get("actor_id").and_then(|v| v.as_str()).unwrap_or("");
                        let target = body.get("target_id").and_then(|v| v.as_str()).unwrap_or("");
                        let role = match body.get("role").and_then(|v| v.as_str()) {
                            Some("moderator") => ParticipantRole::Moderator,
                            Some("listener") => ParticipantRole::Listener,
                            _ => ParticipantRole::Speaker,
                        };
                        return match self.rtc.set_stage_role(room_id, actor, target, role) {
                            Ok(p) => HttpResponse::json(200, &serde_json::to_value(p).unwrap_or(json!({}))),
                            Err(e) => rtc_err(e),
                        };
                    }
                    ("POST", "guest-pass") => {
                        let session = match authed_matrix {
                            Some(s) => s,
                            None => return rtc_err(RtcError::forbidden("Guests cannot mint guest passes")),
                        };
                        let label = body.get("label").and_then(|v| v.as_str()).unwrap_or("Guest Pass");
                        let ttl = body.get("ttl_secs").and_then(|v| v.as_u64()).unwrap_or(3600);
                        let max_uses = body.get("max_uses").and_then(|v| v.as_u64()).unwrap_or(10) as u32;
                        return match self.rtc.create_guest_pass(
                            room_id,
                            &session.user_id,
                            label,
                            ttl,
                            max_uses,
                            now_ms,
                        ) {
                            Ok(gp) => HttpResponse::json(200, &serde_json::to_value(gp).unwrap_or(json!({}))),
                            Err(e) => rtc_err(e),
                        };
                    }
                    _ => {}
                }
            }
        }

        rtc_err(RtcError::not_found("Unrecognized RTC SFU endpoint"))
    }
}

fn matrix_err(e: MatrixError) -> HttpResponse {
    HttpResponse::json(e.status, &e.to_json())
}

fn rtc_err(e: RtcError) -> HttpResponse {
    HttpResponse::json(
        e.status,
        &json!({ "code": e.code, "message": e.message }),
    )
}

fn percent_decode(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            if let (Some(hi), Some(lo)) = (hex_nibble(bytes[i + 1]), hex_nibble(bytes[i + 2])) {
                out.push((hi << 4) | lo);
                i += 3;
                continue;
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8(out).unwrap_or_else(|_| input.to_string())
}

fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}
