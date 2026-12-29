// SPDX-License-Identifier: GPL-3.0-only
//! Tracearr Stream Analytics & Watch Telemetry (`analytics`).
//!
//! Native `#![no_std]` + `alloc` replacement for Tracearr / Tautulli:
//! - Live active stream session tracking (user, device, item, Direct-Play vs Remux vs
//!   HW Transcode QSV/VAAPI/NVENC, bitrate, bandwidth, progress)
//! - Watch history archive & per-user watch-time leaderboards
//! - `/api/v1/analytics/sessions` and `/api/v1/analytics/history` JSON endpoints.

use crate::catalog::{Catalog, ItemId, UserId};
use crate::http::{HttpRequest, HttpResponse, HwAccelBackend, Method};
use crate::json::{self, JsonBuf};
use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

/// How a media stream is being delivered to the client.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StreamMethod {
    DirectPlay,
    Remux,
    Transcode(HwAccelBackend),
}

impl StreamMethod {
    pub fn as_str(self) -> &'static str {
        match self {
            StreamMethod::DirectPlay => "direct_play",
            StreamMethod::Remux => "remux",
            StreamMethod::Transcode(HwAccelBackend::IntelQuickSyncVaapi) => "transcode_qsv_vaapi",
            StreamMethod::Transcode(HwAccelBackend::NvidiaNvdecNvenc) => "transcode_nvenc",
            StreamMethod::Transcode(HwAccelBackend::Software) => "transcode_software",
        }
    }

    pub fn from_str(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "direct_play" | "directplay" | "direct" => StreamMethod::DirectPlay,
            "remux" | "direct_stream" => StreamMethod::Remux,
            "transcode_qsv" | "transcode_qsv_vaapi" | "qsv" | "vaapi" => {
                StreamMethod::Transcode(HwAccelBackend::IntelQuickSyncVaapi)
            }
            "transcode_nvenc" | "nvenc" | "nvdec" => {
                StreamMethod::Transcode(HwAccelBackend::NvidiaNvdecNvenc)
            }
            _ => StreamMethod::Transcode(HwAccelBackend::Software),
        }
    }

    pub fn is_transcode(self) -> bool {
        matches!(self, StreamMethod::Transcode(_))
    }

    pub fn hw_accel_label(self) -> &'static str {
        match self {
            StreamMethod::DirectPlay => "none",
            StreamMethod::Remux => "copy",
            StreamMethod::Transcode(hw) => hw.as_str(),
        }
    }
}

/// Live active stream session.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ActiveStreamSession {
    pub session_id: String,
    pub user_id: UserId,
    pub username: String,
    pub device_name: String,
    pub client_app: String,
    pub ip_addr: String,
    pub item_id: ItemId,
    pub item_title: String,
    pub item_kind: &'static str,
    pub method: StreamMethod,
    pub video_codec: String,
    pub audio_codec: String,
    pub resolution: String,
    pub bitrate_kbps: u32,
    pub bandwidth_kbps: u32,
    pub position_ms: u64,
    pub duration_ms: u64,
    pub paused: bool,
    pub started_epoch: u64,
    pub last_heartbeat_epoch: u64,
}

/// Completed stream session archived into watch history.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WatchHistoryEntry {
    pub history_id: u64,
    pub user_id: UserId,
    pub username: String,
    pub item_id: ItemId,
    pub item_title: String,
    pub item_kind: &'static str,
    pub device_name: String,
    pub method: StreamMethod,
    pub bitrate_kbps: u32,
    pub watched_secs: u64,
    pub started_epoch: u64,
    pub stopped_epoch: u64,
    pub completed: bool,
}

/// Per-user aggregated watch-time leaderboard row.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LeaderboardEntry {
    pub user_id: UserId,
    pub username: String,
    pub total_watch_secs: u64,
    pub sessions_count: u64,
    pub direct_play_count: u64,
    pub remux_count: u64,
    pub transcode_count: u64,
}

/// Maximum concurrent active stream sessions tracked in [`StreamAnalytics`].
pub const MAX_ACTIVE_SESSIONS: usize = 512;

/// Maximum archived watch history entries retained in [`StreamAnalytics`].
pub const MAX_WATCH_HISTORY: usize = 4096;

/// Tracearr-compatible Stream Analytics & Telemetry engine.
#[derive(Clone, Debug, Default)]
pub struct StreamAnalytics {
    next_history_id: u64,
    next_session_seq: u64,
    active: Vec<ActiveStreamSession>,
    history: Vec<WatchHistoryEntry>,
}

impl StreamAnalytics {
    pub fn new() -> Self {
        Self {
            next_history_id: 1,
            next_session_seq: 1,
            active: Vec::new(),
            history: Vec::new(),
        }
    }

    pub fn active_sessions(&self) -> &[ActiveStreamSession] {
        &self.active
    }

    pub fn history(&self) -> &[WatchHistoryEntry] {
        &self.history
    }

    pub fn total_bandwidth_kbps(&self) -> u64 {
        self.active
            .iter()
            .filter(|s| !s.paused)
            .map(|s| s.bandwidth_kbps as u64)
            .sum()
    }

    pub fn direct_play_count(&self) -> usize {
        self.active
            .iter()
            .filter(|s| s.method == StreamMethod::DirectPlay)
            .count()
    }

    pub fn remux_count(&self) -> usize {
        self.active
            .iter()
            .filter(|s| s.method == StreamMethod::Remux)
            .count()
    }

    pub fn transcode_count(&self) -> usize {
        self.active.iter().filter(|s| s.method.is_transcode()).count()
    }

    pub fn upsert_session(&mut self, mut session: ActiveStreamSession) -> String {
        if session.session_id.is_empty() {
            session.session_id = format!("sess-{}", self.next_session_seq);
            self.next_session_seq += 1;
        }
        let sid = session.session_id.clone();
        if let Some(existing) = self.active.iter_mut().find(|s| s.session_id == sid) {
            existing.position_ms = session.position_ms;
            if session.duration_ms > 0 {
                existing.duration_ms = session.duration_ms;
            }
            existing.bitrate_kbps = session.bitrate_kbps;
            existing.bandwidth_kbps = session.bandwidth_kbps;
            existing.method = session.method;
            existing.paused = session.paused;
            existing.last_heartbeat_epoch = session.last_heartbeat_epoch;
        } else {
            if self.active.len() >= MAX_ACTIVE_SESSIONS {
                if let Some((idx, _)) = self
                    .active
                    .iter()
                    .enumerate()
                    .min_by_key(|(_, s)| s.last_heartbeat_epoch)
                {
                    self.active.remove(idx);
                }
            }
            self.active.push(session);
        }
        sid
    }

    pub fn heartbeat(
        &mut self,
        session_id: &str,
        position_ms: u64,
        bandwidth_kbps: Option<u32>,
        paused: bool,
        now_epoch: u64,
    ) -> bool {
        let Some(s) = self.active.iter_mut().find(|s| s.session_id == session_id) else {
            return false;
        };
        s.position_ms = position_ms;
        if let Some(bw) = bandwidth_kbps {
            s.bandwidth_kbps = bw;
        }
        s.paused = paused;
        s.last_heartbeat_epoch = now_epoch;
        true
    }

    pub fn stop_session(&mut self, session_id: &str, now_epoch: u64) -> Option<WatchHistoryEntry> {
        let pos = self.active.iter().position(|s| s.session_id == session_id)?;
        let s = self.active.remove(pos);
        let watched_secs = now_epoch
            .saturating_sub(s.started_epoch)
            .max(s.position_ms / 1000);
        let completed = s.duration_ms > 0
            && (s.position_ms as u128) * 100 >= (s.duration_ms as u128) * 90;
        let entry = WatchHistoryEntry {
            history_id: self.next_history_id,
            user_id: s.user_id,
            username: s.username,
            item_id: s.item_id,
            item_title: s.item_title,
            item_kind: s.item_kind,
            device_name: s.device_name,
            method: s.method,
            bitrate_kbps: s.bitrate_kbps,
            watched_secs,
            started_epoch: s.started_epoch,
            stopped_epoch: now_epoch,
            completed,
        };
        self.next_history_id += 1;
        if self.history.len() >= MAX_WATCH_HISTORY {
            let excess = self.history.len() + 1 - MAX_WATCH_HISTORY;
            self.history.drain(0..excess);
        }
        self.history.push(entry.clone());
        Some(entry)
    }

    pub fn reap_stale_sessions(&mut self, now_epoch: u64, ttl_secs: u64) -> usize {
        let stale_ids: Vec<String> = self
            .active
            .iter()
            .filter(|s| s.last_heartbeat_epoch.saturating_add(ttl_secs) <= now_epoch)
            .map(|s| s.session_id.clone())
            .collect();
        let count = stale_ids.len();
        for sid in stale_ids {
            let _ = self.stop_session(&sid, now_epoch);
        }
        count
    }

    pub fn watch_time_leaderboard(&self, now_epoch: u64) -> Vec<LeaderboardEntry> {
        let mut by_user: BTreeMap<UserId, LeaderboardEntry> = BTreeMap::new();

        for h in &self.history {
            let e = by_user.entry(h.user_id).or_insert_with(|| LeaderboardEntry {
                user_id: h.user_id,
                username: h.username.clone(),
                total_watch_secs: 0,
                sessions_count: 0,
                direct_play_count: 0,
                remux_count: 0,
                transcode_count: 0,
            });
            e.total_watch_secs = e.total_watch_secs.saturating_add(h.watched_secs);
            e.sessions_count += 1;
            match h.method {
                StreamMethod::DirectPlay => e.direct_play_count += 1,
                StreamMethod::Remux => e.remux_count += 1,
                StreamMethod::Transcode(_) => e.transcode_count += 1,
            }
        }

        for s in &self.active {
            let e = by_user.entry(s.user_id).or_insert_with(|| LeaderboardEntry {
                user_id: s.user_id,
                username: s.username.clone(),
                total_watch_secs: 0,
                sessions_count: 0,
                direct_play_count: 0,
                remux_count: 0,
                transcode_count: 0,
            });
            let live_secs = now_epoch
                .saturating_sub(s.started_epoch)
                .max(s.position_ms / 1000);
            e.total_watch_secs = e.total_watch_secs.saturating_add(live_secs);
            e.sessions_count += 1;
            match s.method {
                StreamMethod::DirectPlay => e.direct_play_count += 1,
                StreamMethod::Remux => e.remux_count += 1,
                StreamMethod::Transcode(_) => e.transcode_count += 1,
            }
        }

        let mut rows: Vec<LeaderboardEntry> = by_user.into_values().collect();
        rows.sort_by(|a, b| {
            b.total_watch_secs
                .cmp(&a.total_watch_secs)
                .then_with(|| a.username.cmp(&b.username))
        });
        rows
    }

    pub fn top_items(&self, limit: usize) -> Vec<(ItemId, String, u64)> {
        let mut counts: BTreeMap<ItemId, (String, u64)> = BTreeMap::new();
        for h in &self.history {
            let entry = counts
                .entry(h.item_id)
                .or_insert_with(|| (h.item_title.clone(), 0));
            entry.1 += 1;
        }
        let mut out: Vec<(ItemId, String, u64)> = counts
            .into_iter()
            .map(|(id, (title, c))| (id, title, c))
            .collect();
        out.sort_by(|a, b| b.2.cmp(&a.2).then_with(|| a.1.cmp(&b.1)));
        out.truncate(limit);
        out
    }
}

fn forbidden(msg: &str) -> HttpResponse {
    let mut j = JsonBuf::new();
    j.begin_object();
    j.field_str("error", msg);
    j.end_object();
    HttpResponse::json(403, j.into_string())
}

fn require_user(catalog: &Catalog, req: &HttpRequest) -> Result<UserId, HttpResponse> {
    req.auth_token()
        .and_then(|t| catalog.user_by_token(&t))
        .ok_or_else(|| HttpResponse::unauthorized("authentication required"))
}

fn require_admin(catalog: &Catalog, req: &HttpRequest) -> Result<UserId, HttpResponse> {
    let uid = require_user(catalog, req)?;
    if !catalog.is_admin(uid) {
        return Err(forbidden("admin privileges required"));
    }
    Ok(uid)
}

pub fn handle_request(
    analytics: &mut StreamAnalytics,
    catalog: &Catalog,
    req: &HttpRequest,
) -> Option<HttpResponse> {
    let path = req.path.trim_end_matches('/');

    if path == "/api/v1/analytics/sessions" && req.method == Method::Get {
        if let Err(resp) = require_admin(catalog, req) {
            return Some(resp);
        }
        return Some(handle_get_sessions(analytics));
    }
    if path == "/api/v1/analytics/sessions" && req.method == Method::Post {
        let caller = match require_user(catalog, req) {
            Ok(u) => u,
            Err(resp) => return Some(resp),
        };
        return Some(handle_post_session(analytics, catalog, caller, req));
    }
    if let Some(sid) = path.strip_prefix("/api/v1/analytics/sessions/") {
        if req.method == Method::Delete && !sid.is_empty() {
            let caller = match require_user(catalog, req) {
                Ok(u) => u,
                Err(resp) => return Some(resp),
            };
            let Some(existing) = analytics.active.iter().find(|s| s.session_id == sid) else {
                return Some(HttpResponse::not_found("session not found"));
            };
            if existing.user_id != caller && !catalog.is_admin(caller) {
                return Some(forbidden("cannot terminate another user's stream session"));
            }
            return Some(match analytics.stop_session(sid, req.now_epoch) {
                Some(entry) => {
                    let mut j = JsonBuf::new();
                    j.begin_object();
                    j.field_u64("history_id", entry.history_id);
                    j.field_u64("watched_secs", entry.watched_secs);
                    j.field_bool("completed", entry.completed);
                    j.end_object();
                    HttpResponse::json(200, j.into_string())
                }
                None => HttpResponse::not_found("session not found"),
            });
        }
    }
    if path == "/api/v1/analytics/history" && req.method == Method::Get {
        if let Err(resp) = require_admin(catalog, req) {
            return Some(resp);
        }
        return Some(handle_get_history(analytics, req.now_epoch));
    }

    None
}

fn handle_get_sessions(analytics: &StreamAnalytics) -> HttpResponse {
    let mut j = JsonBuf::with_capacity(1024);
    j.begin_object();
    j.field_u64("active_count", analytics.active.len() as u64);
    j.field_u64("total_bandwidth_kbps", analytics.total_bandwidth_kbps());
    j.field_u64("direct_play_count", analytics.direct_play_count() as u64);
    j.field_u64("remux_count", analytics.remux_count() as u64);
    j.field_u64("transcode_count", analytics.transcode_count() as u64);
    j.field_array("sessions", |j| {
        for s in &analytics.active {
            j.elem_object(|j| {
                j.field_str("session_id", &s.session_id);
                j.field_u64("user_id", s.user_id.0);
                j.field_str("username", &s.username);
                j.field_str("device_name", &s.device_name);
                j.field_str("client_app", &s.client_app);
                j.field_str("ip_addr", &s.ip_addr);
                j.field_u64("item_id", s.item_id.0);
                j.field_str("item_title", &s.item_title);
                j.field_str("item_kind", s.item_kind);
                j.field_str("method", s.method.as_str());
                j.field_str("hw_accel", s.method.hw_accel_label());
                j.field_str("video_codec", &s.video_codec);
                j.field_str("audio_codec", &s.audio_codec);
                j.field_str("resolution", &s.resolution);
                j.field_u64("bitrate_kbps", s.bitrate_kbps as u64);
                j.field_u64("bandwidth_kbps", s.bandwidth_kbps as u64);
                j.field_u64("position_ms", s.position_ms);
                j.field_u64("duration_ms", s.duration_ms);
                j.field_bool("paused", s.paused);
                j.field_u64("started_epoch", s.started_epoch);
                j.field_u64("last_heartbeat_epoch", s.last_heartbeat_epoch);
            });
        }
    });
    j.end_object();
    HttpResponse::json(200, j.into_string())
}

fn handle_post_session(
    analytics: &mut StreamAnalytics,
    catalog: &Catalog,
    caller_uid: UserId,
    req: &HttpRequest,
) -> HttpResponse {
    let body = req.body_str();
    let is_admin = catalog.is_admin(caller_uid);
    let session_id = json::extract_str(body, "session_id").unwrap_or_default();

    // Prevent non-admin users from hijacking another user's existing session_id
    // or exhausting global session slots.
    if !session_id.is_empty() {
        if let Some(existing) = analytics.active.iter().find(|s| s.session_id == session_id) {
            if existing.user_id != caller_uid && !is_admin {
                return forbidden("cannot modify another user's stream session");
            }
        } else if analytics.active.len() >= MAX_ACTIVE_SESSIONS {
            return HttpResponse::service_unavailable("maximum active stream sessions reached");
        }
    } else if analytics.active.len() >= MAX_ACTIVE_SESSIONS {
        return HttpResponse::service_unavailable("maximum active stream sessions reached");
    }

    let user_id = if is_admin {
        json::extract_u64(body, "user_id")
            .map(UserId)
            .filter(|uid| catalog.user(*uid).is_some())
            .unwrap_or(caller_uid)
    } else {
        caller_uid
    };
    let username = catalog
        .user(user_id)
        .map(|u| u.username.clone())
        .unwrap_or_else(|| String::from("user"));
    let item_id = ItemId(json::extract_u64(body, "item_id").unwrap_or(0));
    let (item_title, item_kind, item_dur) = catalog
        .get(item_id)
        .map(|it| (it.title.clone(), it.kind.jellyfin_type(), it.runtime_ms()))
        .unwrap_or_else(|| {
            (
                json::extract_str(body, "item_title").unwrap_or_else(|| String::from("Unknown")),
                "Video",
                0,
            )
        });
    let device_name = json::extract_str(body, "device_name").unwrap_or_else(|| String::from("Web Browser"));
    let client_app = json::extract_str(body, "client_app").unwrap_or_else(|| String::from("Brootlite Web"));
    let ip_addr = json::extract_str(body, "ip_addr").unwrap_or_else(|| String::from("127.0.0.1"));
    let method = json::extract_str(body, "method")
        .map(|m| StreamMethod::from_str(&m))
        .unwrap_or(StreamMethod::DirectPlay);
    let video_codec = json::extract_str(body, "video_codec").unwrap_or_else(|| String::from("h264"));
    let audio_codec = json::extract_str(body, "audio_codec").unwrap_or_else(|| String::from("aac"));
    let resolution = json::extract_str(body, "resolution").unwrap_or_else(|| String::from("1080p"));
    let bitrate_kbps = json::extract_u64(body, "bitrate_kbps").unwrap_or(8_000) as u32;
    let bandwidth_kbps = json::extract_u64(body, "bandwidth_kbps").unwrap_or(bitrate_kbps as u64) as u32;
    let position_ms = json::extract_u64(body, "position_ms").unwrap_or(0);
    let duration_ms = json::extract_u64(body, "duration_ms").unwrap_or(item_dur);
    let paused = json::extract_bool(body, "paused").unwrap_or(false);

    let sid = analytics.upsert_session(ActiveStreamSession {
        session_id,
        user_id,
        username,
        device_name,
        client_app,
        ip_addr,
        item_id,
        item_title,
        item_kind,
        method,
        video_codec,
        audio_codec,
        resolution,
        bitrate_kbps,
        bandwidth_kbps,
        position_ms,
        duration_ms,
        paused,
        started_epoch: req.now_epoch,
        last_heartbeat_epoch: req.now_epoch,
    });

    let mut j = JsonBuf::new();
    j.begin_object();
    j.field_str("session_id", &sid);
    j.field_str("status", "active");
    j.end_object();
    HttpResponse::json(201, j.into_string())
}

fn handle_get_history(analytics: &StreamAnalytics, now_epoch: u64) -> HttpResponse {
    let leaderboard = analytics.watch_time_leaderboard(now_epoch);
    let top = analytics.top_items(10);
    let mut j = JsonBuf::with_capacity(1024);
    j.begin_object();
    j.field_u64("total_entries", analytics.history.len() as u64);
    j.field_array("leaderboard", |j| {
        for row in &leaderboard {
            j.elem_object(|j| {
                j.field_u64("user_id", row.user_id.0);
                j.field_str("username", &row.username);
                j.field_u64("total_watch_secs", row.total_watch_secs);
                j.field_u64("sessions_count", row.sessions_count);
                j.field_u64("direct_play_count", row.direct_play_count);
                j.field_u64("remux_count", row.remux_count);
                j.field_u64("transcode_count", row.transcode_count);
            });
        }
    });
    j.field_array("top_items", |j| {
        for (id, title, plays) in &top {
            j.elem_object(|j| {
                j.field_u64("item_id", id.0);
                j.field_str("title", title);
                j.field_u64("plays", *plays);
            });
        }
    });
    j.field_array("history", |j| {
        for h in analytics.history.iter().rev().take(100) {
            j.elem_object(|j| {
                j.field_u64("history_id", h.history_id);
                j.field_u64("user_id", h.user_id.0);
                j.field_str("username", &h.username);
                j.field_u64("item_id", h.item_id.0);
                j.field_str("item_title", &h.item_title);
                j.field_str("item_kind", h.item_kind);
                j.field_str("device_name", &h.device_name);
                j.field_str("method", h.method.as_str());
                j.field_u64("bitrate_kbps", h.bitrate_kbps as u64);
                j.field_u64("watched_secs", h.watched_secs);
                j.field_u64("started_epoch", h.started_epoch);
                j.field_u64("stopped_epoch", h.stopped_epoch);
                j.field_bool("completed", h.completed);
            });
        }
    });
    j.end_object();
    HttpResponse::json(200, j.into_string())
}
