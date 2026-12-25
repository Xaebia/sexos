// SPDX-License-Identifier: GPL-3.0-only
//! Jellyfin / Emby REST API + Adaptive HLS Transcode Planner (`jellyfin`).
//!
//! Handles:
//! - `GET /System/Info/Public`
//! - `POST /Users/AuthenticateByName`
//! - `GET /Users/{id}/Items`
//! - `GET /Users/{id}/Items/Resume`
//! - `GET|POST /Items/{id}/PlaybackInfo`
//! - `GET /Videos/{id}/master.m3u8`
//! - `GET /Videos/{id}/hls/variant.m3u8` (media playlist)
//! - `GET /Videos/{id}/hls/{seg}.ts` (zero-copy segment pipeline descriptor)
//! - `POST /Sessions/Playing/Progress`
//! - `GET /MediaSegments/{id}` (`sex-episodes` skip-intro/credits segments)

use crate::catalog::{Catalog, CatalogItem, FileLendRef, ItemId, KindTag, MediaKind, UserId, VideoStreamInfo};
use crate::http::{HttpRequest, HttpResponse, HwAccelBackend, Method, ServerConfig, StreamDescriptor};
use crate::json::{self, JsonBuf};
use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

/// 1 millisecond = 10,000 Jellyfin/Emby ticks (100-nanosecond intervals).
pub const TICKS_PER_MS: u64 = 10_000;

/// Client playback capabilities parsed from query params or device profile.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ClientProfile {
    pub max_bitrate_kbps: u32,
    pub max_height: u32,
    pub containers: Vec<String>,
    pub video_codecs: Vec<String>,
    pub audio_codecs: Vec<String>,
    pub supports_hdr: bool,
}

impl Default for ClientProfile {
    fn default() -> Self {
        Self {
            max_bitrate_kbps: 20_000,
            max_height: 2160,
            containers: vec![String::from("mp4"), String::from("mkv"), String::from("webm")],
            video_codecs: vec![String::from("h264"), String::from("hevc")],
            audio_codecs: vec![String::from("aac"), String::from("opus"), String::from("mp3")],
            supports_hdr: false,
        }
    }
}

impl ClientProfile {
    /// Build a profile from query parameters (`MaxStreamingBitrate` in bps, `VideoCodec`,
    /// `AudioCodec`, `Container`, `MaxHeight`, `SupportsHdr`).
    pub fn from_request(req: &HttpRequest, cfg: &ServerConfig) -> Self {
        let mut p = Self::default();
        p.max_bitrate_kbps = cfg.max_transcode_bitrate_kbps;
        if let Some(bps) = req.query_u64("MaxStreamingBitrate") {
            let kbps = (bps / 1000).max(128) as u32;
            p.max_bitrate_kbps = kbps;
        }
        if let Some(h) = req.query_u32("MaxHeight") {
            if h >= 240 {
                p.max_height = h;
            }
        }
        if let Some(vc) = req.query_param("VideoCodec") {
            let list: Vec<String> = vc
                .split(',')
                .map(|s| s.trim().to_ascii_lowercase())
                .filter(|s| !s.is_empty())
                .collect();
            if !list.is_empty() {
                p.video_codecs = list;
            }
        }
        if let Some(ac) = req.query_param("AudioCodec") {
            let list: Vec<String> = ac
                .split(',')
                .map(|s| s.trim().to_ascii_lowercase())
                .filter(|s| !s.is_empty())
                .collect();
            if !list.is_empty() {
                p.audio_codecs = list;
            }
        }
        if let Some(ct) = req.query_param("Container") {
            let list: Vec<String> = ct
                .split(',')
                .map(|s| s.trim().to_ascii_lowercase())
                .filter(|s| !s.is_empty())
                .collect();
            if !list.is_empty() {
                p.containers = list;
            }
        }
        if let Some(hdr) = req.query_bool("SupportsHdr") {
            p.supports_hdr = hdr;
        }
        p
    }
}

/// Output of the Direct-Play vs. Remux vs. HW-Transcode decision engine.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PlayDecision {
    DirectPlay,
    Remux {
        target_container: &'static str,
        transcode_audio: bool,
        target_audio_codec: &'static str,
        reasons: Vec<&'static str>,
    },
    Transcode {
        hw_accel: HwAccelBackend,
        target_video_codec: &'static str,
        target_audio_codec: &'static str,
        target_width: u32,
        target_height: u32,
        target_bitrate_kbps: u32,
        reasons: Vec<&'static str>,
    },
}

/// Evaluate whether `stream` can DirectPlay, Remux (video copy), or requires HW/SW Transcode.
pub fn plan_playback(
    stream: &VideoStreamInfo,
    client: &ClientProfile,
    hw_accel: HwAccelBackend,
) -> PlayDecision {
    let container_ok = client
        .containers
        .iter()
        .any(|c| c.eq_ignore_ascii_case(&stream.container));
    let vcodec_ok = client
        .video_codecs
        .iter()
        .any(|c| c.eq_ignore_ascii_case(&stream.video_codec));
    let acodec_ok = client
        .audio_codecs
        .iter()
        .any(|c| c.eq_ignore_ascii_case(&stream.audio_codec));
    let bitrate_ok = stream.bitrate_kbps <= client.max_bitrate_kbps;
    let res_ok = stream.height <= client.max_height;
    let hdr_ok = !stream.hdr || client.supports_hdr;

    if container_ok && vcodec_ok && acodec_ok && bitrate_ok && res_ok && hdr_ok {
        return PlayDecision::DirectPlay;
    }

    if vcodec_ok && bitrate_ok && res_ok && hdr_ok {
        let mut reasons = Vec::new();
        if !container_ok {
            reasons.push("ContainerNotSupported");
        }
        if !acodec_ok {
            reasons.push("AudioCodecNotSupported");
        }
        return PlayDecision::Remux {
            target_container: "ts",
            transcode_audio: !acodec_ok,
            target_audio_codec: if acodec_ok { "copy" } else { "aac" },
            reasons,
        };
    }

    let mut reasons = Vec::new();
    if !vcodec_ok {
        reasons.push("VideoCodecNotSupported");
    }
    if !bitrate_ok {
        reasons.push("ContainerBitrateExceedsLimit");
    }
    if !res_ok {
        reasons.push("VideoResolutionNotSupported");
    }
    if !hdr_ok {
        reasons.push("VideoRangeTypeNotSupported");
    }
    if !acodec_ok {
        reasons.push("AudioCodecNotSupported");
    }

    let target_height = stream.height.min(client.max_height).max(360);
    let target_width = ((stream.width as u64 * target_height as u64) / stream.height.max(1) as u64) as u32;
    let target_width = (target_width + 1) & !1; // even width for H.264/HEVC macroblocks
    let target_bitrate_kbps = stream.bitrate_kbps.min(client.max_bitrate_kbps).max(500);
    let target_video_codec = if client.video_codecs.iter().any(|c| c == "hevc") && hw_accel != HwAccelBackend::Software {
        "hevc"
    } else {
        "h264"
    };

    PlayDecision::Transcode {
        hw_accel,
        target_video_codec,
        target_audio_codec: "aac",
        target_width,
        target_height,
        target_bitrate_kbps,
        reasons,
    }
}

/// Generate an adaptive HLS master playlist (`#EXTM3U`) for a video item.
pub fn render_hls_master(
    item_id: ItemId,
    stream: &VideoStreamInfo,
    decision: &PlayDecision,
) -> String {
    let mut out = String::from("#EXTM3U\n#EXT-X-VERSION:6\n#EXT-X-INDEPENDENT-SEGMENTS\n");
    match decision {
        PlayDecision::DirectPlay | PlayDecision::Remux { .. } => {
            let bw = (stream.bitrate_kbps as u64 + stream.audio_bitrate_kbps as u64) * 1000;
            let codecs = hls_codecs(&stream.video_codec, "aac");
            out.push_str(&format!(
                "#EXT-X-STREAM-INF:BANDWIDTH={},RESOLUTION={}x{},CODECS=\"{}\"\n/Videos/{}/hls/variant.m3u8?remux=1\n",
                bw, stream.width, stream.height, codecs, item_id.0
            ));
        }
        PlayDecision::Transcode {
            hw_accel,
            target_video_codec,
            target_width,
            target_height,
            target_bitrate_kbps,
            ..
        } => {
            out.push_str(&format!("#EXT-X-SEXOS-HWACCEL:{}\n", hw_accel.as_str()));
            // Primary rung + adaptive lower rungs (never upscaling).
            let rungs: &[(u32, u32, u32)] = &[
                (*target_width, *target_height, *target_bitrate_kbps),
                (1280, 720, (*target_bitrate_kbps).min(4_000)),
                (854, 480, (*target_bitrate_kbps).min(1_500)),
            ];
            let mut emitted_heights: Vec<u32> = Vec::new();
            for &(w, h, kbps) in rungs {
                if h > *target_height || emitted_heights.contains(&h) {
                    continue;
                }
                emitted_heights.push(h);
                let bw = (kbps as u64 + 192) * 1000;
                let codecs = hls_codecs(target_video_codec, "aac");
                out.push_str(&format!(
                    "#EXT-X-STREAM-INF:BANDWIDTH={},RESOLUTION={}x{},CODECS=\"{}\"\n/Videos/{}/hls/variant.m3u8?height={}&bitrate={}&codec={}\n",
                    bw, w, h, codecs, item_id.0, h, kbps, target_video_codec
                ));
            }
        }
    }
    out
}

/// Generate an HLS media playlist (`variant.m3u8`) listing `/Videos/{id}/hls/{seg}.ts` segments.
pub fn render_hls_media_playlist(
    item_id: ItemId,
    runtime_ms: u64,
    segment_secs: u32,
) -> String {
    let seg_secs = segment_secs.max(1);
    let seg_ms = (seg_secs as u64) * 1000;
    let total_ms = runtime_ms.max(seg_ms);
    let count = ((total_ms + seg_ms - 1) / seg_ms) as u32;

    let mut out = format!(
        "#EXTM3U\n#EXT-X-VERSION:6\n#EXT-X-TARGETDURATION:{}\n#EXT-X-MEDIA-SEQUENCE:0\n#EXT-X-PLAYLIST-TYPE:VOD\n",
        seg_secs
    );
    for idx in 0..count {
        let start = idx as u64 * seg_ms;
        let dur_ms = (total_ms.saturating_sub(start)).min(seg_ms);
        let whole = dur_ms / 1000;
        let frac = dur_ms % 1000;
        out.push_str(&format!(
            "#EXTINF:{}.{:03},\n/Videos/{}/hls/{}.ts\n",
            whole, frac, item_id.0, idx
        ));
    }
    out.push_str("#EXT-X-ENDLIST\n");
    out
}

fn hls_codecs(vcodec: &str, acodec: &str) -> String {
    let v = match vcodec {
        "hevc" | "h265" => "hvc1.1.6.L120.90",
        "av1" => "av01.0.08M.08",
        _ => "avc1.640028",
    };
    let a = match acodec {
        "opus" => "Opus",
        _ => "mp4a.40.2",
    };
    format!("{},{}", v, a)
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

fn authorize_user_scope(
    catalog: &Catalog,
    caller: UserId,
    target: UserId,
) -> Result<(), HttpResponse> {
    if caller == target || catalog.is_admin(caller) {
        Ok(())
    } else {
        Err(forbidden("forbidden: cannot access another user's library state"))
    }
}

/// Dispatch an HTTP request to the Jellyfin / Emby REST router.
/// Returns `None` if the path does not belong to the Jellyfin namespace.
pub fn handle_request(
    catalog: &mut Catalog,
    cfg: &ServerConfig,
    req: &HttpRequest,
) -> Option<HttpResponse> {
    let path = req.path.trim_end_matches('/');

    // 1. GET /System/Info/Public (intentionally unauthenticated discovery info)
    if path.eq_ignore_ascii_case("/System/Info/Public") && req.method == Method::Get {
        return Some(handle_system_info_public(cfg));
    }

    // 2. POST /Users/AuthenticateByName (login endpoint)
    if path.eq_ignore_ascii_case("/Users/AuthenticateByName") && req.method == Method::Post {
        return Some(handle_authenticate(catalog, cfg, req));
    }

    // 3. POST /Sessions/Playing/Progress (authenticated)
    if path.eq_ignore_ascii_case("/Sessions/Playing/Progress") && req.method == Method::Post {
        let uid = match require_user(catalog, req) {
            Ok(u) => u,
            Err(resp) => return Some(resp),
        };
        return Some(handle_playing_progress(catalog, uid, req));
    }

    // 4. /Users/{id}/Items and /Users/{id}/Items/Resume (authenticated + user-ownership check)
    let segs: Vec<&str> = path.split('/').filter(|s| !s.is_empty()).collect();
    if segs.len() == 3 && segs[0].eq_ignore_ascii_case("Users") && segs[2].eq_ignore_ascii_case("Items") {
        let caller = match require_user(catalog, req) {
            Ok(u) => u,
            Err(resp) => return Some(resp),
        };
        let Some(uid) = UserId::parse(segs[1]) else {
            return Some(HttpResponse::bad_request("invalid user id"));
        };
        if let Err(resp) = authorize_user_scope(catalog, caller, uid) {
            return Some(resp);
        }
        return Some(handle_user_items(catalog, uid, req));
    }
    if segs.len() == 4
        && segs[0].eq_ignore_ascii_case("Users")
        && segs[2].eq_ignore_ascii_case("Items")
        && segs[3].eq_ignore_ascii_case("Resume")
    {
        let caller = match require_user(catalog, req) {
            Ok(u) => u,
            Err(resp) => return Some(resp),
        };
        let Some(uid) = UserId::parse(segs[1]) else {
            return Some(HttpResponse::bad_request("invalid user id"));
        };
        if let Err(resp) = authorize_user_scope(catalog, caller, uid) {
            return Some(resp);
        }
        return Some(handle_user_resume(catalog, uid, req));
    }

    // 5. /Items/{id}/PlaybackInfo (authenticated)
    if segs.len() == 3
        && segs[0].eq_ignore_ascii_case("Items")
        && segs[2].eq_ignore_ascii_case("PlaybackInfo")
    {
        if let Err(resp) = require_user(catalog, req) {
            return Some(resp);
        }
        let Some(item_id) = ItemId::parse(segs[1]) else {
            return Some(HttpResponse::bad_request("invalid item id"));
        };
        return Some(handle_playback_info(catalog, cfg, item_id, req));
    }

    // 6. /MediaSegments/{id} (authenticated)
    if segs.len() == 2 && segs[0].eq_ignore_ascii_case("MediaSegments") {
        if let Err(resp) = require_user(catalog, req) {
            return Some(resp);
        }
        let Some(item_id) = ItemId::parse(segs[1]) else {
            return Some(HttpResponse::bad_request("invalid item id"));
        };
        return Some(handle_media_segments(catalog, item_id));
    }

    // 7. /Videos/{id}/master.m3u8 (authenticated)
    if segs.len() == 3
        && segs[0].eq_ignore_ascii_case("Videos")
        && segs[2].eq_ignore_ascii_case("master.m3u8")
    {
        if let Err(resp) = require_user(catalog, req) {
            return Some(resp);
        }
        let Some(item_id) = ItemId::parse(segs[1]) else {
            return Some(HttpResponse::bad_request("invalid item id"));
        };
        return Some(handle_hls_master(catalog, cfg, item_id, req));
    }

    // 8. /Videos/{id}/hls/variant.m3u8 and /Videos/{id}/hls/{seg}.ts (authenticated)
    if segs.len() == 4 && segs[0].eq_ignore_ascii_case("Videos") && segs[2].eq_ignore_ascii_case("hls") {
        if let Err(resp) = require_user(catalog, req) {
            return Some(resp);
        }
        let Some(item_id) = ItemId::parse(segs[1]) else {
            return Some(HttpResponse::bad_request("invalid item id"));
        };
        if segs[3].eq_ignore_ascii_case("variant.m3u8") {
            return Some(handle_hls_variant(catalog, cfg, item_id));
        }
        if let Some(num_str) = segs[3].strip_suffix(".ts") {
            let Ok(seg_idx) = num_str.parse::<u32>() else {
                return Some(HttpResponse::bad_request("invalid segment index"));
            };
            return Some(handle_hls_segment(catalog, cfg, item_id, seg_idx, req));
        }
    }

    None
}

fn handle_system_info_public(cfg: &ServerConfig) -> HttpResponse {
    let mut j = JsonBuf::new();
    j.begin_object();
    j.field_str("LocalAddress", &cfg.base_url);
    j.field_str("ServerName", &cfg.server_name);
    j.field_str("Version", cfg.version);
    j.field_str("ProductName", "SexOS Media Engine");
    j.field_str("OperatingSystem", "SexOS");
    j.field_str("Id", &cfg.server_id);
    j.field_bool("StartupWizardCompleted", true);
    j.end_object();
    HttpResponse::json(200, j.into_string())
}

fn handle_authenticate(catalog: &mut Catalog, cfg: &ServerConfig, req: &HttpRequest) -> HttpResponse {
    if !catalog.is_entropy_seeded() {
        return HttpResponse::service_unavailable("authentication entropy unavailable");
    }
    let body = req.body_str();
    let username = json::extract_str(body, "Username").unwrap_or_default();
    let password = json::extract_str(body, "Pw").unwrap_or_default();

    let Some((uid, token)) = catalog.authenticate(&username, &password) else {
        return HttpResponse::unauthorized("invalid username or password");
    };
    let canonical_name = catalog
        .user(uid)
        .map(|u| u.username.as_str())
        .unwrap_or(&username);
    let is_admin = catalog.is_admin(uid);

    let mut j = JsonBuf::new();
    j.begin_object();
    j.field_object("User", |j| {
        j.field_str("Name", canonical_name);
        j.field_str("ServerId", &cfg.server_id);
        j.field_str("Id", &uid.to_id_string());
        j.field_object("Policy", |j| {
            j.field_bool("IsAdministrator", is_admin);
        });
    });
    j.field_str("AccessToken", &token);
    j.field_str("ServerId", &cfg.server_id);
    j.end_object();
    HttpResponse::json(200, j.into_string())
}

fn handle_user_items(catalog: &Catalog, uid: UserId, req: &HttpRequest) -> HttpResponse {
    let search = req.query_param("SearchTerm").unwrap_or_default();
    let start_index = req.query_u64("StartIndex").unwrap_or(0) as usize;
    let limit = req.query_u64("Limit").unwrap_or(50).min(500) as usize;
    let parent_id = req.query_param("ParentId").and_then(|s| ItemId::parse(&s));
    let type_filter: Vec<KindTag> = req
        .query_param("IncludeItemTypes")
        .map(|s| {
            s.split(',')
                .filter_map(|t| match t.trim().to_ascii_lowercase().as_str() {
                    "movie" => Some(KindTag::Movie),
                    "series" => Some(KindTag::Series),
                    "season" => Some(KindTag::Season),
                    "episode" => Some(KindTag::Episode),
                    "audio" => Some(KindTag::Track),
                    "musicalbum" => Some(KindTag::Album),
                    "musicartist" => Some(KindTag::Artist),
                    "book" => Some(KindTag::Book),
                    "audiobook" => Some(KindTag::Audiobook),
                    "tvchannel" => Some(KindTag::LiveChannel),
                    _ => None,
                })
                .collect()
        })
        .unwrap_or_default();

    let mut items: Vec<&CatalogItem> = if !search.is_empty() {
        catalog.search(&search, None, 1000)
    } else {
        catalog.all_items().collect()
    };

    if !type_filter.is_empty() {
        items.retain(|it| type_filter.contains(&it.kind.tag()));
    }
    if let Some(pid) = parent_id {
        items.retain(|it| match &it.kind {
            MediaKind::Season(s) => s.series_id == pid,
            MediaKind::Episode(e) => e.season_id == pid || e.series_id == pid,
            MediaKind::Album(a) => a.artist_id == pid,
            MediaKind::Track(t) => t.album_id == pid || t.artist_id == pid,
            _ => false,
        });
    }

    let total = items.len();
    let page = items.into_iter().skip(start_index).take(limit);

    let mut j = JsonBuf::with_capacity(512);
    j.begin_object();
    j.field_array("Items", |j| {
        for item in page {
            write_jellyfin_item(j, catalog, uid, item);
        }
    });
    j.field_u64("TotalRecordCount", total as u64);
    j.field_u64("StartIndex", start_index as u64);
    j.end_object();
    HttpResponse::json(200, j.into_string())
}

fn handle_user_resume(catalog: &Catalog, uid: UserId, req: &HttpRequest) -> HttpResponse {
    let limit = req.query_u64("Limit").unwrap_or(20).min(100) as usize;
    let queue = catalog.continue_watching(uid, limit);
    let total = queue.len();

    let mut j = JsonBuf::with_capacity(512);
    j.begin_object();
    j.field_array("Items", |j| {
        for (item, _) in &queue {
            write_jellyfin_item(j, catalog, uid, item);
        }
    });
    j.field_u64("TotalRecordCount", total as u64);
    j.field_u64("StartIndex", 0);
    j.end_object();
    HttpResponse::json(200, j.into_string())
}

fn write_jellyfin_item(j: &mut JsonBuf, catalog: &Catalog, uid: UserId, item: &CatalogItem) {
    let st = catalog.playback_state(uid, item.id);
    j.elem_object(|j| {
        j.field_str("Name", &item.title);
        j.field_str("Id", &item.id.to_id_string());
        j.field_str("Type", item.kind.jellyfin_type());
        let rt_ms = item.runtime_ms();
        if rt_ms > 0 {
            j.field_u64("RunTimeTicks", rt_ms.saturating_mul(TICKS_PER_MS));
        }
        match &item.kind {
            MediaKind::Movie(m) => {
                if m.year > 0 {
                    j.field_u64("ProductionYear", m.year as u64);
                }
                j.field_str("Container", &m.stream.container);
                j.field_str("MediaType", "Video");
            }
            MediaKind::Episode(e) => {
                j.field_str("SeriesId", &e.series_id.to_id_string());
                j.field_str("SeasonId", &e.season_id.to_id_string());
                j.field_u64("ParentIndexNumber", e.season_number as u64);
                j.field_u64("IndexNumber", e.episode_number as u64);
                j.field_str("MediaType", "Video");
            }
            MediaKind::Track(_) | MediaKind::Audiobook(_) => {
                j.field_str("MediaType", "Audio");
            }
            MediaKind::Book(_) => {
                j.field_str("MediaType", "Book");
            }
            _ => {}
        }
        j.field_object("UserData", |j| {
            let pos_ms = st.map_or(0, |s| s.position_ms);
            let played = st.is_some_and(|s| s.played);
            let pct = st.map_or(0.0, |s| s.progress_ratio() * 100.0);
            j.field_u64("PlaybackPositionTicks", pos_ms.saturating_mul(TICKS_PER_MS));
            j.field_u64("PlayCount", st.map_or(0, |s| s.play_count as u64));
            j.field_bool("IsFavorite", st.is_some_and(|s| s.starred));
            j.field_bool("Played", played);
            j.field_f64("PlayedPercentage", pct);
        });
    });
}

fn video_info(item: &CatalogItem) -> Option<(&VideoStreamInfo, &FileLendRef, u64)> {
    match &item.kind {
        MediaKind::Movie(m) => Some((&m.stream, &m.file, m.runtime_ms)),
        MediaKind::Episode(e) => Some((&e.stream, &e.file, e.runtime_ms)),
        _ => None,
    }
}

fn handle_playback_info(
    catalog: &Catalog,
    cfg: &ServerConfig,
    item_id: ItemId,
    req: &HttpRequest,
) -> HttpResponse {
    let Some(item) = catalog.get(item_id) else {
        return HttpResponse::not_found("item not found");
    };
    let Some((stream, file, runtime_ms)) = video_info(item) else {
        return HttpResponse::bad_request("item is not a video");
    };

    let client = ClientProfile::from_request(req, cfg);
    let decision = plan_playback(stream, &client, cfg.hw_accel);
    let session_id = format!("sexos-play-{}-{}", item_id.0, req.now_epoch);

    let (direct_play, direct_stream, transcoding, transcode_url, hw_str, reasons) = match &decision {
        PlayDecision::DirectPlay => (true, true, false, None, "none", Vec::new()),
        PlayDecision::Remux { reasons, .. } => (
            false,
            true,
            true,
            Some(format!("/Videos/{}/master.m3u8?remux=1", item_id.0)),
            "remux",
            reasons.clone(),
        ),
        PlayDecision::Transcode {
            hw_accel,
            target_video_codec,
            target_height,
            target_bitrate_kbps,
            reasons,
            ..
        } => (
            false,
            false,
            true,
            Some(format!(
                "/Videos/{}/master.m3u8?MaxStreamingBitrate={}&VideoCodec={}&MaxHeight={}",
                item_id.0,
                (*target_bitrate_kbps as u64) * 1000,
                target_video_codec,
                target_height
            )),
            hw_accel.as_str(),
            reasons.clone(),
        ),
    };

    let mut j = JsonBuf::with_capacity(512);
    j.begin_object();
    j.field_str("PlaySessionId", &session_id);
    j.field_array("MediaSources", |j| {
        j.elem_object(|j| {
            j.field_str("Id", &item_id.to_id_string());
            j.field_str("Protocol", "File");
            j.field_str("Container", &stream.container);
            j.field_u64("Size", file.size_bytes);
            j.field_u64("Bitrate", (stream.bitrate_kbps as u64) * 1000);
            j.field_u64("RunTimeTicks", runtime_ms.saturating_mul(TICKS_PER_MS));
            j.field_bool("SupportsDirectPlay", direct_play);
            j.field_bool("SupportsDirectStream", direct_stream);
            j.field_bool("SupportsTranscoding", transcoding);
            j.field_str("HwAccel", hw_str);
            j.field_str("DirectStreamUrl", &format!("/Videos/{}/stream?static=true", item_id.0));
            if let Some(url) = &transcode_url {
                j.field_str("TranscodingUrl", url);
                j.field_str("TranscodingSubProtocol", "hls");
                j.field_str("TranscodingContainer", "ts");
            }
            j.field_array("TranscodeReasons", |j| {
                for r in &reasons {
                    j.str_val(r);
                }
            });
            j.field_array("MediaStreams", |j| {
                j.elem_object(|j| {
                    j.field_str("Type", "Video");
                    j.field_str("Codec", &stream.video_codec);
                    j.field_u64("Width", stream.width as u64);
                    j.field_u64("Height", stream.height as u64);
                    j.field_u64("BitRate", (stream.bitrate_kbps as u64) * 1000);
                    j.field_bool("IsHDR", stream.hdr);
                });
                j.elem_object(|j| {
                    j.field_str("Type", "Audio");
                    j.field_str("Codec", &stream.audio_codec);
                    j.field_u64("Channels", stream.audio_channels as u64);
                    j.field_u64("BitRate", (stream.audio_bitrate_kbps as u64) * 1000);
                });
            });
        });
    });
    j.end_object();
    HttpResponse::json(200, j.into_string())
}

fn handle_hls_master(
    catalog: &Catalog,
    cfg: &ServerConfig,
    item_id: ItemId,
    req: &HttpRequest,
) -> HttpResponse {
    let Some(item) = catalog.get(item_id) else {
        return HttpResponse::not_found("video not found");
    };
    let Some((stream, _, _)) = video_info(item) else {
        return HttpResponse::bad_request("item is not a video");
    };
    let client = ClientProfile::from_request(req, cfg);
    let decision = plan_playback(stream, &client, cfg.hw_accel);
    let m3u8 = render_hls_master(item_id, stream, &decision);
    HttpResponse::text(200, "application/vnd.apple.mpegurl", m3u8)
}

fn handle_hls_variant(catalog: &Catalog, cfg: &ServerConfig, item_id: ItemId) -> HttpResponse {
    let Some(item) = catalog.get(item_id) else {
        return HttpResponse::not_found("video not found");
    };
    let Some((_, _, runtime_ms)) = video_info(item) else {
        return HttpResponse::bad_request("item is not a video");
    };
    let m3u8 = render_hls_media_playlist(item_id, runtime_ms, cfg.hls_segment_secs);
    HttpResponse::text(200, "application/vnd.apple.mpegurl", m3u8)
}

fn handle_hls_segment(
    catalog: &Catalog,
    cfg: &ServerConfig,
    item_id: ItemId,
    seg_idx: u32,
    req: &HttpRequest,
) -> HttpResponse {
    let Some(item) = catalog.get(item_id) else {
        return HttpResponse::not_found("video not found");
    };
    let Some((stream, file, runtime_ms)) = video_info(item) else {
        return HttpResponse::bad_request("item is not a video");
    };
    let seg_ms = (cfg.hls_segment_secs.max(1) as u64) * 1000;
    let start_ms = (seg_idx as u64).saturating_mul(seg_ms);
    if runtime_ms > 0 && start_ms >= runtime_ms {
        return HttpResponse::not_found("segment out of range");
    }
    let dur_ms = if runtime_ms > 0 {
        (runtime_ms - start_ms).min(seg_ms)
    } else {
        seg_ms
    };

    let client = ClientProfile::from_request(req, cfg);
    let decision = plan_playback(stream, &client, cfg.hw_accel);
    let (hw_accel, remux_only, video_codec, audio_codec, target_height, target_bitrate_kbps) =
        match decision {
            PlayDecision::DirectPlay => (
                HwAccelBackend::Software,
                true,
                "copy",
                "copy",
                stream.height,
                stream.bitrate_kbps,
            ),
            PlayDecision::Remux {
                target_audio_codec, ..
            } => (
                HwAccelBackend::Software,
                true,
                "copy",
                target_audio_codec,
                stream.height,
                stream.bitrate_kbps,
            ),
            PlayDecision::Transcode {
                hw_accel,
                target_video_codec,
                target_audio_codec,
                target_height,
                target_bitrate_kbps,
                ..
            } => (
                hw_accel,
                false,
                target_video_codec,
                target_audio_codec,
                target_height,
                target_bitrate_kbps,
            ),
        };

    HttpResponse::stream(
        "video/mp2t",
        StreamDescriptor::HlsSegment {
            source: file.clone(),
            segment_index: seg_idx,
            start_ms,
            duration_ms: dur_ms,
            hw_accel,
            remux_only,
            video_codec,
            audio_codec,
            target_height,
            target_bitrate_kbps,
        },
    )
}

fn handle_playing_progress(catalog: &mut Catalog, uid: UserId, req: &HttpRequest) -> HttpResponse {
    let body = req.body_str();
    let item_id = json::extract_str(body, "ItemId")
        .and_then(|s| ItemId::parse(&s))
        .or_else(|| json::extract_u64(body, "ItemId").map(ItemId));
    let Some(item_id) = item_id else {
        return HttpResponse::bad_request("missing ItemId");
    };
    let pos_ticks = json::extract_u64(body, "PositionTicks").unwrap_or(0);
    let pos_ms = pos_ticks / TICKS_PER_MS;

    if catalog
        .update_progress(uid, item_id, pos_ms, 0, None, req.now_epoch)
        .is_none()
    {
        return HttpResponse::not_found("item not found");
    }
    HttpResponse::no_content()
}

fn handle_media_segments(catalog: &Catalog, item_id: ItemId) -> HttpResponse {
    let Some(item) = catalog.get(item_id) else {
        return HttpResponse::not_found("item not found");
    };
    let segments = match &item.kind {
        MediaKind::Movie(m) => m.segments.as_slice(),
        MediaKind::Episode(e) => e.segments.as_slice(),
        _ => &[],
    };
    let mut j = JsonBuf::new();
    j.begin_object();
    j.field_array("Items", |j| {
        for seg in segments {
            j.elem_object(|j| {
                j.field_str("ItemId", &item_id.to_id_string());
                j.field_str("Type", match seg.kind {
                    sex_episodes::segments::Kind::Recap => "Recap",
                    sex_episodes::segments::Kind::Intro => "Intro",
                    sex_episodes::segments::Kind::Credits => "Outro",
                    sex_episodes::segments::Kind::Preview => "Preview",
                });
                j.field_u64("StartTicks", seg.start_ms.saturating_mul(TICKS_PER_MS));
                j.field_u64("EndTicks", seg.end_ms.saturating_mul(TICKS_PER_MS));
            });
        }
    });
    j.field_u64("TotalRecordCount", segments.len() as u64);
    j.end_object();
    HttpResponse::json(200, j.into_string())
}
