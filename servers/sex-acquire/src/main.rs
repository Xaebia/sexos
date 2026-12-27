// SPDX-License-Identifier: GPL-3.0-only
//! **Swingers (`sex-acquire-server`)**: Runnable Unified Acquisition Daemon.
//!
//! Serves over HTTP/1.1 (one request per connection, bounded worker threads, strict
//! framing validation, constant-time Bearer admin auth):
//! - `/` & `/ui`: Embedded zero-CDN Swingers dark-mode WebUI
//! - `/api/v2/...`: qBittorrent WebAPI v2 compatibility router (credential/token gated)
//! - `/api/acquire/...`: Unified *Arr, Prowlarr, Seerr, Bazarr, and `sexnet/vpn_policy`
//!   fail-closed kill-switch guard REST + SSE endpoints (Bearer admin token required)

use std::collections::BTreeMap;
use std::io::{ErrorKind, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::process::ExitCode;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{mpsc, Arc};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use sex_acquire::{
    render_webui_response, AcquireEngine, EgressBlockedReason, EpisodeEntry, IndexerClient,
    IndexerEndpoint, IndexerProtocol, KillSwitch, LibraryItemKind, MediaKind, MultipassRole,
    MultipassUser, ProtocolQuery, ProtocolSearchMode, RequestMediaType, RequestPortal,
    RequestPortalError, SubmitRequestParams, SubtitleEngine, SubtitleProviderConfig, TunnelState,
    VpnGuard,
};
use sex_torrent::rpc::{self, Json, Request, Response};
use sex_torrent::{Ip, Millis};

const DEFAULT_BIND_ADDR: &str = "127.0.0.1:8085";
const ADMIN_TOKEN_ENV: &str = "SEX_ACQUIRE_ADMIN_TOKEN";
const MIN_ADMIN_TOKEN_LEN: usize = 32;
const ADMIN_PRINCIPAL_ID: &str = "mp-admin";
const MAX_CONCURRENT_CONNS: usize = 64;
const READ_DEADLINE: Duration = Duration::from_secs(5);
const WRITE_TIMEOUT: Duration = Duration::from_secs(5);
const STATE_REPLY_TIMEOUT: Duration = Duration::from_secs(5);
const MAX_REQUEST_HEAD: usize = 16 * 1024;
const MAX_REQUEST_HEADERS: usize = 64;
const MAX_REQUEST_BODY: usize = 1024 * 1024;
const MAX_REQUEST_TARGET: usize = 8 * 1024;
const MAX_QUERY_PARAMS: usize = 32;
const MAX_TITLE_LEN: usize = 256;
const MAX_REASON_LEN: usize = 512;
const MAX_REGION_LEN: usize = 64;
const MAX_USER_ID_LEN: usize = 64;

/// Admin Bearer token held in memory with redacted `Debug` and volatile zeroization on drop.
struct SecretToken(Vec<u8>);

impl SecretToken {
    fn from_bytes(bytes: Vec<u8>) -> Result<Self, &'static str> {
        validate_admin_token(&bytes)?;
        Ok(Self(bytes))
    }

    fn as_bytes(&self) -> &[u8] {
        &self.0
    }

    fn as_str(&self) -> Result<&str, &'static str> {
        core::str::from_utf8(&self.0).map_err(|_| "admin token must be valid UTF-8")
    }
}

impl core::fmt::Debug for SecretToken {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("<redacted>")
    }
}

impl Drop for SecretToken {
    fn drop(&mut self) {
        scrub_bytes(&mut self.0);
    }
}

fn scrub_bytes(bytes: &mut [u8]) {
    for b in bytes {
        // SAFETY: `b` is a valid, aligned mutable reference to owned memory.
        unsafe { core::ptr::write_volatile(b, 0) };
    }
    core::sync::atomic::compiler_fence(Ordering::SeqCst);
}

fn validate_admin_token(bytes: &[u8]) -> Result<(), &'static str> {
    if bytes.len() < MIN_ADMIN_TOKEN_LEN {
        return Err("admin token too short (minimum 32 printable ASCII characters)");
    }
    if bytes.iter().any(|&b| b <= 0x20 || b >= 0x7f) {
        return Err("admin token must not contain whitespace, control, or non-ASCII characters");
    }
    Ok(())
}

fn generate_csprng_hex_32() -> Result<String, &'static str> {
    let mut raw = [0u8; 32];
    let mut file = std::fs::File::open("/dev/urandom")
        .map_err(|_| "failed to open /dev/urandom for CSPRNG token generation")?;
    file.read_exact(&mut raw)
        .map_err(|_| "failed to read 32 bytes from /dev/urandom")?;
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(64);
    for b in raw {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    scrub_bytes(&mut raw);
    Ok(out)
}

fn load_admin_token_from(
    env_val: Option<Result<String, std::env::VarError>>,
) -> Result<(SecretToken, bool), &'static str> {
    match env_val {
        Some(Ok(val)) => {
            let token = SecretToken::from_bytes(val.into_bytes())?;
            Ok((token, false))
        }
        Some(Err(_)) => Err("SEX_ACQUIRE_ADMIN_TOKEN contains invalid UTF-8"),
        None => {
            let hex = generate_csprng_hex_32()?;
            let token = SecretToken::from_bytes(hex.into_bytes())?;
            Ok((token, true))
        }
    }
}

fn load_admin_token() -> Result<(SecretToken, bool), &'static str> {
    let env_val = match std::env::var(ADMIN_TOKEN_ENV) {
        Ok(v) => Some(Ok(v)),
        Err(std::env::VarError::NotPresent) => None,
        Err(e) => Some(Err(e)),
    };
    load_admin_token_from(env_val)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct AuthenticatedPrincipal {
    user_id: &'static str,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AuthError {
    Missing,
    Invalid,
    DuplicateHeader,
}

/// Shared daemon state owned exclusively by the dedicated `sex-acquire-state` actor thread
/// (since `sex_torrent::session::Session` carries a `!Send` trait object verifier).
pub struct DaemonState {
    pub engine: AcquireEngine,
    pub indexer_client: IndexerClient,
    pub portal: RequestPortal,
    pub subtitles: SubtitleEngine,
    admin_token: SecretToken,
}

impl DaemonState {
    /// Creates a new daemon state with a fresh 256-bit CSPRNG admin token (fails closed).
    pub fn try_new(
        vpn_interface: &str,
        vpn_region: &str,
        downloads_root: &str,
    ) -> Result<Self, &'static str> {
        let hex = generate_csprng_hex_32()?;
        let token = SecretToken::from_bytes(hex.into_bytes())?;
        Self::with_admin_token(vpn_interface, vpn_region, downloads_root, token)
    }

    fn with_admin_token(
        vpn_interface: &str,
        vpn_region: &str,
        downloads_root: &str,
        admin_token: SecretToken,
    ) -> Result<Self, &'static str> {
        let token_str = admin_token.as_str()?;
        let session_cookie = generate_csprng_hex_32()?;

        // Fail-closed strict VPN kill-switch guard (mirrors `servers/sexnet/src/vpn_policy.rs`).
        let vpn = VpnGuard::strict(vpn_interface, vpn_region);
        let mut engine = AcquireEngine::new(vpn, downloads_root);
        engine.qb.set_credentials("admin", token_str);
        engine.qb.auth.session_cookie = session_cookie;

        // Seed default Multipass users so Seerr role quotas work out-of-the-box.
        let mut portal = RequestPortal::new();
        portal.register_user(MultipassUser::new(
            ADMIN_PRINCIPAL_ID,
            "admin",
            "Administrator",
            MultipassRole::Admin,
        ));
        portal.register_user(MultipassUser::new(
            "mp-bob",
            "bob",
            "Bob (PowerUser)",
            MultipassRole::PowerUser,
        ));
        portal.register_user(MultipassUser::new(
            "mp-alice",
            "alice",
            "Alice (Member)",
            MultipassRole::Member,
        ));

        // Seed default Torznab / Newznab indexers and subtitle providers.
        let mut indexer_client = IndexerClient::new();
        indexer_client.add_endpoint(IndexerEndpoint::new(
            1,
            "Prowlarr-Torznab",
            IndexerProtocol::Torznab,
            "https://torznab.local/api",
            "local-key",
            Ip::V4([198, 51, 100, 10]),
        ));
        indexer_client.add_endpoint(IndexerEndpoint::new(
            2,
            "Prowlarr-Newznab",
            IndexerProtocol::Newznab,
            "https://newznab.local/api",
            "local-key",
            Ip::V4([198, 51, 100, 11]),
        ));

        let mut subtitles = SubtitleEngine::new();
        subtitles.add_provider(SubtitleProviderConfig::opensubtitles(
            "",
            Ip::V4([198, 51, 100, 50]),
        ));
        subtitles.add_provider(SubtitleProviderConfig::subdl(
            "",
            Ip::V4([198, 51, 100, 51]),
        ));

        // Seed an example monitored library item so Wanted & Library is immediately inspectable.
        engine.add_library_item(
            "Severance",
            "HD-1080p",
            "/srv/media/tv",
            vec![String::from("en"), String::from("en-sdh")],
            LibraryItemKind::Series {
                tvdb_id: Some(371980),
                episodes: vec![EpisodeEntry {
                    season: 2,
                    episode: 1,
                    monitored: true,
                    file: None,
                }],
            },
        );

        Ok(Self {
            engine,
            indexer_client,
            portal,
            subtitles,
            admin_token,
        })
    }

    fn authenticate_admin(&self, req: &Request) -> Result<AuthenticatedPrincipal, AuthError> {
        let mut auth_header: Option<&str> = None;
        for (k, v) in &req.headers {
            if k.eq_ignore_ascii_case("Authorization") {
                if auth_header.is_some() {
                    return Err(AuthError::DuplicateHeader);
                }
                auth_header = Some(v.as_str());
            }
        }
        let val = auth_header.ok_or(AuthError::Missing)?;
        let (scheme, token) = val.split_once(' ').ok_or(AuthError::Invalid)?;
        if !scheme.eq_ignore_ascii_case("Bearer") {
            return Err(AuthError::Invalid);
        }
        if token.is_empty() || token.bytes().any(|b| b <= 0x20 || b >= 0x7f) {
            return Err(AuthError::Invalid);
        }
        if rpc::ct_eq(token.as_bytes(), self.admin_token.as_bytes()) {
            Ok(AuthenticatedPrincipal {
                user_id: ADMIN_PRINCIPAL_ID,
            })
        } else {
            Err(AuthError::Invalid)
        }
    }

    /// Dispatches an incoming HTTP/1.1 [`Request`] to WebUI, qBittorrent v2, or `/api/acquire/...`.
    pub fn handle_request(&mut self, req: &Request, now: Millis) -> Response {
        // Reject duplicate Authorization headers across all routes to prevent ambiguity.
        if count_header(req, "Authorization") > 1 {
            return auth_error_response(AuthError::DuplicateHeader);
        }

        if req.path == "/" || req.path == "/ui" || req.path == "/index.html" {
            if req.method != "GET" {
                return json_error(405, "method not allowed");
            }
            return render_webui_response();
        }

        if req.path.starts_with("/api/v2/") {
            if req.path == "/api/v2/auth/login" {
                return self.engine.qb.handle_request(req, &self.engine.vpn, now);
            }
            if req.header("Authorization").is_some() {
                if let Err(err) = self.authenticate_admin(req) {
                    return auth_error_response(err);
                }
                let mut authed_req = req.clone();
                authed_req
                    .headers
                    .retain(|(k, _)| !k.eq_ignore_ascii_case("Cookie"));
                authed_req.headers.push((
                    String::from("Cookie"),
                    format!("SID={}", self.engine.qb.auth.session_cookie),
                ));
                return self
                    .engine
                    .qb
                    .handle_request(&authed_req, &self.engine.vpn, now);
            }
            return self.engine.qb.handle_request(req, &self.engine.vpn, now);
        }

        if req.path == "/api/acquire" || req.path.starts_with("/api/acquire/") {
            let principal = match self.authenticate_admin(req) {
                Ok(p) => p,
                Err(err) => return auth_error_response(err),
            };
            return match (req.method.as_str(), req.path.as_str()) {
                ("GET", "/api/acquire/status") => self.handle_status(now),
                ("POST", "/api/acquire/vpn/tunnel") => self.handle_vpn_tunnel(req, now),
                ("GET", "/api/acquire/indexers") => self.handle_indexers_list(now),
                ("POST", "/api/acquire/indexers/search") => self.handle_indexers_search(req, now),
                ("GET", "/api/acquire/library") => self.handle_library_list(),
                ("GET", "/api/acquire/requests") => self.handle_requests_list(now),
                ("POST", "/api/acquire/requests") => self.handle_requests_submit(req, now),
                ("POST", "/api/acquire/requests/approve") => {
                    self.handle_requests_approve(req, principal, now)
                }
                ("POST", "/api/acquire/requests/deny") => {
                    self.handle_requests_deny(req, principal, now)
                }
                ("GET", "/api/acquire/requests/events") => self.handle_requests_sse(),
                ("GET", "/api/acquire/subtitles") => self.handle_subtitles_list(),
                ("GET", "/api/acquire/profiles") => self.handle_profiles_list(),
                _ => json_error(404, "not found"),
            };
        }

        json_error(404, "not found")
    }

    fn handle_status(&self, now: Millis) -> Response {
        let vpn = &self.engine.vpn;
        let stats = vpn.stats();
        let ks = match vpn.config().kill_switch {
            KillSwitch::Strict => "STRICT",
            KillSwitch::Off => "OFF",
        };
        let state = match vpn.state() {
            TunnelState::Down => "down",
            TunnelState::Connecting => "connecting",
            TunnelState::Up => "up",
            TunnelState::Reconnecting => "reconnecting",
        };
        let body = Json::obj([
            ("service", Json::from("sex-acquire")),
            ("kill_switch", Json::from(ks)),
            ("tunnel_state", Json::from(state)),
            ("tunnel_live", Json::from(vpn.is_tunnel_live(now))),
            ("interface", Json::from(vpn.interface())),
            ("region", Json::from(vpn.region())),
            ("dns_leak_guard", Json::from(vpn.config().dns_leak_guard)),
            ("allowed_total", Json::from(stats.allowed_total)),
            ("blocked_total", Json::from(stats.blocked_total)),
            ("blocked_tunnel_down", Json::from(stats.blocked_tunnel_down)),
            ("blocked_dns_leak", Json::from(stats.blocked_dns_leak)),
            (
                "active_torrents",
                Json::from(self.engine.qb.session.len() as u64),
            ),
        ]);
        json_ok(body)
    }

    fn handle_vpn_tunnel(&mut self, req: &Request, now: Millis) -> Response {
        let params = match parse_query_strict(&req.query) {
            Ok(p) => p,
            Err(msg) => return json_error(400, msg),
        };
        let action = params.get("action").map(|s| s.as_str()).unwrap_or("");
        match action {
            "up" => self.engine.vpn.mark_tunnel_up(now),
            "down" => self.engine.vpn.mark_tunnel_down(),
            "heartbeat" => self.engine.vpn.heartbeat(now),
            "switch_region" => {
                let region = params
                    .get("region")
                    .map(|s| s.as_str())
                    .unwrap_or("ch-zrh-01");
                if region.is_empty()
                    || region.len() > MAX_REGION_LEN
                    || !region
                        .bytes()
                        .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
                {
                    return json_error(400, "invalid region");
                }
                self.engine.vpn.switch_region(region, None);
            }
            _ => {
                return json_error(
                    400,
                    "invalid action (expected up|down|heartbeat|switch_region)",
                );
            }
        }
        self.handle_status(now)
    }

    fn handle_indexers_list(&self, now: Millis) -> Response {
        let arr = self
            .indexer_client
            .endpoints()
            .iter()
            .map(|e| e.to_json(now))
            .collect();
        json_ok(Json::Arr(arr))
    }

    fn handle_indexers_search(&mut self, req: &Request, now: Millis) -> Response {
        let params = match parse_query_strict(&req.query) {
            Ok(p) => p,
            Err(msg) => return json_error(400, msg),
        };
        let mode = match params.get("mode").map(|s| s.as_str()).unwrap_or("search") {
            "tv" | "tvsearch" => ProtocolSearchMode::TvSearch,
            "movie" => ProtocolSearchMode::Movie,
            "music" => ProtocolSearchMode::Music,
            "book" => ProtocolSearchMode::Book,
            _ => ProtocolSearchMode::Search,
        };
        let q = match params.get("q").filter(|s| !s.is_empty()) {
            Some(s) if s.len() > MAX_TITLE_LEN => return json_error(400, "query too long"),
            other => other.cloned(),
        };
        let tvdb_id = match params.get("tvdbid").filter(|s| !s.is_empty()) {
            Some(s) => match s.parse::<u32>() {
                Ok(v) => Some(v),
                Err(_) => return json_error(400, "invalid tvdbid"),
            },
            None => None,
        };
        let tmdb_id = match params.get("tmdbid").filter(|s| !s.is_empty()) {
            Some(s) => match s.parse::<u32>() {
                Ok(v) => Some(v),
                Err(_) => return json_error(400, "invalid tmdbid"),
            },
            None => None,
        };
        let query = ProtocolQuery {
            mode,
            q,
            tvdb_id,
            tmdb_id,
            imdb_id: params.get("imdbid").cloned().filter(|s| !s.is_empty()),
            musicbrainz_id: params.get("mbid").cloned().filter(|s| !s.is_empty()),
            ..ProtocolQuery::default()
        };

        match self
            .indexer_client
            .fan_out_search(&query, &mut self.engine.vpn, now)
        {
            Ok(planned) => {
                let items: Vec<Json> = planned
                    .iter()
                    .map(|p| {
                        Json::obj([
                            ("indexer_id", Json::from(p.indexer_id as u64)),
                            ("indexer", Json::from(p.indexer_name.as_str())),
                            ("protocol", Json::from(p.protocol.as_str())),
                            ("url", Json::from(p.url.as_str())),
                            ("vpn_interface", Json::from(p.permit.interface.as_str())),
                            ("vpn_region", Json::from(p.permit.region.as_str())),
                        ])
                    })
                    .collect();
                json_ok(Json::obj([("planned", Json::Arr(items))]))
            }
            Err(reason) => json_error(503, blocked_reason_str(reason)),
        }
    }

    fn handle_library_list(&self) -> Response {
        let items: Vec<Json> = self
            .engine
            .library_items()
            .map(|it| {
                Json::obj([
                    ("id", Json::from(it.id)),
                    ("title", Json::from(it.title.as_str())),
                    ("media_kind", Json::from(media_kind_str(it.media_kind()))),
                    ("quality_profile", Json::from(it.quality_profile.as_str())),
                    ("root_folder", Json::from(it.root_folder.as_str())),
                    ("monitored", Json::from(it.monitored)),
                ])
            })
            .collect();
        let wanted: Vec<Json> = self
            .engine
            .collect_wanted_searches()
            .into_iter()
            .map(|w| {
                Json::obj([
                    ("item_id", Json::from(w.item_id)),
                    ("title", Json::from(w.title.as_str())),
                    ("media_kind", Json::from(media_kind_str(w.media_kind))),
                    ("quality_profile", Json::from(w.quality_profile.as_str())),
                    (
                        "season",
                        w.season.map(|s| Json::from(s as u64)).unwrap_or(Json::Null),
                    ),
                    (
                        "episode",
                        w.episode.map(|e| Json::from(e as u64)).unwrap_or(Json::Null),
                    ),
                ])
            })
            .collect();
        json_ok(Json::obj([
            ("items", Json::Arr(items)),
            ("wanted", Json::Arr(wanted)),
        ]))
    }

    fn handle_requests_list(&self, now: Millis) -> Response {
        let reqs: Vec<Json> = self.portal.requests().iter().map(|r| r.to_json()).collect();
        let quotas: Vec<Json> = self
            .portal
            .users()
            .filter_map(|u| self.portal.quota_usage(&u.user_id, now))
            .map(|q| q.to_json())
            .collect();
        json_ok(Json::obj([
            ("requests", Json::Arr(reqs)),
            ("quotas", Json::Arr(quotas)),
        ]))
    }

    fn handle_requests_submit(&mut self, req: &Request, now: Millis) -> Response {
        let params = match parse_query_strict(&req.query) {
            Ok(p) => p,
            Err(msg) => return json_error(400, msg),
        };
        let user_id = params
            .get("user")
            .cloned()
            .unwrap_or_else(|| String::from("mp-alice"));
        if user_id.is_empty() || user_id.len() > MAX_USER_ID_LEN {
            return json_error(400, "invalid user");
        }
        let title = match params.get("title").filter(|s| !s.trim().is_empty()) {
            Some(t) if t.len() <= MAX_TITLE_LEN => t.clone(),
            Some(_) => return json_error(400, "title too long"),
            None => return json_error(400, "missing title"),
        };
        let year = match params.get("year").filter(|s| !s.is_empty()) {
            Some(s) => match s.parse::<u16>() {
                Ok(y) => Some(y),
                Err(_) => return json_error(400, "invalid year"),
            },
            None => None,
        };
        let is_4k = params.get("is_4k").is_some_and(|v| v == "true" || v == "1");
        let media = match params.get("kind").map(|s| s.as_str()).unwrap_or("movie") {
            "movie" => RequestMediaType::Movie,
            "tv" => RequestMediaType::TvSeason { seasons: vec![1] },
            "music" => RequestMediaType::MusicAlbum,
            "book" => RequestMediaType::Book,
            _ => return json_error(400, "invalid kind"),
        };
        let profile = if is_4k {
            String::from("UHD-2160p-DV")
        } else {
            String::from("HD-1080p")
        };

        match self.portal.submit(
            SubmitRequestParams {
                user_id,
                media,
                title,
                year,
                external_id: params.get("external_id").cloned(),
                quality_profile: profile,
                is_4k,
            },
            now,
        ) {
            Ok(created) => json_ok(created.to_json()),
            Err(err) => json_error(403, portal_error_str(&err)),
        }
    }

    fn handle_requests_approve(
        &mut self,
        req: &Request,
        principal: AuthenticatedPrincipal,
        now: Millis,
    ) -> Response {
        let params = match parse_query_strict(&req.query) {
            Ok(p) => p,
            Err(msg) => return json_error(400, msg),
        };
        if has_param_case_insensitive(&params, "approver") {
            return json_error(
                403,
                "caller-supplied approver is rejected; identity is bound to authenticated principal",
            );
        }
        let Some(id) = params.get("id").and_then(|s| s.parse::<u64>().ok()) else {
            return json_error(400, "missing id");
        };
        match self.portal.approve(id, principal.user_id, None, now) {
            Ok(updated) => json_ok(updated.to_json()),
            Err(err) => json_error(400, portal_error_str(&err)),
        }
    }

    fn handle_requests_deny(
        &mut self,
        req: &Request,
        principal: AuthenticatedPrincipal,
        now: Millis,
    ) -> Response {
        let params = match parse_query_strict(&req.query) {
            Ok(p) => p,
            Err(msg) => return json_error(400, msg),
        };
        if has_param_case_insensitive(&params, "approver") {
            return json_error(
                403,
                "caller-supplied approver is rejected; identity is bound to authenticated principal",
            );
        }
        let Some(id) = params.get("id").and_then(|s| s.parse::<u64>().ok()) else {
            return json_error(400, "missing id");
        };
        let reason = params
            .get("reason")
            .map(|s| s.as_str())
            .unwrap_or("denied by moderator");
        if reason.len() > MAX_REASON_LEN {
            return json_error(400, "reason too long");
        }
        match self.portal.deny(id, principal.user_id, reason, now) {
            Ok(updated) => json_ok(updated.to_json()),
            Err(err) => json_error(400, portal_error_str(&err)),
        }
    }

    fn handle_requests_sse(&self) -> Response {
        let mut body = String::new();
        for n in self.portal.notifications() {
            body.push_str(&n.sse_frame());
        }
        Response::new(200, "text/event-stream; charset=UTF-8", body.into_bytes())
            .with("Cache-Control", "no-store")
    }

    fn handle_subtitles_list(&self) -> Response {
        let profiles: Vec<Json> = self.subtitles.profiles().map(|p| p.to_json()).collect();
        let tasks: Vec<Json> = self.subtitles.tasks().iter().map(|t| t.to_json()).collect();
        let whisper: Vec<Json> = self
            .subtitles
            .whisper_queue()
            .iter()
            .map(|j| {
                Json::obj([
                    ("job_id", Json::from(j.job_id)),
                    ("media_path", Json::from(j.media_path.as_str())),
                    ("language", Json::from(j.language.as_str())),
                    ("model", Json::from(j.model.as_str())),
                    (
                        "target_sidecar_path",
                        Json::from(j.target_sidecar_path.as_str()),
                    ),
                ])
            })
            .collect();
        json_ok(Json::obj([
            ("profiles", Json::Arr(profiles)),
            ("tasks", Json::Arr(tasks)),
            ("whisper_queue", Json::Arr(whisper)),
        ]))
    }

    fn handle_profiles_list(&self) -> Response {
        let profiles: Vec<Json> = self
            .engine
            .profiles()
            .map(|p| {
                Json::obj([
                    ("name", Json::from(p.name.as_str())),
                    ("cutoff", Json::from(p.cutoff.as_str())),
                    ("upgrade_allowed", Json::from(p.upgrade_allowed)),
                    ("min_seeders", Json::from(p.min_seeders as u64)),
                    ("custom_formats", Json::from(p.custom_formats.len() as u64)),
                ])
            })
            .collect();
        json_ok(Json::obj([
            ("profiles", Json::Arr(profiles)),
            (
                "blocklist_count",
                Json::from(self.engine.blocklist.len() as u64),
            ),
        ]))
    }
}

fn count_header(req: &Request, name: &str) -> usize {
    req.headers
        .iter()
        .filter(|(k, _)| k.eq_ignore_ascii_case(name))
        .count()
}

fn has_param_case_insensitive(params: &BTreeMap<String, String>, name: &str) -> bool {
    params.keys().any(|k| k.eq_ignore_ascii_case(name))
}

fn now_millis() -> Millis {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as Millis)
        .unwrap_or(0)
}

fn json_ok(val: Json) -> Response {
    Response::new(200, "application/json", val.encode().into_bytes())
        .with("Cache-Control", "no-store")
}

fn json_error(status: u16, msg: &str) -> Response {
    let body = Json::obj([("error", Json::from(msg))]).encode();
    Response::new(status, "application/json", body.into_bytes()).with("Cache-Control", "no-store")
}

fn auth_error_response(err: AuthError) -> Response {
    match err {
        AuthError::Missing => json_error(401, "missing Bearer token")
            .with("WWW-Authenticate", "Bearer realm=\"sex-acquire\""),
        AuthError::Invalid => json_error(401, "invalid Bearer token")
            .with("WWW-Authenticate", "Bearer realm=\"sex-acquire\""),
        AuthError::DuplicateHeader => json_error(400, "duplicate Authorization header"),
    }
}

fn http_reason(status: u16) -> &'static str {
    match status {
        200 => "OK",
        204 => "No Content",
        301 => "Moved Permanently",
        304 => "Not Modified",
        400 => "Bad Request",
        401 => "Unauthorized",
        403 => "Forbidden",
        404 => "Not Found",
        405 => "Method Not Allowed",
        408 => "Request Timeout",
        409 => "Conflict",
        413 => "Payload Too Large",
        421 => "Misdirected Request",
        431 => "Request Header Fields Too Large",
        500 => "Internal Server Error",
        501 => "Not Implemented",
        503 => "Service Unavailable",
        _ => "Unknown",
    }
}

fn encode_response(resp: &Response) -> Vec<u8> {
    let mut head = format!("HTTP/1.1 {} {}\r\n", resp.status, http_reason(resp.status));
    let mut has_nosniff = false;
    for (k, v) in &resp.headers {
        if k.is_empty() || !k.bytes().all(is_tchar) {
            continue;
        }
        if k.eq_ignore_ascii_case("Content-Length") || k.eq_ignore_ascii_case("Connection") {
            continue;
        }
        if k.eq_ignore_ascii_case("X-Content-Type-Options") {
            has_nosniff = true;
        }
        let clean: String = v
            .chars()
            .filter(|c| !matches!(c, '\0'..='\x08' | '\x0a'..='\x1f' | '\x7f'))
            .collect();
        head.push_str(k);
        head.push_str(": ");
        head.push_str(&clean);
        head.push_str("\r\n");
    }
    if !has_nosniff {
        head.push_str("X-Content-Type-Options: nosniff\r\n");
    }
    head.push_str("Connection: close\r\n");
    head.push_str(&format!("Content-Length: {}\r\n\r\n", resp.body.len()));
    let mut out = head.into_bytes();
    out.extend_from_slice(&resp.body);
    out
}

fn media_kind_str(kind: MediaKind) -> &'static str {
    match kind {
        MediaKind::Tv => "tv",
        MediaKind::Movie => "movie",
        MediaKind::Music => "music",
        MediaKind::Unknown => "unknown",
    }
}

fn blocked_reason_str(reason: EgressBlockedReason) -> &'static str {
    match reason {
        EgressBlockedReason::TunnelDown => "VPN kill-switch blocked: tunnel down",
        EgressBlockedReason::TunnelStale => "VPN kill-switch blocked: tunnel heartbeat stale",
        EgressBlockedReason::NonTunnelEgress => "VPN kill-switch blocked: non-tunnel egress",
        EgressBlockedReason::DnsLeakBlocked => "VPN DNS leak guard blocked egress",
        EgressBlockedReason::AnonymousPolicyDenied => "AnonymousPolicy denied protocol",
        EgressBlockedReason::PayloadLeakDetected => "AnonymousPolicy payload leak detected",
    }
}

fn portal_error_str(err: &RequestPortalError) -> &'static str {
    match err {
        RequestPortalError::UnknownUser => "unknown Multipass user",
        RequestPortalError::WeeklyQuotaExceeded { .. } => "weekly role quota exceeded",
        RequestPortalError::Uhd4kNotPermitted => "role not permitted to request 4K",
        RequestPortalError::InsufficientRole => "insufficient Multipass role",
        RequestPortalError::RequestNotFound => "request not found",
        RequestPortalError::InvalidStatusTransition { .. } => "invalid request status transition",
    }
}

fn parse_query_strict(qs: &str) -> Result<BTreeMap<String, String>, &'static str> {
    let mut map = BTreeMap::new();
    if qs.is_empty() {
        return Ok(map);
    }
    for pair in qs.split('&') {
        if pair.is_empty() {
            continue;
        }
        if map.len() >= MAX_QUERY_PARAMS {
            return Err("too many query parameters");
        }
        let (raw_k, raw_v) = pair.split_once('=').unwrap_or((pair, ""));
        let key = percent_decode_strict(raw_k)?;
        let val = percent_decode_strict(raw_v)?;
        if key.is_empty() {
            return Err("empty query parameter name");
        }
        if key.bytes().any(|b| b < 0x20 || b == 0x7f) || val.bytes().any(|b| b < 0x20 || b == 0x7f)
        {
            return Err("control character in query parameter");
        }
        if map.contains_key(&key) {
            return Err("duplicate query parameter");
        }
        map.insert(key, val);
    }
    Ok(map)
}

fn percent_decode_strict(s: &str) -> Result<String, &'static str> {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'+' {
            out.push(b' ');
            i += 1;
        } else if bytes[i] == b'%' {
            if i + 2 >= bytes.len() {
                return Err("truncated percent-encoding");
            }
            let hi = hex_val(bytes[i + 1]).ok_or("invalid percent-encoding")?;
            let lo = hex_val(bytes[i + 2]).ok_or("invalid percent-encoding")?;
            out.push((hi << 4) | lo);
            i += 3;
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }
    String::from_utf8(out).map_err(|_| "invalid UTF-8 in query parameter")
}

fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

/// RFC 9110 `tchar` check for HTTP header names (rejects whitespace, CTL, delimiters, non-ASCII).
fn is_tchar(b: u8) -> bool {
    b.is_ascii_alphanumeric()
        || matches!(
            b,
            b'!' | b'#'
                | b'$'
                | b'%'
                | b'&'
                | b'\''
                | b'*'
                | b'+'
                | b'-'
                | b'.'
                | b'^'
                | b'_'
                | b'`'
                | b'|'
                | b'~'
        )
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct HttpParseError {
    status: u16,
    msg: &'static str,
}

impl HttpParseError {
    const fn new(status: u16, msg: &'static str) -> Self {
        Self { status, msg }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BodyFraming {
    None,
    ContentLength(usize),
}

fn find_bytes(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack.windows(needle.len()).position(|w| w == needle)
}

/// Strictly validates and parses an HTTP/1.x request head (everything before `\r\n\r\n`).
fn parse_http_request_head(head: &[u8]) -> Result<(Request, BodyFraming), HttpParseError> {
    if head.len() > MAX_REQUEST_HEAD {
        return Err(HttpParseError::new(431, "request headers too large"));
    }
    if head.is_empty() {
        return Err(HttpParseError::new(400, "empty request head"));
    }
    // Reject bare CR, bare LF, NUL, and disallowed CTL bytes across the entire head.
    let mut i = 0;
    while i < head.len() {
        let b = head[i];
        if b == b'\r' {
            if head.get(i + 1) != Some(&b'\n') {
                return Err(HttpParseError::new(400, "bare CR in request head"));
            }
            i += 2;
            continue;
        }
        if b == b'\n' {
            return Err(HttpParseError::new(400, "bare LF in request head"));
        }
        if (b < 0x20 && b != b'\t') || b == 0x7f {
            return Err(HttpParseError::new(400, "control character in request head"));
        }
        i += 1;
    }

    let head_str = core::str::from_utf8(head)
        .map_err(|_| HttpParseError::new(400, "non-UTF-8 request head"))?;
    let mut lines = head_str.split("\r\n");
    let request_line = lines
        .next()
        .ok_or_else(|| HttpParseError::new(400, "missing request line"))?;

    let mut parts = request_line.split(' ');
    let method = parts.next().unwrap_or("");
    let target = parts.next().unwrap_or("");
    let version = parts.next().unwrap_or("");
    if parts.next().is_some() {
        return Err(HttpParseError::new(400, "malformed request line"));
    }
    if method.is_empty() || method.len() > 16 || !method.bytes().all(|c| c.is_ascii_uppercase()) {
        return Err(HttpParseError::new(400, "invalid HTTP method"));
    }
    if target.is_empty()
        || target.len() > MAX_REQUEST_TARGET
        || !target.starts_with('/')
        || target
            .bytes()
            .any(|b| b <= 0x20 || b >= 0x7f || b == b'#')
    {
        return Err(HttpParseError::new(400, "invalid request target"));
    }
    let http10 = match version {
        "HTTP/1.1" => false,
        "HTTP/1.0" => true,
        _ => return Err(HttpParseError::new(400, "unsupported HTTP version")),
    };

    let (path, query) = target.split_once('?').unwrap_or((target, ""));
    let mut req = Request {
        method: String::from(method),
        path: String::from(path),
        query: String::from(query),
        close: true,
        http10,
        ..Request::default()
    };

    let mut host_count = 0usize;
    let mut cl_val: Option<usize> = None;
    let mut cl_count = 0usize;
    let mut te_val: Option<String> = None;
    let mut te_count = 0usize;
    let mut auth_count = 0usize;

    for line in lines {
        if line.is_empty() {
            return Err(HttpParseError::new(400, "unexpected empty header line"));
        }
        // Reject obs-fold lines beginning with SP or HTAB.
        if matches!(line.as_bytes().first(), Some(b' ' | b'\t')) {
            return Err(HttpParseError::new(400, "obs-fold header rejected"));
        }
        let (k, raw_v) = line
            .split_once(':')
            .ok_or_else(|| HttpParseError::new(400, "malformed header line"))?;
        // Reject empty header names, whitespace-before-colon, and non-tchar bytes.
        if k.is_empty() || !k.bytes().all(is_tchar) {
            return Err(HttpParseError::new(400, "invalid header name"));
        }
        if req.headers.len() >= MAX_REQUEST_HEADERS {
            return Err(HttpParseError::new(431, "too many request headers"));
        }
        let v = raw_v.trim_matches(|c| c == ' ' || c == '\t');
        if v.bytes().any(|b| (b < 0x20 && b != b'\t') || b == 0x7f) {
            return Err(HttpParseError::new(400, "control character in header value"));
        }

        if k.eq_ignore_ascii_case("Host") {
            host_count += 1;
            if host_count > 1 {
                return Err(HttpParseError::new(400, "duplicate Host header"));
            }
            if v.is_empty()
                || v.bytes()
                    .any(|b| b <= 0x20 || b >= 0x7f || matches!(b, b'/' | b'\\' | b'@' | b'?' | b'#'))
            {
                return Err(HttpParseError::new(400, "invalid Host header"));
            }
        } else if k.eq_ignore_ascii_case("Content-Length") {
            cl_count += 1;
            if cl_count > 1 {
                return Err(HttpParseError::new(400, "duplicate Content-Length header"));
            }
            if v.is_empty() || !v.bytes().all(|b| b.is_ascii_digit()) {
                return Err(HttpParseError::new(400, "invalid Content-Length header"));
            }
            let n = v
                .parse::<usize>()
                .map_err(|_| HttpParseError::new(413, "request body too large"))?;
            if n > MAX_REQUEST_BODY {
                return Err(HttpParseError::new(413, "request body too large"));
            }
            cl_val = Some(n);
        } else if k.eq_ignore_ascii_case("Transfer-Encoding") {
            te_count += 1;
            if te_count > 1 {
                return Err(HttpParseError::new(400, "duplicate Transfer-Encoding header"));
            }
            te_val = Some(String::from(v));
        } else if k.eq_ignore_ascii_case("Authorization") {
            auth_count += 1;
            if auth_count > 1 {
                return Err(HttpParseError::new(400, "duplicate Authorization header"));
            }
        }

        req.headers.push((String::from(k), String::from(v)));
    }

    if !http10 && host_count == 0 {
        return Err(HttpParseError::new(400, "missing Host header"));
    }

    if let Some(te) = te_val {
        if cl_count > 0 {
            return Err(HttpParseError::new(
                400,
                "conflicting Transfer-Encoding and Content-Length headers",
            ));
        }
        if te.eq_ignore_ascii_case("chunked") {
            return Err(HttpParseError::new(501, "Transfer-Encoding is not supported"));
        }
        return Err(HttpParseError::new(400, "unsupported Transfer-Encoding header"));
    }

    let framing = match cl_val {
        Some(n) if n > 0 => BodyFraming::ContentLength(n),
        _ => BodyFraming::None,
    };
    Ok((req, framing))
}

#[cfg(test)]
fn parse_http_request_strict(raw: &[u8]) -> Result<(Request, usize), HttpParseError> {
    let head_search_len = raw.len().min(MAX_REQUEST_HEAD + 4);
    let Some(head_end) = find_bytes(&raw[..head_search_len], b"\r\n\r\n") else {
        return Err(if raw.len() > MAX_REQUEST_HEAD {
            HttpParseError::new(431, "request headers too large")
        } else {
            HttpParseError::new(400, "incomplete HTTP request")
        });
    };
    let (mut req, framing) = parse_http_request_head(&raw[..head_end])?;
    let body_start = head_end + 4;
    let body_len = match framing {
        BodyFraming::None => 0,
        BodyFraming::ContentLength(n) => {
            if raw.len() < body_start + n {
                return Err(HttpParseError::new(400, "incomplete request body"));
            }
            req.body = raw[body_start..body_start + n].to_vec();
            n
        }
    };
    Ok((req, body_start + body_len))
}

enum ReadRequestError {
    Eof,
    Timeout,
    Http(HttpParseError),
    Io,
}

fn read_chunk_with_deadline(
    stream: &mut TcpStream,
    deadline: Instant,
    out: &mut [u8],
) -> Result<usize, ReadRequestError> {
    loop {
        let Some(remaining) = deadline.checked_duration_since(Instant::now()) else {
            return Err(ReadRequestError::Timeout);
        };
        if remaining.is_zero() {
            return Err(ReadRequestError::Timeout);
        }
        let _ = stream.set_read_timeout(Some(remaining));
        match stream.read(out) {
            Ok(n) => return Ok(n),
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(e) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut) => {
                return Err(ReadRequestError::Timeout);
            }
            Err(_) => return Err(ReadRequestError::Io),
        }
    }
}

/// Reads and strictly validates one HTTP/1.x request under a monotonic deadline (Slowloris defense).
fn read_http_request(stream: &mut TcpStream, deadline_dur: Duration) -> Result<Request, ReadRequestError> {
    let deadline = Instant::now() + deadline_dur;
    let mut buf = Vec::with_capacity(2048);
    let mut chunk = [0u8; 8192];

    let (head_end, mut req, framing) = loop {
        let search_len = buf.len().min(MAX_REQUEST_HEAD + 4);
        if let Some(pos) = find_bytes(&buf[..search_len], b"\r\n\r\n") {
            let (req, framing) =
                parse_http_request_head(&buf[..pos]).map_err(ReadRequestError::Http)?;
            break (pos, req, framing);
        }
        if buf.len() > MAX_REQUEST_HEAD {
            return Err(ReadRequestError::Http(HttpParseError::new(
                431,
                "request headers too large",
            )));
        }
        let n = read_chunk_with_deadline(stream, deadline, &mut chunk)?;
        if n == 0 {
            return Err(ReadRequestError::Eof);
        }
        buf.extend_from_slice(&chunk[..n]);
    };

    let body_start = head_end + 4;
    if let BodyFraming::ContentLength(content_len) = framing {
        let total_needed = body_start
            .checked_add(content_len)
            .ok_or_else(|| ReadRequestError::Http(HttpParseError::new(413, "request body too large")))?;
        while buf.len() < total_needed {
            let want = (total_needed - buf.len()).min(chunk.len());
            let n = read_chunk_with_deadline(stream, deadline, &mut chunk[..want])?;
            if n == 0 {
                return Err(ReadRequestError::Eof);
            }
            buf.extend_from_slice(&chunk[..n]);
        }
        req.body = buf[body_start..total_needed].to_vec();
    }

    Ok(req)
}

/// Lock-free RAII connection concurrency limiter preventing unbounded thread spawning.
struct ConnLimiter {
    active: Arc<AtomicUsize>,
    max: usize,
}

struct ConnPermit {
    active: Arc<AtomicUsize>,
}

impl Drop for ConnPermit {
    fn drop(&mut self) {
        self.active.fetch_sub(1, Ordering::Release);
    }
}

impl ConnLimiter {
    fn new(max: usize) -> Self {
        Self {
            active: Arc::new(AtomicUsize::new(0)),
            max,
        }
    }

    fn try_acquire(&self) -> Option<ConnPermit> {
        let mut cur = self.active.load(Ordering::Acquire);
        loop {
            if cur >= self.max {
                return None;
            }
            match self.active.compare_exchange_weak(
                cur,
                cur + 1,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => {
                    return Some(ConnPermit {
                        active: Arc::clone(&self.active),
                    });
                }
                Err(next) => cur = next,
            }
        }
    }

    #[cfg(test)]
    fn active_count(&self) -> usize {
        self.active.load(Ordering::Acquire)
    }
}

fn send_response(stream: &mut TcpStream, resp: &Response) {
    let _ = stream.set_write_timeout(Some(WRITE_TIMEOUT));
    let bytes = encode_response(resp);
    let _ = stream.write_all(&bytes);
    let _ = stream.flush();
}

fn send_busy_503(mut stream: TcpStream) {
    // Non-blocking best-effort write so the accept loop never stalls under saturation.
    let _ = stream.set_nonblocking(true);
    let resp = json_error(503, "server busy; too many concurrent connections")
        .with("Retry-After", "1");
    let bytes = encode_response(&resp);
    let _ = stream.write(&bytes);
}

struct DaemonInit {
    vpn_iface: String,
    vpn_region: String,
    downloads_root: String,
    token: SecretToken,
    start_tunnel_up: bool,
}

struct StateJob {
    req: Request,
    reply: mpsc::SyncSender<Response>,
}

/// Bounded `Send + Sync` handle to the dedicated single-owner `DaemonState` actor thread.
///
/// All slow socket I/O happens on per-connection HTTP worker threads; only fully parsed
/// requests cross the bounded channel. Disconnection, saturation, or timeout returns `503`.
#[derive(Clone)]
struct StateHandle {
    tx: mpsc::SyncSender<StateJob>,
}

impl StateHandle {
    fn spawn(cfg: DaemonInit) -> Result<Self, &'static str> {
        let (tx, rx) = mpsc::sync_channel::<StateJob>(MAX_CONCURRENT_CONNS);
        let (init_tx, init_rx) = mpsc::sync_channel::<Result<(), &'static str>>(1);

        thread::Builder::new()
            .name(String::from("sex-acquire-state"))
            .spawn(move || {
                let mut state = match DaemonState::with_admin_token(
                    &cfg.vpn_iface,
                    &cfg.vpn_region,
                    &cfg.downloads_root,
                    cfg.token,
                ) {
                    Ok(s) => s,
                    Err(msg) => {
                        let _ = init_tx.send(Err(msg));
                        return;
                    }
                };
                if cfg.start_tunnel_up {
                    state.engine.vpn.mark_tunnel_up(now_millis());
                }
                let _ = init_tx.send(Ok(()));
                drop(init_tx);

                while let Ok(job) = rx.recv() {
                    let resp = state.handle_request(&job.req, now_millis());
                    let _ = job.reply.send(resp);
                }
            })
            .map_err(|_| "failed to spawn state actor thread")?;

        match init_rx.recv() {
            Ok(Ok(())) => Ok(Self { tx }),
            Ok(Err(msg)) => Err(msg),
            Err(_) => Err("state actor thread exited during initialization"),
        }
    }

    fn handle(&self, req: Request) -> Response {
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        let job = StateJob {
            req,
            reply: reply_tx,
        };
        if self.tx.try_send(job).is_err() {
            return json_error(503, "daemon state unavailable");
        }
        match reply_rx.recv_timeout(STATE_REPLY_TIMEOUT) {
            Ok(resp) => resp,
            Err(_) => json_error(503, "daemon state unavailable"),
        }
    }
}

fn serve_stream(mut stream: TcpStream, state: &StateHandle, read_deadline: Duration) {
    let req = match read_http_request(&mut stream, read_deadline) {
        Ok(req) => req,
        Err(ReadRequestError::Eof) | Err(ReadRequestError::Io) => return,
        Err(ReadRequestError::Timeout) => {
            send_response(&mut stream, &json_error(408, "request read timed out"));
            return;
        }
        Err(ReadRequestError::Http(err)) => {
            send_response(&mut stream, &json_error(err.status, err.msg));
            return;
        }
    };

    let resp = state.handle(req);
    send_response(&mut stream, &resp);
}

fn dispatch_connection(
    stream: TcpStream,
    state: &StateHandle,
    limiter: &ConnLimiter,
    read_deadline: Duration,
) {
    let Some(permit) = limiter.try_acquire() else {
        send_busy_503(stream);
        return;
    };
    let state = state.clone();
    let spawn_res = thread::Builder::new()
        .name(String::from("sex-acquire-http"))
        .spawn(move || {
            let _permit = permit;
            serve_stream(stream, &state, read_deadline);
        });
    if spawn_res.is_err() {
        // OS thread pool exhausted; permit drops immediately as this block exits.
        // Nothing can be written back cleanly because `stream` was moved into the closure.
        eprintln!("warning: failed to spawn HTTP worker thread");
    }
}

struct CliConfig {
    bind_addr: SocketAddr,
    vpn_iface: String,
    vpn_region: String,
    downloads_root: String,
    start_tunnel_up: bool,
}

fn parse_cli_args<I>(args: I) -> Result<CliConfig, String>
where
    I: IntoIterator<Item = String>,
{
    let mut bind_raw = String::from(DEFAULT_BIND_ADDR);
    let mut allow_non_loopback = false;
    let mut vpn_iface = String::from("wg0");
    let mut vpn_region = String::from("nl-ams-01");
    let mut downloads_root = String::from("/srv/media/downloads");
    let mut start_tunnel_up = false;

    let mut iter = args.into_iter();
    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "--bind" => {
                bind_raw = iter
                    .next()
                    .ok_or_else(|| String::from("--bind requires a socket address"))?;
            }
            "--allow-non-loopback" => allow_non_loopback = true,
            "--vpn-interface" => {
                vpn_iface = iter
                    .next()
                    .ok_or_else(|| String::from("--vpn-interface requires a value"))?;
            }
            "--vpn-region" => {
                vpn_region = iter
                    .next()
                    .ok_or_else(|| String::from("--vpn-region requires a value"))?;
            }
            "--downloads-root" => {
                downloads_root = iter
                    .next()
                    .ok_or_else(|| String::from("--downloads-root requires a value"))?;
            }
            "--vpn-up" => start_tunnel_up = true,
            other => return Err(format!("unknown argument: {other}")),
        }
    }

    let bind_addr: SocketAddr = bind_raw
        .parse()
        .map_err(|_| format!("invalid --bind socket address: {bind_raw}"))?;
    if !bind_addr.ip().is_loopback() && !allow_non_loopback {
        return Err(format!(
            "refusing non-loopback bind address {bind_addr}; default is {DEFAULT_BIND_ADDR} (pass --allow-non-loopback to override)"
        ));
    }
    if vpn_iface.is_empty() || vpn_iface.bytes().any(|b| b < 0x20 || b == 0x7f) {
        return Err(String::from("invalid --vpn-interface"));
    }
    if vpn_region.is_empty()
        || vpn_region.len() > MAX_REGION_LEN
        || !vpn_region
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
    {
        return Err(String::from("invalid --vpn-region"));
    }
    if downloads_root.is_empty() || downloads_root.bytes().any(|b| b < 0x20 || b == 0x7f) {
        return Err(String::from("invalid --downloads-root"));
    }

    Ok(CliConfig {
        bind_addr,
        vpn_iface,
        vpn_region,
        downloads_root,
        start_tunnel_up,
    })
}

fn main() -> ExitCode {
    let cfg = match parse_cli_args(std::env::args().skip(1)) {
        Ok(c) => c,
        Err(msg) => {
            eprintln!("error: {msg}");
            return ExitCode::FAILURE;
        }
    };

    let (token, generated) = match load_admin_token() {
        Ok(t) => t,
        Err(msg) => {
            eprintln!("error: {msg}");
            return ExitCode::FAILURE;
        }
    };
    if generated {
        eprintln!(
            "Swingers auth: generated ephemeral 256-bit CSPRNG admin token (set {ADMIN_TOKEN_ENV} to configure)"
        );
    }

    let state = match StateHandle::spawn(DaemonInit {
        vpn_iface: cfg.vpn_iface.clone(),
        vpn_region: cfg.vpn_region.clone(),
        downloads_root: cfg.downloads_root.clone(),
        token,
        start_tunnel_up: cfg.start_tunnel_up,
    }) {
        Ok(s) => s,
        Err(msg) => {
            eprintln!("error: {msg}");
            return ExitCode::FAILURE;
        }
    };

    let listener = match TcpListener::bind(cfg.bind_addr) {
        Ok(l) => l,
        Err(err) => {
            eprintln!("error: failed to bind {}: {}", cfg.bind_addr, err);
            return ExitCode::FAILURE;
        }
    };
    eprintln!(
        "Swingers (sex-acquire) listening on http://{} [VPN KillSwitch::Strict iface={} region={} max_conns={}]",
        cfg.bind_addr, cfg.vpn_iface, cfg.vpn_region, MAX_CONCURRENT_CONNS
    );

    let limiter = ConnLimiter::new(MAX_CONCURRENT_CONNS);

    for incoming in listener.incoming() {
        match incoming {
            Ok(stream) => dispatch_connection(stream, &state, &limiter, READ_DEADLINE),
            Err(err) => {
                eprintln!("warning: accept error: {err}");
                thread::sleep(Duration::from_millis(10));
            }
        }
    }
    ExitCode::SUCCESS
}

#[cfg(test)]
mod tests {
    use super::*;

    const TEST_TOKEN: &str = "0123456789abcdef0123456789abcdef0123456789abcdef";

    fn test_state() -> DaemonState {
        let token = SecretToken::from_bytes(TEST_TOKEN.as_bytes().to_vec()).unwrap();
        DaemonState::with_admin_token("wg0", "nl-ams-01", "/srv/media/downloads", token).unwrap()
    }

    fn req(raw: &str) -> Request {
        parse_http_request_strict(raw.as_bytes()).unwrap().0
    }

    fn auth_req(method: &str, target: &str) -> Request {
        req(&format!(
            "{method} {target} HTTP/1.1\r\nHost: 127.0.0.1:8085\r\nAuthorization: Bearer {TEST_TOKEN}\r\n\r\n"
        ))
    }

    #[test]
    fn daemon_routes_webui_qb_v2_fail_closed_vpn_and_seerr_api() {
        let mut st = test_state();

        // 1. Embedded Swingers WebUI at `/`.
        let ui = st.handle_request(
            &req("GET / HTTP/1.1\r\nHost: localhost\r\n\r\n"),
            1_000,
        );
        assert_eq!(ui.status, 200);
        assert!(String::from_utf8_lossy(&ui.body).contains("Swingers"));

        // Non-GET on WebUI is rejected.
        let bad_ui = st.handle_request(
            &req("POST / HTTP/1.1\r\nHost: localhost\r\n\r\n"),
            1_000,
        );
        assert_eq!(bad_ui.status, 405);

        // 2. qBittorrent WebAPI v2 requires auth (403 without token/cookie, 200 with Bearer).
        let ver_unauth = st.handle_request(
            &req("GET /api/v2/app/webapiVersion HTTP/1.1\r\nHost: localhost\r\n\r\n"),
            1_000,
        );
        assert_eq!(ver_unauth.status, 403);
        let ver = st.handle_request(&auth_req("GET", "/api/v2/app/webapiVersion"), 1_000);
        assert_eq!(ver.status, 200);

        // 3. Fail-closed VPN kill-switch blocks indexer search while tunnel is DOWN.
        let blocked = st.handle_request(
            &auth_req("POST", "/api/acquire/indexers/search?mode=movie&q=Dune"),
            2_000,
        );
        assert_eq!(blocked.status, 503);

        // 4. Bring tunnel UP -> indexer fan-out succeeds.
        let up = st.handle_request(
            &auth_req("POST", "/api/acquire/vpn/tunnel?action=up"),
            2_500,
        );
        assert_eq!(up.status, 200);
        let search = st.handle_request(
            &auth_req("POST", "/api/acquire/indexers/search?mode=movie&q=Dune"),
            3_000,
        );
        assert_eq!(search.status, 200);
        assert!(String::from_utf8_lossy(&search.body).contains("Prowlarr-Torznab"));

        // 5. Seerr request submission & SSE event stream.
        let sub = st.handle_request(
            &auth_req(
                "POST",
                "/api/acquire/requests?user=mp-bob&kind=movie&title=Dune&year=2024",
            ),
            3_500,
        );
        assert_eq!(sub.status, 200);
        assert!(String::from_utf8_lossy(&sub.body).contains("\"status\":\"approved\""));

        let sse = st.handle_request(&auth_req("GET", "/api/acquire/requests/events"), 4_000);
        assert_eq!(sse.status, 200);
        assert!(String::from_utf8_lossy(&sse.body).contains("event: request.auto_approved"));
    }

    #[test]
    fn unauth_and_wrong_bearer_rejected_on_all_acquire_routes() {
        let mut st = test_state();
        let routes = [
            ("GET", "/api/acquire/status"),
            ("POST", "/api/acquire/vpn/tunnel?action=up"),
            ("GET", "/api/acquire/indexers"),
            ("POST", "/api/acquire/indexers/search?mode=movie&q=Dune"),
            ("GET", "/api/acquire/library"),
            ("GET", "/api/acquire/requests"),
            ("POST", "/api/acquire/requests?user=mp-bob&kind=movie&title=Dune"),
            ("POST", "/api/acquire/requests/approve?id=1"),
            ("POST", "/api/acquire/requests/approve?id=1&approver=mp-admin"),
            ("POST", "/api/acquire/requests/deny?id=1"),
            ("POST", "/api/acquire/requests/deny?id=1&approver=mp-admin"),
            ("GET", "/api/acquire/requests/events"),
            ("GET", "/api/acquire/subtitles"),
            ("GET", "/api/acquire/profiles"),
            ("GET", "/api/acquire/nonexistent"),
        ];

        let bad_auths = [
            String::new(),
            String::from("Authorization: Bearer wrong-token\r\n"),
            format!("Authorization: Bearer {TEST_TOKEN}x\r\n"),
            format!("Authorization: Bearer {}\r\n", &TEST_TOKEN[..TEST_TOKEN.len() - 1]),
            format!("Authorization: Basic {TEST_TOKEN}\r\n"),
            format!("Authorization: Bearer  {TEST_TOKEN}\r\n"),
            format!("Authorization: Bearer {TEST_TOKEN} extra\r\n"),
            String::from("Authorization: Bearer \r\n"),
        ];

        for (method, target) in routes {
            for hdr in &bad_auths {
                let raw = format!("{method} {target} HTTP/1.1\r\nHost: 127.0.0.1:8085\r\n{hdr}\r\n");
                let resp = st.handle_request(&req(&raw), 1_000);
                assert_eq!(resp.status, 401, "expected 401 for {method} {target} with {hdr:?}");
                assert!(
                    resp.header("WWW-Authenticate")
                        .is_some_and(|v| v.starts_with("Bearer ")),
                    "missing WWW-Authenticate on {method} {target}"
                );
            }
        }
        // VPN tunnel must remain strictly down after rejected unauth calls.
        assert_eq!(st.engine.vpn.state(), TunnelState::Down);
    }

    #[test]
    fn approver_spoofing_rejected_and_bound_to_authenticated_principal() {
        let mut st = test_state();

        // Submit two pending requests for mp-alice (Member).
        let r1 = st.handle_request(
            &auth_req("POST", "/api/acquire/requests?user=mp-alice&kind=movie&title=Heat"),
            1_000,
        );
        assert_eq!(r1.status, 200);
        assert!(String::from_utf8_lossy(&r1.body).contains("\"status\":\"pending\""));

        let r2 = st.handle_request(
            &auth_req("POST", "/api/acquire/requests?user=mp-alice&kind=movie&title=Ronin"),
            1_000,
        );
        assert_eq!(r2.status, 200);

        // Even WITH a valid admin token, caller-supplied `approver` is rejected (no spoofing).
        for target in [
            "/api/acquire/requests/approve?id=1&approver=mp-admin",
            "/api/acquire/requests/approve?id=1&approver=mp-bob",
            "/api/acquire/requests/approve?id=1&Approver=mp-admin",
            "/api/acquire/requests/deny?id=2&approver=mp-admin",
            "/api/acquire/requests/deny?id=2&APPROVER=mp-bob",
        ] {
            let resp = st.handle_request(&auth_req("POST", target), 1_500);
            assert_eq!(resp.status, 403, "expected 403 for {target}");
        }

        // Requests remain pending after spoof attempts.
        assert_eq!(
            st.portal.get_request(1).unwrap().status,
            sex_acquire::RequestStatus::Pending
        );
        assert_eq!(
            st.portal.get_request(2).unwrap().status,
            sex_acquire::RequestStatus::Pending
        );

        // Approve & deny without caller-supplied approver succeed and bind to mp-admin (`admin`).
        let ok_approve = st.handle_request(&auth_req("POST", "/api/acquire/requests/approve?id=1"), 2_000);
        assert_eq!(ok_approve.status, 200);
        let body = String::from_utf8_lossy(&ok_approve.body);
        assert!(body.contains("\"status\":\"approved\""), "body={body}");
        assert!(body.contains("\"approved_by\":\"admin\""), "body={body}");

        let ok_deny = st.handle_request(
            &auth_req("POST", "/api/acquire/requests/deny?id=2&reason=duplicate"),
            2_500,
        );
        assert_eq!(ok_deny.status, 200);
        assert!(String::from_utf8_lossy(&ok_deny.body).contains("\"status\":\"denied\""));
    }

    #[test]
    fn duplicate_authorization_and_token_loading_fail_closed() {
        let mut st = test_state();

        // Direct handler check rejects duplicate Authorization even if one matches.
        let dup_req = Request {
            method: String::from("POST"),
            path: String::from("/api/acquire/vpn/tunnel"),
            query: String::from("action=up"),
            headers: vec![
                (String::from("Host"), String::from("127.0.0.1:8085")),
                (String::from("Authorization"), format!("Bearer {TEST_TOKEN}")),
                (String::from("authorization"), String::from("Bearer other")),
            ],
            ..Request::default()
        };
        assert_eq!(st.handle_request(&dup_req, 1_000).status, 400);
        assert_eq!(st.engine.vpn.state(), TunnelState::Down);

        // Wire parser also rejects duplicate Authorization.
        let raw_dup = format!(
            "POST /api/acquire/vpn/tunnel?action=up HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer {TEST_TOKEN}\r\nAuthorization: Bearer {TEST_TOKEN}\r\n\r\n"
        );
        assert_eq!(parse_http_request_strict(raw_dup.as_bytes()).unwrap_err().status, 400);

        // Env token validation rejects empty, whitespace, short, control, non-ASCII, non-UTF-8.
        for bad in [
            "",
            "   ",
            "short-token",
            "0123456789abcdef0123456789abcdef ",
            " 0123456789abcdef0123456789abcdef",
            "0123456789abcdef\t0123456789abcdef",
            "0123456789abcdef\n0123456789abcdef",
            "0123456789abcdef0123456789abcdefé",
        ] {
            assert!(
                load_admin_token_from(Some(Ok(String::from(bad)))).is_err(),
                "expected rejection for token {bad:?}"
            );
        }
        assert!(
            load_admin_token_from(Some(Err(std::env::VarError::NotUnicode(
                std::ffi::OsString::from("bad")
            ))))
            .is_err()
        );

        // Unset env generates distinct 64-char CSPRNG hex tokens.
        let (t1, gen1) = load_admin_token_from(None).unwrap();
        let (t2, gen2) = load_admin_token_from(None).unwrap();
        assert!(gen1 && gen2);
        assert_eq!(t1.as_bytes().len(), 64);
        assert!(!rpc::ct_eq(t1.as_bytes(), t2.as_bytes()));
    }

    #[test]
    fn http_framing_rejects_crlf_obs_fold_whitespace_duplicates_te_and_bounds() {
        let cases: &[(&[u8], u16, &str)] = &[
            (b"GET / HTTP/1.1\nHost: localhost\n\n", 400, "bare LF"),
            (b"GET / HTTP/1.1\r\nHost: local\rhost\r\n\r\n", 400, "bare CR"),
            (b"GET / HTTP/1.1\r\nHost: localhost\r\nX-A: b\x00c\r\n\r\n", 400, "NUL in value"),
            (b"GET / HTTP/1.1\r\nHost: localhost\r\n folded: 1\r\n\r\n", 400, "SP obs-fold"),
            (b"GET / HTTP/1.1\r\nHost: localhost\r\n\tfolded: 1\r\n\r\n", 400, "HTAB obs-fold"),
            (b"GET / HTTP/1.1\r\nHost : localhost\r\n\r\n", 400, "SP before colon"),
            (b"GET / HTTP/1.1\r\nHost: localhost\r\nContent-Length\t: 0\r\n\r\n", 400, "HTAB before colon"),
            (b"GET / HTTP/1.99\r\nHost: localhost\r\n\r\n", 400, "bogus HTTP/1.99"),
            (b"GET / HTTP/1.1\r\n\r\n", 400, "missing Host on HTTP/1.1"),
            (b"GET / HTTP/1.1\r\nHost: a\r\nHost: b\r\n\r\n", 400, "duplicate Host"),
            (b"GET / HTTP/1.1\r\nHost: a\r\nContent-Length: 0\r\nContent-Length: 0\r\n\r\n", 400, "duplicate CL"),
            (b"POST / HTTP/1.1\r\nHost: a\r\nContent-Length: +5\r\n\r\n12345", 400, "signed CL"),
            (b"POST / HTTP/1.1\r\nHost: a\r\nContent-Length: 1048577\r\n\r\n", 413, "body too large"),
            (b"POST / HTTP/1.1\r\nHost: a\r\nTransfer-Encoding: chunked\r\nContent-Length: 0\r\n\r\n", 400, "TE+CL smuggling"),
            (b"POST / HTTP/1.1\r\nHost: a\r\nTransfer-Encoding: chunked\r\nTransfer-Encoding: chunked\r\n\r\n", 400, "duplicate TE"),
            (b"POST / HTTP/1.1\r\nHost: a\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n", 501, "unsupported chunked TE"),
            (b"POST / HTTP/1.1\r\nHost: a\r\nTransfer-Encoding: xchunked\r\n\r\n", 400, "invalid TE"),
        ];
        for (raw, want_status, label) in cases {
            let err = parse_http_request_strict(raw).unwrap_err();
            assert_eq!(err.status, *want_status, "{label}: got {err:?}");
        }

        // Too many headers (> 64) -> 431.
        let mut many = String::from("GET / HTTP/1.1\r\nHost: localhost\r\n");
        for i in 0..MAX_REQUEST_HEADERS {
            many.push_str(&format!("X-H-{i}: v\r\n"));
        }
        many.push_str("\r\n");
        assert_eq!(parse_http_request_strict(many.as_bytes()).unwrap_err().status, 431);

        // Oversized head (> 16 KiB) -> 431.
        let big_head = format!(
            "GET / HTTP/1.1\r\nHost: localhost\r\nX-Big: {}\r\n\r\n",
            "a".repeat(MAX_REQUEST_HEAD)
        );
        assert_eq!(parse_http_request_strict(big_head.as_bytes()).unwrap_err().status, 431);

        // Query parameter pollution & control char rejection.
        assert!(parse_query_strict("action=down&action=up").is_err());
        assert!(parse_query_strict("title=hi%0d%0aSet-Cookie:evil").is_err());
        assert!(parse_query_strict("title=hi%00").is_err());
        assert!(parse_query_strict("title=bad%2").is_err());

        // JSON escaping round-trips cleanly and response header CRLF is stripped.
        let tricky = "quote\"slash\\cr\rlf\nnul\0esc\x1b";
        let err_resp = json_error(503, tricky).with("X-Test", "ok\r\nInjected: yes");
        let parsed = rpc::json::parse(&err_resp.body).unwrap();
        assert_eq!(parsed.get("error").and_then(|v| v.as_str()), Some(tricky));
        let wire = String::from_utf8(encode_response(&err_resp)).unwrap();
        assert!(wire.starts_with("HTTP/1.1 503 Service Unavailable\r\n"));
        assert!(!wire.contains("\r\nInjected:"));
        assert!(wire.contains("Connection: close\r\n"));
        assert!(wire.contains("X-Content-Type-Options: nosniff\r\n"));
    }

    fn test_state_handle() -> StateHandle {
        let token = SecretToken::from_bytes(TEST_TOKEN.as_bytes().to_vec()).unwrap();
        StateHandle::spawn(DaemonInit {
            vpn_iface: String::from("wg0"),
            vpn_region: String::from("nl-ams-01"),
            downloads_root: String::from("/srv/media/downloads"),
            token,
            start_tunnel_up: false,
        })
        .unwrap()
    }

    #[test]
    fn concurrent_slow_client_does_not_stall_and_deadline_enforces() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let state = test_state_handle();
        let limiter = Arc::new(ConnLimiter::new(MAX_CONCURRENT_CONNS));
        let deadline = Duration::from_millis(300);

        let srv_state = state.clone();
        let srv_limiter = Arc::clone(&limiter);
        let srv = thread::spawn(move || {
            for _ in 0..2 {
                let (stream, _) = listener.accept().unwrap();
                dispatch_connection(stream, &srv_state, &srv_limiter, deadline);
            }
        });

        // Slowloris client drips bytes faster than a naive per-read timeout would reset.
        let mut slow = TcpStream::connect(addr).unwrap();
        slow.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
        slow.write_all(b"GET / HTTP/1.1\r\n").unwrap();
        let slow_handle = thread::spawn(move || {
            for _ in 0..8 {
                if slow.write_all(b"X").is_err() {
                    break;
                }
                thread::sleep(Duration::from_millis(60));
            }
            let mut reply = Vec::new();
            let _ = slow.read_to_end(&mut reply);
            String::from_utf8_lossy(&reply).into_owned()
        });

        // Fast client runs concurrently and must finish well before the slow client times out.
        let t0 = Instant::now();
        let mut fast = TcpStream::connect(addr).unwrap();
        fast.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
        fast.write_all(b"GET / HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
            .unwrap();
        let mut fast_reply = Vec::new();
        fast.read_to_end(&mut fast_reply).unwrap();
        let elapsed = t0.elapsed();

        assert!(
            String::from_utf8_lossy(&fast_reply).starts_with("HTTP/1.1 200 OK\r\n"),
            "fast client failed: {}",
            String::from_utf8_lossy(&fast_reply)
        );
        assert!(
            elapsed < Duration::from_millis(250),
            "fast client stalled behind slow client: {elapsed:?}"
        );

        let slow_reply = slow_handle.join().unwrap();
        assert!(
            slow_reply.starts_with("HTTP/1.1 408 Request Timeout\r\n"),
            "expected 408 on Slowloris client, got: {slow_reply:?}"
        );
        srv.join().unwrap();

        // Wait briefly for detached worker thread permit drop.
        let wait_deadline = Instant::now() + Duration::from_secs(1);
        while limiter.active_count() > 0 && Instant::now() < wait_deadline {
            thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(limiter.active_count(), 0);
    }

    #[test]
    fn conn_limiter_saturation_returns_503_and_recovers_on_drop() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let state = test_state_handle();
        let limiter = ConnLimiter::new(2);

        let p1 = limiter.try_acquire().unwrap();
        let p2 = limiter.try_acquire().unwrap();
        assert!(limiter.try_acquire().is_none());

        // Saturated server immediately answers 503 without spawning a thread.
        let mut c1 = TcpStream::connect(addr).unwrap();
        let (s1, _) = listener.accept().unwrap();
        dispatch_connection(s1, &state, &limiter, READ_DEADLINE);
        let mut buf1 = Vec::new();
        c1.read_to_end(&mut buf1).unwrap();
        let txt1 = String::from_utf8_lossy(&buf1);
        assert!(txt1.starts_with("HTTP/1.1 503 Service Unavailable\r\n"), "{txt1}");
        assert!(txt1.contains("Retry-After: 1\r\n"), "{txt1}");

        // Panic while holding a permit still releases it via RAII Drop.
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _p = p1;
            panic!("boom");
        }));
        assert!(res.is_err());
        drop(p2);
        assert_eq!(limiter.active_count(), 0);

        // Next request succeeds.
        let mut c2 = TcpStream::connect(addr).unwrap();
        c2.write_all(b"GET / HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
            .unwrap();
        let (s2, _) = listener.accept().unwrap();
        serve_stream(s2, &state, READ_DEADLINE);
        let mut buf2 = Vec::new();
        c2.read_to_end(&mut buf2).unwrap();
        assert!(String::from_utf8_lossy(&buf2).starts_with("HTTP/1.1 200 OK\r\n"));
    }

    #[test]
    fn unavailable_state_actor_returns_503_gracefully() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();

        // Simulate a panicked/exited state actor thread (disconnected channel).
        let (tx, rx) = mpsc::sync_channel::<StateJob>(1);
        drop(rx);
        let dead_state = StateHandle { tx };

        let mut client = TcpStream::connect(addr).unwrap();
        client
            .write_all(b"GET / HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
            .unwrap();
        let (server, _) = listener.accept().unwrap();
        serve_stream(server, &dead_state, READ_DEADLINE);

        let mut reply = Vec::new();
        client.read_to_end(&mut reply).unwrap();
        assert!(
            String::from_utf8_lossy(&reply).starts_with("HTTP/1.1 503 Service Unavailable\r\n")
        );

        // Simulate an in-flight panic where the job is received and `reply` sender drops.
        let (tx2, rx2) = mpsc::sync_channel::<StateJob>(1);
        let panic_state = StateHandle { tx: tx2 };
        let actor = thread::spawn(move || {
            let job = rx2.recv().unwrap();
            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let _job = job;
                panic!("simulated actor panic");
            }));
        });
        let mut client2 = TcpStream::connect(addr).unwrap();
        client2
            .write_all(b"GET / HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
            .unwrap();
        let (server2, _) = listener.accept().unwrap();
        serve_stream(server2, &panic_state, READ_DEADLINE);
        actor.join().unwrap();

        let mut reply2 = Vec::new();
        client2.read_to_end(&mut reply2).unwrap();
        assert!(
            String::from_utf8_lossy(&reply2).starts_with("HTTP/1.1 503 Service Unavailable\r\n")
        );
    }

    #[test]
    fn cli_bind_defaults_to_loopback_and_rejects_wildcard_without_opt_in() {
        let def = parse_cli_args(Vec::<String>::new()).unwrap();
        assert!(def.bind_addr.ip().is_loopback());
        assert_eq!(def.bind_addr.to_string(), DEFAULT_BIND_ADDR);

        assert!(parse_cli_args(vec![String::from("--bind"), String::from("0.0.0.0:8085")]).is_err());
        assert!(parse_cli_args(vec![String::from("--bind"), String::from("[::]:8085")]).is_err());
        assert!(parse_cli_args(vec![String::from("--bind")]).is_err());
        assert!(parse_cli_args(vec![String::from("--bind"), String::from("not-an-addr")]).is_err());

        let opt_in = parse_cli_args(vec![
            String::from("--bind"),
            String::from("0.0.0.0:8085"),
            String::from("--allow-non-loopback"),
        ])
        .unwrap();
        assert_eq!(opt_in.bind_addr.to_string(), "0.0.0.0:8085");
    }
}
