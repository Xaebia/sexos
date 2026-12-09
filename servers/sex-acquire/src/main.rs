// SPDX-License-Identifier: GPL-3.0-only
//! **Swingers (`sex-acquire-server`)**: Runnable Unified Acquisition Daemon.
//!
//! Serves over HTTP/1.1:
//! - `/` & `/ui`: Embedded zero-CDN Swingers dark-mode WebUI
//! - `/api/v2/...`: qBittorrent WebAPI v2 compatibility router
//! - `/api/acquire/...`: Unified *Arr, Prowlarr, Seerr, Bazarr, and `sexnet/vpn_policy`
//!   fail-closed kill-switch guard REST + SSE endpoints

use std::collections::BTreeMap;
#[cfg(target_os = "hermit")]
use sex_std as _;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use sex_acquire::{
    render_webui_response, AcquireEngine, EgressBlockedReason, EpisodeEntry, IndexerClient,
    IndexerEndpoint, IndexerProtocol, KillSwitch, LibraryItemKind, MediaKind, MultipassRole,
    MultipassUser, ProtocolQuery, ProtocolSearchMode, RequestMediaType, RequestPortal,
    RequestPortalError, SubmitRequestParams, SubtitleEngine, SubtitleProviderConfig, TunnelState,
    VpnGuard,
};
use sex_torrent::rpc::{self, Json, Request, Response};
use sex_torrent::{Ip, Millis};

/// Shared daemon state protected by a mutex across HTTP worker threads.
pub struct DaemonState {
    pub engine: AcquireEngine,
    pub indexer_client: IndexerClient,
    pub portal: RequestPortal,
    pub subtitles: SubtitleEngine,
}

impl DaemonState {
    pub fn new(vpn_interface: &str, vpn_region: &str, downloads_root: &str) -> Self {
        // Fail-closed strict VPN kill-switch guard (mirrors `servers/sexnet/src/vpn_policy.rs`).
        let vpn = VpnGuard::strict(vpn_interface, vpn_region);
        let mut engine = AcquireEngine::new(vpn, downloads_root);

        // Seed default Multipass users so Seerr role quotas work out-of-the-box.
        let mut portal = RequestPortal::new();
        portal.register_user(MultipassUser::new(
            "mp-admin",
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

        Self {
            engine,
            indexer_client,
            portal,
            subtitles,
        }
    }

    /// Dispatches an incoming HTTP/1.1 [`Request`] to WebUI, qBittorrent v2, or `/api/acquire/...`.
    pub fn handle_request(&mut self, req: &Request, now: Millis) -> Response {
        if req.path == "/" || req.path == "/ui" || req.path == "/index.html" {
            return render_webui_response();
        }
        if req.path.starts_with("/api/v2/") {
            return self.engine.qb.handle_request(req, &self.engine.vpn, now);
        }

        match (req.method.as_str(), req.path.as_str()) {
            ("GET", "/api/acquire/status") => self.handle_status(now),
            ("POST", "/api/acquire/vpn/tunnel") => self.handle_vpn_tunnel(req, now),
            ("GET", "/api/acquire/indexers") => self.handle_indexers_list(now),
            ("POST", "/api/acquire/indexers/search") => self.handle_indexers_search(req, now),
            ("GET", "/api/acquire/library") => self.handle_library_list(),
            ("GET", "/api/acquire/requests") => self.handle_requests_list(now),
            ("POST", "/api/acquire/requests") => self.handle_requests_submit(req, now),
            ("POST", "/api/acquire/requests/approve") => self.handle_requests_approve(req, now),
            ("POST", "/api/acquire/requests/deny") => self.handle_requests_deny(req, now),
            ("GET", "/api/acquire/requests/events") => self.handle_requests_sse(),
            ("GET", "/api/acquire/subtitles") => self.handle_subtitles_list(),
            ("GET", "/api/acquire/profiles") => self.handle_profiles_list(),
            _ => json_error(404, "not found"),
        }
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
            ("active_torrents", Json::from(self.engine.qb.session.len() as u64)),
        ]);
        json_ok(body)
    }

    fn handle_vpn_tunnel(&mut self, req: &Request, now: Millis) -> Response {
        let params = parse_query(&req.query);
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
                self.engine.vpn.switch_region(region, None);
            }
            _ => return json_error(400, "invalid action (expected up|down|heartbeat|switch_region)"),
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
        let params = parse_query(&req.query);
        let mode = match params.get("mode").map(|s| s.as_str()).unwrap_or("search") {
            "tv" | "tvsearch" => ProtocolSearchMode::TvSearch,
            "movie" => ProtocolSearchMode::Movie,
            "music" => ProtocolSearchMode::Music,
            "book" => ProtocolSearchMode::Book,
            _ => ProtocolSearchMode::Search,
        };
        let query = ProtocolQuery {
            mode,
            q: params.get("q").cloned().filter(|s| !s.is_empty()),
            tvdb_id: params.get("tvdbid").and_then(|s| s.parse().ok()),
            tmdb_id: params.get("tmdbid").and_then(|s| s.parse().ok()),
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
        let params = parse_query(&req.query);
        let user_id = params
            .get("user")
            .cloned()
            .unwrap_or_else(|| String::from("mp-alice"));
        let title = match params.get("title").filter(|s| !s.trim().is_empty()) {
            Some(t) => t.clone(),
            None => return json_error(400, "missing title"),
        };
        let year = params.get("year").and_then(|s| s.parse::<u16>().ok());
        let is_4k = params.get("is_4k").is_some_and(|v| v == "true" || v == "1");
        let media = match params.get("kind").map(|s| s.as_str()).unwrap_or("movie") {
            "tv" => RequestMediaType::TvSeason { seasons: vec![1] },
            "music" => RequestMediaType::MusicAlbum,
            "book" => RequestMediaType::Book,
            _ => RequestMediaType::Movie,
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

    fn handle_requests_approve(&mut self, req: &Request, now: Millis) -> Response {
        let params = parse_query(&req.query);
        let Some(id) = params.get("id").and_then(|s| s.parse::<u64>().ok()) else {
            return json_error(400, "missing id");
        };
        let approver = params
            .get("approver")
            .map(|s| s.as_str())
            .unwrap_or("mp-admin");
        match self.portal.approve(id, approver, None, now) {
            Ok(updated) => json_ok(updated.to_json()),
            Err(err) => json_error(400, portal_error_str(&err)),
        }
    }

    fn handle_requests_deny(&mut self, req: &Request, now: Millis) -> Response {
        let params = parse_query(&req.query);
        let Some(id) = params.get("id").and_then(|s| s.parse::<u64>().ok()) else {
            return json_error(400, "missing id");
        };
        let approver = params
            .get("approver")
            .map(|s| s.as_str())
            .unwrap_or("mp-admin");
        let reason = params
            .get("reason")
            .map(|s| s.as_str())
            .unwrap_or("denied by moderator");
        match self.portal.deny(id, approver, reason, now) {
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
                    ("target_sidecar_path", Json::from(j.target_sidecar_path.as_str())),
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
            ("blocklist_count", Json::from(self.engine.blocklist.len() as u64)),
        ]))
    }
}

fn now_millis() -> Millis {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as Millis)
        .unwrap_or(0)
}

fn json_ok(val: Json) -> Response {
    Response::new(200, "application/json", val.encode().into_bytes())
}

fn json_error(status: u16, msg: &str) -> Response {
    let body = Json::obj([("error", Json::from(msg))]).encode();
    Response::new(status, "application/json", body.into_bytes())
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

fn parse_query(qs: &str) -> BTreeMap<String, String> {
    let mut map = BTreeMap::new();
    for pair in qs.split('&') {
        if pair.is_empty() {
            continue;
        }
        let (k, v) = pair.split_once('=').unwrap_or((pair, ""));
        map.insert(percent_decode(k), percent_decode(v));
    }
    map
}

fn percent_decode(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'+' {
            out.push(b' ');
            i += 1;
        } else if bytes[i] == b'%' && i + 2 < bytes.len() {
            if let (Some(hi), Some(lo)) = (hex_val(bytes[i + 1]), hex_val(bytes[i + 2])) {
                out.push((hi << 4) | lo);
                i += 3;
                continue;
            }
            out.push(bytes[i]);
            i += 1;
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn handle_client(mut stream: TcpStream, state: &mut DaemonState) {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
    let mut buf = vec![0u8; 64 * 1024];
    let n = match stream.read(&mut buf) {
        Ok(0) | Err(_) => return,
        Ok(n) => n,
    };
    let resp = match rpc::parse_request(&buf[..n]) {
        Ok((req, _)) => state.handle_request(&req, now_millis()),
        Err(_) => json_error(400, "malformed HTTP request"),
    };
    let _ = stream.write_all(&resp.to_bytes());
    let _ = stream.flush();
}

fn main() {
    let mut bind_addr = String::from("127.0.0.1:8085");
    let mut vpn_iface = String::from("wg0");
    let mut vpn_region = String::from("nl-ams-01");
    let mut downloads_root = String::from("/srv/media/downloads");
    let mut start_tunnel_up = false;

    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--bind" => {
                if let Some(v) = args.next() {
                    bind_addr = v;
                }
            }
            "--vpn-interface" => {
                if let Some(v) = args.next() {
                    vpn_iface = v;
                }
            }
            "--vpn-region" => {
                if let Some(v) = args.next() {
                    vpn_region = v;
                }
            }
            "--downloads-root" => {
                if let Some(v) = args.next() {
                    downloads_root = v;
                }
            }
            "--vpn-up" => start_tunnel_up = true,
            _ => {}
        }
    }

    let mut state = DaemonState::new(&vpn_iface, &vpn_region, &downloads_root);
    if start_tunnel_up {
        state.engine.vpn.mark_tunnel_up(now_millis());
    }

    let listener = TcpListener::bind(&bind_addr).expect("failed to bind sex-acquire listener");
    eprintln!(
        "Swingers (sex-acquire) listening on http://{} [VPN KillSwitch::Strict iface={} region={}]",
        bind_addr, vpn_iface, vpn_region
    );

    for stream in listener.incoming().flatten() {
        handle_client(stream, &mut state);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn req(raw: &str) -> Request {
        rpc::parse_request(raw.as_bytes()).unwrap().0
    }

    #[test]
    fn daemon_routes_webui_qb_v2_fail_closed_vpn_and_seerr_api() {
        let mut st = DaemonState::new("wg0", "nl-ams-01", "/srv/media/downloads");

        // 1. Embedded Swingers WebUI at `/`.
        let ui = st.handle_request(&req("GET / HTTP/1.1\r\nHost: localhost\r\n\r\n"), 1_000);
        assert_eq!(ui.status, 200);
        assert!(String::from_utf8_lossy(&ui.body).contains("Swingers"));

        // 2. qBittorrent WebAPI v2 version endpoint.
        let ver = st.handle_request(
            &req("GET /api/v2/app/webapiVersion HTTP/1.1\r\nHost: localhost\r\n\r\n"),
            1_000,
        );
        assert_eq!(ver.status, 200);

        // 3. Fail-closed VPN kill-switch blocks indexer search while tunnel is DOWN.
        let blocked = st.handle_request(
            &req("POST /api/acquire/indexers/search?mode=movie&q=Dune HTTP/1.1\r\nHost: localhost\r\n\r\n"),
            2_000,
        );
        assert_eq!(blocked.status, 503);

        // 4. Bring tunnel UP -> indexer fan-out succeeds.
        let up = st.handle_request(
            &req("POST /api/acquire/vpn/tunnel?action=up HTTP/1.1\r\nHost: localhost\r\n\r\n"),
            2_500,
        );
        assert_eq!(up.status, 200);
        let search = st.handle_request(
            &req("POST /api/acquire/indexers/search?mode=movie&q=Dune HTTP/1.1\r\nHost: localhost\r\n\r\n"),
            3_000,
        );
        assert_eq!(search.status, 200);
        assert!(String::from_utf8_lossy(&search.body).contains("Prowlarr-Torznab"));

        // 5. Seerr request submission & SSE event stream.
        let sub = st.handle_request(
            &req("POST /api/acquire/requests?user=mp-bob&kind=movie&title=Dune&year=2024 HTTP/1.1\r\nHost: localhost\r\n\r\n"),
            3_500,
        );
        assert_eq!(sub.status, 200);
        assert!(String::from_utf8_lossy(&sub.body).contains("\"status\":\"approved\""));

        let sse = st.handle_request(
            &req("GET /api/acquire/requests/events HTTP/1.1\r\nHost: localhost\r\n\r\n"),
            4_000,
        );
        assert_eq!(sse.status, 200);
        assert!(String::from_utf8_lossy(&sse.body).contains("event: request.auto_approved"));
    }
}
