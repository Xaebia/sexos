// SPDX-License-Identifier: GPL-3.0-only
//! qBittorrent WebAPI v2 compatibility router bridged directly to `sex_torrent::session::Session`.
//!
//! Allows existing mobile/desktop clients (`qui`, Flood, VueTorrent, Sonarr/Radarr,
//! LunaSea, nzb360) to drive `sex-acquire` over `sex-http` / `sex-io-ring` with zero
//! external JSON or HTTP parser dependencies (reusing `sex_torrent::rpc::{Request,
//! Response, parse_request, Json, ct_eq}` and `sex_torrent::magnet::Magnet`).

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use sex_torrent::magnet::Magnet;
use sex_torrent::rpc::{self, HttpError, Json, Request, Response};
use sex_torrent::session::{
    Session, SessionAction, SessionConfig, Torrent, TorrentKey, TorrentParams, TorrentState,
};
use sex_torrent::{from_hex, to_hex, Millis, PeerId};

use crate::vpn_guard::VpnGuard;

/// Reported qBittorrent application version.
pub const QB_APP_VERSION: &str = "v4.6.7";
/// Reported qBittorrent WebAPI v2 version.
pub const QB_WEBAPI_VERSION: &str = "2.9.3";

/// Category definition returned by `/api/v2/torrents/categories`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CategorySpec {
    pub name: String,
    pub save_path: String,
}

/// Per-torrent acquisition metadata held alongside `sex_torrent::session::Session`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TorrentMeta {
    pub hash: TorrentKey,
    pub name: String,
    pub category: String,
    pub tags: Vec<String>,
    pub save_path: String,
    pub magnet_uri: String,
    pub total_size: u64,
    pub added_on: i64,
    pub completion_on: i64,
    pub completed: bool,
}

/// Record of a torrent deletion request (used by the host to unlink files if `delete_files`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeleteRecord {
    pub hash: TorrentKey,
    pub save_path: String,
    pub delete_files: bool,
}

/// Optional authentication settings for the WebAPI v2 router.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct QbAuthConfig {
    pub username: Option<String>,
    pub password: Option<String>,
    pub session_cookie: String,
}

/// qBittorrent WebAPI v2 router owning a [`sex_torrent::session::Session`].
pub struct QbApiRouter {
    pub session: Session,
    pub default_save_path: String,
    pub dl_rate_limit: u64,
    pub up_rate_limit: u64,
    pub dht_nodes: u64,
    pub auth: QbAuthConfig,
    peer_id_seed: u64,
    meta: BTreeMap<TorrentKey, TorrentMeta>,
    categories: BTreeMap<String, CategorySpec>,
    pending_actions: Vec<SessionAction>,
    deleted: Vec<DeleteRecord>,
}

impl QbApiRouter {
    pub fn new(session_cfg: SessionConfig, default_save_path: &str) -> Self {
        let mut categories = BTreeMap::new();
        for (cat, sub) in [
            ("tv", "tv"),
            ("movies", "movies"),
            ("music", "music"),
            ("books", "books"),
        ] {
            categories.insert(
                String::from(cat),
                CategorySpec {
                    name: String::from(cat),
                    save_path: format!("{}/{}", default_save_path.trim_end_matches('/'), sub),
                },
            );
        }
        Self {
            session: Session::new(session_cfg),
            default_save_path: String::from(default_save_path),
            dl_rate_limit: 0,
            up_rate_limit: 0,
            dht_nodes: 0,
            auth: QbAuthConfig {
                username: None,
                password: None,
                session_cookie: String::from("sexos-acquire-sid-v1"),
            },
            peer_id_seed: 0x5e70_5a11_u64,
            meta: BTreeMap::new(),
            categories,
            pending_actions: Vec::new(),
            deleted: Vec::new(),
        }
    }

    pub fn set_credentials(&mut self, username: &str, password: &str) {
        self.auth.username = Some(String::from(username));
        self.auth.password = Some(String::from(password));
    }

    pub fn create_category(&mut self, name: &str, save_path: &str) {
        self.categories.insert(
            String::from(name),
            CategorySpec {
                name: String::from(name),
                save_path: String::from(save_path),
            },
        );
    }

    pub fn meta(&self, hash: &TorrentKey) -> Option<&TorrentMeta> {
        self.meta.get(hash)
    }

    pub fn all_meta(&self) -> impl Iterator<Item = &TorrentMeta> {
        self.meta.values()
    }

    /// Marks a torrent completed (used by tests and completion hooks).
    pub fn mark_completed(&mut self, hash: &TorrentKey, now_secs: i64) {
        if let Some(m) = self.meta.get_mut(hash) {
            m.completed = true;
            m.completion_on = now_secs;
        }
    }

    /// Drains queued [`SessionAction`]s produced by API mutations (pause/resume/add/delete).
    pub fn drain_actions(&mut self) -> Vec<SessionAction> {
        core::mem::take(&mut self.pending_actions)
    }

    /// Drains queued deletion records.
    pub fn drain_deletions(&mut self) -> Vec<DeleteRecord> {
        core::mem::take(&mut self.deleted)
    }

    fn next_peer_id(&mut self, anonymous: bool) -> PeerId {
        let mut s = self.peer_id_seed;
        let mut fill = |buf: &mut [u8]| {
            for b in buf.iter_mut() {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                *b = (s >> 56) as u8;
            }
        };
        let id = PeerId::generate(anonymous, &mut fill);
        self.peer_id_seed = s;
        id
    }

    /// Adds a magnet URI directly into `self.session` and records its acquisition metadata.
    pub fn add_magnet(
        &mut self,
        magnet_uri: &str,
        category: Option<&str>,
        tags: Vec<String>,
        save_path: Option<&str>,
        paused: bool,
        vpn: &VpnGuard,
        now: Millis,
    ) -> Result<TorrentKey, &'static str> {
        let magnet = Magnet::parse(magnet_uri).map_err(|_| "invalid magnet uri")?;
        let key = magnet.info_hashes.wire();
        if self.session.get(&key).is_some() {
            return Ok(key);
        }

        let anonymous = vpn.anonymous_policy().enabled;
        let peer_id = self.next_peer_id(anonymous);
        let mut params = TorrentParams::new(magnet.info_hashes, peer_id);
        params.paused = paused;
        params.config.anonymous = anonymous;
        params.config.pex = vpn.anonymous_policy().pex_allowed();

        let torrent = Torrent::new(params, now);
        if let Some(acts) = self.session.add(torrent, now) {
            self.pending_actions.extend(acts);
        }

        let cat = category.unwrap_or("").trim();
        let resolved_save = save_path
            .filter(|s| !s.is_empty())
            .map(String::from)
            .or_else(|| self.categories.get(cat).map(|c| c.save_path.clone()))
            .unwrap_or_else(|| self.default_save_path.clone());

        let name = magnet
            .display_name
            .unwrap_or_else(|| to_hex(&key));

        self.meta.insert(
            key,
            TorrentMeta {
                hash: key,
                name,
                category: String::from(cat),
                tags,
                save_path: resolved_save,
                magnet_uri: String::from(magnet_uri),
                total_size: magnet.exact_length.unwrap_or(0),
                added_on: (now / 1000) as i64,
                completion_on: -1,
                completed: false,
            },
        );
        Ok(key)
    }

    /// Parses raw HTTP/1.1 bytes via `sex_torrent::rpc::parse_request` and dispatches
    /// the qBittorrent WebAPI v2 request.
    pub fn handle_http(
        &mut self,
        raw: &[u8],
        vpn: &VpnGuard,
        now: Millis,
    ) -> Result<(Response, usize), HttpError> {
        let (req, used) = rpc::parse_request(raw)?;
        let resp = self.handle_request(&req, vpn, now);
        Ok((resp, used))
    }

    fn is_authorized(&self, req: &Request) -> bool {
        let (Some(_user), Some(_pass)) = (&self.auth.username, &self.auth.password) else {
            return true;
        };
        if let Some(cookie) = req.header("Cookie") {
            let expected = format!("SID={}", self.auth.session_cookie);
            for part in cookie.split(';') {
                if rpc::ct_eq(part.trim().as_bytes(), expected.as_bytes()) {
                    return true;
                }
            }
        }
        false
    }

    /// Dispatches a parsed [`sex_torrent::rpc::Request`] to the matching `/api/v2/...` handler.
    pub fn handle_request(&mut self, req: &Request, vpn: &VpnGuard, now: Millis) -> Response {
        if req.path == "/api/v2/auth/login" {
            return self.handle_login(req);
        }
        if !self.is_authorized(req) {
            return Response::new(403, "text/plain; charset=UTF-8", b"Forbidden".to_vec());
        }

        match req.path.as_str() {
            "/api/v2/app/version" => {
                Response::new(200, "text/plain; charset=UTF-8", QB_APP_VERSION.as_bytes().to_vec())
            }
            "/api/v2/app/webapiVersion" => Response::new(
                200,
                "text/plain; charset=UTF-8",
                QB_WEBAPI_VERSION.as_bytes().to_vec(),
            ),
            "/api/v2/transfer/info" => self.handle_transfer_info(vpn, now),
            "/api/v2/torrents/info" => self.handle_torrents_info(req, now),
            "/api/v2/torrents/add" => self.handle_torrents_add(req, vpn, now),
            "/api/v2/torrents/pause" | "/api/v2/torrents/stop" => {
                self.handle_torrents_pause(req, now)
            }
            "/api/v2/torrents/resume" | "/api/v2/torrents/start" => {
                self.handle_torrents_resume(req, now)
            }
            "/api/v2/torrents/delete" => self.handle_torrents_delete(req, now),
            "/api/v2/torrents/categories" => self.handle_categories(),
            "/api/v2/torrents/createCategory" => self.handle_create_category(req),
            "/api/v2/torrents/setCategory" => self.handle_set_category(req),
            _ => Response::new(404, "text/plain; charset=UTF-8", b"Not Found".to_vec()),
        }
    }

    fn handle_login(&self, req: &Request) -> Response {
        let params = parse_params(req);
        let u = params.get("username").map(|s| s.as_str()).unwrap_or("");
        let p = params.get("password").map(|s| s.as_str()).unwrap_or("");
        let ok = match (&self.auth.username, &self.auth.password) {
            (Some(eu), Some(ep)) => {
                rpc::ct_eq(u.as_bytes(), eu.as_bytes()) && rpc::ct_eq(p.as_bytes(), ep.as_bytes())
            }
            _ => true,
        };
        if ok {
            Response::new(200, "text/plain; charset=UTF-8", b"Ok.".to_vec())
                .with("Set-Cookie", &format!("SID={}; HttpOnly; Path=/", self.auth.session_cookie))
        } else {
            Response::new(200, "text/plain; charset=UTF-8", b"Fails.".to_vec())
        }
    }

    fn handle_transfer_info(&self, vpn: &VpnGuard, now: Millis) -> Response {
        let mut dl_speed = 0u64;
        let mut up_speed = 0u64;
        let mut dl_data = 0u64;
        let mut up_data = 0u64;
        for key in self.session.keys() {
            if let Some(t) = self.session.get(key) {
                let st = t.stats(now);
                dl_speed = dl_speed.saturating_add(st.download_rate);
                up_speed = up_speed.saturating_add(st.upload_rate);
                dl_data = dl_data.saturating_add(st.downloaded);
                up_data = up_data.saturating_add(st.uploaded);
            }
        }
        let body = Json::obj([
            ("dl_info_speed", Json::from(dl_speed)),
            ("dl_info_data", Json::from(dl_data)),
            ("up_info_speed", Json::from(up_speed)),
            ("up_info_data", Json::from(up_data)),
            ("dl_rate_limit", Json::from(self.dl_rate_limit)),
            ("up_rate_limit", Json::from(self.up_rate_limit)),
            ("dht_nodes", Json::from(self.dht_nodes)),
            ("connection_status", Json::from(vpn.qb_connection_status(now))),
        ])
        .encode();
        Response::new(200, "application/json", body.into_bytes())
    }

    fn handle_torrents_info(&self, req: &Request, now: Millis) -> Response {
        let params = parse_query(&req.query);
        let filter = params.get("filter").map(|s| s.as_str());
        let category_filter = params.get("category").map(|s| s.as_str());
        let tag_filter = params.get("tag").map(|s| s.as_str());
        let hashes_filter: Option<Vec<String>> = params.get("hashes").map(|h| {
            h.split('|')
                .filter(|s| !s.is_empty())
                .map(|s| s.to_ascii_lowercase())
                .collect()
        });

        let mut items = Vec::new();
        for key in self.session.keys() {
            let Some(t) = self.session.get(key) else {
                continue;
            };
            let hash_hex = to_hex(key);
            if let Some(ref wanted) = hashes_filter {
                if !wanted.iter().any(|w| w == &hash_hex) {
                    continue;
                }
            }
            let meta = self.meta.get(key);
            let cat = meta.map(|m| m.category.as_str()).unwrap_or("");
            if let Some(cf) = category_filter {
                if cat != cf {
                    continue;
                }
            }
            if let Some(tf) = tag_filter {
                if !meta.is_some_and(|m| m.tags.iter().any(|x| x == tf)) {
                    continue;
                }
            }

            let st = t.stats(now);
            let completed = meta.is_some_and(|m| m.completed) || st.state == TorrentState::Seeding;
            let qb_state = map_qb_state(st.state, st.download_rate, st.upload_rate, completed);
            if let Some(f) = filter {
                if !matches_filter(f, st.state, completed) {
                    continue;
                }
            }

            let progress = if completed {
                1.0
            } else {
                (st.progress_ppm as f64) / 1_000_000.0
            };
            let ratio = (st.ratio_milli as f64) / 1000.0;
            let eta = st.eta_secs.map(|e| e as i64).unwrap_or(8_640_000);
            let size = meta.map(|m| m.total_size).unwrap_or(0);
            let name = meta.map(|m| m.name.as_str()).unwrap_or(hash_hex.as_str());
            let save_path = meta
                .map(|m| m.save_path.as_str())
                .unwrap_or(self.default_save_path.as_str());
            let tags_str = meta.map(|m| m.tags.join(", ")).unwrap_or_default();
            let added_on = meta.map(|m| m.added_on).unwrap_or(0);
            let completion_on = meta.map(|m| m.completion_on).unwrap_or(-1);

            items.push(Json::obj([
                ("hash", Json::from(hash_hex.as_str())),
                ("name", Json::from(name)),
                ("size", Json::from(size)),
                ("progress", Json::from(progress)),
                ("dlspeed", Json::from(st.download_rate)),
                ("upspeed", Json::from(st.upload_rate)),
                ("num_seeds", Json::from(st.seeds as u64)),
                ("num_leechs", Json::from(st.peers.saturating_sub(st.seeds) as u64)),
                ("state", Json::from(qb_state)),
                ("eta", Json::from(eta)),
                ("ratio", Json::from(ratio)),
                ("category", Json::from(cat)),
                ("tags", Json::from(tags_str.as_str())),
                ("save_path", Json::from(save_path)),
                ("added_on", Json::from(added_on)),
                ("completion_on", Json::from(completion_on)),
                ("amount_left", Json::from(st.left)),
                ("downloaded", Json::from(st.downloaded)),
                ("uploaded", Json::from(st.uploaded)),
            ]));
        }

        let body = Json::Arr(items).encode();
        Response::new(200, "application/json", body.into_bytes())
    }

    fn handle_torrents_add(&mut self, req: &Request, vpn: &VpnGuard, now: Millis) -> Response {
        let params = parse_params(req);
        let Some(urls) = params.get("urls") else {
            return Response::new(400, "text/plain; charset=UTF-8", b"Fails.".to_vec());
        };
        let category = params.get("category").map(|s| s.as_str());
        let save_path = params.get("savepath").map(|s| s.as_str());
        let paused = params
            .get("paused")
            .or_else(|| params.get("stopped"))
            .is_some_and(|v| v.eq_ignore_ascii_case("true") || v == "1");
        let tags: Vec<String> = params
            .get("tags")
            .map(|t| {
                t.split(',')
                    .map(|s| String::from(s.trim()))
                    .filter(|s| !s.is_empty())
                    .collect()
            })
            .unwrap_or_default();

        let mut added_any = false;
        for line in urls.lines() {
            let uri = line.trim();
            if uri.is_empty() {
                continue;
            }
            if self
                .add_magnet(uri, category, tags.clone(), save_path, paused, vpn, now)
                .is_ok()
            {
                added_any = true;
            }
        }

        if added_any {
            Response::new(200, "text/plain; charset=UTF-8", b"Ok.".to_vec())
        } else {
            Response::new(415, "text/plain; charset=UTF-8", b"Fails.".to_vec())
        }
    }

    fn resolve_target_hashes(&self, hashes_param: &str) -> Vec<TorrentKey> {
        let trimmed = hashes_param.trim();
        if trimmed.eq_ignore_ascii_case("all") {
            return self.session.keys().copied().collect();
        }
        trimmed
            .split('|')
            .filter_map(|h| from_hex::<20>(h.trim()))
            .filter(|k| self.session.get(k).is_some())
            .collect()
    }

    fn handle_torrents_pause(&mut self, req: &Request, now: Millis) -> Response {
        let params = parse_params(req);
        let Some(hashes) = params.get("hashes") else {
            return Response::new(400, "text/plain; charset=UTF-8", b"Missing hashes".to_vec());
        };
        let keys = self.resolve_target_hashes(hashes);
        for key in keys {
            let acts = self.session.with(&key, now, |t, now| t.pause(now));
            self.pending_actions.extend(acts);
        }
        Response::new(200, "text/plain; charset=UTF-8", Vec::new())
    }

    fn handle_torrents_resume(&mut self, req: &Request, now: Millis) -> Response {
        let params = parse_params(req);
        let Some(hashes) = params.get("hashes") else {
            return Response::new(400, "text/plain; charset=UTF-8", b"Missing hashes".to_vec());
        };
        let keys = self.resolve_target_hashes(hashes);
        for key in keys {
            let acts = self.session.with(&key, now, |t, now| t.resume(now));
            self.pending_actions.extend(acts);
        }
        Response::new(200, "text/plain; charset=UTF-8", Vec::new())
    }

    fn handle_torrents_delete(&mut self, req: &Request, now: Millis) -> Response {
        let params = parse_params(req);
        let Some(hashes) = params.get("hashes") else {
            return Response::new(400, "text/plain; charset=UTF-8", b"Missing hashes".to_vec());
        };
        let delete_files = params
            .get("deleteFiles")
            .is_some_and(|v| v.eq_ignore_ascii_case("true") || v == "1");
        let keys = self.resolve_target_hashes(hashes);
        for key in keys {
            let acts = self.session.remove(&key, now);
            self.pending_actions.extend(acts);
            let save_path = self
                .meta
                .remove(&key)
                .map(|m| m.save_path)
                .unwrap_or_else(|| self.default_save_path.clone());
            self.deleted.push(DeleteRecord {
                hash: key,
                save_path,
                delete_files,
            });
        }
        Response::new(200, "text/plain; charset=UTF-8", Vec::new())
    }

    fn handle_categories(&self) -> Response {
        let entries: Vec<(String, Json)> = self
            .categories
            .iter()
            .map(|(k, spec)| {
                (
                    k.clone(),
                    Json::obj([
                        ("name", Json::from(spec.name.as_str())),
                        ("savePath", Json::from(spec.save_path.as_str())),
                    ]),
                )
            })
            .collect();
        let body = Json::Obj(entries).encode();
        Response::new(200, "application/json", body.into_bytes())
    }

    fn handle_create_category(&mut self, req: &Request) -> Response {
        let params = parse_params(req);
        let Some(name) = params.get("category").filter(|s| !s.trim().is_empty()) else {
            return Response::new(400, "text/plain; charset=UTF-8", b"Category name empty".to_vec());
        };
        let save_path = params
            .get("savePath")
            .cloned()
            .unwrap_or_else(|| format!("{}/{}", self.default_save_path.trim_end_matches('/'), name));
        self.create_category(name.trim(), &save_path);
        Response::new(200, "text/plain; charset=UTF-8", Vec::new())
    }

    fn handle_set_category(&mut self, req: &Request) -> Response {
        let params = parse_params(req);
        let Some(hashes) = params.get("hashes") else {
            return Response::new(400, "text/plain; charset=UTF-8", b"Missing hashes".to_vec());
        };
        let cat = params.get("category").map(|s| s.as_str()).unwrap_or("");
        if !cat.is_empty() && !self.categories.contains_key(cat) {
            return Response::new(409, "text/plain; charset=UTF-8", b"Category does not exist".to_vec());
        }
        let keys = self.resolve_target_hashes(hashes);
        for key in keys {
            if let Some(m) = self.meta.get_mut(&key) {
                m.category = String::from(cat);
                if let Some(spec) = self.categories.get(cat) {
                    m.save_path = spec.save_path.clone();
                }
            }
        }
        Response::new(200, "text/plain; charset=UTF-8", Vec::new())
    }
}

fn map_qb_state(
    state: TorrentState,
    dl_rate: u64,
    up_rate: u64,
    completed: bool,
) -> &'static str {
    match state {
        TorrentState::Checking => {
            if completed {
                "checkingUP"
            } else {
                "checkingDL"
            }
        }
        TorrentState::DownloadingMetadata => "metaDL",
        TorrentState::Downloading => {
            if dl_rate > 0 {
                "downloading"
            } else {
                "stalledDL"
            }
        }
        TorrentState::Seeding => {
            if up_rate > 0 {
                "uploading"
            } else {
                "stalledUP"
            }
        }
        TorrentState::Paused => {
            if completed {
                "pausedUP"
            } else {
                "pausedDL"
            }
        }
        TorrentState::Queued => {
            if completed {
                "queuedUP"
            } else {
                "queuedDL"
            }
        }
        TorrentState::Error => "error",
    }
}

fn matches_filter(filter: &str, state: TorrentState, completed: bool) -> bool {
    match filter {
        "all" | "" => true,
        "downloading" => matches!(
            state,
            TorrentState::Downloading | TorrentState::DownloadingMetadata
        ),
        "seeding" | "completed" => completed || state == TorrentState::Seeding,
        "paused" | "stopped" => state == TorrentState::Paused,
        "active" => matches!(
            state,
            TorrentState::Downloading | TorrentState::Seeding | TorrentState::DownloadingMetadata
        ),
        "inactive" => matches!(state, TorrentState::Paused | TorrentState::Queued),
        "errored" => state == TorrentState::Error,
        _ => true,
    }
}

fn url_decode(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'+' => {
                out.push(b' ');
                i += 1;
            }
            b'%' if i + 2 < bytes.len() => {
                let hi = (bytes[i + 1] as char).to_digit(16);
                let lo = (bytes[i + 2] as char).to_digit(16);
                if let (Some(h), Some(l)) = (hi, lo) {
                    out.push((h * 16 + l) as u8);
                    i += 3;
                } else {
                    out.push(b'%');
                    i += 1;
                }
            }
            b => {
                out.push(b);
                i += 1;
            }
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn parse_query(q: &str) -> BTreeMap<String, String> {
    let mut map = BTreeMap::new();
    for pair in q.split('&').filter(|p| !p.is_empty()) {
        let (k, v) = pair.split_once('=').unwrap_or((pair, ""));
        map.insert(url_decode(k), url_decode(v));
    }
    map
}

fn parse_params(req: &Request) -> BTreeMap<String, String> {
    let mut map = parse_query(&req.query);
    if req.body.is_empty() {
        return map;
    }
    if let Some(ct) = req.header("Content-Type") {
        if let Some(b_pos) = ct.find("boundary=") {
            let boundary = ct[b_pos + 9..].trim().trim_matches('"');
            let delim = format!("--{}", boundary);
            if let Ok(body_str) = core::str::from_utf8(&req.body) {
                for part in body_str.split(&delim) {
                    let Some((head, val)) = part.split_once("\r\n\r\n") else {
                        continue;
                    };
                    if let Some(npos) = head.find("name=\"") {
                        let rest = &head[npos + 6..];
                        if let Some(end) = rest.find('"') {
                            let name = &rest[..end];
                            let value = val.trim_end_matches("\r\n").trim_end_matches("--");
                            map.insert(String::from(name), String::from(value));
                        }
                    }
                }
                return map;
            }
        }
    }
    if let Ok(body_str) = core::str::from_utf8(&req.body) {
        for (k, v) in parse_query(body_str) {
            map.insert(k, v);
        }
    }
    map
}

#[cfg(test)]
mod tests {
    use super::*;

    fn http_get(path: &str) -> Vec<u8> {
        format!("GET {} HTTP/1.1\r\nHost: localhost:8080\r\n\r\n", path).into_bytes()
    }

    fn http_post_form(path: &str, body: &str) -> Vec<u8> {
        format!(
            "POST {} HTTP/1.1\r\nHost: localhost:8080\r\nContent-Type: application/x-www-form-urlencoded\r\nContent-Length: {}\r\n\r\n{}",
            path,
            body.len(),
            body
        )
        .into_bytes()
    }

    #[test]
    fn qb_v2_version_transfer_categories_and_torrent_lifecycle() {
        let mut vpn = VpnGuard::strict("wg0", "nl-ams-01");
        vpn.mark_tunnel_up(1_000);
        let mut router = QbApiRouter::new(SessionConfig::default(), "/srv/media/downloads");

        // 1. Version endpoints.
        let (resp, _) = router.handle_http(&http_get("/api/v2/app/version"), &vpn, 1_500).unwrap();
        assert_eq!(resp.status, 200);
        assert_eq!(core::str::from_utf8(&resp.body).unwrap(), QB_APP_VERSION);

        let (resp, _) = router.handle_http(&http_get("/api/v2/app/webapiVersion"), &vpn, 1_500).unwrap();
        assert_eq!(resp.status, 200);
        assert_eq!(core::str::from_utf8(&resp.body).unwrap(), QB_WEBAPI_VERSION);

        // 2. Transfer info reflects VPN tunnel liveness.
        let (resp, _) = router.handle_http(&http_get("/api/v2/transfer/info"), &vpn, 1_500).unwrap();
        let j = rpc::json::parse(&resp.body).unwrap();
        assert_eq!(j.get("connection_status").and_then(|v| v.as_str()), Some("firewalled"));

        // 3. Categories endpoint returns default categories.
        let (resp, _) = router.handle_http(&http_get("/api/v2/torrents/categories"), &vpn, 1_500).unwrap();
        let cats = rpc::json::parse(&resp.body).unwrap();
        assert_eq!(
            cats.get("tv").and_then(|c| c.get("savePath")).and_then(|v| v.as_str()),
            Some("/srv/media/downloads/tv")
        );

        // 4. Add a magnet via /api/v2/torrents/add.
        let hash_hex = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
        let magnet = format!(
            "magnet:?xt=urn:btih:{}&dn=Show.S01E01.1080p.WEB-DL",
            hash_hex
        );
        let form = format!(
            "urls={}&category=tv&tags=sonarr,auto",
            magnet.replace('&', "%26").replace(':', "%3A").replace('?', "%3F").replace('=', "%3D")
        );
        let (resp, _) = router
            .handle_http(&http_post_form("/api/v2/torrents/add", &form), &vpn, 2_000)
            .unwrap();
        assert_eq!(resp.status, 200);
        assert_eq!(core::str::from_utf8(&resp.body).unwrap(), "Ok.");

        // 5. List via /api/v2/torrents/info?category=tv.
        let (resp, _) = router
            .handle_http(&http_get("/api/v2/torrents/info?category=tv"), &vpn, 2_100)
            .unwrap();
        let list = rpc::json::parse(&resp.body).unwrap();
        let arr = list.as_arr().unwrap();
        assert_eq!(arr.len(), 1);
        assert_eq!(arr[0].get("hash").and_then(|v| v.as_str()), Some(hash_hex));
        assert_eq!(arr[0].get("category").and_then(|v| v.as_str()), Some("tv"));
        assert_eq!(arr[0].get("state").and_then(|v| v.as_str()), Some("metaDL"));

        // 6. Pause -> verify pausedDL -> Resume -> verify metaDL.
        let (resp, _) = router
            .handle_http(
                &http_post_form("/api/v2/torrents/pause", &format!("hashes={}", hash_hex)),
                &vpn,
                2_200,
            )
            .unwrap();
        assert_eq!(resp.status, 200);
        let (resp, _) = router
            .handle_http(&http_get("/api/v2/torrents/info?filter=paused"), &vpn, 2_300)
            .unwrap();
        assert_eq!(rpc::json::parse(&resp.body).unwrap().as_arr().unwrap().len(), 1);

        let (resp, _) = router
            .handle_http(
                &http_post_form("/api/v2/torrents/resume", &format!("hashes={}", hash_hex)),
                &vpn,
                2_400,
            )
            .unwrap();
        assert_eq!(resp.status, 200);
        let (resp, _) = router
            .handle_http(&http_get("/api/v2/torrents/info?filter=paused"), &vpn, 2_500)
            .unwrap();
        assert_eq!(rpc::json::parse(&resp.body).unwrap().as_arr().unwrap().len(), 0);

        // 7. Delete with deleteFiles=true.
        let (resp, _) = router
            .handle_http(
                &http_post_form(
                    "/api/v2/torrents/delete",
                    &format!("hashes={}&deleteFiles=true", hash_hex),
                ),
                &vpn,
                2_600,
            )
            .unwrap();
        assert_eq!(resp.status, 200);
        assert_eq!(router.session.len(), 0);
        let dels = router.drain_deletions();
        assert_eq!(dels.len(), 1);
        assert!(dels[0].delete_files);
    }
}
