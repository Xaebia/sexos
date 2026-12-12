// SPDX-License-Identifier: GPL-3.0-only
//! `sex-debrid`: Ultra-light pure-Rust `#![no_std]` local Debrid engine for
//! Stremio-powered Brootlite & RoxxyHub.
//!
//! Reuses SexOS's `crates/sex-torrent` BitTorrent engine (magnet parsing, `.torrent`
//! metainfo parsing, streaming `FileSpan` & `Planner`) and exposes:
//! - `real_debrid`: 100% Real-Debrid v1.0 REST API (`/rest/1.0/*`)
//! - `compat`: DebridNest / TorBox v1, AllDebrid v4, and Stremio v3 Addon endpoints
//! - `streamer`: `rqbit`-style sequential piece prioritizer (head 4 MiB + tail 2 MiB
//!   + sliding read-ahead), HTTP `Range` (`206 Partial Content`) planner, and zero-copy
//!   `SEXFS2` CoW reflink library promotion (`FileLendRef`)
//! - `cache`: LRU Debrid cache, byte quota eviction, and `Denim` `AggressiveIdle` hints
//! - `guard`: Fail-closed VPN kill-switch and Multipass / Shibari bearer token auth
//! - `webui`: Zero-CDN frosted-glass dark-mode WebUI (`/`)

#![no_std]
#![forbid(unsafe_code)]

extern crate alloc;

pub mod aggregator;
pub mod cache;
pub mod compat;
pub mod guard;
pub mod http;
pub mod real_debrid;
pub mod streamer;
pub mod webui;

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use sex_torrent::magnet::Magnet;
use sex_torrent::metainfo::Metainfo;
use sha2::{Digest, Sha256};

use crate::aggregator::{
    aggregate_mirrors, plan_mirror_fetches, render_aggregated_stremio_json, FetchTask,
    TorznabIndexer, UpstreamAddon,
};
use crate::cache::{CachedFile, CachedTorrent, DebridCache, DenimPowerHint};
use crate::guard::{AuthGuard, MultipassToken, VpnKillSwitch, VpnTunnelState};
use crate::http::{json_escape, percent_encode, HttpMethod, HttpRequest, HttpResponse};
use crate::streamer::{
    mime_type_for_filename, plan_cow_promotion, LibraryPromotionPlan, RangeError, RangePlan,
    StreamSession,
};

/// Configuration for `DebridEngine`.
#[derive(Clone, Debug)]
pub struct DebridConfig {
    pub public_url: String,
    pub cache_quota_bytes: u64,
    pub library_root: String,
    pub vpn_strict: bool,
    pub default_api_key: String,
    pub username: String,
    pub email: String,
}

impl Default for DebridConfig {
    fn default() -> Self {
        Self {
            public_url: String::from("http://127.0.0.1:8099"),
            cache_quota_bytes: 50 * 1024 * 1024 * 1024, // 50 GiB
            library_root: String::from("/srv/media"),
            vpn_strict: true,
            default_api_key: String::from("sexos-local-debrid-key"),
            username: String::from("sexos_local"),
            email: String::from("debrid@sexos.local"),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EngineError {
    pub status: u16,
    pub code: u32,
    pub message: String,
}

impl EngineError {
    pub fn new(status: u16, code: u32, message: impl Into<String>) -> Self {
        Self {
            status,
            code,
            message: message.into(),
        }
    }
}

#[derive(Clone, Debug)]
pub struct TorrentRecord {
    pub id: String,
    pub numeric_id: u64,
    pub info_hash: String,
    pub filename: String,
    pub total_bytes: u64,
    pub piece_length: u32,
    pub files: Vec<CachedFile>,
    pub files_selected: bool,
    pub links: Vec<String>,
    pub added_iso: String,
    pub speed_bps: u64,
    pub seeders: u32,
    pub trackers: Vec<String>,
}

#[derive(Clone, Debug)]
pub struct DownloadRecord {
    pub id: String,
    pub stream_token: String,
    pub info_hash: String,
    pub file_id: u32,
    pub filename: String,
    pub mime_type: String,
    pub filesize: u64,
    pub source_link: String,
    pub download_url: String,
    pub generated_iso: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StreamTarget {
    pub stream_token: String,
    pub info_hash: String,
    pub file_id: u32,
    pub filename: String,
    pub file_offset: u64,
    pub file_length: u64,
    pub piece_length: u32,
    pub storage_rel_path: Option<String>,
}

/// Unified pure-Rust local Debrid engine facade.
pub struct DebridEngine {
    pub config: DebridConfig,
    pub auth: AuthGuard,
    pub vpn: VpnKillSwitch,
    pub cache: DebridCache,
    pub torrents: BTreeMap<String, TorrentRecord>,
    pub downloads: Vec<DownloadRecord>,
    pub streams: BTreeMap<String, StreamSession>,
    pub stream_tokens: BTreeMap<String, StreamTarget>,
    pub promoted: Vec<LibraryPromotionPlan>,
    /// Maps IMDb IDs (e.g. `tt1234567`) to cached info-hashes for Stremio addon queries.
    pub imdb_index: BTreeMap<String, Vec<String>>,
    /// Configured upstream Stremio v3 addons (Torrentio, Comet, WebStreamr, Nuvio, etc.).
    pub upstream_addons: Vec<UpstreamAddon>,
    /// Configured Torznab indexers (Prowlarr, Jackett, etc.) queried via `sex_torrent::torznab`.
    pub torznab_indexers: Vec<TorznabIndexer>,
    next_seq: u64,
}

impl DebridEngine {
    pub fn new(config: DebridConfig) -> Self {
        let initial_token = MultipassToken::new(
            &config.default_api_key,
            &config.username,
            &config.email,
        );
        let vpn_state = if config.vpn_strict {
            VpnTunnelState::Unknown
        } else {
            VpnTunnelState::Up {
                interface: String::from("wg0"),
                exit_ip: String::from("10.0.0.1"),
            }
        };
        let quota = config.cache_quota_bytes;
        let strict = config.vpn_strict;
        Self {
            config,
            auth: AuthGuard::new(initial_token),
            vpn: VpnKillSwitch::new(strict, vpn_state),
            cache: DebridCache::new(quota),
            torrents: BTreeMap::new(),
            downloads: Vec::new(),
            streams: BTreeMap::new(),
            stream_tokens: BTreeMap::new(),
            promoted: Vec::new(),
            imdb_index: BTreeMap::new(),
            upstream_addons: Vec::new(),
            torznab_indexers: Vec::new(),
            next_seq: 1,
        }
    }

    pub fn add_upstream_addon(&mut self, addon: UpstreamAddon) {
        if !self
            .upstream_addons
            .iter()
            .any(|a| a.base_url == addon.base_url)
        {
            self.upstream_addons.push(addon);
        }
    }

    pub fn add_torznab_indexer(&mut self, indexer: TorznabIndexer) {
        if !self
            .torznab_indexers
            .iter()
            .any(|i| i.base_url == indexer.base_url)
        {
            self.torznab_indexers.push(indexer);
        }
    }

    pub fn has_external_mirror_sources(&self) -> bool {
        !self.upstream_addons.is_empty() || !self.torznab_indexers.is_empty()
    }

    pub fn plan_mirror_fetches(&self, media_type: &str, item_id: &str) -> Vec<FetchTask> {
        plan_mirror_fetches(&self.upstream_addons, &self.torznab_indexers, media_type, item_id)
    }

    pub fn aggregate_stremio_streams(
        &mut self,
        media_type: &str,
        item_id: &str,
        addon_responses: &[(&str, &str)],
        torznab_responses: &[(&str, &[u8])],
        now_ms: u64,
    ) -> String {
        let mirrors =
            aggregate_mirrors(self, media_type, item_id, addon_responses, torznab_responses);
        render_aggregated_stremio_json(self, &mirrors, now_ms)
    }

    /// Registers an IMDb ID (e.g. `tt15398776`) against an info-hash so Stremio
    /// `/stremio/{token}/stream/{type}/{id}.json` resolves it instantaneously.
    pub fn index_imdb(&mut self, imdb_id: &str, info_hash: &str) {
        let hash = info_hash.to_ascii_lowercase();
        let entry = self.imdb_index.entry(imdb_id.to_string()).or_default();
        if !entry.contains(&hash) {
            entry.push(hash);
        }
    }

    /// Returns the current `Denim` power-management hint.
    pub fn denim_power_hint(&self) -> DenimPowerHint {
        let active_swarms = self
            .torrents
            .values()
            .filter(|t| self.torrent_progress(t) < 100)
            .count();
        self.cache.denim_hint(self.streams.len(), active_swarms)
    }

    /// Main transport-agnostic HTTP router for all Real-Debrid, TorBox, AllDebrid,
    /// Stremio, WebUI, management API, and `/stream/{token}/{filename}` endpoints.
    pub fn handle_http(&mut self, req: &HttpRequest, now_ms: u64) -> HttpResponse {
        if req.method == HttpMethod::Options {
            return HttpResponse::empty(204)
                .with_header("Access-Control-Allow-Origin", "*")
                .with_header("Access-Control-Allow-Headers", "Authorization, Content-Type, Range, X-API-Key")
                .with_header("Access-Control-Allow-Methods", "GET, POST, PUT, DELETE, HEAD, OPTIONS");
        }

        let path = req.path.as_str();

        if path == "/" && req.method == HttpMethod::Get {
            return webui::render_dashboard(self);
        }
        if path == "/api/status" && req.method == HttpMethod::Get {
            return webui::render_status_json(self);
        }
        if path == "/api/sources" && req.method == HttpMethod::Get {
            return webui::render_sources_json(self);
        }
        if let Some(rest) = path.strip_prefix("/api/promote/") {
            if req.method == HttpMethod::Post {
                return self.handle_promote_api(rest);
            }
        }
        if path.starts_with("/rest/1.0/") {
            return real_debrid::handle(self, req, now_ms);
        }
        if path.starts_with("/v1/api/torrents/") {
            return compat::handle_torbox(self, req, now_ms);
        }
        if path.starts_with("/v4/magnet/") || path == "/v4/link/unlock" {
            return compat::handle_alldebrid(self, req, now_ms);
        }
        if path.starts_with("/stremio/") {
            return compat::handle_stremio(self, req, now_ms);
        }
        if let Some(rest) = path.strip_prefix("/stream/") {
            if matches!(req.method, HttpMethod::Get | HttpMethod::Head) {
                let token = rest.split('/').next().unwrap_or("");
                return self.handle_stream_http(token, req.header("range"), now_ms);
            }
        }

        HttpResponse::rd_error(404, "not_found", 4)
    }

    fn handle_promote_api(&mut self, rest: &str) -> HttpResponse {
        let Some((hash, fid_s)) = rest.split_once('/') else {
            return HttpResponse::rd_error(400, "invalid_promote_path", 1);
        };
        let fid: u32 = fid_s.parse().unwrap_or(1);
        match self.promote_to_library(hash, fid, "movie") {
            Ok(plan) => HttpResponse::json(
                200,
                format!(
                    "{{\"promoted\":true,\"zero_copy_reflink\":{},\"extra_disk_bytes\":{},\"source\":\"{}\",\"target\":\"{}\"}}",
                    plan.zero_copy_reflink,
                    plan.extra_disk_bytes,
                    json_escape(&plan.lend_ref.source_path),
                    json_escape(&plan.target_library_path)
                ),
            ),
            Err(e) => HttpResponse::rd_error(e.status, &e.message, e.code),
        }
    }

    /// Promotes a cached Debrid file directly into Brootlite / `sex-media-srv`'s
    /// permanent library using a zero-copy `SEXFS2` CoW reflink (`FileLendRef`).
    pub fn promote_to_library(
        &mut self,
        info_hash: &str,
        file_id: u32,
        media_kind: &str,
    ) -> Result<LibraryPromotionPlan, EngineError> {
        let hash = info_hash.to_ascii_lowercase();
        let gen = self.next_seq;
        self.next_seq += 1;

        let cached = self
            .cache
            .get(&hash)
            .ok_or_else(|| EngineError::new(404, 7, "torrent_not_in_cache"))?;
        let plan = plan_cow_promotion(cached, file_id, &self.config.library_root, media_kind, gen)
            .map_err(|msg| EngineError::new(404, 7, msg))?;

        if let Some(entry) = self.cache.get_mut(&hash) {
            entry.promoted_to_library = true;
            entry.pinned = true;
        }
        self.promoted.push(plan.clone());
        Ok(plan)
    }

    /// Adds a magnet URI via `sex_torrent::magnet::Magnet::parse`.
    /// If the info-hash is not already locally cached, enforces the fail-closed
    /// VPN kill-switch before initiating peer/tracker/DHT activity.
    pub fn add_magnet(&mut self, uri: &str, now_ms: u64) -> Result<String, EngineError> {
        let magnet = Magnet::parse(uri)
            .map_err(|e| EngineError::new(400, 30, format!("invalid_magnet: {:?}", e)))?;
        let hash = sex_torrent::to_hex(&magnet.info_hashes.wire());
        let is_cached = self
            .cache
            .get(&hash)
            .map(|c| c.completed_pieces() > 0)
            .unwrap_or(false);

        if !is_cached {
            self.vpn
                .check_swarm_allowed("add_magnet_swarm_announce")
                .map_err(|e| EngineError::new(e.http_status(), 35, e.message()))?;
        } else {
            self.cache.touch(&hash, now_ms);
        }

        let (filename, total_bytes, piece_length, files) = if let Some(cached) = self.cache.get(&hash)
        {
            (
                cached.name.clone(),
                cached.total_bytes,
                cached.piece_length,
                cached.files.clone(),
            )
        } else {
            let name = magnet
                .display_name
                .clone()
                .unwrap_or_else(|| format!("{}.mkv", &hash[..12]));
            let size = magnet.exact_length.unwrap_or(1024 * 1024 * 1024);
            let file = CachedFile::new(1, &name, size, 0, false);
            (name, size, 256 * 1024, alloc::vec![file])
        };

        let seq = self.next_seq;
        self.next_seq += 1;
        let id = make_rd_id(&hash, seq);

        let record = TorrentRecord {
            id: id.clone(),
            numeric_id: seq,
            info_hash: hash.clone(),
            filename: filename.clone(),
            total_bytes,
            piece_length,
            files: files.clone(),
            files_selected: false,
            links: Vec::new(),
            added_iso: String::from("2026-12-09T16:00:00.000Z"),
            speed_bps: if is_cached { 0 } else { 25_000_000 },
            seeders: if is_cached { 100 } else { 24 },
            trackers: magnet.trackers,
        };

        if self.cache.get(&hash).is_none() {
            let entry = CachedTorrent::new_empty(&hash, &filename, piece_length, files, now_ms);
            self.cache.insert_or_update(entry, now_ms);
        }

        self.torrents.insert(id.clone(), record);
        Ok(id)
    }

    /// Adds a raw `.torrent` file via `sex_torrent::metainfo::Metainfo::parse`.
    pub fn add_torrent_bytes(&mut self, bytes: &[u8], now_ms: u64) -> Result<String, EngineError> {
        let meta = Metainfo::parse(bytes)
            .map_err(|e| EngineError::new(400, 30, format!("invalid_torrent: {:?}", e)))?;
        let hash = sex_torrent::to_hex(&meta.info_hashes.wire());
        let is_cached = self
            .cache
            .get(&hash)
            .map(|c| c.completed_pieces() > 0)
            .unwrap_or(false);

        if !is_cached {
            self.vpn
                .check_swarm_allowed("add_torrent_swarm_announce")
                .map_err(|e| EngineError::new(e.http_status(), 35, e.message()))?;
        } else {
            self.cache.touch(&hash, now_ms);
        }

        let mut files = Vec::new();
        let mut next_fid = 1u32;
        for f in &meta.files {
            if f.attr.pad {
                continue;
            }
            let joined = f.path.join("/");
            files.push(CachedFile::new(next_fid, &joined, f.length, f.offset, false));
            next_fid += 1;
        }
        if files.is_empty() {
            files.push(CachedFile::new(1, &meta.name, meta.total_length, 0, false));
        }

        let seq = self.next_seq;
        self.next_seq += 1;
        let id = make_rd_id(&hash, seq);

        let trackers: Vec<String> = meta.trackers.into_iter().flatten().collect();
        let piece_len = meta.piece_length.min(u32::MAX as u64) as u32;

        let record = TorrentRecord {
            id: id.clone(),
            numeric_id: seq,
            info_hash: hash.clone(),
            filename: meta.name.clone(),
            total_bytes: meta.total_length,
            piece_length: piece_len,
            files: files.clone(),
            files_selected: false,
            links: Vec::new(),
            added_iso: String::from("2026-12-09T16:00:00.000Z"),
            speed_bps: if is_cached { 0 } else { 25_000_000 },
            seeders: if is_cached { 100 } else { 24 },
            trackers,
        };

        if self.cache.get(&hash).is_none() {
            let entry = CachedTorrent::new_empty(&hash, &meta.name, piece_len, files, now_ms);
            self.cache.insert_or_update(entry, now_ms);
        }

        self.torrents.insert(id.clone(), record);
        Ok(id)
    }

    /// Selects files (`"all"` or comma-separated 1-based file IDs) on a torrent
    /// and generates virtual Real-Debrid links ready for `/rest/1.0/unrestrict/link`.
    pub fn select_files(
        &mut self,
        torrent_id: &str,
        files_spec: &str,
        now_ms: u64,
    ) -> Result<(), EngineError> {
        let base_url = self.config.public_url.trim_end_matches('/').to_string();
        let Some(t) = self.torrents.get_mut(torrent_id) else {
            return Err(EngineError::new(404, 7, "unknown_resource"));
        };

        let select_all = files_spec.trim().eq_ignore_ascii_case("all") || files_spec.trim().is_empty();
        let wanted: Vec<u32> = if select_all {
            Vec::new()
        } else {
            files_spec
                .split(',')
                .filter_map(|s| s.trim().parse::<u32>().ok())
                .collect()
        };

        t.links.clear();
        for f in &mut t.files {
            f.selected = select_all || wanted.contains(&f.id);
            if f.selected {
                t.links.push(format!("{}/d/{}/{}", base_url, t.id, f.id));
            }
        }
        t.files_selected = true;
        let hash = t.info_hash.clone();
        self.cache.touch(&hash, now_ms);
        Ok(())
    }

    pub fn delete_torrent(&mut self, torrent_id: &str) -> bool {
        self.torrents.remove(torrent_id).is_some()
    }

    pub fn resolve_torrent_id(&self, id_or_numeric: &str) -> Option<String> {
        if self.torrents.contains_key(id_or_numeric) {
            return Some(id_or_numeric.to_string());
        }
        if let Ok(num) = id_or_numeric.parse::<u64>() {
            return self
                .torrents
                .values()
                .find(|t| t.numeric_id == num)
                .map(|t| t.id.clone());
        }
        None
    }

    /// Converts a virtual Debrid link (`.../d/{torrent_id}/{file_id}`) into a
    /// direct HTTP `Range`-capable stream URL (`/stream/{token}/{filename}`).
    pub fn unrestrict_link(
        &mut self,
        link: &str,
        now_ms: u64,
    ) -> Result<DownloadRecord, EngineError> {
        let Some((_, tail)) = link.split_once("/d/") else {
            return Err(EngineError::new(400, 16, "unsupported_hoster"));
        };
        let (tid, fid) = match tail.split_once('/') {
            Some((t, f)) => (t, f.parse::<u32>().unwrap_or(1)),
            None => (tail, 1),
        };
        self.create_stream_link_for_torrent(tid, fid, now_ms)
    }

    pub fn create_stream_link_for_torrent(
        &mut self,
        torrent_id: &str,
        file_id: u32,
        now_ms: u64,
    ) -> Result<DownloadRecord, EngineError> {
        let (info_hash, piece_length, file) = {
            let t = self
                .torrents
                .get(torrent_id)
                .ok_or_else(|| EngineError::new(404, 7, "unknown_resource"))?;
            let f = t
                .files
                .iter()
                .find(|f| f.id == file_id)
                .or_else(|| t.files.first())
                .cloned()
                .ok_or_else(|| EngineError::new(404, 7, "file_not_found"))?;
            (t.info_hash.clone(), t.piece_length, f)
        };

        let storage_rel_path = self
            .cache
            .get(&info_hash)
            .and_then(|c| c.storage_rel_path.clone());
        self.cache.touch(&info_hash, now_ms);

        let seq = self.next_seq;
        self.next_seq += 1;
        let stream_token = make_stream_token(&info_hash, file.id, seq);
        let filename = file.filename().to_string();
        let encoded_name = percent_encode(&filename);
        let base = self.config.public_url.trim_end_matches('/');
        let download_url = format!("{}/stream/{}/{}", base, stream_token, encoded_name);
        let source_link = format!("{}/d/{}/{}", base, torrent_id, file.id);

        let target = StreamTarget {
            stream_token: stream_token.clone(),
            info_hash: info_hash.clone(),
            file_id: file.id,
            filename: filename.clone(),
            file_offset: file.offset,
            file_length: file.bytes,
            piece_length,
            storage_rel_path,
        };
        self.stream_tokens.insert(stream_token.clone(), target);

        let dl = DownloadRecord {
            id: format!("DL{:08X}", seq),
            stream_token,
            info_hash,
            file_id: file.id,
            filename: filename.clone(),
            mime_type: mime_type_for_filename(&filename).to_string(),
            filesize: file.bytes,
            source_link,
            download_url,
            generated_iso: String::from("2026-12-09T16:00:00.000Z"),
        };
        self.downloads.push(dl.clone());
        Ok(dl)
    }

    /// Issues a direct `/stream/{token}/{filename}` URL for an already-cached torrent file.
    pub fn issue_direct_stream_url(
        &mut self,
        info_hash: &str,
        file_id: u32,
        now_ms: u64,
    ) -> String {
        let hash = info_hash.to_ascii_lowercase();
        let Some(cached) = self.cache.get(&hash).cloned() else {
            return String::new();
        };
        let Some(file) = cached.file_by_id(file_id).or_else(|| cached.files.first()) else {
            return String::new();
        };
        self.cache.touch(&hash, now_ms);

        let seq = self.next_seq;
        self.next_seq += 1;
        let stream_token = make_stream_token(&hash, file.id, seq);
        let filename = file.filename().to_string();
        let encoded = percent_encode(&filename);
        let base = self.config.public_url.trim_end_matches('/');

        self.stream_tokens.insert(
            stream_token.clone(),
            StreamTarget {
                stream_token: stream_token.clone(),
                info_hash: hash,
                file_id: file.id,
                filename,
                file_offset: file.offset,
                file_length: file.bytes,
                piece_length: cached.piece_length,
                storage_rel_path: cached.storage_rel_path,
            },
        );
        format!("{}/stream/{}/{}", base, stream_token, encoded)
    }

    /// Plans a byte-range stream request for `/stream/{token}/{filename}`.
    /// Used both by `handle_http` and directly by the `servers/sex-debrid` daemon
    /// to stream bytes from `--cache-dir` with true HTTP `206 Partial Content`.
    pub fn plan_stream_request(
        &mut self,
        token: &str,
        range_header: Option<&str>,
        now_ms: u64,
    ) -> Result<(StreamTarget, RangePlan), HttpResponse> {
        let Some(target) = self.stream_tokens.get(token).cloned() else {
            return Err(HttpResponse::rd_error(404, "stream_token_not_found", 7));
        };

        self.cache.touch(&target.info_hash, now_ms);

        // Ensure a StreamSession exists for this token.
        if !self.streams.contains_key(token) {
            let session = StreamSession::new(
                token,
                &target.info_hash,
                target.file_id,
                &target.filename,
                target.file_offset,
                target.file_length,
                target.piece_length,
                now_ms,
            );
            self.streams.insert(token.to_string(), session);
        }

        let have_pieces = self
            .cache
            .get(&target.info_hash)
            .map(|c| c.have_pieces.clone())
            .unwrap_or_default();

        let session = self.streams.get_mut(token).unwrap();
        let plan = session
            .plan_http_range(
                range_header,
                &|p| have_pieces.get(p as usize).copied().unwrap_or(false),
                now_ms,
            )
            .map_err(|e| match e {
                RangeError::Malformed => HttpResponse::rd_error(400, "invalid_range_header", 1),
                RangeError::Unsatisfiable { total_length } => HttpResponse::empty(416)
                    .with_header("Content-Range", &format!("bytes */{}", total_length)),
            })?;

        Ok((target, plan))
    }

    fn handle_stream_http(
        &mut self,
        token: &str,
        range_header: Option<&str>,
        now_ms: u64,
    ) -> HttpResponse {
        match self.plan_stream_request(token, range_header, now_ms) {
            Ok((target, plan)) => {
                let mut resp = HttpResponse::new(plan.status, Vec::new(), plan.content_type)
                    .with_header("Accept-Ranges", "bytes")
                    .with_header("Content-Length", &plan.range.len().to_string())
                    .with_header("X-SexDebrid-InfoHash", &target.info_hash)
                    .with_header(
                        "X-SexDebrid-Ready",
                        if plan.ready_now { "1" } else { "0" },
                    )
                    .with_header(
                        "X-SexDebrid-Pieces",
                        &format!("{}..{}", plan.required_pieces.start, plan.required_pieces.end),
                    );
                if let Some(cr) = &plan.content_range {
                    resp = resp.with_header("Content-Range", cr);
                }
                resp
            }
            Err(resp) => resp,
        }
    }

    pub fn torrent_progress(&self, t: &TorrentRecord) -> u8 {
        self.cache
            .get(&t.info_hash)
            .map(|c| c.progress_pct())
            .unwrap_or(0)
    }

    pub fn torrent_status(&self, t: &TorrentRecord) -> &'static str {
        if !t.files_selected {
            return "waiting_files_selection";
        }
        if self.torrent_progress(t) == 100 {
            "downloaded"
        } else {
            "downloading"
        }
    }
}

fn make_rd_id(hash: &str, seq: u64) -> String {
    let mut h = Sha256::new();
    h.update(hash.as_bytes());
    h.update(seq.to_le_bytes());
    let digest = h.finalize();
    // 13-char uppercase alphanumeric ID matching Real-Debrid format.
    const ALPHABET: &[u8] = b"234567ABCDEFGHIJKLMNOPQRSTUVWXYZ";
    let mut id = String::with_capacity(13);
    for &b in &digest[..13] {
        id.push(ALPHABET[(b as usize) % ALPHABET.len()] as char);
    }
    id
}

fn make_stream_token(hash: &str, file_id: u32, seq: u64) -> String {
    let mut h = Sha256::new();
    h.update(b"sex-debrid-stream:");
    h.update(hash.as_bytes());
    h.update(file_id.to_le_bytes());
    h.update(seq.to_le_bytes());
    let digest = h.finalize();
    sex_torrent::to_hex(&digest[..12])
}
