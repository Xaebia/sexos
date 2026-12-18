// SPDX-License-Identifier: GPL-3.0-only
//! `#![no_std]` Torznab / Newznab / RSS Indexer Client Protocol (Prowlarr replacement).
//!
//! Provides:
//! - Full Torznab/Newznab query URL builder supporting TVDB, TMDB, IMDB, and
//!   MusicBrainz IDs, categories, season/episode, artist/album/author, and limits.
//! - Zero-dependency `#![no_std]` Torznab / Newznab / RSS XML response parser
//!   extracting seeders, leechers/peers, size, freeleech (`downloadvolumefactor`),
//!   magnet/NZB enclosure URLs, info-hashes, and external IDs.
//! - Per-indexer sliding-window rate limiting and exponential health backoff.
//! - Unified VPN-guarded search fan-out and deduplicated result ranking across
//!   all configured indexers.

use alloc::collections::BTreeSet;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use sex_torrent::rpc::Json;
use sex_torrent::{Ip, Millis};

use crate::vpn_guard::{EgressBlockedReason, EgressPermit, VpnGuard};

/// Supported indexer wire protocols.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IndexerProtocol {
    Torznab,
    Newznab,
    Rss,
}

impl IndexerProtocol {
    pub const fn as_str(self) -> &'static str {
        match self {
            IndexerProtocol::Torznab => "torznab",
            IndexerProtocol::Newznab => "newznab",
            IndexerProtocol::Rss => "rss",
        }
    }
}

/// Torznab / Newznab search endpoint mode (`t=...`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProtocolSearchMode {
    Search,
    TvSearch,
    Movie,
    Music,
    Book,
}

impl ProtocolSearchMode {
    pub const fn as_param(self) -> &'static str {
        match self {
            ProtocolSearchMode::Search => "search",
            ProtocolSearchMode::TvSearch => "tvsearch",
            ProtocolSearchMode::Movie => "movie",
            ProtocolSearchMode::Music => "music",
            ProtocolSearchMode::Book => "book",
        }
    }
}

/// Rich Torznab / Newznab search query with external catalog IDs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProtocolQuery {
    pub mode: ProtocolSearchMode,
    pub q: Option<String>,
    pub categories: Vec<u32>,
    pub tvdb_id: Option<u32>,
    pub tmdb_id: Option<u32>,
    pub imdb_id: Option<String>,
    pub musicbrainz_id: Option<String>,
    pub season: Option<u32>,
    pub episode: Option<u32>,
    pub artist: Option<String>,
    pub album: Option<String>,
    pub author: Option<String>,
    pub title: Option<String>,
    pub limit: Option<u32>,
    pub offset: Option<u32>,
    pub extended: bool,
}

impl Default for ProtocolQuery {
    fn default() -> Self {
        Self {
            mode: ProtocolSearchMode::Search,
            q: None,
            categories: Vec::new(),
            tvdb_id: None,
            tmdb_id: None,
            imdb_id: None,
            musicbrainz_id: None,
            season: None,
            episode: None,
            artist: None,
            album: None,
            author: None,
            title: None,
            limit: Some(100),
            offset: None,
            extended: true,
        }
    }
}

impl ProtocolQuery {
    /// Builds a Torznab or Newznab query URL with percent-encoded query parameters.
    pub fn build_url(&self, base_url: &str, api_key: &str, protocol: IndexerProtocol) -> String {
        if protocol == IndexerProtocol::Rss {
            return String::from(base_url);
        }
        let sep = if base_url.contains('?') { '&' } else { '?' };
        let mut url = format!("{}{}t={}", base_url, sep, self.mode.as_param());

        if !api_key.is_empty() {
            url.push_str("&apikey=");
            percent_encode_into(api_key, &mut url);
        }
        if let Some(q) = &self.q {
            if !q.is_empty() {
                url.push_str("&q=");
                percent_encode_into(q, &mut url);
            }
        }
        if !self.categories.is_empty() {
            url.push_str("&cat=");
            for (i, cat) in self.categories.iter().enumerate() {
                if i > 0 {
                    url.push(',');
                }
                url.push_str(&format!("{}", cat));
            }
        }
        if let Some(tvdb) = self.tvdb_id {
            url.push_str(&format!("&tvdbid={}", tvdb));
        }
        if let Some(tmdb) = self.tmdb_id {
            url.push_str(&format!("&tmdbid={}", tmdb));
        }
        if let Some(imdb) = &self.imdb_id {
            let trimmed = imdb.trim().trim_start_matches("tt");
            if !trimmed.is_empty() {
                url.push_str("&imdbid=");
                percent_encode_into(trimmed, &mut url);
            }
        }
        if let Some(mbid) = &self.musicbrainz_id {
            if !mbid.is_empty() {
                url.push_str("&musicbrainzid=");
                percent_encode_into(mbid, &mut url);
            }
        }
        if let Some(s) = self.season {
            url.push_str(&format!("&season={}", s));
        }
        if let Some(e) = self.episode {
            url.push_str(&format!("&ep={}", e));
        }
        if let Some(artist) = &self.artist {
            url.push_str("&artist=");
            percent_encode_into(artist, &mut url);
        }
        if let Some(album) = &self.album {
            url.push_str("&album=");
            percent_encode_into(album, &mut url);
        }
        if let Some(author) = &self.author {
            url.push_str("&author=");
            percent_encode_into(author, &mut url);
        }
        if let Some(title) = &self.title {
            url.push_str("&title=");
            percent_encode_into(title, &mut url);
        }
        if let Some(limit) = self.limit {
            url.push_str(&format!("&limit={}", limit));
        }
        if let Some(offset) = self.offset {
            url.push_str(&format!("&offset={}", offset));
        }
        if self.extended {
            url.push_str("&extended=1");
        }
        url
    }
}

/// Parsed item from a Torznab, Newznab, or RSS feed response.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParsedIndexerItem {
    pub indexer_name: String,
    pub protocol: IndexerProtocol,
    pub title: String,
    pub guid: Option<String>,
    pub link: Option<String>,
    pub enclosure_url: Option<String>,
    pub magnet_url: Option<String>,
    pub info_hash: Option<String>,
    pub pub_date: Option<String>,
    pub size_bytes: u64,
    pub seeders: u32,
    pub leechers: u32,
    pub grabs: u32,
    pub categories: Vec<u32>,
    pub freeleech: bool,
    pub download_volume_factor_milli: u32,
    pub upload_volume_factor_milli: u32,
    pub tvdb_id: Option<u32>,
    pub tmdb_id: Option<u32>,
    pub imdb_id: Option<String>,
    pub musicbrainz_id: Option<String>,
    pub rank_score: i32,
}

impl ParsedIndexerItem {
    /// Best download URI for this release (prefers `magnet_url`, then `enclosure_url`, then `link`).
    pub fn download_uri(&self) -> Option<&str> {
        self.magnet_url
            .as_deref()
            .or(self.enclosure_url.as_deref())
            .or(self.link.as_deref())
    }

    pub fn to_json(&self) -> Json {
        Json::obj([
            ("indexer", Json::from(self.indexer_name.as_str())),
            ("protocol", Json::from(self.protocol.as_str())),
            ("title", Json::from(self.title.as_str())),
            (
                "download_uri",
                self.download_uri().map(Json::from).unwrap_or(Json::Null),
            ),
            (
                "info_hash",
                self.info_hash
                    .as_deref()
                    .map(Json::from)
                    .unwrap_or(Json::Null),
            ),
            ("size_bytes", Json::from(self.size_bytes)),
            ("seeders", Json::from(self.seeders as u64)),
            ("leechers", Json::from(self.leechers as u64)),
            ("grabs", Json::from(self.grabs as u64)),
            ("freeleech", Json::from(self.freeleech)),
            (
                "categories",
                Json::Arr(
                    self.categories
                        .iter()
                        .map(|c| Json::from(*c as u64))
                        .collect(),
                ),
            ),
            ("rank_score", Json::from(self.rank_score as i64)),
        ])
    }
}

/// Errors returned by the `#![no_std]` Torznab/Newznab XML parser.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum IndexerXmlError {
    InvalidUtf8,
    EmptyDocument,
    ApiError { code: u32, description: String },
}

/// Parses a Torznab, Newznab, or RSS 2.0 XML response into structured [`ParsedIndexerItem`]s.
pub fn parse_indexer_xml(
    indexer_name: &str,
    protocol: IndexerProtocol,
    xml_bytes: &[u8],
) -> Result<Vec<ParsedIndexerItem>, IndexerXmlError> {
    let xml = core::str::from_utf8(xml_bytes).map_err(|_| IndexerXmlError::InvalidUtf8)?;
    let trimmed = xml.trim();
    if trimmed.is_empty() {
        return Err(IndexerXmlError::EmptyDocument);
    }

    // Check for Torznab/Newznab `<error code="..." description="..." />`.
    if let Some(err_tag) = find_opening_tag(trimmed, "error") {
        let code = extract_attr(err_tag, "code")
            .and_then(|s| s.parse::<u32>().ok())
            .unwrap_or(900);
        let description = extract_attr(err_tag, "description")
            .map(decode_xml_entities)
            .unwrap_or_else(|| String::from("indexer API error"));
        return Err(IndexerXmlError::ApiError { code, description });
    }

    let mut items = Vec::new();
    let mut cursor = trimmed;

    while let Some(start) = find_tag_start(cursor, "item") {
        let after_open = &cursor[start..];
        let Some(gt) = after_open.find('>') else {
            break;
        };
        let body_start = &after_open[gt + 1..];
        let Some(end) = body_start.find("</item>") else {
            break;
        };
        let item_xml = &body_start[..end];
        cursor = &body_start[end + "</item>".len()..];

        if let Some(parsed) = parse_single_item(indexer_name, protocol, item_xml) {
            items.push(parsed);
        }
    }

    Ok(items)
}

fn parse_single_item(
    indexer_name: &str,
    protocol: IndexerProtocol,
    item_xml: &str,
) -> Option<ParsedIndexerItem> {
    let title = extract_tag_text(item_xml, "title")
        .map(decode_xml_entities)
        .filter(|t| !t.is_empty())?;
    let guid = extract_tag_text(item_xml, "guid").map(decode_xml_entities);
    let link = extract_tag_text(item_xml, "link").map(decode_xml_entities);
    let pub_date = extract_tag_text(item_xml, "pubDate").map(decode_xml_entities);
    let mut size_bytes = extract_tag_text(item_xml, "size")
        .and_then(|s| s.trim().parse::<u64>().ok())
        .unwrap_or(0);

    let mut enclosure_url = None;
    if let Some(enc) = find_opening_tag(item_xml, "enclosure") {
        if let Some(u) = extract_attr(enc, "url") {
            enclosure_url = Some(decode_xml_entities(u));
        }
        if size_bytes == 0 {
            if let Some(len) = extract_attr(enc, "length").and_then(|s| s.parse::<u64>().ok()) {
                size_bytes = len;
            }
        }
    }

    let mut categories = Vec::new();
    if let Some(cat_text) = extract_tag_text(item_xml, "category") {
        if let Ok(c) = cat_text.trim().parse::<u32>() {
            categories.push(c);
        }
    }

    let mut seeders = 0u32;
    let mut leechers_attr: Option<u32> = None;
    let mut peers_attr: Option<u32> = None;
    let mut grabs = 0u32;
    let mut download_volume_factor_milli = 1000u32;
    let mut upload_volume_factor_milli = 1000u32;
    let mut magnet_url = None;
    let mut info_hash = None;
    let mut tvdb_id = None;
    let mut tmdb_id = None;
    let mut imdb_id = None;
    let mut musicbrainz_id = None;

    for tag_name in ["torznab:attr", "newznab:attr"] {
        let mut scan = item_xml;
        while let Some(pos) = find_tag_start(scan, tag_name) {
            let slice = &scan[pos..];
            let Some(gt) = slice.find('>') else {
                break;
            };
            let tag = &slice[..=gt];
            scan = &slice[gt + 1..];

            let Some(name) = extract_attr(tag, "name") else {
                continue;
            };
            let Some(raw_val) = extract_attr(tag, "value") else {
                continue;
            };
            let val = decode_xml_entities(raw_val);

            match name.to_ascii_lowercase().as_str() {
                "seeders" => {
                    if let Ok(v) = val.trim().parse::<u32>() {
                        seeders = v;
                    }
                }
                "leechers" => {
                    if let Ok(v) = val.trim().parse::<u32>() {
                        leechers_attr = Some(v);
                    }
                }
                "peers" => {
                    if let Ok(v) = val.trim().parse::<u32>() {
                        peers_attr = Some(v);
                    }
                }
                "grabs" => {
                    if let Ok(v) = val.trim().parse::<u32>() {
                        grabs = v;
                    }
                }
                "size" => {
                    if let Ok(v) = val.trim().parse::<u64>() {
                        size_bytes = v;
                    }
                }
                "category" => {
                    if let Ok(c) = val.trim().parse::<u32>() {
                        if !categories.contains(&c) {
                            categories.push(c);
                        }
                    }
                }
                "downloadvolumefactor" => {
                    download_volume_factor_milli = parse_decimal_milli(&val);
                }
                "uploadvolumefactor" => {
                    upload_volume_factor_milli = parse_decimal_milli(&val);
                }
                "magneturl" => {
                    if !val.is_empty() {
                        magnet_url = Some(val);
                    }
                }
                "infohash" => {
                    if !val.is_empty() {
                        info_hash = Some(val.to_ascii_lowercase());
                    }
                }
                "tvdbid" => {
                    tvdb_id = val.trim().parse::<u32>().ok();
                }
                "tmdbid" => {
                    tmdb_id = val.trim().parse::<u32>().ok();
                }
                "imdb" | "imdbid" => {
                    let clean = val.trim();
                    if !clean.is_empty() {
                        imdb_id = Some(if clean.starts_with("tt") {
                            String::from(clean)
                        } else {
                            format!("tt{}", clean)
                        });
                    }
                }
                "musicbrainzid" | "mbid" => {
                    if !val.is_empty() {
                        musicbrainz_id = Some(val);
                    }
                }
                _ => {}
            }
        }
    }

    if magnet_url.is_none() {
        if let Some(l) = &link {
            if l.starts_with("magnet:?") {
                magnet_url = Some(l.clone());
            }
        }
    }
    if info_hash.is_none() {
        if let Some(m) = &magnet_url {
            info_hash = extract_btih_from_magnet(m);
        }
    }

    let leechers = leechers_attr
        .or_else(|| peers_attr.map(|p| p.saturating_sub(seeders)))
        .unwrap_or(0);
    let freeleech = download_volume_factor_milli == 0;

    Some(ParsedIndexerItem {
        indexer_name: String::from(indexer_name),
        protocol,
        title,
        guid,
        link,
        enclosure_url,
        magnet_url,
        info_hash,
        pub_date,
        size_bytes,
        seeders,
        leechers,
        grabs,
        categories,
        freeleech,
        download_volume_factor_milli,
        upload_volume_factor_milli,
        tvdb_id,
        tmdb_id,
        imdb_id,
        musicbrainz_id,
        rank_score: 0,
    })
}

/// Health state of a configured indexer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum IndexerHealth {
    Healthy,
    BackedOff {
        consecutive_failures: u32,
        backoff_until_ms: Millis,
        last_error: String,
    },
    Disabled,
}

impl IndexerHealth {
    pub const fn as_str(&self) -> &'static str {
        match self {
            IndexerHealth::Healthy => "healthy",
            IndexerHealth::BackedOff { .. } => "backed_off",
            IndexerHealth::Disabled => "disabled",
        }
    }
}

/// Configured indexer endpoint with sliding-window rate limiting and exponential backoff.
#[derive(Clone, Debug)]
pub struct IndexerEndpoint {
    pub id: u32,
    pub name: String,
    pub protocol: IndexerProtocol,
    pub base_url: String,
    pub api_key: String,
    pub host_ip: Ip,
    pub host_port: u16,
    pub enabled: bool,
    pub priority: u8,
    pub supported_categories: Vec<u32>,
    pub rate_limit_per_min: u32,
    pub min_interval_ms: u64,
    pub base_backoff_ms: u64,
    pub max_backoff_ms: u64,
    pub last_query_ms: Option<Millis>,
    pub window_start_ms: Millis,
    pub queries_in_window: u32,
    pub consecutive_failures: u32,
    pub backoff_until_ms: Millis,
    pub last_error: Option<String>,
    pub total_queries: u64,
    pub total_failures: u64,
}

impl IndexerEndpoint {
    pub fn new(
        id: u32,
        name: &str,
        protocol: IndexerProtocol,
        base_url: &str,
        api_key: &str,
        host_ip: Ip,
    ) -> Self {
        Self {
            id,
            name: String::from(name),
            protocol,
            base_url: String::from(base_url),
            api_key: String::from(api_key),
            host_ip,
            host_port: 443,
            enabled: true,
            priority: 25,
            supported_categories: Vec::new(),
            rate_limit_per_min: 30,
            min_interval_ms: 1_500,
            base_backoff_ms: 15_000,
            max_backoff_ms: 900_000,
            last_query_ms: None,
            window_start_ms: 0,
            queries_in_window: 0,
            consecutive_failures: 0,
            backoff_until_ms: 0,
            last_error: None,
            total_queries: 0,
            total_failures: 0,
        }
    }

    pub fn health(&self, now: Millis) -> IndexerHealth {
        if !self.enabled {
            return IndexerHealth::Disabled;
        }
        if self.consecutive_failures > 0 && now < self.backoff_until_ms {
            return IndexerHealth::BackedOff {
                consecutive_failures: self.consecutive_failures,
                backoff_until_ms: self.backoff_until_ms,
                last_error: self.last_error.clone().unwrap_or_default(),
            };
        }
        IndexerHealth::Healthy
    }

    pub fn can_query(&self, now: Millis) -> bool {
        if !self.enabled {
            return false;
        }
        if self.consecutive_failures > 0 && now < self.backoff_until_ms {
            return false;
        }
        if let Some(last) = self.last_query_ms {
            if now.saturating_sub(last) < self.min_interval_ms {
                return false;
            }
        }
        let in_window = now.saturating_sub(self.window_start_ms) < 60_000;
        if in_window && self.queries_in_window >= self.rate_limit_per_min {
            return false;
        }
        true
    }

    pub fn supports_categories(&self, requested: &[u32]) -> bool {
        if self.supported_categories.is_empty() || requested.is_empty() {
            return true;
        }
        requested.iter().any(|c| {
            self.supported_categories
                .iter()
                .any(|s| *s == *c || (*s / 1000 == *c / 1000 && *s % 1000 == 0))
        })
    }

    pub fn record_query(&mut self, now: Millis) {
        if now.saturating_sub(self.window_start_ms) >= 60_000 {
            self.window_start_ms = now;
            self.queries_in_window = 0;
        }
        self.queries_in_window = self.queries_in_window.saturating_add(1);
        self.last_query_ms = Some(now);
        self.total_queries = self.total_queries.saturating_add(1);
    }

    pub fn record_success(&mut self) {
        self.consecutive_failures = 0;
        self.backoff_until_ms = 0;
        self.last_error = None;
    }

    pub fn record_failure(&mut self, reason: &str, now: Millis) {
        self.consecutive_failures = self.consecutive_failures.saturating_add(1);
        self.total_failures = self.total_failures.saturating_add(1);
        self.last_error = Some(String::from(reason));
        let shift = (self.consecutive_failures.saturating_sub(1)).min(10);
        let delay = self
            .base_backoff_ms
            .saturating_mul(1u64 << shift)
            .min(self.max_backoff_ms);
        self.backoff_until_ms = now.saturating_add(delay);
    }

    pub fn to_json(&self, now: Millis) -> Json {
        let health = self.health(now);
        Json::obj([
            ("id", Json::from(self.id as u64)),
            ("name", Json::from(self.name.as_str())),
            ("protocol", Json::from(self.protocol.as_str())),
            ("base_url", Json::from(self.base_url.as_str())),
            ("enabled", Json::from(self.enabled)),
            ("priority", Json::from(self.priority as u64)),
            ("health", Json::from(health.as_str())),
            ("rate_limit_per_min", Json::from(self.rate_limit_per_min as u64)),
            ("queries_in_window", Json::from(self.queries_in_window as u64)),
            (
                "consecutive_failures",
                Json::from(self.consecutive_failures as u64),
            ),
            ("backoff_until_ms", Json::from(self.backoff_until_ms)),
            ("total_queries", Json::from(self.total_queries)),
            ("total_failures", Json::from(self.total_failures)),
        ])
    }
}

/// One VPN-authorized HTTP request produced by [`IndexerClient::fan_out_search`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FanOutRequest {
    pub indexer_id: u32,
    pub indexer_name: String,
    pub protocol: IndexerProtocol,
    pub url: String,
    pub permit: EgressPermit,
}

/// Unified Prowlarr-style Torznab / Newznab / RSS indexer fan-out client.
#[derive(Clone, Debug, Default)]
pub struct IndexerClient {
    endpoints: Vec<IndexerEndpoint>,
}

impl IndexerClient {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add_endpoint(&mut self, ep: IndexerEndpoint) {
        self.endpoints.push(ep);
        self.endpoints.sort_by_key(|e| e.priority);
    }

    pub fn endpoints(&self) -> &[IndexerEndpoint] {
        &self.endpoints
    }

    pub fn endpoint_mut(&mut self, id: u32) -> Option<&mut IndexerEndpoint> {
        self.endpoints.iter_mut().find(|e| e.id == id)
    }

    /// Fans out a [`ProtocolQuery`] across all healthy, non-rate-limited, category-compatible
    /// indexers, enforcing [`VpnGuard`] kill-switch authorization for every request.
    pub fn fan_out_search(
        &mut self,
        query: &ProtocolQuery,
        vpn: &mut VpnGuard,
        now: Millis,
    ) -> Result<Vec<FanOutRequest>, EgressBlockedReason> {
        let mut plan = Vec::new();
        for ep in &mut self.endpoints {
            if !ep.can_query(now) || !ep.supports_categories(&query.categories) {
                continue;
            }
            let permit = vpn.authorize_indexer_query(ep.host_ip, ep.host_port, true, now)?;
            let url = query.build_url(&ep.base_url, &ep.api_key, ep.protocol);
            ep.record_query(now);
            plan.push(FanOutRequest {
                indexer_id: ep.id,
                indexer_name: ep.name.clone(),
                protocol: ep.protocol,
                url,
                permit,
            });
        }
        Ok(plan)
    }

    /// Parses, deduplicates, and ranks fan-out XML responses from multiple indexers.
    pub fn ingest_fan_out_responses(
        &mut self,
        responses: &[(u32, &[u8])],
        now: Millis,
    ) -> Vec<ParsedIndexerItem> {
        let mut all = Vec::new();
        for (id, body) in responses {
            let Some(ep) = self.endpoints.iter_mut().find(|e| e.id == *id) else {
                continue;
            };
            let priority = ep.priority;
            let name = ep.name.clone();
            let proto = ep.protocol;
            match parse_indexer_xml(&name, proto, body) {
                Ok(mut parsed) => {
                    ep.record_success();
                    for item in &mut parsed {
                        let fl_bonus = if item.freeleech { 400 } else { 0 };
                        let seed_bonus = (item.seeders.min(500) as i32) * 2;
                        let prio_bonus = (100i32).saturating_sub(priority as i32);
                        item.rank_score = fl_bonus + seed_bonus + prio_bonus;
                    }
                    all.extend(parsed);
                }
                Err(err) => {
                    let msg = match err {
                        IndexerXmlError::InvalidUtf8 => String::from("invalid UTF-8"),
                        IndexerXmlError::EmptyDocument => String::from("empty XML"),
                        IndexerXmlError::ApiError { code, description } => {
                            format!("API error {}: {}", code, description)
                        }
                    };
                    ep.record_failure(&msg, now);
                }
            }
        }

        // Rank descending by score, then seeders, then size.
        all.sort_by(|a, b| {
            b.rank_score
                .cmp(&a.rank_score)
                .then_with(|| b.seeders.cmp(&a.seeders))
                .then_with(|| b.size_bytes.cmp(&a.size_bytes))
        });

        // Deduplicate by info_hash (or normalized title if no info_hash).
        let mut seen = BTreeSet::new();
        let mut deduped = Vec::with_capacity(all.len());
        for item in all {
            let key = item
                .info_hash
                .clone()
                .unwrap_or_else(|| item.title.to_ascii_lowercase());
            if seen.insert(key) {
                deduped.push(item);
            }
        }
        deduped
    }
}

// ============================================================================
// Minimal `#![no_std]` XML & URL helpers
// ============================================================================

fn percent_encode_into(input: &str, out: &mut String) {
    const HEX: &[u8; 16] = b"0123456789ABCDEF";
    for &b in input.as_bytes() {
        let safe = b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~');
        if safe {
            out.push(b as char);
        } else {
            out.push('%');
            out.push(HEX[(b >> 4) as usize] as char);
            out.push(HEX[(b & 0x0F) as usize] as char);
        }
    }
}

fn find_tag_start(xml: &str, tag: &str) -> Option<usize> {
    let needle = format!("<{}", tag);
    let mut offset = 0;
    while let Some(pos) = xml[offset..].find(&needle) {
        let abs = offset + pos;
        let after = abs + needle.len();
        if after < xml.len() {
            let next = xml.as_bytes()[after];
            if matches!(next, b'>' | b' ' | b'\t' | b'\r' | b'\n' | b'/') {
                return Some(abs);
            }
        }
        offset = abs + 1;
    }
    None
}

fn find_opening_tag<'a>(xml: &'a str, tag: &str) -> Option<&'a str> {
    let start = find_tag_start(xml, tag)?;
    let slice = &xml[start..];
    let gt = slice.find('>')?;
    Some(&slice[..=gt])
}

fn extract_tag_text<'a>(xml: &'a str, tag: &str) -> Option<&'a str> {
    let start = find_tag_start(xml, tag)?;
    let after = &xml[start..];
    let gt = after.find('>')?;
    if after[..gt].ends_with('/') {
        return None;
    }
    let body = &after[gt + 1..];
    let close = format!("</{}>", tag);
    let end = body.find(&close)?;
    let raw = body[..end].trim();
    if let Some(cdata) = raw.strip_prefix("<![CDATA[") {
        if let Some(inner) = cdata.strip_suffix("]]>") {
            return Some(inner.trim());
        }
    }
    Some(raw)
}

fn extract_attr<'a>(tag: &'a str, attr: &str) -> Option<&'a str> {
    for quote in ['"', '\''] {
        let pat = format!("{}={}", attr, quote);
        if let Some(pos) = tag.find(&pat) {
            let val_start = pos + pat.len();
            if let Some(end) = tag[val_start..].find(quote) {
                return Some(&tag[val_start..val_start + end]);
            }
        }
    }
    None
}

fn decode_xml_entities(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut rest = input;
    while let Some(amp) = rest.find('&') {
        out.push_str(&rest[..amp]);
        let after = &rest[amp + 1..];
        if let Some(semi) = after.find(';') {
            let entity = &after[..semi];
            match entity {
                "amp" => out.push('&'),
                "lt" => out.push('<'),
                "gt" => out.push('>'),
                "quot" => out.push('"'),
                "apos" => out.push('\''),
                _ if entity.starts_with('#') => {
                    let parsed = if let Some(hex) = entity.strip_prefix("#x") {
                        u32::from_str_radix(hex, 16).ok()
                    } else if let Some(dec) = entity.strip_prefix('#') {
                        dec.parse::<u32>().ok()
                    } else {
                        None
                    };
                    if let Some(ch) = parsed.and_then(char::from_u32) {
                        out.push(ch);
                    } else {
                        out.push('&');
                        out.push_str(entity);
                        out.push(';');
                    }
                }
                _ => {
                    out.push('&');
                    out.push_str(entity);
                    out.push(';');
                }
            }
            rest = &after[semi + 1..];
        } else {
            out.push('&');
            rest = after;
        }
    }
    out.push_str(rest);
    out
}

fn parse_decimal_milli(s: &str) -> u32 {
    let trimmed = s.trim();
    if let Some((whole, frac)) = trimmed.split_once('.') {
        let w = whole.parse::<u32>().unwrap_or(0);
        let mut f_val = 0u32;
        let mut mult = 100u32;
        for b in frac.bytes().take(3) {
            if b.is_ascii_digit() {
                f_val += (b - b'0') as u32 * mult;
                mult /= 10;
            }
        }
        w.saturating_mul(1000).saturating_add(f_val)
    } else {
        trimmed.parse::<u32>().unwrap_or(1).saturating_mul(1000)
    }
}

fn extract_btih_from_magnet(magnet: &str) -> Option<String> {
    let lower = magnet.to_ascii_lowercase();
    let idx = lower.find("xt=urn:btih:")?;
    let after = &lower[idx + "xt=urn:btih:".len()..];
    let end = after.find('&').unwrap_or(after.len());
    let hash = &after[..end];
    if hash.len() >= 32 {
        Some(String::from(hash))
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    const SAMPLE_TORZNAB: &str = r#"<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0" xmlns:torznab="http://torznab.com/schemas/2015/feed">
  <channel>
    <item>
      <title><![CDATA[Severance.S02E01.2160p.ATVP.WEB-DL.DDP5.1.DV.HDR.H.265-NTb]]></title>
      <guid>https://tracker-a.example/details/101</guid>
      <enclosure url="https://tracker-a.example/download/101.torrent" length="6442450944" type="application/x-bittorrent" />
      <torznab:attr name="seeders" value="240" />
      <torznab:attr name="peers" value="265" />
      <torznab:attr name="downloadvolumefactor" value="0" />
      <torznab:attr name="tvdbid" value="371980" />
      <torznab:attr name="category" value="5040" />
      <torznab:attr name="magneturl" value="magnet:?xt=urn:btih:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa&amp;dn=Severance" />
    </item>
  </channel>
</rss>"#;

    const SAMPLE_NEWZNAB_ERROR: &str = r#"<?xml version="1.0" encoding="UTF-8"?>
<error code="429" description="API rate limit exceeded" />"#;

    #[test]
    fn query_builder_xml_parser_backoff_and_fan_out() {
        let q = ProtocolQuery {
            mode: ProtocolSearchMode::TvSearch,
            q: Some(String::from("Severance")),
            tvdb_id: Some(371980),
            season: Some(2),
            episode: Some(1),
            categories: vec![5000, 5040],
            ..ProtocolQuery::default()
        };
        let url = q.build_url(
            "https://prowlarr.local/1/api",
            "secret",
            IndexerProtocol::Torznab,
        );
        assert!(url.contains("t=tvsearch"));
        assert!(url.contains("tvdbid=371980"));
        assert!(url.contains("season=2&ep=1"));
        assert!(url.contains("cat=5000,5040"));

        let mut client = IndexerClient::new();
        client.add_endpoint(IndexerEndpoint::new(
            1,
            "TrackerA",
            IndexerProtocol::Torznab,
            "https://tracker-a.example/api",
            "k1",
            Ip::V4([198, 51, 100, 10]),
        ));
        client.add_endpoint(IndexerEndpoint::new(
            2,
            "UsenetB",
            IndexerProtocol::Newznab,
            "https://usenet-b.example/api",
            "k2",
            Ip::V4([198, 51, 100, 11]),
        ));

        let mut vpn = VpnGuard::strict("wg0", "nl-ams-01");
        assert_eq!(
            client.fan_out_search(&q, &mut vpn, 1_000),
            Err(EgressBlockedReason::TunnelDown)
        );
        vpn.mark_tunnel_up(1_500);
        let fan = client.fan_out_search(&q, &mut vpn, 2_000).unwrap();
        assert_eq!(fan.len(), 2);

        // Ingest one success and one 429 API error -> UsenetB enters exponential health backoff!
        let merged = client.ingest_fan_out_responses(
            &[
                (1, SAMPLE_TORZNAB.as_bytes()),
                (2, SAMPLE_NEWZNAB_ERROR.as_bytes()),
            ],
            2_500,
        );
        assert_eq!(merged.len(), 1);
        assert!(merged[0].freeleech);
        assert_eq!(merged[0].seeders, 240);
        assert_eq!(merged[0].leechers, 25);
        assert_eq!(merged[0].tvdb_id, Some(371980));
        assert_eq!(
            merged[0].info_hash.as_deref(),
            Some("aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa")
        );

        let ep2 = client.endpoint_mut(2).unwrap();
        assert_eq!(ep2.health(3_000).as_str(), "backed_off");
        assert!(!ep2.can_query(3_000));
        assert!(ep2.can_query(20_000));
    }
}
