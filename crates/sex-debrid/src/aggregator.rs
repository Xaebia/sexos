// SPDX-License-Identifier: GPL-3.0-only
//! Unified Mirror Aggregator: combines local cached `[RD+]` torrents, upstream
//! Stremio v3 addons (Torrentio, Comet, MediaFusion, WebStreamr, Nuvio), and
//! self-hosted Torznab indexers (Prowlarr / Jackett via `sex_torrent::torznab`).
//!
//! Pure `#![no_std]` + `alloc`, zero I/O:
//! 1. [`plan_mirror_fetches`] produces the exact HTTP URLs for the daemon/runtime to fetch.
//! 2. [`aggregate_mirrors`] parses all Stremio JSON + Torznab XML answers, deduplicates
//!    by info-hash or direct URL, checks local cache & VPN kill-switch, ranks mirrors
//!    (**Local Cached `[RD+]` → Direct HTTPS Web Mirrors → High-Seeder Torrents**),
//!    and emits standard Stremio v3 `{"streams":[...]}` JSON for Brootlite.

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;
use core::fmt::Write;

use sex_torrent::magnet::Magnet;
use sex_torrent::torznab::{self, IndexerResult, SearchMode, SearchQuery};

use crate::http::{extract_json_str, json_escape};
use crate::DebridEngine;

/// Configured upstream Stremio v3 stream addon (e.g. Torrentio, Comet, WebStreamr, Nuvio).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UpstreamAddon {
    pub name: String,
    pub base_url: String,
}

impl UpstreamAddon {
    pub fn new(name: impl Into<String>, base_url: impl Into<String>) -> Self {
        let raw = base_url.into();
        let trimmed = raw
            .trim_end_matches('/')
            .trim_end_matches("/manifest.json")
            .to_string();
        Self {
            name: name.into(),
            base_url: trimmed,
        }
    }

    pub fn stream_url(&self, media_type: &str, item_id: &str) -> String {
        format!("{}/stream/{}/{}.json", self.base_url, media_type, item_id)
    }
}

/// Configured Torznab indexer (e.g. Prowlarr or Jackett endpoint).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TorznabIndexer {
    pub name: String,
    pub base_url: String,
    pub api_key: String,
}

impl TorznabIndexer {
    pub fn new(
        name: impl Into<String>,
        base_url: impl Into<String>,
        api_key: impl Into<String>,
    ) -> Self {
        Self {
            name: name.into(),
            base_url: base_url.into(),
            api_key: api_key.into(),
        }
    }
}

/// A planned outbound HTTP GET task for the daemon / runtime to execute.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FetchTask {
    StremioAddon { name: String, url: String },
    TorznabIndexer { name: String, url: String },
}

/// Ranking tier for a discovered mirror. Lower numeric value = higher priority.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum MirrorTier {
    /// Already in local `sex-debrid` LRU cache (`[RD+]`) — instant LAN HTTP 206 playback.
    LocalCached = 0,
    /// Direct HTTP/HTTPS web-hosted video mirror (e.g. WebStreamr / Nuvio) — zero P2P wait.
    DirectWeb = 1,
    /// Uncached BitTorrent swarm (from Stremio scraper or Torznab), wrapped into local HTTP 206.
    TorrentSwarm = 2,
}

/// One deduplicated, ranked mirror candidate.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RankedMirror {
    pub tier: MirrorTier,
    pub source_label: String,
    pub title: String,
    pub resolution: String,
    pub seeders: u32,
    pub size_bytes: u64,
    pub info_hash: Option<String>,
    pub magnet_uri: Option<String>,
    pub direct_url: Option<String>,
    pub file_idx: Option<u32>,
    pub score: i32,
}

/// Builds a `sex_torrent::torznab::SearchQuery` from a Stremio `(media_type, item_id)` pair.
/// Handles both movies (`tt15398776`) and series episodes (`tt0944947:1:1`).
pub fn torznab_query_for_stremio(media_type: &str, item_id: &str) -> SearchQuery {
    let mut parts = item_id.split(':');
    let imdb = parts.next().unwrap_or(item_id);
    let season = parts.next().and_then(|s| s.parse::<u32>().ok());
    let ep = parts.next().and_then(|s| s.parse::<u32>().ok());

    let is_series = media_type.eq_ignore_ascii_case("series") || season.is_some();
    SearchQuery {
        mode: if is_series {
            SearchMode::TvSearch
        } else {
            SearchMode::Movie
        },
        imdbid: Some(imdb.to_string()),
        season,
        ep,
        cats: if is_series {
            alloc::vec![5000]
        } else {
            alloc::vec![2000]
        },
        limit: Some(50),
        ..SearchQuery::default()
    }
}

/// Plans all upstream Stremio addon and Torznab indexer HTTP GET requests for `(media_type, item_id)`.
pub fn plan_mirror_fetches(
    addons: &[UpstreamAddon],
    indexers: &[TorznabIndexer],
    media_type: &str,
    item_id: &str,
) -> Vec<FetchTask> {
    let mut tasks = Vec::with_capacity(addons.len() + indexers.len());
    for addon in addons {
        tasks.push(FetchTask::StremioAddon {
            name: addon.name.clone(),
            url: addon.stream_url(media_type, item_id),
        });
    }
    if !indexers.is_empty() {
        let query = torznab_query_for_stremio(media_type, item_id);
        for idx in indexers {
            tasks.push(FetchTask::TorznabIndexer {
                name: idx.name.clone(),
                url: query.url(&idx.base_url, &idx.api_key),
            });
        }
    }
    tasks
}

/// Aggregates local cached torrents, upstream Stremio addon JSON payloads, and
/// Torznab XML payloads into a deduplicated, ranked list of mirrors.
pub fn aggregate_mirrors(
    engine: &DebridEngine,
    media_type: &str,
    item_id: &str,
    addon_responses: &[(&str, &str)],
    torznab_responses: &[(&str, &[u8])],
) -> Vec<RankedMirror> {
    let mut by_key: BTreeMap<String, usize> = BTreeMap::new();
    let mut mirrors: Vec<RankedMirror> = Vec::new();

    let mut insert_or_merge = |key: String, candidate: RankedMirror| {
        if let Some(&idx) = by_key.get(&key) {
            let existing = &mut mirrors[idx];
            if candidate.tier < existing.tier {
                existing.tier = candidate.tier;
            }
            if candidate.seeders > existing.seeders {
                existing.seeders = candidate.seeders;
            }
            if candidate.size_bytes > existing.size_bytes {
                existing.size_bytes = candidate.size_bytes;
            }
            if candidate.score > existing.score {
                existing.score = candidate.score;
            }
            if existing.magnet_uri.is_none() {
                existing.magnet_uri = candidate.magnet_uri;
            }
            if !existing.source_label.contains(&candidate.source_label) {
                existing.source_label.push('+');
                existing.source_label.push_str(&candidate.source_label);
            }
        } else {
            let idx = mirrors.len();
            by_key.insert(key, idx);
            mirrors.push(candidate);
        }
    };

    // 1. Local IMDb-indexed cached torrents -> Tier 0 (LocalCached)
    let base_imdb = item_id.split(':').next().unwrap_or(item_id);
    for key_id in [item_id, base_imdb] {
        if let Some(hashes) = engine.imdb_index.get(key_id) {
            for hash in hashes {
                if let Some(cached) = engine.cache.get(hash) {
                    if let Some(file) = cached.primary_video_file() {
                        let res = detect_resolution(file.filename());
                        insert_or_merge(
                            format!("ih:{}", cached.info_hash),
                            RankedMirror {
                                tier: MirrorTier::LocalCached,
                                source_label: String::from("SexDebrid"),
                                title: file.filename().to_string(),
                                resolution: res.to_string(),
                                seeders: 999,
                                size_bytes: file.bytes,
                                info_hash: Some(cached.info_hash.clone()),
                                magnet_uri: None,
                                direct_url: None,
                                file_idx: Some(file.id.saturating_sub(1)),
                                score: 1000 + resolution_bonus(res),
                            },
                        );
                    }
                }
            }
        }
    }

    // 2. Upstream Stremio addons (both torrent infoHash/magnet & direct HTTPS web mirrors)
    for &(addon_name, json) in addon_responses {
        for raw in parse_stremio_stream_objects(json) {
            let combined = format!("{} {}", raw.name, raw.title);
            let res = detect_resolution(&combined);
            let seeders = parse_seeders_hint(&combined).unwrap_or(0);

            if let Some(hash) = raw.info_hash {
                let lower = hash.to_ascii_lowercase();
                let is_cached = engine
                    .cache
                    .get(&lower)
                    .map(|c| c.completed_pieces() > 0)
                    .unwrap_or(false);
                let tier = if is_cached {
                    MirrorTier::LocalCached
                } else {
                    MirrorTier::TorrentSwarm
                };
                let title = if !raw.title.is_empty() {
                    raw.title
                } else {
                    raw.name
                };
                insert_or_merge(
                    format!("ih:{}", lower),
                    RankedMirror {
                        tier,
                        source_label: addon_name.to_string(),
                        title,
                        resolution: res.to_string(),
                        seeders,
                        size_bytes: 0,
                        info_hash: Some(lower),
                        magnet_uri: raw.magnet,
                        direct_url: None,
                        file_idx: raw.file_idx,
                        score: resolution_bonus(res) + seeder_bonus(seeders),
                    },
                );
            } else if let Some(url) = raw.direct_url {
                let title = if !raw.title.is_empty() {
                    raw.title
                } else if !raw.name.is_empty() {
                    raw.name
                } else {
                    addon_name.to_string()
                };
                insert_or_merge(
                    format!("url:{}", url),
                    RankedMirror {
                        tier: MirrorTier::DirectWeb,
                        source_label: addon_name.to_string(),
                        title,
                        resolution: res.to_string(),
                        seeders: 0,
                        size_bytes: 0,
                        info_hash: None,
                        magnet_uri: None,
                        direct_url: Some(url),
                        file_idx: None,
                        score: 500 + resolution_bonus(res),
                    },
                );
            }
        }
    }

    // 3. Torznab indexers (Prowlarr / Jackett) via `sex_torrent::torznab`
    if !torznab_responses.is_empty() {
        let query = torznab_query_for_stremio(media_type, item_id);
        let mut lists: Vec<Vec<IndexerResult>> = Vec::new();
        for &(indexer_name, xml_bytes) in torznab_responses {
            if let Ok(items) = torznab::parse_results(indexer_name, xml_bytes) {
                lists.push(items);
            }
        }
        let ranked = torznab::merge_and_rank(lists, &query);
        for item in ranked {
            let hash_opt = item
                .info_hash
                .map(|h| sex_torrent::to_hex(&h.0))
                .or_else(|| {
                    item.magnet
                        .as_deref()
                        .and_then(|m| Magnet::parse(m).ok())
                        .map(|m| sex_torrent::to_hex(&m.info_hashes.wire()))
                });
            let Some(lower) = hash_opt else {
                continue;
            };
            let is_cached = engine
                .cache
                .get(&lower)
                .map(|c| c.completed_pieces() > 0)
                .unwrap_or(false);
            let tier = if is_cached {
                MirrorTier::LocalCached
            } else {
                MirrorTier::TorrentSwarm
            };
            let res = detect_resolution(&item.title);
            let seeders = item.seeders.unwrap_or(0);
            insert_or_merge(
                format!("ih:{}", lower),
                RankedMirror {
                    tier,
                    source_label: item.indexer,
                    title: item.title,
                    resolution: res.to_string(),
                    seeders,
                    size_bytes: item.size.unwrap_or(0),
                    info_hash: Some(lower),
                    magnet_uri: item.magnet,
                    direct_url: None,
                    file_idx: None,
                    score: item.score + resolution_bonus(res) + seeder_bonus(seeders),
                },
            );
        }
    }

    // Final sort: LocalCached -> DirectWeb -> TorrentSwarm, then highest score & seeders.
    mirrors.sort_by(|a, b| {
        a.tier
            .cmp(&b.tier)
            .then_with(|| b.score.cmp(&a.score))
            .then_with(|| b.seeders.cmp(&a.seeders))
            .then_with(|| a.title.cmp(&b.title))
    });
    mirrors
}

/// Converts ranked mirrors into a Stremio v3 `{"streams":[...]}` JSON response,
/// wrapping cached & uncached torrents into local HTTP `206` `/stream/{token}/{filename}` URLs
/// while passing direct HTTPS web mirrors straight through.
pub fn render_aggregated_stremio_json(
    engine: &mut DebridEngine,
    mirrors: &[RankedMirror],
    now_ms: u64,
) -> String {
    let mut out = String::from("{\"streams\":[");
    let mut count = 0usize;

    for m in mirrors {
        let (badge, url) = match m.tier {
            MirrorTier::LocalCached => {
                let Some(hash) = m.info_hash.as_deref() else {
                    continue;
                };
                let fid = m.file_idx.map(|i| i + 1).unwrap_or(1);
                let stream_url = engine.issue_direct_stream_url(hash, fid, now_ms);
                if stream_url.is_empty() {
                    continue;
                }
                (
                    format!("[RD+] {} {}", m.source_label, m.resolution).trim().to_string(),
                    stream_url,
                )
            }
            MirrorTier::DirectWeb => {
                let Some(direct) = m.direct_url.as_deref() else {
                    continue;
                };
                (
                    format!("[WEB] {} {}", m.source_label, m.resolution).trim().to_string(),
                    direct.to_string(),
                )
            }
            MirrorTier::TorrentSwarm => {
                let Some(hash) = m.info_hash.as_deref() else {
                    continue;
                };
                let magnet_uri = m
                    .magnet_uri
                    .clone()
                    .unwrap_or_else(|| format!("magnet:?xt=urn:btih:{}", hash));
                // Respects VPN kill-switch: if strict & VPN down, uncached swarms are skipped.
                let Ok(tid) = engine.add_magnet(&magnet_uri, now_ms) else {
                    continue;
                };
                let _ = engine.select_files(&tid, "all", now_ms);
                let fid = m.file_idx.map(|i| i + 1).unwrap_or(1);
                let Ok(dl) = engine.create_stream_link_for_torrent(&tid, fid, now_ms) else {
                    continue;
                };
                (
                    format!("[P2P] {} {} (S:{})", m.source_label, m.resolution, m.seeders)
                        .trim()
                        .to_string(),
                    dl.download_url,
                )
            }
        };

        if count > 0 {
            out.push(',');
        }
        count += 1;
        let _ = write!(
            out,
            "{{\"name\":\"{}\",\"title\":\"{}\",\"url\":\"{}\",\"behaviorHints\":{{\"notWebReady\":false}}}}",
            json_escape(&badge),
            json_escape(&m.title),
            json_escape(&url)
        );
    }

    out.push_str("]}");
    out
}

struct RawStremioStream {
    name: String,
    title: String,
    info_hash: Option<String>,
    magnet: Option<String>,
    direct_url: Option<String>,
    file_idx: Option<u32>,
}

fn parse_stremio_stream_objects(json: &str) -> Vec<RawStremioStream> {
    let mut out = Vec::new();
    let mut rest = json;
    while let Some(start) = rest.find('{') {
        rest = &rest[start + 1..];
        let Some(end) = rest.find('}') else {
            break;
        };
        let obj = &rest[..end];
        rest = &rest[end + 1..];

        let name = extract_json_str(obj, "name").unwrap_or_default();
        let title = extract_json_str(obj, "title")
            .or_else(|| extract_json_str(obj, "description"))
            .unwrap_or_default();
        let raw_url = extract_json_str(obj, "url");
        let mut info_hash = extract_json_str(obj, "infoHash").filter(|h| h.len() == 40);
        let mut magnet = None;
        let mut direct_url = None;

        if let Some(u) = raw_url {
            if u.starts_with("magnet:?") {
                if info_hash.is_none() {
                    if let Ok(parsed) = Magnet::parse(&u) {
                        info_hash = Some(sex_torrent::to_hex(&parsed.info_hashes.wire()));
                    }
                }
                magnet = Some(u);
            } else if u.starts_with("http://") || u.starts_with("https://") {
                direct_url = Some(u);
            }
        }

        let file_idx = extract_json_u32(obj, "fileIdx");
        if info_hash.is_some() || direct_url.is_some() {
            out.push(RawStremioStream {
                name,
                title,
                info_hash,
                magnet,
                direct_url,
                file_idx,
            });
        }
    }
    out
}

fn extract_json_u32(obj: &str, key: &str) -> Option<u32> {
    let needle = format!("\"{}\"", key);
    let idx = obj.find(&needle)?;
    let after = obj[idx + needle.len()..].trim_start().strip_prefix(':')?.trim_start();
    let digits: String = after.chars().take_while(|c| c.is_ascii_digit()).collect();
    digits.parse().ok()
}

fn detect_resolution(text: &str) -> &'static str {
    let lower = text.to_ascii_lowercase();
    if lower.contains("2160p") || lower.contains("4k") || lower.contains("uhd") {
        "4K"
    } else if lower.contains("1080p") {
        "1080p"
    } else if lower.contains("720p") {
        "720p"
    } else if lower.contains("480p") {
        "480p"
    } else {
        "HD"
    }
}

fn resolution_bonus(res: &str) -> i32 {
    match res {
        "4K" => 120,
        "1080p" => 90,
        "720p" => 50,
        "480p" => 20,
        _ => 30,
    }
}

fn seeder_bonus(seeders: u32) -> i32 {
    if seeders == 0 {
        0
    } else {
        ((32 - (seeders.min(1 << 20) + 1).leading_zeros()) as i32 * 20).min(240)
    }
}

/// Extracts common Stremio scraper seeder hints like `👤 142`, `S: 85`, or `Seeders: 40`.
fn parse_seeders_hint(text: &str) -> Option<u32> {
    for marker in ["👤", "S:", "s:", "seeders:", "Seeders:"] {
        if let Some(pos) = text.find(marker) {
            let after = text[pos + marker.len()..].trim_start();
            let digits: String = after.chars().take_while(|c| c.is_ascii_digit()).collect();
            if let Ok(n) = digits.parse::<u32>() {
                return Some(n);
            }
        }
    }
    None
}
