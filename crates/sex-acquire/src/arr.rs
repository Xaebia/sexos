// SPDX-License-Identifier: GPL-3.0-only
//! Unified `*Arr` Automation Engine: Sonarr (TV), Radarr (Movies), Lidarr (Music),
//! Bazarr (Subtitles), Seerr (User Requests), and Prowlarr (Torznab/RSS Indexer
//! Aggregator) in one lean `#![no_std]` Rust engine.
//!
//! Reuses `sex_torrent::torznab` (`SearchQuery`, `SearchMode`, `Caps`, `parse_caps`,
//! `parse_results`, `merge_and_rank`), `sex_torrent::rss` (`FeedState`, `parse_feed`),
//! and `sex_torrent::session::Session` (via [`crate::qb_api::QbApiRouter`]).
//!
//! All external indexer and subtitle queries are strictly gated through [`VpnGuard`],
//! and completed downloads emit zero-copy `sexfiles` atomic import / DMA-lend hooks
//! for `sex-media-srv`.

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use sex_torrent::rss::{self, FeedState};
use sex_torrent::session::{SessionConfig, TorrentKey};
use sex_torrent::torznab::{self, Caps, IndexerResult, SearchMode, SearchQuery, TorznabError};
use sex_torrent::{Ip, Millis};

use crate::denim_hint::{ColdRegionKind, DenimHint, DenimIdleTracker};
use crate::qb_api::QbApiRouter;
use crate::quality::{
    evaluate_candidate, Blocklist, ExistingQuality, QualityProfile, QualityTier, UpgradeDecision,
};
use crate::release_parser::{parse_arr_release, MediaKind, ParsedRelease};
use crate::vpn_guard::{EgressBlockedReason, EgressKind, EgressPermit, VpnGuard};

// ============================================================================
// Indexer Aggregator (Prowlarr / Jackett replacement)
// ============================================================================

/// Configuration and rate-limit state for one Torznab/RSS indexer.
#[derive(Clone, Debug)]
pub struct IndexerConfig {
    pub id: u32,
    pub name: String,
    pub base_url: String,
    pub api_key: String,
    pub host_ip: Ip,
    pub host_port: u16,
    pub enabled: bool,
    pub priority: u8,
    pub caps: Option<Caps>,
    /// Maximum queries per 60-second window.
    pub rate_limit_per_min: u32,
    /// Minimum milliseconds between consecutive queries to this indexer.
    pub min_interval_ms: u64,
    pub last_query_ms: Option<Millis>,
    pub window_start_ms: Millis,
    pub queries_in_window: u32,
    pub consecutive_failures: u32,
}

impl IndexerConfig {
    pub fn new(id: u32, name: &str, base_url: &str, api_key: &str, host_ip: Ip) -> Self {
        Self {
            id,
            name: String::from(name),
            base_url: String::from(base_url),
            api_key: String::from(api_key),
            host_ip,
            host_port: 443,
            enabled: true,
            priority: 25,
            caps: None,
            rate_limit_per_min: 30,
            min_interval_ms: 2_000,
            last_query_ms: None,
            window_start_ms: 0,
            queries_in_window: 0,
            consecutive_failures: 0,
        }
    }

    pub fn can_query(&self, now: Millis) -> bool {
        if !self.enabled {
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

    fn record_query(&mut self, now: Millis) {
        if now.saturating_sub(self.window_start_ms) >= 60_000 {
            self.window_start_ms = now;
            self.queries_in_window = 0;
        }
        self.queries_in_window = self.queries_in_window.saturating_add(1);
        self.last_query_ms = Some(now);
    }
}

/// A planned, VPN-authorized Torznab HTTP request ready for `sex-http` / `sex-io-ring`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlannedIndexerQuery {
    pub indexer_id: u32,
    pub indexer_name: String,
    pub url: String,
    pub permit: EgressPermit,
}

/// Shared Torznab + RSS aggregator (Prowlarr replacement).
#[derive(Clone, Debug, Default)]
pub struct IndexerAggregator {
    indexers: Vec<IndexerConfig>,
    rss_feeds: Vec<FeedState>,
    cached_results: Vec<IndexerResult>,
}

impl IndexerAggregator {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add_indexer(&mut self, cfg: IndexerConfig) {
        self.indexers.push(cfg);
        self.indexers.sort_by_key(|i| i.priority);
    }

    pub fn add_rss_feed(&mut self, url: &str, interval_ms: u64) {
        self.rss_feeds.push(FeedState::new(url, interval_ms));
    }

    pub fn indexers(&self) -> &[IndexerConfig] {
        &self.indexers
    }

    pub fn set_caps_xml(&mut self, indexer_id: u32, xml_body: &[u8]) -> Result<(), TorznabError> {
        let caps = torznab::parse_caps(xml_body)?;
        if let Some(ix) = self.indexers.iter_mut().find(|i| i.id == indexer_id) {
            ix.caps = Some(caps);
        }
        Ok(())
    }

    /// Plans rate-limited, VPN-guarded Torznab search URLs across all enabled indexers.
    ///
    /// Returns `Err(EgressBlockedReason)` immediately if the VPN kill-switch blocks egress.
    pub fn plan_search(
        &mut self,
        query: &SearchQuery,
        vpn: &mut VpnGuard,
        now: Millis,
    ) -> Result<Vec<PlannedIndexerQuery>, EgressBlockedReason> {
        let mut planned = Vec::new();
        for ix in &mut self.indexers {
            if !ix.can_query(now) {
                continue;
            }
            let permit = vpn.authorize_indexer_query(ix.host_ip, ix.host_port, true, now)?;
            let adapted = match &ix.caps {
                Some(caps) => query.adapt(caps),
                None => query.clone(),
            };
            let url = adapted.url(&ix.base_url, &ix.api_key);
            ix.record_query(now);
            planned.push(PlannedIndexerQuery {
                indexer_id: ix.id,
                indexer_name: ix.name.clone(),
                url,
                permit,
            });
        }
        Ok(planned)
    }

    /// Parses raw Torznab XML responses from multiple indexers and merges/ranks them
    /// via `sex_torrent::torznab::merge_and_rank`.
    pub fn ingest_responses(
        &mut self,
        responses: &[(&str, &[u8])],
        query: &SearchQuery,
    ) -> Result<Vec<IndexerResult>, TorznabError> {
        let mut lists = Vec::with_capacity(responses.len());
        for (name, body) in responses {
            let parsed = torznab::parse_results(name, body)?;
            lists.push(parsed);
        }
        let merged = torznab::merge_and_rank(lists, query);
        self.cached_results = merged.clone();
        Ok(merged)
    }

    /// Ingests an RSS feed response using `sex_torrent::rss::parse_feed` and updates seen state.
    pub fn ingest_rss(
        &mut self,
        feed_url: &str,
        xml_body: &[u8],
        now: Millis,
    ) -> Result<Vec<rss::FeedItem>, rss::FeedError> {
        let feed = rss::parse_feed(xml_body)?;
        if let Some(st) = self.rss_feeds.iter_mut().find(|f| f.url == feed_url) {
            let fresh_indices = st.on_success(now, &feed, None, None);
            Ok(fresh_indices
                .into_iter()
                .map(|i| feed.items[i].clone())
                .collect())
        } else {
            Ok(feed.items)
        }
    }

    /// Estimated memory footprint of cached results & seen RSS keys (for Denim hinting).
    pub fn cache_approx_bytes(&self) -> usize {
        self.cached_results
            .iter()
            .map(|r| r.title.len() + r.indexer.len() + 128)
            .sum::<usize>()
    }

    pub fn rss_seen_approx_bytes(&self) -> usize {
        self.rss_feeds.iter().map(|f| f.seen_len() * 64).sum()
    }
}

// ============================================================================
// Unified Library, Requests (Seerr), Subtitles (Bazarr) & Zero-Copy Import
// ============================================================================

/// Imported file metadata tracked on a library item.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ImportedFile {
    pub canonical_path: String,
    pub quality: ExistingQuality,
    pub imported_at_ms: Millis,
    pub subtitle_languages: Vec<String>,
}

/// An episode entry inside a monitored TV series (Sonarr).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EpisodeEntry {
    pub season: u32,
    pub episode: u32,
    pub monitored: bool,
    pub file: Option<ImportedFile>,
}

/// Monitored library item (unified Sonarr / Radarr / Lidarr model).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LibraryItemKind {
    Series {
        tvdb_id: Option<u32>,
        episodes: Vec<EpisodeEntry>,
    },
    Movie {
        tmdb_id: Option<u32>,
        imdb_id: Option<String>,
        year: u16,
        file: Option<ImportedFile>,
    },
    Album {
        artist: String,
        year: u16,
        mbid: Option<String>,
        file: Option<ImportedFile>,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LibraryItem {
    pub id: u64,
    pub title: String,
    pub quality_profile: String,
    pub root_folder: String,
    pub monitored: bool,
    pub subtitle_languages: Vec<String>,
    pub kind: LibraryItemKind,
}

impl LibraryItem {
    pub fn media_kind(&self) -> MediaKind {
        match self.kind {
            LibraryItemKind::Series { .. } => MediaKind::Tv,
            LibraryItemKind::Movie { .. } => MediaKind::Movie,
            LibraryItemKind::Album { .. } => MediaKind::Music,
        }
    }
}

/// A wanted search task produced by the scheduler.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WantedSearch {
    pub item_id: u64,
    pub title: String,
    pub media_kind: MediaKind,
    pub quality_profile: String,
    pub query: SearchQuery,
    pub season: Option<u32>,
    pub episode: Option<u32>,
    pub existing: Option<ExistingQuality>,
}

/// User request lifecycle (Seerr replacement).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RequestStatus {
    Pending,
    Approved,
    Searching,
    Downloading,
    Available,
    Denied,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MediaRequest {
    pub id: u64,
    pub requester: String,
    pub media_kind: MediaKind,
    pub title: String,
    pub year: Option<u16>,
    pub external_id: Option<u32>,
    pub quality_profile: String,
    pub status: RequestStatus,
    pub library_item_id: Option<u64>,
    pub created_at_ms: Millis,
}

/// Subtitle search want (Bazarr replacement).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SubtitleWant {
    pub item_id: u64,
    pub media_path: String,
    pub language: String,
    pub fulfilled_path: Option<String>,
}

/// Zero-copy `sexfiles` import strategy into `sex-media-srv`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImportMode {
    /// Preferred SexOS zero-copy read-only page lend (`sex_pdx::dma_lend`).
    DmaLendReadOnly,
    /// `SEXFS2` Copy-on-Write extent refcount clone.
    CoWReflink,
    /// Atomic hardlink within the same `sexfiles` volume.
    AtomicHardlink,
    /// Atomic rename/move.
    AtomicMove,
}

/// Atomic import operation emitted when a grabbed torrent finishes downloading.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ImportPlan {
    pub torrent_hash: TorrentKey,
    pub item_id: u64,
    pub source_path: String,
    pub destination_path: String,
    pub mode: ImportMode,
    pub tier: QualityTier,
    pub cf_score: i32,
}

/// Zero-copy handoff notification sent to `sex-media-srv` over local IPC/ring.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MediaSrvNotification {
    pub item_id: u64,
    pub media_kind: MediaKind,
    pub canonical_path: String,
    pub mode: ImportMode,
    /// Monotonic DMA-lend / CoW generation token for `sex-media-srv` library refresh.
    pub lend_token: u64,
}

/// Record of an active torrent grab tied back to a library item and optional request.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ActiveGrab {
    pub torrent_hash: TorrentKey,
    pub item_id: u64,
    pub request_id: Option<u64>,
    pub season: Option<u32>,
    pub episode: Option<u32>,
    pub release_title: String,
    pub parsed: ParsedRelease,
    pub tier: QualityTier,
    pub cf_score: i32,
    pub grabbed_at_ms: Millis,
}

/// Result of selecting and grabbing the best candidate from Torznab search results.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GrabOutcome {
    pub torrent_hash: TorrentKey,
    pub release_title: String,
    pub indexer: String,
    pub decision: UpgradeDecision,
}

// ============================================================================
// Top-Level Acquisition Engine (`AcquireEngine`)
// ============================================================================

/// Unified Engine 3 orchestrator combining VPN kill-switch, qBittorrent WebAPI v2,
/// Torznab/RSS aggregator, `*Arr` library/wanted scheduler, Seerr request queue,
/// Bazarr subtitle queue, zero-copy `sexfiles` import hooks, and Denim idle hinting.
pub struct AcquireEngine {
    pub vpn: VpnGuard,
    pub qb: QbApiRouter,
    pub indexers: IndexerAggregator,
    pub blocklist: Blocklist,
    pub denim: DenimIdleTracker,
    pub import_mode: ImportMode,
    profiles: BTreeMap<String, QualityProfile>,
    library: BTreeMap<u64, LibraryItem>,
    requests: Vec<MediaRequest>,
    subtitles: Vec<SubtitleWant>,
    active_grabs: BTreeMap<TorrentKey, ActiveGrab>,
    notifications: Vec<MediaSrvNotification>,
    next_id: u64,
    next_lend_token: u64,
}

impl AcquireEngine {
    pub fn new(vpn: VpnGuard, downloads_root: &str) -> Self {
        let mut profiles = BTreeMap::new();
        for p in [
            QualityProfile::hd_1080p(),
            QualityProfile::uhd_2160p_dv(),
            QualityProfile::lossless_music(),
        ] {
            profiles.insert(p.name.clone(), p);
        }
        Self {
            vpn,
            qb: QbApiRouter::new(SessionConfig::default(), downloads_root),
            indexers: IndexerAggregator::new(),
            blocklist: Blocklist::new(),
            denim: DenimIdleTracker::aggressive_idle(),
            import_mode: ImportMode::DmaLendReadOnly,
            profiles,
            library: BTreeMap::new(),
            requests: Vec::new(),
            subtitles: Vec::new(),
            active_grabs: BTreeMap::new(),
            notifications: Vec::new(),
            next_id: 1,
            next_lend_token: 1,
        }
    }

    pub fn add_profile(&mut self, profile: QualityProfile) {
        self.profiles.insert(profile.name.clone(), profile);
    }

    pub fn profile(&self, name: &str) -> Option<&QualityProfile> {
        self.profiles.get(name)
    }

    pub fn profiles(&self) -> impl Iterator<Item = &QualityProfile> {
        self.profiles.values()
    }

    pub fn library_item(&self, id: u64) -> Option<&LibraryItem> {
        self.library.get(&id)
    }

    pub fn library_items(&self) -> impl Iterator<Item = &LibraryItem> {
        self.library.values()
    }

    pub fn requests(&self) -> &[MediaRequest] {
        &self.requests
    }

    pub fn subtitle_wants(&self) -> &[SubtitleWant] {
        &self.subtitles
    }

    pub fn drain_media_srv_notifications(&mut self) -> Vec<MediaSrvNotification> {
        core::mem::take(&mut self.notifications)
    }

    /// Adds a monitored library item directly (Sonarr / Radarr / Lidarr).
    pub fn add_library_item(
        &mut self,
        title: &str,
        quality_profile: &str,
        root_folder: &str,
        subtitle_languages: Vec<String>,
        kind: LibraryItemKind,
    ) -> u64 {
        let id = self.next_id;
        self.next_id += 1;
        self.library.insert(
            id,
            LibraryItem {
                id,
                title: String::from(title),
                quality_profile: String::from(quality_profile),
                root_folder: String::from(root_folder),
                monitored: true,
                subtitle_languages,
                kind,
            },
        );
        id
    }

    /// Submits a user media request (Seerr).
    pub fn submit_request(
        &mut self,
        requester: &str,
        media_kind: MediaKind,
        title: &str,
        year: Option<u16>,
        external_id: Option<u32>,
        quality_profile: &str,
        now: Millis,
    ) -> u64 {
        let id = self.next_id;
        self.next_id += 1;
        self.requests.push(MediaRequest {
            id,
            requester: String::from(requester),
            media_kind,
            title: String::from(title),
            year,
            external_id,
            quality_profile: String::from(quality_profile),
            status: RequestStatus::Pending,
            library_item_id: None,
            created_at_ms: now,
        });
        id
    }

    /// Approves a pending request and inserts it into the monitored library.
    pub fn approve_request(
        &mut self,
        request_id: u64,
        root_folder: &str,
        subtitle_languages: Vec<String>,
    ) -> Option<u64> {
        let req = self.requests.iter_mut().find(|r| r.id == request_id)?;
        if req.status != RequestStatus::Pending {
            return req.library_item_id;
        }
        let kind = match req.media_kind {
            MediaKind::Movie => LibraryItemKind::Movie {
                tmdb_id: req.external_id,
                imdb_id: None,
                year: req.year.unwrap_or(2026),
                file: None,
            },
            MediaKind::Tv => LibraryItemKind::Series {
                tvdb_id: req.external_id,
                episodes: vec![EpisodeEntry {
                    season: 1,
                    episode: 1,
                    monitored: true,
                    file: None,
                }],
            },
            MediaKind::Music => LibraryItemKind::Album {
                artist: req.title.clone(),
                year: req.year.unwrap_or(2026),
                mbid: None,
                file: None,
            },
            MediaKind::Unknown => LibraryItemKind::Movie {
                tmdb_id: req.external_id,
                imdb_id: None,
                year: req.year.unwrap_or(2026),
                file: None,
            },
        };
        let title = req.title.clone();
        let profile = req.quality_profile.clone();
        let item_id = self.add_library_item(&title, &profile, root_folder, subtitle_languages, kind);
        let req = self.requests.iter_mut().find(|r| r.id == request_id)?;
        req.status = RequestStatus::Approved;
        req.library_item_id = Some(item_id);
        Some(item_id)
    }

    /// Collects all missing or cutoff-unmet wanted searches across TV, Movies, and Music.
    pub fn collect_wanted_searches(&self) -> Vec<WantedSearch> {
        let mut out = Vec::new();
        for item in self.library.values() {
            if !item.monitored {
                continue;
            }
            let Some(profile) = self.profiles.get(&item.quality_profile) else {
                continue;
            };
            match &item.kind {
                LibraryItemKind::Movie {
                    tmdb_id,
                    imdb_id,
                    year,
                    file,
                } => {
                    let needs = match file {
                        None => true,
                        Some(f) => {
                            profile.upgrade_allowed
                                && (f.quality.tier < profile.cutoff
                                    || f.quality.cf_score < profile.upgrade_until_cf_score)
                        }
                    };
                    if needs {
                        let q = SearchQuery {
                            mode: SearchMode::Movie,
                            q: Some(format!("{} {}", item.title, year)),
                            tmdbid: *tmdb_id,
                            imdbid: imdb_id.clone(),
                            cats: vec![2000],
                            ..SearchQuery::default()
                        };
                        out.push(WantedSearch {
                            item_id: item.id,
                            title: item.title.clone(),
                            media_kind: MediaKind::Movie,
                            quality_profile: item.quality_profile.clone(),
                            query: q,
                            season: None,
                            episode: None,
                            existing: file.as_ref().map(|f| f.quality.clone()),
                        });
                    }
                }
                LibraryItemKind::Series { tvdb_id, episodes } => {
                    for ep in episodes {
                        if !ep.monitored {
                            continue;
                        }
                        let needs = match &ep.file {
                            None => true,
                            Some(f) => {
                                profile.upgrade_allowed
                                    && (f.quality.tier < profile.cutoff
                                        || f.quality.cf_score < profile.upgrade_until_cf_score)
                            }
                        };
                        if needs {
                            let q = SearchQuery {
                                mode: SearchMode::TvSearch,
                                q: Some(item.title.clone()),
                                season: Some(ep.season),
                                ep: Some(ep.episode),
                                tvdbid: *tvdb_id,
                                cats: vec![5000],
                                ..SearchQuery::default()
                            };
                            out.push(WantedSearch {
                                item_id: item.id,
                                title: item.title.clone(),
                                media_kind: MediaKind::Tv,
                                quality_profile: item.quality_profile.clone(),
                                query: q,
                                season: Some(ep.season),
                                episode: Some(ep.episode),
                                existing: ep.file.as_ref().map(|f| f.quality.clone()),
                            });
                        }
                    }
                }
                LibraryItemKind::Album { artist, file, .. } => {
                    let needs = match file {
                        None => true,
                        Some(f) => profile.upgrade_allowed && f.quality.tier < profile.cutoff,
                    };
                    if needs {
                        let q = SearchQuery {
                            mode: SearchMode::Music,
                            q: Some(format!("{} {}", artist, item.title)),
                            cats: vec![3000],
                            ..SearchQuery::default()
                        };
                        out.push(WantedSearch {
                            item_id: item.id,
                            title: item.title.clone(),
                            media_kind: MediaKind::Music,
                            quality_profile: item.quality_profile.clone(),
                            query: q,
                            season: None,
                            episode: None,
                            existing: file.as_ref().map(|f| f.quality.clone()),
                        });
                    }
                }
            }
        }
        out
    }

    /// Evaluates merged Torznab results for a [`WantedSearch`], picks the highest-scoring
    /// accepted release, and grabs it into `sex_torrent::session::Session` via `QbApiRouter`.
    pub fn evaluate_and_grab(
        &mut self,
        want: &WantedSearch,
        results: &[IndexerResult],
        now: Millis,
    ) -> Option<GrabOutcome> {
        let profile = self.profiles.get(&want.quality_profile)?.clone();
        let mut best: Option<(i32, &IndexerResult, ParsedRelease, UpgradeDecision)> = None;

        for res in results {
            let Some(_url) = res.torrent_url() else {
                continue;
            };
            let parsed = parse_arr_release(&res.title);
            let is_freeleech = res.download_factor == Some(0.0);
            let decision = evaluate_candidate(
                &profile,
                &self.blocklist,
                want.existing.as_ref(),
                &res.title,
                res.info_hash,
                &parsed,
                res.seeders,
                is_freeleech,
            );
            if let Some(score) = decision.total_score() {
                let rank = score.saturating_add(res.score);
                if best.as_ref().is_none_or(|(b, _, _, _)| rank > *b) {
                    best = Some((rank, res, parsed, decision));
                }
            }
        }

        let (_, winner, parsed, decision) = best?;
        let magnet = winner.magnet.as_deref()?;
        let category = match want.media_kind {
            MediaKind::Tv => "tv",
            MediaKind::Movie => "movies",
            MediaKind::Music => "music",
            MediaKind::Unknown => "",
        };
        let hash = self
            .qb
            .add_magnet(
                magnet,
                Some(category),
                vec![String::from("sex-acquire")],
                None,
                false,
                &self.vpn,
                now,
            )
            .ok()?;

        let (tier, cf_score) = match &decision {
            UpgradeDecision::Accept { tier, cf_score, .. } => (*tier, *cf_score),
            UpgradeDecision::Upgrade {
                new_tier, new_cf, ..
            } => (*new_tier, *new_cf),
            UpgradeDecision::Reject(_) => return None,
        };

        let request_id = self
            .requests
            .iter_mut()
            .find(|r| r.library_item_id == Some(want.item_id))
            .map(|r| {
                r.status = RequestStatus::Downloading;
                r.id
            });

        self.active_grabs.insert(
            hash,
            ActiveGrab {
                torrent_hash: hash,
                item_id: want.item_id,
                request_id,
                season: want.season,
                episode: want.episode,
                release_title: winner.title.clone(),
                parsed,
                tier,
                cf_score,
                grabbed_at_ms: now,
            },
        );

        Some(GrabOutcome {
            torrent_hash: hash,
            release_title: winner.title.clone(),
            indexer: winner.indexer.clone(),
            decision,
        })
    }

    /// Completes a grabbed torrent, builds its zero-copy `sexfiles` [`ImportPlan`],
    /// updates library + request state, queues Bazarr subtitle wants, and emits a
    /// [`MediaSrvNotification`] for `sex-media-srv`.
    pub fn on_torrent_completed(
        &mut self,
        hash: &TorrentKey,
        source_file_path: &str,
        now: Millis,
    ) -> Option<ImportPlan> {
        self.qb.mark_completed(hash, (now / 1000) as i64);
        let grab = self.active_grabs.remove(hash)?;
        let item = self.library.get_mut(&grab.item_id)?;

        let dest = build_canonical_path(item, &grab);
        let imported = ImportedFile {
            canonical_path: dest.clone(),
            quality: ExistingQuality {
                tier: grab.tier,
                cf_score: grab.cf_score,
                proper: grab.parsed.base.proper,
            },
            imported_at_ms: now,
            subtitle_languages: Vec::new(),
        };

        let media_kind = item.media_kind();
        let sub_langs = item.subtitle_languages.clone();

        match &mut item.kind {
            LibraryItemKind::Movie { file, .. } => *file = Some(imported),
            LibraryItemKind::Album { file, .. } => *file = Some(imported),
            LibraryItemKind::Series { episodes, .. } => {
                if let (Some(s), Some(e)) = (grab.season, grab.episode) {
                    if let Some(ep) = episodes
                        .iter_mut()
                        .find(|x| x.season == s && x.episode == e)
                    {
                        ep.file = Some(imported);
                    }
                }
            }
        }

        if let Some(req_id) = grab.request_id {
            if let Some(req) = self.requests.iter_mut().find(|r| r.id == req_id) {
                req.status = RequestStatus::Available;
            }
        }

        for lang in sub_langs {
            self.subtitles.push(SubtitleWant {
                item_id: grab.item_id,
                media_path: dest.clone(),
                language: lang,
                fulfilled_path: None,
            });
        }

        let lend_token = self.next_lend_token;
        self.next_lend_token += 1;
        self.notifications.push(MediaSrvNotification {
            item_id: grab.item_id,
            media_kind,
            canonical_path: dest.clone(),
            mode: self.import_mode,
            lend_token,
        });

        Some(ImportPlan {
            torrent_hash: *hash,
            item_id: grab.item_id,
            source_path: String::from(source_file_path),
            destination_path: dest,
            mode: self.import_mode,
            tier: grab.tier,
            cf_score: grab.cf_score,
        })
    }

    /// Authorizes a Bazarr subtitle provider query through [`VpnGuard`].
    pub fn authorize_subtitle_search(
        &mut self,
        provider_ip: Ip,
        provider_port: u16,
        now: Millis,
    ) -> Result<EgressPermit, EgressBlockedReason> {
        self.vpn
            .authorize(EgressKind::SubtitleQuery, provider_ip, provider_port, true, now)
    }

    /// Records a downloaded subtitle sidecar (`.srt` / `.ass`) for a pending [`SubtitleWant`].
    pub fn fulfill_subtitle(&mut self, item_id: u64, language: &str, subtitle_path: &str) -> bool {
        let Some(want) = self
            .subtitles
            .iter_mut()
            .find(|w| w.item_id == item_id && w.language == language && w.fulfilled_path.is_none())
        else {
            return false;
        };
        want.fulfilled_path = Some(String::from(subtitle_path));
        if let Some(item) = self.library.get_mut(&item_id) {
            match &mut item.kind {
                LibraryItemKind::Movie { file: Some(f), .. }
                | LibraryItemKind::Album { file: Some(f), .. } => {
                    if !f.subtitle_languages.iter().any(|l| l == language) {
                        f.subtitle_languages.push(String::from(language));
                    }
                }
                LibraryItemKind::Series { episodes, .. } => {
                    for ep in episodes.iter_mut() {
                        if let Some(f) = &mut ep.file {
                            if f.canonical_path == want.media_path
                                && !f.subtitle_languages.iter().any(|l| l == language)
                            {
                                f.subtitle_languages.push(String::from(language));
                            }
                        }
                    }
                }
                _ => {}
            }
        }
        true
    }

    /// Runs a Denim `AggressiveIdle` accounting pass, updating cold-slab footprints
    /// and returning whether `servers/denim` should pack cold pages.
    pub fn poll_denim_hint(&mut self, now: Millis) -> DenimHint {
        self.denim.update_region_size(
            ColdRegionKind::IndexerCache,
            self.indexers.cache_approx_bytes(),
        );
        self.denim.update_region_size(
            ColdRegionKind::SeenFeedKeys,
            self.indexers.rss_seen_approx_bytes(),
        );
        self.denim.update_region_size(
            ColdRegionKind::BlocklistArchive,
            self.blocklist.approx_bytes(),
        );
        self.denim.update_region_size(
            ColdRegionKind::CompletedLibraryIndex,
            self.library.len() * 256,
        );

        let active_torrents = self.qb.session.scheduled();
        let pending_jobs = self.active_grabs.len()
            + self
                .subtitles
                .iter()
                .filter(|s| s.fulfilled_path.is_none())
                .count();
        self.denim.on_poll_cycle(now, active_torrents, pending_jobs)
    }
}

fn build_canonical_path(item: &LibraryItem, grab: &ActiveGrab) -> String {
    let root = item.root_folder.trim_end_matches('/');
    match &item.kind {
        LibraryItemKind::Movie { year, .. } => format!(
            "{}/{} ({})/{} ({}) [{}].mkv",
            root,
            item.title,
            year,
            item.title,
            year,
            grab.tier.as_str()
        ),
        LibraryItemKind::Series { .. } => {
            let s = grab.season.unwrap_or(1);
            let e = grab.episode.unwrap_or(1);
            format!(
                "{}/{}/Season {:02}/{} - S{:02}E{:02} [{}].mkv",
                root,
                item.title,
                s,
                item.title,
                s,
                e,
                grab.tier.as_str()
            )
        }
        LibraryItemKind::Album { artist, year, .. } => format!(
            "{}/{}/{} ({}) [{}]",
            root,
            artist,
            item.title,
            year,
            grab.tier.as_str()
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TORZNAB_MOVIE_XML: &str = r#"<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0" xmlns:torznab="http://torznab.com/schemas/2015/feed">
  <channel>
    <title>Prowlarr</title>
    <item>
      <title>Dune.Part.Two.2024.1080p.WEB-DL.DDP5.1.H.264-GRP</title>
      <size>8589934592</size>
      <torznab:attr name="seeders" value="40" />
      <torznab:attr name="peers" value="45" />
      <torznab:attr name="magneturl" value="magnet:?xt=urn:btih:1111111111111111111111111111111111111111&amp;dn=Dune.Part.Two.2024.1080p.WEB-DL" />
    </item>
    <item>
      <title>Dune.Part.Two.2024.2160p.UHD.BluRay.REMUX.DV.HDR10.TrueHD.Atmos.7.1.HEVC-FraMeSToR</title>
      <size>75161927680</size>
      <torznab:attr name="seeders" value="120" />
      <torznab:attr name="peers" value="130" />
      <torznab:attr name="downloadvolumefactor" value="0" />
      <torznab:attr name="magneturl" value="magnet:?xt=urn:btih:2222222222222222222222222222222222222222&amp;dn=Dune.Part.Two.2024.2160p.REMUX" />
    </item>
  </channel>
</rss>"#;

    #[test]
    fn end_to_end_request_search_grab_import_and_subtitles() {
        let mut engine = AcquireEngine::new(
            VpnGuard::strict("wg0", "nl-ams-01"),
            "/srv/media/downloads",
        );
        engine.indexers.add_indexer(IndexerConfig::new(
            1,
            "IndexerA",
            "https://indexer.example/api",
            "secret-key",
            Ip::V4([203, 0, 113, 10]),
        ));

        // 1. User submits a Seerr request -> approved into Radarr library.
        let req_id = engine.submit_request(
            "alice",
            MediaKind::Movie,
            "Dune Part Two",
            Some(2024),
            Some(693134),
            "UHD-2160p-DV",
            1_000,
        );
        let item_id = engine
            .approve_request(req_id, "/srv/media/movies", vec![String::from("en")])
            .unwrap();

        // 2. Wanted scheduler produces a movie search.
        let wanted = engine.collect_wanted_searches();
        assert_eq!(wanted.len(), 1);
        assert_eq!(wanted[0].item_id, item_id);

        // 3. Planning search while VPN tunnel is DOWN is blocked by KillSwitch::Strict!
        assert_eq!(
            engine
                .indexers
                .plan_search(&wanted[0].query, &mut engine.vpn, 2_000),
            Err(EgressBlockedReason::TunnelDown)
        );

        // 4. Bring VPN tunnel UP -> search is planned & rate-limited.
        engine.vpn.mark_tunnel_up(2_500);
        let planned = engine
            .indexers
            .plan_search(&wanted[0].query, &mut engine.vpn, 3_000)
            .unwrap();
        assert_eq!(planned.len(), 1);
        assert!(planned[0].url.contains("t=movie"));
        assert!(planned[0].url.contains("tmdbid=693134"));

        // Immediate second query within min_interval_ms (2000ms) is rate-limited.
        let rate_limited = engine
            .indexers
            .plan_search(&wanted[0].query, &mut engine.vpn, 3_500)
            .unwrap();
        assert!(rate_limited.is_empty());

        // 5. Ingest Torznab XML -> merge_and_rank -> evaluate_and_grab picks 2160p DV Atmos Remux!
        let merged = engine
            .indexers
            .ingest_responses(&[("IndexerA", TORZNAB_MOVIE_XML.as_bytes())], &wanted[0].query)
            .unwrap();
        let grab = engine
            .evaluate_and_grab(&wanted[0], &merged, 4_000)
            .expect("should grab best release");
        assert_eq!(grab.torrent_hash, [0x22; 20]);
        assert_eq!(engine.qb.session.len(), 1);
        assert_eq!(engine.requests()[0].status, RequestStatus::Downloading);

        // 6. Torrent finishes -> zero-copy DMA-lend import -> MediaSrvNotification + Bazarr subtitle want.
        let plan = engine
            .on_torrent_completed(
                &grab.torrent_hash,
                "/srv/media/downloads/movies/Dune.Part.Two.2024.2160p.REMUX.mkv",
                50_000,
            )
            .expect("import plan");
        assert_eq!(plan.mode, ImportMode::DmaLendReadOnly);
        assert_eq!(
            plan.destination_path,
            "/srv/media/movies/Dune Part Two (2024)/Dune Part Two (2024) [Remux-2160p].mkv"
        );
        assert_eq!(engine.requests()[0].status, RequestStatus::Available);

        let notifs = engine.drain_media_srv_notifications();
        assert_eq!(notifs.len(), 1);
        assert_eq!(notifs[0].lend_token, 1);
        assert_eq!(notifs[0].media_kind, MediaKind::Movie);

        // 7. Bazarr subtitle want was queued -> authorize through VPN -> fulfill.
        assert_eq!(engine.subtitle_wants().len(), 1);
        assert_eq!(engine.subtitle_wants()[0].language, "en");
        engine.vpn.heartbeat(51_000);
        assert!(engine
            .authorize_subtitle_search(Ip::V4([198, 51, 100, 99]), 443, 52_000)
            .is_ok());
        assert!(engine.fulfill_subtitle(
            item_id,
            "en",
            "/srv/media/movies/Dune Part Two (2024)/Dune Part Two (2024) [Remux-2160p].en.srt"
        ));

        // 8. Denim AggressiveIdle sweeps cold slabs after 2 idle poll passes.
        engine
            .denim
            .record_region(ColdRegionKind::IndexerCache, 32 * 1024, 10_000);
        assert_eq!(engine.poll_denim_hint(100_000), DenimHint::StayHot);
        match engine.poll_denim_hint(160_000) {
            DenimHint::SweepColdPages {
                idle_cycles,
                total_reclaimable_pages,
                ..
            } => {
                assert_eq!(idle_cycles, 2);
                assert!(total_reclaimable_pages >= 1);
            }
            DenimHint::StayHot => panic!("expected Denim SweepColdPages after 2 idle cycles"),
        }
    }
}
