// SPDX-License-Identifier: GPL-3.0-only
//! **SexOS Server Edition — Engine 4 (`sex-media-srv` / Brootlite & Qupid Media Cloud)**
//!
//! Unified, `#![no_std]` + `alloc`, non-POSIX Media, Audio, Photos, Books, Documents,
//! Live TV/DVR & Stream Analytics Server Engine consolidating:
//! Jellyfin/Emby + Navidrome + Koito + Kavita + Audiobookshelf + Dispatcharr + Tracearr
//! into a single lean Rust engine.
//!
//! # Modules
//! - [`catalog`]: Compact unified library (Movies, Series/Seasons/Episodes, Artists/Albums/Tracks,
//!   Books/Comics, Audiobooks, Photos/HomeVideos, Documents, Live TV) with fast prefix/substring
//!   search, continue-watching/listening queues, Koito-compatible scrobble history, and zero-copy
//!   [`catalog::FileLendRef`] handles.
//! - [`ingest`]: Unified upload, magic-byte/extension auto-classifier, metadata/artwork extractor,
//!   library scanner, and zero-copy `sex-acquire` CoW-reflink import hook.
//! - [`jellyfin`]: Jellyfin/Emby REST API + Direct-Play / Remux / HW-Transcode (Intel QSV/VAAPI &
//!   NVIDIA NVDEC/NVENC) planner + adaptive HLS master/media playlist generator.
//! - [`transcode`]: `#![no_std]` HW transcode job scheduler & LRU segment descriptor cache with
//!   pluggable codec backends, per-session ABR adaptation, and WebVTT/burn-in subtitle support.
//! - [`subsonic`]: OpenSubsonic REST API (`/rest/*`) with compliant `subsonic-response` JSON
//!   envelopes, scrobbling, starring, and zero-copy or transcoded audio streaming.
//! - [`books`]: OPDS 2.0 JSON catalog/search feeds + Audiobookshelf libraries, chapters, and
//!   per-user audiobook/e-book progress sync.
//! - [`iptv`]: Native `#EXTM3U`/`#EXTINF` playlist parser, XMLTV EPG parser (via `sex-xml`),
//!   HDHomeRun emulation, virtual tuner stream lease pool, scheduled EPG DVR recordings,
//!   series-pass rules, time-shift ring buffers, and Dispatcharr channel-group/logo management.
//! - [`analytics`]: Tracearr stream analytics, active session telemetry, bandwidth tracking,
//!   watch history, and watch-time leaderboards.
//! - [`webui`]: Embedded zero-CDN dark-mode Brootlite / Qupid Media Cloud HTML5/CSS/JS SPA,
//!   Multipass user badge, Koito scrobble feed, and Watch-Party link generator.
//! - [`http`]: `#![no_std]` HTTP request/response types and zero-copy [`http::StreamDescriptor`]s.
//! - [`json`]: Zero-dependency `#![no_std]` JSON serializer and lightweight field extractor.

#![no_std]

extern crate alloc;

pub mod analytics;
pub mod books;
pub mod catalog;
pub mod http;
pub mod ingest;
pub mod iptv;
pub mod jellyfin;
pub mod json;
pub mod subsonic;
pub mod transcode;
pub mod webui;

use crate::analytics::StreamAnalytics;
use crate::catalog::{Catalog, LiveChannelMeta};
use crate::http::{HttpRequest, HttpResponse, ServerConfig};
use crate::ingest::IngestPipeline;
use crate::iptv::IptvRegistry;
use crate::transcode::{CodecBackendKind, TranscodeScheduler};

/// Top-level unified SexOS Media Cloud Engine state & HTTP dispatcher.
#[derive(Clone, Debug)]
pub struct MediaServer {
    pub config: ServerConfig,
    pub catalog: Catalog,
    pub iptv: IptvRegistry,
    pub ingest: IngestPipeline,
    pub analytics: StreamAnalytics,
    pub transcode: TranscodeScheduler,
}

impl MediaServer {
    pub fn new(config: ServerConfig, tuner_count: u32) -> Self {
        let backend = CodecBackendKind::from_hw_accel(config.hw_accel);
        Self {
            config,
            catalog: Catalog::new(),
            iptv: IptvRegistry::new(tuner_count),
            ingest: IngestPipeline::new(),
            analytics: StreamAnalytics::new(),
            transcode: TranscodeScheduler::new(backend, 256),
        }
    }

    /// Mirror all loaded IPTV channels into the unified [`Catalog`] so they are searchable
    /// alongside Movies, Episodes, Music, Books, Audiobooks, Photos, and Documents.
    pub fn sync_iptv_to_catalog(&mut self) -> usize {
        let mut added = 0;
        for ch in &self.iptv.channels {
            self.catalog.add_live_channel(
                ch.display_name.clone(),
                LiveChannelMeta {
                    tvg_id: ch.tvg_id.clone(),
                    guide_number: ch.guide_number.clone(),
                    group: ch.group_title.clone(),
                    logo_url: ch.tvg_logo.clone(),
                    stream_url: ch.stream_url.clone(),
                    hd: ch.hd,
                },
            );
            added += 1;
        }
        added
    }

    /// Route an incoming [`HttpRequest`] across all unified Media Cloud adapters:
    /// WebUI -> Ingest/Upload -> Analytics (Tracearr) -> Transcode ->
    /// Jellyfin/Emby -> OpenSubsonic -> OPDS 2.0 / Audiobookshelf -> HDHomeRun / IPTV / DVR.
    pub fn handle(&mut self, req: &HttpRequest) -> HttpResponse {
        if let Some(resp) = webui::handle_request(&self.catalog, &self.config, req) {
            return resp;
        }
        if let Some(resp) = ingest::handle_request(&mut self.ingest, &mut self.catalog, req) {
            return resp;
        }
        if let Some(resp) = analytics::handle_request(&mut self.analytics, &self.catalog, req) {
            return resp;
        }
        if let Some(resp) =
            transcode::handle_request(&mut self.transcode, &self.catalog, &self.config, req)
        {
            return resp;
        }
        if let Some(resp) = jellyfin::handle_request(&mut self.catalog, &self.config, req) {
            return resp;
        }
        if let Some(resp) = subsonic::handle_request(&mut self.catalog, req) {
            return resp;
        }
        if let Some(resp) = books::handle_request(&mut self.catalog, &self.config, req) {
            return resp;
        }
        if let Some(resp) = iptv::handle_request(&mut self.iptv, &self.catalog, &self.config, req) {
            return resp;
        }
        HttpResponse::not_found("no matching route in sex-media-srv")
    }
}

impl Default for MediaServer {
    fn default() -> Self {
        Self::new(ServerConfig::default(), 4)
    }
}
