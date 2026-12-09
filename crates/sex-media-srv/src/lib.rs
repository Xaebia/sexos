// SPDX-License-Identifier: GPL-3.0-only
//! **SexOS Server Edition — Engine 4 (`sex-media-srv`)**
//!
//! Unified, `#![no_std]` + `alloc`, non-POSIX Media, Audio, Books & Live TV Streaming
//! Server Engine consolidating Jellyfin/Emby + Navidrome + Koito + Kavita +
//! Audiobookshelf + Dispatcharr IPTV into a single lean Rust engine (~32–48 MiB RAM
//! vs. ~1.6 GiB across 6 Linux containers).
//!
//! # Modules
//! - [`catalog`]: Compact unified library (Movies, Series/Seasons/Episodes, Artists/Albums/Tracks,
//!   Books/Comics, Audiobooks, Live TV) with fast prefix/substring search, continue-watching/listening
//!   queues, Koito-compatible scrobble history, and zero-copy [`catalog::FileLendRef`] handles.
//! - [`jellyfin`]: Jellyfin/Emby REST API + Direct-Play / Remux / HW-Transcode (Intel QSV/VAAPI &
//!   NVIDIA NVDEC/NVENC) planner + adaptive HLS master/media playlist generator.
//! - [`subsonic`]: OpenSubsonic REST API (`/rest/*`) with compliant `subsonic-response` JSON
//!   envelopes, scrobbling, starring, and zero-copy or transcoded audio streaming.
//! - [`books`]: OPDS 2.0 JSON catalog/search feeds + Audiobookshelf libraries, chapters, and
//!   per-user audiobook/e-book progress sync.
//! - [`iptv`]: Native `#EXTM3U`/`#EXTINF` playlist parser, XMLTV EPG parser (via `sex-xml`),
//!   HDHomeRun emulation (`/discover.json`, `/lineup_status.json`, `/lineup.json`, `/playlist.m3u`),
//!   and virtual tuner stream lease pool.
//! - [`http`]: `#![no_std]` HTTP request/response types and zero-copy [`http::StreamDescriptor`]s.
//! - [`json`]: Zero-dependency `#![no_std]` JSON serializer and lightweight field extractor.

#![no_std]

extern crate alloc;

pub mod books;
pub mod catalog;
pub mod http;
pub mod iptv;
pub mod jellyfin;
pub mod json;
pub mod subsonic;

use crate::catalog::{Catalog, LiveChannelMeta};
use crate::http::{HttpRequest, HttpResponse, ServerConfig};
use crate::iptv::IptvRegistry;

/// Top-level unified SexOS Media Server Engine state & HTTP dispatcher.
#[derive(Clone, Debug)]
pub struct MediaServer {
    pub config: ServerConfig,
    pub catalog: Catalog,
    pub iptv: IptvRegistry,
}

impl MediaServer {
    pub fn new(config: ServerConfig, tuner_count: u32) -> Self {
        Self {
            config,
            catalog: Catalog::new(),
            iptv: IptvRegistry::new(tuner_count),
        }
    }

    /// Mirror all loaded IPTV channels into the unified [`Catalog`] so they are searchable
    /// alongside Movies, Episodes, Music, Books, and Audiobooks.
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

    /// Route an incoming [`HttpRequest`] across all 4 protocol adapters:
    /// Jellyfin/Emby -> OpenSubsonic -> OPDS 2.0 / Audiobookshelf -> HDHomeRun / IPTV.
    pub fn handle(&mut self, req: &HttpRequest) -> HttpResponse {
        if let Some(resp) = jellyfin::handle_request(&mut self.catalog, &self.config, req) {
            return resp;
        }
        if let Some(resp) = subsonic::handle_request(&mut self.catalog, req) {
            return resp;
        }
        if let Some(resp) = books::handle_request(&mut self.catalog, &self.config, req) {
            return resp;
        }
        if let Some(resp) = iptv::handle_request(&mut self.iptv, &self.config, req) {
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
