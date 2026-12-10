// SPDX-License-Identifier: GPL-3.0-only
//! **Engine 3 of SexOS Server Edition (`sex-acquire`)**: Unified Acquisition & Media
//! Automation Engine.
//!
//! Consolidates qBittorrent + Prowlarr + Sonarr + Radarr + Lidarr + Whisparr + Bazarr +
//! Seerr into a single `#![no_std]` Rust engine built directly on top of `sex-torrent`
//! (19.5k LoC), strictly confined by `vpn_guard` (`KillSwitch::Strict` + DNS leak guard)
//! and `Denim` `AggressiveIdle` cold-page hinting.
//!
//! ## Modules
//! - [`vpn_guard`]: Strict VPN kill-switch, tunnel liveness/region tracking, DNS leak
//!   guard, and `sex_torrent::anonymous::AnonymousPolicy` enforcement with audit counters.
//! - [`qb_api`]: qBittorrent WebAPI v2 compatibility router (`/api/v2/...`) bridged
//!   directly to `sex_torrent::session::Session`.
//! - [`release_parser`]: Unified `*Arr` release title parser extending
//!   `sex_torrent::rules::parse_release` with movie year, HDR/Dolby Vision, Atmos/TrueHD,
//!   release group, and lossless music metadata.
//! - [`quality`]: Quality tiers, custom format scoring, cutoff-unmet upgrade decisions,
//!   and hash/title/group blocklist rejection.
//! - [`arr`]: Unified library, wanted scheduler, rate-limited Torznab/RSS indexer
//!   aggregator, Seerr request queue, Bazarr subtitle queue, and zero-copy `sexfiles`
//!   DMA-lend import hooks for `sex-media-srv`.
//! - [`denim_hint`]: `Denim` `AggressiveIdle` idle-cycle tracking and cold-slab page
//!   accounting.

#![no_std]
extern crate alloc;
#[cfg(test)]
extern crate std;

pub mod arr;
pub mod denim_hint;
pub mod indexers;
pub mod qb_api;
pub mod quality;
pub mod release_parser;
pub mod requests;
pub mod subtitles;
pub mod vpn_guard;
pub mod webui;

pub use arr::{
    AcquireEngine, ActiveGrab, EpisodeEntry, GrabOutcome, ImportMode, ImportPlan, ImportedFile,
    IndexerAggregator, IndexerConfig, LibraryItem, LibraryItemKind, MediaRequest,
    MediaSrvNotification, PlannedIndexerQuery, RequestStatus, SubtitleWant, WantedSearch,
};
pub use denim_hint::{ColdRegion, ColdRegionKind, DenimHint, DenimIdleStats, DenimIdleTracker, DenimPolicy};
pub use indexers::{
    parse_indexer_xml, FanOutRequest, IndexerClient, IndexerEndpoint, IndexerHealth,
    IndexerProtocol, IndexerXmlError, ParsedIndexerItem, ProtocolQuery, ProtocolSearchMode,
};
pub use qb_api::{CategorySpec, DeleteRecord, QbApiRouter, QbAuthConfig, TorrentMeta, QB_APP_VERSION, QB_WEBAPI_VERSION};
pub use quality::{
    evaluate_candidate, BlockEntry, BlockReason, Blocklist, CustomFormatCondition,
    CustomFormatRule, ExistingQuality, QualityProfile, QualityTier, RejectReason, UpgradeDecision,
};
pub use release_parser::{parse_arr_release, AudioCodec, HdrFormat, MediaKind, ParsedRelease};
pub use requests::{
    MultipassRole, MultipassUser, PortalRequest, QuotaUsage, RequestEventKind, RequestMediaType,
    RequestNotification, RequestPortal, RequestPortalError, RoleQuotaPolicy, SubmitRequestParams,
    WebhookTarget, WEEKLY_QUOTA_WINDOW_MS,
};
pub use subtitles::{
    build_sidecar_path, compute_opensubtitles_hash, format_opensubtitles_hash,
    score_subtitle_candidate, EmbeddedSubtitleTrack, MediaSubtitleProbe, PlannedSubtitleQuery,
    SubtitleCandidate, SubtitleEngine, SubtitleFormat, SubtitleLanguageSpec, SubtitleProfile,
    SubtitleProviderConfig, SubtitleProviderKind, SubtitleResolution, SubtitleScore,
    SubtitleSidecarPlan, SubtitleTask, WhisperTranscribeJob,
};
pub use vpn_guard::{
    EgressBlockedReason, EgressKind, EgressPermit, KillSwitch, TunnelState, VpnAuditStats,
    VpnGuard, VpnGuardConfig,
};
pub use webui::{render_webui_response, SWINGERS_WEBUI_HTML, WEBUI_CONTENT_TYPE};
