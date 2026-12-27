// SPDX-License-Identifier: GPL-3.0-only
//! Hardware Transcode Pipeline Bridge (`transcode`).
//!
//! `#![no_std]` + `alloc` transcode job scheduler and LRU segment descriptor cache
//! bridging the HLS planner in [`crate::jellyfin`] to pluggable HW codec backends:
//! - [`CodecBackendKind::NvencNvdec`] (NVIDIA `sex-gpu-nv`)
//! - [`CodecBackendKind::IntelQsvVaapi`] (Intel QuickSync / VAAPI)
//! - [`CodecBackendKind::SoftwareCopyRemux`] (zero-transcode copy/remux or CPU fallback)
//!
//! Features per-session adaptive bitrate (ABR) ladder adaptation and subtitle
//! burn-in / WebVTT extraction.

use crate::catalog::{Catalog, FileLendRef, ItemId, MediaKind, UserId, VideoStreamInfo};
use crate::http::{HttpRequest, HttpResponse, HwAccelBackend, Method, ServerConfig, StreamDescriptor};
use crate::jellyfin::{self, ClientProfile, PlayDecision};
use crate::json::{self, JsonBuf};
use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

/// Maximum concurrent + retained transcode jobs tracked by [`TranscodeScheduler`].
pub const MAX_TRANSCODE_JOBS: usize = 256;

/// Maximum SRT subtitle body accepted by `/api/v1/transcode/subtitles/vtt` (2 MiB).
const MAX_SUBTITLE_BODY_BYTES: usize = 2 * 1024 * 1024;

/// Pluggable hardware/software codec backend selector.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CodecBackendKind {
    NvencNvdec,
    IntelQsvVaapi,
    SoftwareCopyRemux,
}

impl CodecBackendKind {
    pub fn from_hw_accel(hw: HwAccelBackend) -> Self {
        match hw {
            HwAccelBackend::NvidiaNvdecNvenc => CodecBackendKind::NvencNvdec,
            HwAccelBackend::IntelQuickSyncVaapi => CodecBackendKind::IntelQsvVaapi,
            HwAccelBackend::Software => CodecBackendKind::SoftwareCopyRemux,
        }
    }

    pub fn to_hw_accel(self) -> HwAccelBackend {
        match self {
            CodecBackendKind::NvencNvdec => HwAccelBackend::NvidiaNvdecNvenc,
            CodecBackendKind::IntelQsvVaapi => HwAccelBackend::IntelQuickSyncVaapi,
            CodecBackendKind::SoftwareCopyRemux => HwAccelBackend::Software,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            CodecBackendKind::NvencNvdec => "nvenc-nvdec",
            CodecBackendKind::IntelQsvVaapi => "intel-qsv-vaapi",
            CodecBackendKind::SoftwareCopyRemux => "software-copy-remux",
        }
    }

    pub fn capabilities(self) -> CodecCapabilities {
        match self {
            CodecBackendKind::NvencNvdec => CodecCapabilities {
                max_concurrent_sessions: 8,
                supports_hevc_encode: true,
                supports_av1_decode: true,
                supports_hdr_tonemap: true,
                supports_subtitle_burnin: true,
            },
            CodecBackendKind::IntelQsvVaapi => CodecCapabilities {
                max_concurrent_sessions: 6,
                supports_hevc_encode: true,
                supports_av1_decode: true,
                supports_hdr_tonemap: true,
                supports_subtitle_burnin: true,
            },
            CodecBackendKind::SoftwareCopyRemux => CodecCapabilities {
                max_concurrent_sessions: 4,
                supports_hevc_encode: false,
                supports_av1_decode: true,
                supports_hdr_tonemap: false,
                supports_subtitle_burnin: true,
            },
        }
    }
}

/// Hardware/software encoder capabilities reported by a [`TranscodeBackend`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CodecCapabilities {
    pub max_concurrent_sessions: u32,
    pub supports_hevc_encode: bool,
    pub supports_av1_decode: bool,
    pub supports_hdr_tonemap: bool,
    pub supports_subtitle_burnin: bool,
}

/// Trait implemented by host runtime codec bridges (`sex-codecs`, `sex-gpu-nv`, VAAPI)
/// to execute scheduled segment descriptors.
pub trait TranscodeBackend {
    fn kind(&self) -> CodecBackendKind;
    fn capabilities(&self) -> CodecCapabilities {
        self.kind().capabilities()
    }
    /// Plan or execute one segment, returning estimated encoded byte size on success.
    fn plan_segment(&self, desc: &StreamDescriptor, subtitle: &SubtitleMode) -> Result<u64, TranscodeError>;
}

/// Built-in `#![no_std]` descriptor planner backend used when running headless/embedded.
#[derive(Clone, Copy, Debug)]
pub struct DescriptorOnlyBackend(pub CodecBackendKind);

impl TranscodeBackend for DescriptorOnlyBackend {
    fn kind(&self) -> CodecBackendKind {
        self.0
    }

    fn plan_segment(&self, desc: &StreamDescriptor, _subtitle: &SubtitleMode) -> Result<u64, TranscodeError> {
        match desc {
            StreamDescriptor::HlsSegment {
                duration_ms,
                target_bitrate_kbps,
                ..
            } => {
                let bytes = (*target_bitrate_kbps as u64)
                    .saturating_mul(*duration_ms)
                    / 8;
                Ok(bytes.max(1024))
            }
            StreamDescriptor::DirectFile(f) => Ok(f.size_bytes),
            _ => Err(TranscodeError::UnsupportedDescriptor),
        }
    }
}

/// Subtitle delivery mode for a transcode job.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SubtitleMode {
    None,
    /// Extract text subtitles to a sidecar WebVTT track (no video re-encode required).
    WebVttSidecar {
        track_index: u32,
        language: String,
    },
    /// Burn bitmap/ASS/PGS subtitles into video frames during HW/SW transcode.
    BurnIn {
        track_index: u32,
        language: String,
        format: String,
    },
}

impl SubtitleMode {
    pub fn as_str(&self) -> &'static str {
        match self {
            SubtitleMode::None => "none",
            SubtitleMode::WebVttSidecar { .. } => "webvtt_sidecar",
            SubtitleMode::BurnIn { .. } => "burn_in",
        }
    }

    pub fn requires_video_encode(&self) -> bool {
        matches!(self, SubtitleMode::BurnIn { .. })
    }
}

/// Convert an SRT subtitle payload into WebVTT (`WEBVTT`) in pure `#![no_std]`.
pub fn extract_webvtt_from_srt(srt: &str) -> String {
    let mut out = String::with_capacity(srt.len() + 16);
    out.push_str("WEBVTT\n\n");
    for raw_line in srt.lines() {
        let line = raw_line.trim_end_matches('\r');
        if line.contains("-->") {
            // Convert SRT timestamp commas (`00:01:02,345`) to WebVTT dots (`00:01:02.345`).
            for ch in line.chars() {
                out.push(if ch == ',' { '.' } else { ch });
            }
            out.push('\n');
        } else {
            out.push_str(line);
            out.push('\n');
        }
    }
    out
}

/// Per-session adaptive bitrate (ABR) state.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AdaptiveBitrateState {
    pub source_height: u32,
    pub source_bitrate_kbps: u32,
    pub current_height: u32,
    pub current_bitrate_kbps: u32,
    pub measured_bandwidth_kbps: u32,
    pub adaptations: u32,
}

const ABR_LADDER: &[(u32, u32)] = &[
    (2160, 20_000),
    (1080, 8_000),
    (720, 4_000),
    (480, 1_500),
    (360, 800),
];

impl AdaptiveBitrateState {
    pub fn new(source_height: u32, source_bitrate_kbps: u32, initial_height: u32, initial_bitrate_kbps: u32) -> Self {
        Self {
            source_height: source_height.max(360),
            source_bitrate_kbps: source_bitrate_kbps.max(500),
            current_height: initial_height.max(360),
            current_bitrate_kbps: initial_bitrate_kbps.max(500),
            measured_bandwidth_kbps: initial_bitrate_kbps.max(500),
            adaptations: 0,
        }
    }

    /// Adapt target height and bitrate to `measured_kbps` with 15% safety headroom,
    /// never upscaling beyond source resolution/bitrate.
    pub fn adapt(&mut self, measured_kbps: u32) -> (u32, u32) {
        self.measured_bandwidth_kbps = measured_kbps;
        let safe_budget = (measured_kbps as u64 * 85 / 100) as u32;
        let mut chosen = (360u32, 800u32.min(self.source_bitrate_kbps));

        for &(h, kbps) in ABR_LADDER {
            if h > self.source_height {
                continue;
            }
            let capped_kbps = kbps.min(self.source_bitrate_kbps);
            if capped_kbps <= safe_budget {
                chosen = (h, capped_kbps);
                break;
            }
        }

        if chosen.0 != self.current_height || chosen.1 != self.current_bitrate_kbps {
            self.current_height = chosen.0;
            self.current_bitrate_kbps = chosen.1;
            self.adaptations += 1;
        }
        chosen
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TranscodeJobState {
    Queued,
    Running,
    Completed,
    Cancelled,
}

impl TranscodeJobState {
    pub fn as_str(self) -> &'static str {
        match self {
            TranscodeJobState::Queued => "queued",
            TranscodeJobState::Running => "running",
            TranscodeJobState::Completed => "completed",
            TranscodeJobState::Cancelled => "cancelled",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TranscodeError {
    JobNotFound,
    SegmentOutOfRange,
    UnsupportedDescriptor,
    ItemNotVideo,
}

/// Scheduled HLS transcode/remux job.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TranscodeJob {
    pub job_id: u64,
    pub owner_id: Option<UserId>,
    pub session_id: String,
    pub item_id: ItemId,
    pub source: FileLendRef,
    pub backend: CodecBackendKind,
    pub remux_only: bool,
    pub video_codec: &'static str,
    pub audio_codec: &'static str,
    pub subtitle: SubtitleMode,
    pub abr: AdaptiveBitrateState,
    pub runtime_ms: u64,
    pub segment_secs: u32,
    pub total_segments: u32,
    pub completed_segments: u32,
    pub state: TranscodeJobState,
    pub created_epoch: u64,
    pub last_access_epoch: u64,
}

/// Cache key uniquely identifying an encoded HLS segment.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct SegmentCacheKey {
    pub item_id: ItemId,
    pub segment_index: u32,
    pub target_height: u32,
    pub target_bitrate_kbps: u32,
    pub burn_in_subs: bool,
}

/// Cached HLS segment descriptor entry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CachedSegmentDescriptor {
    pub key: SegmentCacheKey,
    pub descriptor: StreamDescriptor,
    pub estimated_bytes: u64,
    pub hits: u64,
    pub last_used_epoch: u64,
}

/// Scheduler + LRU segment cache bridging `jellyfin` HLS planning to HW codec backends.
#[derive(Clone, Debug)]
pub struct TranscodeScheduler {
    pub backend: CodecBackendKind,
    pub max_cache_entries: usize,
    next_job_id: u64,
    jobs: Vec<TranscodeJob>,
    segment_cache: BTreeMap<SegmentCacheKey, CachedSegmentDescriptor>,
    pub cache_hits: u64,
    pub cache_misses: u64,
}

impl Default for TranscodeScheduler {
    fn default() -> Self {
        Self::new(CodecBackendKind::IntelQsvVaapi, 256)
    }
}

impl TranscodeScheduler {
    pub fn new(backend: CodecBackendKind, max_cache_entries: usize) -> Self {
        Self {
            backend,
            max_cache_entries: max_cache_entries.max(8),
            next_job_id: 1,
            jobs: Vec::new(),
            segment_cache: BTreeMap::new(),
            cache_hits: 0,
            cache_misses: 0,
        }
    }

    pub fn jobs(&self) -> &[TranscodeJob] {
        &self.jobs
    }

    pub fn cache_len(&self) -> usize {
        self.segment_cache.len()
    }

    pub fn active_running_jobs(&self) -> usize {
        self.jobs
            .iter()
            .filter(|j| j.state == TranscodeJobState::Running)
            .count()
    }

    /// Schedule a transcode/remux job from a [`PlayDecision`] produced by [`jellyfin::plan_playback`].
    #[allow(clippy::too_many_arguments)]
    pub fn schedule_from_decision(
        &mut self,
        session_id: impl Into<String>,
        item_id: ItemId,
        stream: &VideoStreamInfo,
        source: FileLendRef,
        runtime_ms: u64,
        segment_secs: u32,
        decision: &PlayDecision,
        subtitle: SubtitleMode,
        now_epoch: u64,
    ) -> u64 {
        let seg_secs = segment_secs.max(1);
        let seg_ms = (seg_secs as u64).saturating_mul(1000);
        let total_segments = (runtime_ms
            .max(seg_ms)
            .saturating_add(seg_ms - 1)
            / seg_ms)
            .min(u32::MAX as u64) as u32;

        let (mut remux_only, mut video_codec, audio_codec, target_height, target_bitrate_kbps, job_backend) =
            match decision {
                PlayDecision::DirectPlay => (
                    true,
                    "copy",
                    "copy",
                    stream.height,
                    stream.bitrate_kbps,
                    CodecBackendKind::SoftwareCopyRemux,
                ),
                PlayDecision::Remux {
                    target_audio_codec, ..
                } => (
                    true,
                    "copy",
                    *target_audio_codec,
                    stream.height,
                    stream.bitrate_kbps,
                    CodecBackendKind::SoftwareCopyRemux,
                ),
                PlayDecision::Transcode {
                    hw_accel,
                    target_video_codec,
                    target_audio_codec,
                    target_height,
                    target_bitrate_kbps,
                    ..
                } => (
                    false,
                    *target_video_codec,
                    *target_audio_codec,
                    *target_height,
                    *target_bitrate_kbps,
                    CodecBackendKind::from_hw_accel(*hw_accel),
                ),
            };

        // Burning in subtitles requires a video encode pass even if the stream was otherwise remuxable.
        let effective_backend = if subtitle.requires_video_encode() && remux_only {
            remux_only = false;
            video_codec = "h264";
            self.backend
        } else {
            job_backend
        };

        let caps = effective_backend.capabilities();
        let state = if self.active_running_jobs() < caps.max_concurrent_sessions as usize {
            TranscodeJobState::Running
        } else {
            TranscodeJobState::Queued
        };

        let job_id = self.next_job_id;
        self.next_job_id += 1;

        if self.jobs.len() >= MAX_TRANSCODE_JOBS {
            if let Some(pos) = self.jobs.iter().position(|j| {
                matches!(j.state, TranscodeJobState::Completed | TranscodeJobState::Cancelled)
            }) {
                self.jobs.remove(pos);
            } else {
                self.jobs.remove(0);
            }
        }

        self.jobs.push(TranscodeJob {
            job_id,
            owner_id: None,
            session_id: session_id.into(),
            item_id,
            source,
            backend: effective_backend,
            remux_only,
            video_codec,
            audio_codec,
            subtitle,
            abr: AdaptiveBitrateState::new(
                stream.height,
                stream.bitrate_kbps,
                target_height,
                target_bitrate_kbps,
            ),
            runtime_ms,
            segment_secs: seg_secs,
            total_segments,
            completed_segments: 0,
            state,
            created_epoch: now_epoch,
            last_access_epoch: now_epoch,
        });
        job_id
    }

    /// Request an HLS segment for `job_id`, hitting the LRU segment cache first or
    /// planning a fresh [`StreamDescriptor::HlsSegment`] via the configured backend.
    pub fn request_segment(
        &mut self,
        job_id: u64,
        segment_index: u32,
        now_epoch: u64,
    ) -> Result<(StreamDescriptor, bool), TranscodeError> {
        let idx = self
            .jobs
            .iter()
            .position(|j| j.job_id == job_id)
            .ok_or(TranscodeError::JobNotFound)?;

        if segment_index >= self.jobs[idx].total_segments {
            return Err(TranscodeError::SegmentOutOfRange);
        }

        let key = SegmentCacheKey {
            item_id: self.jobs[idx].item_id,
            segment_index,
            target_height: self.jobs[idx].abr.current_height,
            target_bitrate_kbps: self.jobs[idx].abr.current_bitrate_kbps,
            burn_in_subs: self.jobs[idx].subtitle.requires_video_encode(),
        };

        self.jobs[idx].last_access_epoch = now_epoch;
        if self.jobs[idx].state == TranscodeJobState::Queued {
            self.jobs[idx].state = TranscodeJobState::Running;
        }

        if let Some(entry) = self.segment_cache.get_mut(&key) {
            entry.hits += 1;
            entry.last_used_epoch = now_epoch;
            self.cache_hits += 1;
            return Ok((entry.descriptor.clone(), true));
        }

        self.cache_misses += 1;
        let seg_ms = (self.jobs[idx].segment_secs as u64).saturating_mul(1000);
        let start_ms = (segment_index as u64).saturating_mul(seg_ms);
        let duration_ms = self.jobs[idx]
            .runtime_ms
            .saturating_sub(start_ms)
            .min(seg_ms)
            .max(1000);

        let desc = StreamDescriptor::HlsSegment {
            source: self.jobs[idx].source.clone(),
            segment_index,
            start_ms,
            duration_ms,
            hw_accel: self.jobs[idx].backend.to_hw_accel(),
            remux_only: self.jobs[idx].remux_only,
            video_codec: self.jobs[idx].video_codec,
            audio_codec: self.jobs[idx].audio_codec,
            target_height: self.jobs[idx].abr.current_height,
            target_bitrate_kbps: self.jobs[idx].abr.current_bitrate_kbps,
        };

        let backend = DescriptorOnlyBackend(self.jobs[idx].backend);
        let estimated_bytes = backend.plan_segment(&desc, &self.jobs[idx].subtitle)?;

        self.jobs[idx].completed_segments = self.jobs[idx].completed_segments.saturating_add(1);
        if self.jobs[idx].completed_segments >= self.jobs[idx].total_segments {
            self.jobs[idx].state = TranscodeJobState::Completed;
        }

        self.evict_if_full();
        self.segment_cache.insert(
            key,
            CachedSegmentDescriptor {
                key,
                descriptor: desc.clone(),
                estimated_bytes,
                hits: 1,
                last_used_epoch: now_epoch,
            },
        );
        Ok((desc, false))
    }

    /// Adapt a running job's ABR target rung to newly measured client bandwidth.
    pub fn adapt_session_bandwidth(&mut self, job_id: u64, measured_kbps: u32) -> Option<(u32, u32)> {
        let job = self.jobs.iter_mut().find(|j| j.job_id == job_id)?;
        let res = job.abr.adapt(measured_kbps);
        if job.remux_only && res.1 < job.abr.source_bitrate_kbps {
            job.remux_only = false;
            job.video_codec = "h264";
            job.backend = self.backend;
        }
        Some(res)
    }

    pub fn set_job_owner(&mut self, job_id: u64, owner: UserId) -> bool {
        if let Some(job) = self.jobs.iter_mut().find(|j| j.job_id == job_id) {
            job.owner_id = Some(owner);
            true
        } else {
            false
        }
    }

    pub fn prune_finished_jobs(&mut self) {
        self.jobs.retain(|j| {
            !matches!(j.state, TranscodeJobState::Completed | TranscodeJobState::Cancelled)
        });
    }

    pub fn cancel_job(&mut self, job_id: u64) -> bool {
        let Some(job) = self.jobs.iter_mut().find(|j| j.job_id == job_id) else {
            return false;
        };
        job.state = TranscodeJobState::Cancelled;
        // Promote first queued job if any.
        if let Some(next) = self
            .jobs
            .iter_mut()
            .find(|j| j.state == TranscodeJobState::Queued)
        {
            next.state = TranscodeJobState::Running;
        }
        true
    }

    fn evict_if_full(&mut self) {
        while self.segment_cache.len() >= self.max_cache_entries {
            let oldest_key = self
                .segment_cache
                .iter()
                .min_by_key(|(_, v)| v.last_used_epoch)
                .map(|(k, _)| *k);
            if let Some(k) = oldest_key {
                self.segment_cache.remove(&k);
            } else {
                break;
            }
        }
    }
}

fn forbidden(msg: &str) -> HttpResponse {
    let mut j = JsonBuf::new();
    j.begin_object();
    j.field_str("error", msg);
    j.end_object();
    HttpResponse::json(403, j.into_string())
}

fn require_user(catalog: &Catalog, req: &HttpRequest) -> Result<UserId, HttpResponse> {
    req.auth_token()
        .and_then(|t| catalog.user_by_token(&t))
        .ok_or_else(|| HttpResponse::unauthorized("authentication required"))
}

/// Dispatch HTTP requests under `/api/v1/transcode/*`.
pub fn handle_request(
    scheduler: &mut TranscodeScheduler,
    catalog: &Catalog,
    cfg: &ServerConfig,
    req: &HttpRequest,
) -> Option<HttpResponse> {
    let path = req.path.trim_end_matches('/');

    if path == "/api/v1/transcode/jobs" && req.method == Method::Get {
        let caller = match require_user(catalog, req) {
            Ok(u) => u,
            Err(resp) => return Some(resp),
        };
        return Some(handle_list_jobs(scheduler, catalog, caller));
    }
    if path == "/api/v1/transcode/jobs" && req.method == Method::Post {
        let caller = match require_user(catalog, req) {
            Ok(u) => u,
            Err(resp) => return Some(resp),
        };
        return Some(handle_create_job(scheduler, catalog, cfg, caller, req));
    }
    if let Some(rest) = path.strip_prefix("/api/v1/transcode/jobs/") {
        if req.method == Method::Delete {
            let caller = match require_user(catalog, req) {
                Ok(u) => u,
                Err(resp) => return Some(resp),
            };
            let Ok(id) = rest.parse::<u64>() else {
                return Some(HttpResponse::bad_request("invalid job id"));
            };
            let Some(job) = scheduler.jobs.iter().find(|j| j.job_id == id) else {
                return Some(HttpResponse::not_found("job not found"));
            };
            if !catalog.is_admin(caller) && job.owner_id != Some(caller) {
                return Some(forbidden("cannot cancel another user's transcode job"));
            }
            return Some(if scheduler.cancel_job(id) {
                HttpResponse::no_content()
            } else {
                HttpResponse::not_found("job not found")
            });
        }
    }
    if path == "/api/v1/transcode/subtitles/vtt" && req.method == Method::Post {
        if let Err(resp) = require_user(catalog, req) {
            return Some(resp);
        }
        if req.body.len() > MAX_SUBTITLE_BODY_BYTES {
            return Some(HttpResponse::bad_request("subtitle payload too large"));
        }
        let vtt = extract_webvtt_from_srt(req.body_str());
        return Some(HttpResponse::text(200, "text/vtt; charset=utf-8", vtt));
    }

    None
}

fn handle_list_jobs(
    scheduler: &TranscodeScheduler,
    catalog: &Catalog,
    caller: UserId,
) -> HttpResponse {
    let is_admin = catalog.is_admin(caller);
    let caps = scheduler.backend.capabilities();
    let mut j = JsonBuf::with_capacity(512);
    j.begin_object();
    j.field_str("backend", scheduler.backend.as_str());
    j.field_u64("max_concurrent_sessions", caps.max_concurrent_sessions as u64);
    j.field_bool("supports_hevc_encode", caps.supports_hevc_encode);
    j.field_bool("supports_av1_decode", caps.supports_av1_decode);
    j.field_bool("supports_hdr_tonemap", caps.supports_hdr_tonemap);
    j.field_u64("cache_entries", scheduler.cache_len() as u64);
    j.field_u64("cache_hits", scheduler.cache_hits);
    j.field_u64("cache_misses", scheduler.cache_misses);
    j.field_array("jobs", |j| {
        for job in &scheduler.jobs {
            if !is_admin && job.owner_id != Some(caller) {
                continue;
            }
            j.elem_object(|j| {
                j.field_u64("job_id", job.job_id);
                j.field_str("session_id", &job.session_id);
                j.field_u64("item_id", job.item_id.0);
                j.field_str("backend", job.backend.as_str());
                j.field_bool("remux_only", job.remux_only);
                j.field_str("video_codec", job.video_codec);
                j.field_str("audio_codec", job.audio_codec);
                j.field_str("subtitle_mode", job.subtitle.as_str());
                j.field_u64("target_height", job.abr.current_height as u64);
                j.field_u64("target_bitrate_kbps", job.abr.current_bitrate_kbps as u64);
                j.field_u64("completed_segments", job.completed_segments as u64);
                j.field_u64("total_segments", job.total_segments as u64);
                j.field_str("state", job.state.as_str());
            });
        }
    });
    j.end_object();
    HttpResponse::json(200, j.into_string())
}

fn handle_create_job(
    scheduler: &mut TranscodeScheduler,
    catalog: &Catalog,
    cfg: &ServerConfig,
    caller: UserId,
    req: &HttpRequest,
) -> HttpResponse {
    if scheduler.jobs.len() >= MAX_TRANSCODE_JOBS {
        scheduler.prune_finished_jobs();
        if scheduler.jobs.len() >= MAX_TRANSCODE_JOBS {
            return HttpResponse::service_unavailable("transcode job queue full");
        }
    }
    let body = req.body_str();
    let Some(raw_id) = json::extract_u64(body, "item_id") else {
        return HttpResponse::bad_request("missing item_id");
    };
    let item_id = ItemId(raw_id);
    let Some(item) = catalog.get(item_id) else {
        return HttpResponse::not_found("item not found");
    };
    let (stream, file, runtime_ms) = match &item.kind {
        MediaKind::Movie(m) => (&m.stream, &m.file, m.runtime_ms),
        MediaKind::Episode(e) => (&e.stream, &e.file, e.runtime_ms),
        _ => return HttpResponse::bad_request("item is not a video"),
    };

    let mut profile = ClientProfile::from_request(req, cfg);
    if let Some(kbps) = json::extract_u64(body, "max_bitrate_kbps") {
        profile.max_bitrate_kbps = (kbps.min(u32::MAX as u64) as u32).max(256);
    }
    if let Some(h) = json::extract_u64(body, "max_height") {
        profile.max_height = (h.min(u32::MAX as u64) as u32).max(240);
    }
    let decision = jellyfin::plan_playback(stream, &profile, scheduler.backend.to_hw_accel());
    let sub_mode = match json::extract_str(body, "subtitle_mode").as_deref() {
        Some("burn_in") => SubtitleMode::BurnIn {
            track_index: 0,
            language: String::from("eng"),
            format: String::from("ass"),
        },
        Some("webvtt") => SubtitleMode::WebVttSidecar {
            track_index: 0,
            language: String::from("eng"),
        },
        _ => SubtitleMode::None,
    };
    let session_id = json::extract_str(body, "session_id")
        .unwrap_or_else(|| format!("tc-sess-{}-{}", caller.0, item_id.0));
    let job_id = scheduler.schedule_from_decision(
        session_id,
        item_id,
        stream,
        file.clone(),
        runtime_ms,
        cfg.hls_segment_secs,
        &decision,
        sub_mode,
        req.now_epoch,
    );
    scheduler.set_job_owner(job_id, caller);

    let mut j = JsonBuf::new();
    j.begin_object();
    j.field_u64("job_id", job_id);
    j.field_str("backend", scheduler.backend.as_str());
    j.end_object();
    HttpResponse::json(201, j.into_string())
}
