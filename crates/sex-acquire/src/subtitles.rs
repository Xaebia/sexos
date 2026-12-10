// SPDX-License-Identifier: GPL-3.0-only
//! Bazarr-compatible Subtitle Automation Engine.
//!
//! Features:
//! - Language profiles supporting ISO-639-1 codes (`en`, `es`, `fr`), SDH (`en-sdh`),
//!   and forced subtitle tracks.
//! - Multi-provider query & scoring model (`OpenSubtitles`, `Subdl`, embedded container
//!   stream inspection, and local Whisper GPU transcription fallback flag).
//! - OpenSubtitles 64-bit file hash computation (`compute_opensubtitles_hash`) and
//!   high-priority hash matching.
//! - Automatic post-import sidecar `.srt` / `.vtt` placement plans via zero-copy
//!   `sexfiles` hooks (`ImportMode::DmaLendReadOnly` / `CoWReflink` / `AtomicHardlink`).

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use sex_torrent::rpc::Json;
use sex_torrent::{Ip, Millis};

use crate::arr::ImportMode;
use crate::release_parser::parse_arr_release;
use crate::vpn_guard::{EgressBlockedReason, EgressKind, EgressPermit, VpnGuard};

/// Supported subtitle sidecar container formats.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SubtitleFormat {
    Srt,
    Vtt,
    Ass,
}

impl SubtitleFormat {
    pub const fn extension(self) -> &'static str {
        match self {
            SubtitleFormat::Srt => "srt",
            SubtitleFormat::Vtt => "vtt",
            SubtitleFormat::Ass => "ass",
        }
    }
}

/// Subtitle provider backends.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum SubtitleProviderKind {
    EmbeddedStream,
    OpenSubtitles,
    Subdl,
    WhisperGpuLocal,
}

impl SubtitleProviderKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            SubtitleProviderKind::EmbeddedStream => "embedded",
            SubtitleProviderKind::OpenSubtitles => "opensubtitles",
            SubtitleProviderKind::Subdl => "subdl",
            SubtitleProviderKind::WhisperGpuLocal => "whisper-gpu",
        }
    }
}

/// One language requirement inside a [`SubtitleProfile`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SubtitleLanguageSpec {
    /// ISO-639-1 language tag (e.g. `"en"`, `"es"`, `"ja"`).
    pub code: String,
    /// Subtitles for the Deaf and Hard-of-Hearing (`en-sdh`).
    pub sdh: bool,
    /// Forced subtitles (foreign dialogue only).
    pub forced: bool,
}

impl SubtitleLanguageSpec {
    pub fn new(code: &str, sdh: bool, forced: bool) -> Self {
        Self {
            code: code.trim().to_ascii_lowercase(),
            sdh,
            forced,
        }
    }

    /// Parses shorthand specs like `"en"`, `"en-sdh"`, `"en-forced"`, `"en-sdh-forced"`.
    pub fn parse(tag: &str) -> Self {
        let lower = tag.trim().to_ascii_lowercase();
        let mut parts = lower.split('-');
        let code = parts.next().unwrap_or("en");
        let mut sdh = false;
        let mut forced = false;
        for part in parts {
            match part {
                "sdh" | "hi" | "cc" => sdh = true,
                "forced" => forced = true,
                _ => {}
            }
        }
        Self {
            code: String::from(code),
            sdh,
            forced,
        }
    }

    /// Canonical display label such as `"en"`, `"en-sdh"`, or `"en-forced"`.
    pub fn label(&self) -> String {
        let mut out = self.code.clone();
        if self.sdh {
            out.push_str("-sdh");
        }
        if self.forced {
            out.push_str("-forced");
        }
        out
    }
}

/// Named Bazarr language profile attached to monitored media items.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SubtitleProfile {
    pub id: u32,
    pub name: String,
    pub languages: Vec<SubtitleLanguageSpec>,
    /// Minimum normalized score (0..=100) required to accept an external provider candidate.
    pub min_score: u32,
    /// Preferred output sidecar format (`.srt` or `.vtt`).
    pub preferred_format: SubtitleFormat,
    /// Skip external providers if an equivalent embedded stream is already present in the container.
    pub use_embedded_streams: bool,
    /// Queue local Whisper GPU transcription when no provider meets `min_score`.
    pub whisper_gpu_fallback: bool,
    /// Whisper model preset (e.g. `"large-v3-turbo"`).
    pub whisper_model: String,
}

impl SubtitleProfile {
    /// Default English + English-SDH + Forced profile with Whisper GPU fallback enabled.
    pub fn english_default() -> Self {
        Self {
            id: 1,
            name: String::from("English-Default"),
            languages: vec![
                SubtitleLanguageSpec::new("en", false, false),
                SubtitleLanguageSpec::new("en", true, false),
                SubtitleLanguageSpec::new("en", false, true),
            ],
            min_score: 70,
            preferred_format: SubtitleFormat::Srt,
            use_embedded_streams: true,
            whisper_gpu_fallback: true,
            whisper_model: String::from("large-v3-turbo"),
        }
    }

    /// WebVTT profile tuned for instant browser/HLS playback without transcoding.
    pub fn web_vtt_sdh() -> Self {
        Self {
            id: 2,
            name: String::from("WebVTT-SDH"),
            languages: vec![SubtitleLanguageSpec::new("en", true, false)],
            min_score: 65,
            preferred_format: SubtitleFormat::Vtt,
            use_embedded_streams: true,
            whisper_gpu_fallback: true,
            whisper_model: String::from("large-v3-turbo"),
        }
    }

    pub fn to_json(&self) -> Json {
        Json::obj([
            ("id", Json::from(self.id as u64)),
            ("name", Json::from(self.name.as_str())),
            (
                "languages",
                Json::Arr(
                    self.languages
                        .iter()
                        .map(|l| Json::from(l.label().as_str()))
                        .collect(),
                ),
            ),
            ("min_score", Json::from(self.min_score as u64)),
            ("preferred_format", Json::from(self.preferred_format.extension())),
            ("use_embedded_streams", Json::from(self.use_embedded_streams)),
            ("whisper_gpu_fallback", Json::from(self.whisper_gpu_fallback)),
            ("whisper_model", Json::from(self.whisper_model.as_str())),
        ])
    }
}

/// External subtitle provider configuration (OpenSubtitles / Subdl).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SubtitleProviderConfig {
    pub kind: SubtitleProviderKind,
    pub base_url: String,
    pub api_key: String,
    pub host_ip: Ip,
    pub host_port: u16,
    pub enabled: bool,
    pub priority: u8,
}

impl SubtitleProviderConfig {
    pub fn opensubtitles(api_key: &str, host_ip: Ip) -> Self {
        Self {
            kind: SubtitleProviderKind::OpenSubtitles,
            base_url: String::from("https://api.opensubtitles.com/api/v1/subtitles"),
            api_key: String::from(api_key),
            host_ip,
            host_port: 443,
            enabled: true,
            priority: 10,
        }
    }

    pub fn subdl(api_key: &str, host_ip: Ip) -> Self {
        Self {
            kind: SubtitleProviderKind::Subdl,
            base_url: String::from("https://api.subdl.com/api/v1/subtitles"),
            api_key: String::from(api_key),
            host_ip,
            host_port: 443,
            enabled: true,
            priority: 20,
        }
    }
}

/// Embedded subtitle track metadata probed from an MKV/MP4 container.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EmbeddedSubtitleTrack {
    pub stream_index: u32,
    pub language: String,
    pub sdh: bool,
    pub forced: bool,
    pub codec: String,
}

/// Media file probe used for embedded-stream detection, hash matching, and candidate scoring.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MediaSubtitleProbe {
    pub item_id: u64,
    pub media_path: String,
    pub release_title: String,
    pub file_size: u64,
    pub opensubtitles_hash: Option<u64>,
    pub imdb_id: Option<String>,
    pub embedded_tracks: Vec<EmbeddedSubtitleTrack>,
}

/// Computes the standard OpenSubtitles 64-bit hash (`file_size + sum(first 64KiB u64 LE) + sum(last 64KiB u64 LE)`).
pub fn compute_opensubtitles_hash(file_size: u64, first_64k: &[u8], last_64k: &[u8]) -> u64 {
    let mut hash = file_size;
    for chunk in first_64k.chunks_exact(8) {
        let v = u64::from_le_bytes([
            chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
        ]);
        hash = hash.wrapping_add(v);
    }
    for chunk in last_64k.chunks_exact(8) {
        let v = u64::from_le_bytes([
            chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
        ]);
        hash = hash.wrapping_add(v);
    }
    hash
}

/// Formats an OpenSubtitles 64-bit hash as a 16-character lowercase hex string.
pub fn format_opensubtitles_hash(hash: u64) -> String {
    format!("{:016x}", hash)
}

/// Builds the canonical sidecar path for a media file (e.g., `/movies/Film.en.sdh.srt`).
pub fn build_sidecar_path(
    media_path: &str,
    spec: &SubtitleLanguageSpec,
    format: SubtitleFormat,
) -> String {
    let stem = match media_path.rfind('.') {
        Some(dot) if dot > media_path.rfind('/').unwrap_or(0) => &media_path[..dot],
        _ => media_path,
    };
    let mut path = format!("{}.{}", stem, spec.code);
    if spec.sdh {
        path.push_str(".sdh");
    }
    if spec.forced {
        path.push_str(".forced");
    }
    path.push('.');
    path.push_str(format.extension());
    path
}

/// A subtitle candidate returned by OpenSubtitles or Subdl.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SubtitleCandidate {
    pub provider: SubtitleProviderKind,
    pub provider_id: String,
    pub language: String,
    pub sdh: bool,
    pub forced: bool,
    pub format: SubtitleFormat,
    pub release_name: String,
    pub movie_hash: Option<u64>,
    pub download_url: String,
    pub downloads: u32,
    pub trusted_uploader: bool,
}

/// Detailed score breakdown for a [`SubtitleCandidate`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SubtitleScore {
    /// Clamped 0..=100 score.
    pub score: u32,
    pub hash_matched: bool,
    pub release_group_matched: bool,
    pub resolution_matched: bool,
    pub source_matched: bool,
}

/// Scores a subtitle candidate against a [`MediaSubtitleProbe`] and desired [`SubtitleLanguageSpec`].
pub fn score_subtitle_candidate(
    probe: &MediaSubtitleProbe,
    spec: &SubtitleLanguageSpec,
    cand: &SubtitleCandidate,
) -> SubtitleScore {
    if !cand.language.eq_ignore_ascii_case(&spec.code) {
        return SubtitleScore {
            score: 0,
            hash_matched: false,
            release_group_matched: false,
            resolution_matched: false,
            source_matched: false,
        };
    }

    let mut score: i32 = 30;
    let hash_matched = match (probe.opensubtitles_hash, cand.movie_hash) {
        (Some(a), Some(b)) => a == b,
        _ => false,
    };
    if hash_matched {
        score += 55;
    }

    let media_parsed = parse_arr_release(&probe.release_title);
    let cand_parsed = parse_arr_release(&cand.release_name);

    let release_group_matched = match (&media_parsed.release_group, &cand_parsed.release_group) {
        (Some(a), Some(b)) => a.eq_ignore_ascii_case(b),
        _ => false,
    };
    if release_group_matched {
        score += 20;
    }

    let resolution_matched = media_parsed.resolution().is_some()
        && media_parsed.resolution() == cand_parsed.resolution();
    if resolution_matched {
        score += 10;
    }

    let source_matched = media_parsed.source() == cand_parsed.source()
        && media_parsed.source() != sex_torrent::rules::Source::Unknown;
    if source_matched {
        score += 10;
    }

    if cand.sdh == spec.sdh {
        score += 5;
    } else {
        score -= 15;
    }

    if cand.forced == spec.forced {
        score += 5;
    } else {
        score -= 35;
    }

    if cand.trusted_uploader {
        score += 5;
    }
    if cand.downloads >= 100 {
        score += 3;
    }

    SubtitleScore {
        score: score.clamp(0, 100) as u32,
        hash_matched,
        release_group_matched,
        resolution_matched,
        source_matched,
    }
}

/// Planned VPN-authorized HTTP query to an external subtitle provider.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlannedSubtitleQuery {
    pub provider: SubtitleProviderKind,
    pub url: String,
    pub permit: EgressPermit,
}

/// Zero-copy `sexfiles` sidecar placement plan emitted after a subtitle is acquired or transcribed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SubtitleSidecarPlan {
    pub item_id: u64,
    pub media_path: String,
    pub staging_path: String,
    pub sidecar_path: String,
    pub language: String,
    pub sdh: bool,
    pub forced: bool,
    pub format: SubtitleFormat,
    pub provider: SubtitleProviderKind,
    pub score: u32,
    pub hash_matched: bool,
    pub import_mode: ImportMode,
}

/// Local Whisper GPU transcription job queued when providers miss `min_score`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WhisperTranscribeJob {
    pub job_id: u64,
    pub item_id: u64,
    pub media_path: String,
    pub language: String,
    pub target_sidecar_path: String,
    pub format: SubtitleFormat,
    pub model: String,
    pub created_at_ms: Millis,
}

/// Resolution outcome for one subtitle language requirement.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SubtitleResolution {
    /// Already satisfied by an embedded container stream.
    EmbeddedStream {
        stream_index: u32,
        language: String,
    },
    /// Best external provider candidate selected; ready for download & sidecar placement.
    SelectedProvider {
        candidate: SubtitleCandidate,
        score: SubtitleScore,
        sidecar_plan: SubtitleSidecarPlan,
    },
    /// No external provider met `min_score`; queued for local Whisper GPU transcription.
    QueuedWhisperGpu(WhisperTranscribeJob),
    /// No provider met `min_score` and Whisper GPU fallback is disabled.
    NoMatch { best_score: u32, min_score: u32 },
}

/// Persistent record of a fulfilled or pending subtitle job in [`SubtitleEngine`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SubtitleTask {
    pub id: u64,
    pub item_id: u64,
    pub media_path: String,
    pub spec: SubtitleLanguageSpec,
    pub status: &'static str,
    pub provider: Option<SubtitleProviderKind>,
    pub sidecar_path: Option<String>,
    pub score: u32,
    pub hash_matched: bool,
    pub updated_at_ms: Millis,
}

impl SubtitleTask {
    pub fn to_json(&self) -> Json {
        Json::obj([
            ("id", Json::from(self.id)),
            ("item_id", Json::from(self.item_id)),
            ("media_path", Json::from(self.media_path.as_str())),
            ("language", Json::from(self.spec.label().as_str())),
            ("status", Json::from(self.status)),
            (
                "provider",
                self.provider
                    .map(|p| Json::from(p.as_str()))
                    .unwrap_or(Json::Null),
            ),
            (
                "sidecar_path",
                self.sidecar_path
                    .as_deref()
                    .map(Json::from)
                    .unwrap_or(Json::Null),
            ),
            ("score", Json::from(self.score as u64)),
            ("hash_matched", Json::from(self.hash_matched)),
            ("updated_at_ms", Json::from(self.updated_at_ms)),
        ])
    }
}

/// Unified Bazarr Subtitle Engine managing profiles, providers, scoring, Whisper GPU fallback,
/// and zero-copy `sexfiles` sidecar placement plans.
#[derive(Clone, Debug)]
pub struct SubtitleEngine {
    profiles: BTreeMap<String, SubtitleProfile>,
    providers: Vec<SubtitleProviderConfig>,
    tasks: Vec<SubtitleTask>,
    whisper_queue: Vec<WhisperTranscribeJob>,
    sidecar_plans: Vec<SubtitleSidecarPlan>,
    pub import_mode: ImportMode,
    next_id: u64,
}

impl Default for SubtitleEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl SubtitleEngine {
    pub fn new() -> Self {
        let mut profiles = BTreeMap::new();
        for p in [
            SubtitleProfile::english_default(),
            SubtitleProfile::web_vtt_sdh(),
        ] {
            profiles.insert(p.name.clone(), p);
        }
        Self {
            profiles,
            providers: Vec::new(),
            tasks: Vec::new(),
            whisper_queue: Vec::new(),
            sidecar_plans: Vec::new(),
            import_mode: ImportMode::DmaLendReadOnly,
            next_id: 1,
        }
    }

    pub fn add_profile(&mut self, profile: SubtitleProfile) {
        self.profiles.insert(profile.name.clone(), profile);
    }

    pub fn profile(&self, name: &str) -> Option<&SubtitleProfile> {
        self.profiles.get(name)
    }

    pub fn profiles(&self) -> impl Iterator<Item = &SubtitleProfile> {
        self.profiles.values()
    }

    pub fn add_provider(&mut self, cfg: SubtitleProviderConfig) {
        self.providers.push(cfg);
        self.providers.sort_by_key(|p| p.priority);
    }

    pub fn providers(&self) -> &[SubtitleProviderConfig] {
        &self.providers
    }

    pub fn tasks(&self) -> &[SubtitleTask] {
        &self.tasks
    }

    pub fn whisper_queue(&self) -> &[WhisperTranscribeJob] {
        &self.whisper_queue
    }

    pub fn drain_sidecar_plans(&mut self) -> Vec<SubtitleSidecarPlan> {
        core::mem::take(&mut self.sidecar_plans)
    }

    /// Checks whether the container already has an embedded track satisfying `spec`.
    pub fn find_embedded_match<'a>(
        probe: &'a MediaSubtitleProbe,
        spec: &SubtitleLanguageSpec,
    ) -> Option<&'a EmbeddedSubtitleTrack> {
        probe.embedded_tracks.iter().find(|t| {
            t.language.eq_ignore_ascii_case(&spec.code)
                && t.sdh == spec.sdh
                && t.forced == spec.forced
        })
    }

    /// Plans VPN-authorized provider search URLs for a media probe and language spec.
    pub fn plan_provider_queries(
        &self,
        probe: &MediaSubtitleProbe,
        spec: &SubtitleLanguageSpec,
        vpn: &mut VpnGuard,
        now: Millis,
    ) -> Result<Vec<PlannedSubtitleQuery>, EgressBlockedReason> {
        let mut out = Vec::new();
        for prov in &self.providers {
            if !prov.enabled {
                continue;
            }
            let permit = vpn.authorize(
                EgressKind::SubtitleQuery,
                prov.host_ip,
                prov.host_port,
                true,
                now,
            )?;
            let mut url = format!("{}?languages={}", prov.base_url, spec.code);
            if let Some(h) = probe.opensubtitles_hash {
                url.push_str(&format!("&moviehash={}", format_opensubtitles_hash(h)));
            }
            if let Some(imdb) = &probe.imdb_id {
                url.push_str(&format!("&imdb_id={}", imdb));
            }
            if spec.sdh {
                url.push_str("&hearing_impaired=only");
            }
            if spec.forced {
                url.push_str("&foreign_parts_only=only");
            }
            out.push(PlannedSubtitleQuery {
                provider: prov.kind,
                url,
                permit,
            });
        }
        Ok(out)
    }

    /// Evaluates embedded streams and provider candidates for one language spec,
    /// emitting a zero-copy `sexfiles` sidecar placement plan or queuing a Whisper GPU job.
    pub fn resolve_language(
        &mut self,
        probe: &MediaSubtitleProbe,
        profile_name: &str,
        spec: &SubtitleLanguageSpec,
        candidates: &[SubtitleCandidate],
        staging_dir: &str,
        now: Millis,
    ) -> SubtitleResolution {
        let profile = self
            .profiles
            .get(profile_name)
            .cloned()
            .unwrap_or_else(SubtitleProfile::english_default);

        // 1. Embedded container stream check (zero network egress).
        if profile.use_embedded_streams {
            if let Some(track) = Self::find_embedded_match(probe, spec) {
                let id = self.next_id;
                self.next_id += 1;
                self.tasks.push(SubtitleTask {
                    id,
                    item_id: probe.item_id,
                    media_path: probe.media_path.clone(),
                    spec: spec.clone(),
                    status: "embedded",
                    provider: Some(SubtitleProviderKind::EmbeddedStream),
                    sidecar_path: None,
                    score: 100,
                    hash_matched: true,
                    updated_at_ms: now,
                });
                return SubtitleResolution::EmbeddedStream {
                    stream_index: track.stream_index,
                    language: spec.label(),
                };
            }
        }

        // 2. Score all external provider candidates and pick the highest-scoring one.
        let mut best: Option<(&SubtitleCandidate, SubtitleScore)> = None;
        for cand in candidates {
            let sc = score_subtitle_candidate(probe, spec, cand);
            if best.as_ref().is_none_or(|(_, b)| sc.score > b.score) {
                best = Some((cand, sc));
            }
        }

        let best_score = best.as_ref().map(|(_, s)| s.score).unwrap_or(0);
        if let Some((winner, sc)) = best {
            if sc.score >= profile.min_score {
                let sidecar_path =
                    build_sidecar_path(&probe.media_path, spec, profile.preferred_format);
                let staging_path = format!(
                    "{}/sub-{}-{}.{}",
                    staging_dir.trim_end_matches('/'),
                    probe.item_id,
                    spec.label(),
                    profile.preferred_format.extension()
                );
                let plan = SubtitleSidecarPlan {
                    item_id: probe.item_id,
                    media_path: probe.media_path.clone(),
                    staging_path,
                    sidecar_path: sidecar_path.clone(),
                    language: spec.code.clone(),
                    sdh: spec.sdh,
                    forced: spec.forced,
                    format: profile.preferred_format,
                    provider: winner.provider,
                    score: sc.score,
                    hash_matched: sc.hash_matched,
                    import_mode: self.import_mode,
                };
                self.sidecar_plans.push(plan.clone());
                let id = self.next_id;
                self.next_id += 1;
                self.tasks.push(SubtitleTask {
                    id,
                    item_id: probe.item_id,
                    media_path: probe.media_path.clone(),
                    spec: spec.clone(),
                    status: "downloaded",
                    provider: Some(winner.provider),
                    sidecar_path: Some(sidecar_path),
                    score: sc.score,
                    hash_matched: sc.hash_matched,
                    updated_at_ms: now,
                });
                return SubtitleResolution::SelectedProvider {
                    candidate: winner.clone(),
                    score: sc,
                    sidecar_plan: plan,
                };
            }
        }

        // 3. Local Whisper GPU fallback if enabled on profile.
        if profile.whisper_gpu_fallback {
            let job_id = self.next_id;
            self.next_id += 1;
            let sidecar_path =
                build_sidecar_path(&probe.media_path, spec, profile.preferred_format);
            let job = WhisperTranscribeJob {
                job_id,
                item_id: probe.item_id,
                media_path: probe.media_path.clone(),
                language: spec.code.clone(),
                target_sidecar_path: sidecar_path.clone(),
                format: profile.preferred_format,
                model: profile.whisper_model.clone(),
                created_at_ms: now,
            };
            self.whisper_queue.push(job.clone());
            self.tasks.push(SubtitleTask {
                id: job_id,
                item_id: probe.item_id,
                media_path: probe.media_path.clone(),
                spec: spec.clone(),
                status: "whisper_queued",
                provider: Some(SubtitleProviderKind::WhisperGpuLocal),
                sidecar_path: Some(sidecar_path),
                score: 0,
                hash_matched: false,
                updated_at_ms: now,
            });
            return SubtitleResolution::QueuedWhisperGpu(job);
        }

        SubtitleResolution::NoMatch {
            best_score,
            min_score: profile.min_score,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hash_match_embedded_check_whisper_fallback_and_sidecar_placement() {
        let mut engine = SubtitleEngine::new();
        engine.add_provider(SubtitleProviderConfig::opensubtitles(
            "os-key",
            Ip::V4([198, 51, 100, 50]),
        ));
        engine.add_provider(SubtitleProviderConfig::subdl(
            "subdl-key",
            Ip::V4([198, 51, 100, 51]),
        ));

        let hash = compute_opensubtitles_hash(4_294_967_296, &[1u8; 64], &[2u8; 64]);
        let probe = MediaSubtitleProbe {
            item_id: 7,
            media_path: String::from(
                "/srv/media/movies/Dune Part Two (2024)/Dune Part Two (2024) [Remux-2160p].mkv",
            ),
            release_title: String::from(
                "Dune.Part.Two.2024.2160p.UHD.BluRay.REMUX.DV.HEVC-FraMeSToR",
            ),
            file_size: 4_294_967_296,
            opensubtitles_hash: Some(hash),
            imdb_id: Some(String::from("tt15239678")),
            embedded_tracks: vec![EmbeddedSubtitleTrack {
                stream_index: 3,
                language: String::from("en"),
                sdh: false,
                forced: true,
                codec: String::from("subrip"),
            }],
        };

        // 1. VPN-guarded provider query planning.
        let mut vpn = VpnGuard::strict("wg0", "nl-ams-01");
        let en_sdh = SubtitleLanguageSpec::parse("en-sdh");
        assert_eq!(
            engine.plan_provider_queries(&probe, &en_sdh, &mut vpn, 1_000),
            Err(EgressBlockedReason::TunnelDown)
        );
        vpn.mark_tunnel_up(1_500);
        let queries = engine
            .plan_provider_queries(&probe, &en_sdh, &mut vpn, 2_000)
            .unwrap();
        assert_eq!(queries.len(), 2);
        assert!(queries[0].url.contains(&format_opensubtitles_hash(hash)));
        assert!(queries[0].url.contains("hearing_impaired=only"));

        // 2. Embedded forced track is detected without downloading external subs.
        let forced_spec = SubtitleLanguageSpec::parse("en-forced");
        match engine.resolve_language(&probe, "English-Default", &forced_spec, &[], "/tmp", 2_500) {
            SubtitleResolution::EmbeddedStream { stream_index, .. } => assert_eq!(stream_index, 3),
            other => panic!("expected EmbeddedStream, got {:?}", other),
        }

        // 3. Hash-matched OpenSubtitles candidate beats non-hash Subdl candidate and produces .en.sdh.srt plan.
        let candidates = vec![
            SubtitleCandidate {
                provider: SubtitleProviderKind::Subdl,
                provider_id: String::from("subdl-1"),
                language: String::from("en"),
                sdh: true,
                forced: false,
                format: SubtitleFormat::Srt,
                release_name: String::from("Dune.Part.Two.2024.1080p.WEB-DL-GRP"),
                movie_hash: None,
                download_url: String::from("https://subdl.example/1.srt"),
                downloads: 50,
                trusted_uploader: false,
            },
            SubtitleCandidate {
                provider: SubtitleProviderKind::OpenSubtitles,
                provider_id: String::from("os-99"),
                language: String::from("en"),
                sdh: true,
                forced: false,
                format: SubtitleFormat::Srt,
                release_name: String::from("Dune.Part.Two.2024.2160p.BluRay.REMUX-FraMeSToR"),
                movie_hash: Some(hash),
                download_url: String::from("https://os.example/99.srt"),
                downloads: 500,
                trusted_uploader: true,
            },
        ];
        match engine.resolve_language(
            &probe,
            "English-Default",
            &en_sdh,
            &candidates,
            "/srv/media/staging",
            3_000,
        ) {
            SubtitleResolution::SelectedProvider {
                candidate,
                score,
                sidecar_plan,
            } => {
                assert_eq!(candidate.provider_id, "os-99");
                assert!(score.hash_matched);
                assert_eq!(score.score, 100);
                assert_eq!(sidecar_plan.import_mode, ImportMode::DmaLendReadOnly);
                assert!(sidecar_plan.sidecar_path.ends_with(".en.sdh.srt"));
            }
            other => panic!("expected SelectedProvider, got {:?}", other),
        }

        // 4. Missing language with no provider hits triggers local Whisper GPU fallback.
        let ja_spec = SubtitleLanguageSpec::parse("ja");
        match engine.resolve_language(
            &probe,
            "WebVTT-SDH",
            &ja_spec,
            &[],
            "/srv/media/staging",
            4_000,
        ) {
            SubtitleResolution::QueuedWhisperGpu(job) => {
                assert_eq!(job.language, "ja");
                assert_eq!(job.format, SubtitleFormat::Vtt);
                assert!(job.target_sidecar_path.ends_with(".ja.vtt"));
            }
            other => panic!("expected QueuedWhisperGpu, got {:?}", other),
        }
        assert_eq!(engine.whisper_queue().len(), 1);
    }
}
