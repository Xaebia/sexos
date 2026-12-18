// SPDX-License-Identifier: GPL-3.0-only
//! Unified `*Arr` release title parser built on top of `sex_torrent::rules::parse_release`.
//!
//! Reuses `sex_torrent::rules::{parse_release, Release, Source, Codec, EpisodeKey}` for
//! episode/season/date/anime/resolution/source/codec extraction, and extends it with:
//! - Media classification (`Tv`, `Movie`, `Music`, `Unknown`)
//! - Release year extraction (`Dune.Part.Two.2024.2160p...`)
//! - HDR / Dolby Vision detection (`DV`, `DoVi`, `HDR10+`, `HDR10`, `HLG`)
//! - Audio codec & channel layout (`Atmos`, `TrueHD`, `DTS-HD MA`, `DDP5.1`/`EAC3`, `AC3`, `AAC`, `FLAC`, `Opus`, `MP3`)
//! - Bit depth (`10bit`, `12bit`)
//! - Release group extraction (`-GROUP` or leading `[SubGroup]`)
//! - PROPER / REPACK / Hardcoded Subs / 3D / Season Pack / Multi-Episode flags

use alloc::string::String;
use alloc::vec::Vec;
use sex_torrent::rules::{self, Codec, EpisodeKey, Release, Source};

/// Media domain for unified Sonarr/Radarr/Lidarr routing.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Default)]
pub enum MediaKind {
    #[default]
    Unknown,
    Tv,
    Movie,
    Music,
}

/// High Dynamic Range / Dolby Vision format.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Default)]
pub enum HdrFormat {
    #[default]
    None,
    Hlg,
    Hdr10,
    Hdr10Plus,
    DolbyVision,
    DolbyVisionHdr10,
}

/// Audio codec ordered roughly by fidelity.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Default)]
pub enum AudioCodec {
    #[default]
    Unknown,
    Mp3,
    Aac,
    Opus,
    Ac3,
    Eac3,
    Dts,
    Flac,
    DtsHdMa,
    TrueHd,
    Atmos,
}

/// Enriched `*Arr` release metadata wrapping [`sex_torrent::rules::Release`].
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct ParsedRelease {
    /// Underlying `sex-torrent` release parse (show, season, episodes, resolution, source, codec, proper).
    pub base: Release,
    /// Clean normalized title (lower-case, with movie year stripped).
    pub title: String,
    pub media_kind: MediaKind,
    /// Release year (e.g. `2024`) when present.
    pub year: Option<u16>,
    pub hdr: HdrFormat,
    pub audio: AudioCodec,
    /// Audio channel layout such as `"2.0"`, `"5.1"`, `"7.1"`.
    pub audio_channels: Option<&'static str>,
    /// Bit depth (`8`, `10`, `12`) when declared.
    pub bit_depth: Option<u8>,
    /// Release group name (e.g., `"NTb"`, `"FraMeSToR"`, `"SubsPlease"`).
    pub release_group: Option<String>,
    pub is_proper: bool,
    pub is_repack: bool,
    pub is_remux: bool,
    pub is_season_pack: bool,
    pub is_multi_episode: bool,
    pub is_hardcoded_subs: bool,
    pub is_3d: bool,
    /// Music-specific lossless indicator (FLAC / ALAC / WAV).
    pub is_lossless_audio: bool,
    /// Music-specific 24-bit indicator (`24bit`, `24-96`, `24-48`).
    pub is_24bit_audio: bool,
}

impl ParsedRelease {
    pub fn resolution(&self) -> Option<u16> {
        self.base.resolution
    }

    pub fn source(&self) -> Source {
        self.base.source
    }

    pub fn codec(&self) -> Codec {
        self.base.codec
    }

    pub fn episode_key(&self) -> Option<EpisodeKey> {
        self.base.key()
    }
}

/// Strips a known media file extension (`.mkv`, `.mp4`, `.avi`, `.ts`, `.m4v`, `.flac`, `.mp3`).
fn strip_extension(s: &str) -> &str {
    for ext in [".mkv", ".mp4", ".avi", ".m4v", ".ts", ".mov", ".flac", ".mp3", ".m2ts"] {
        if s.len() > ext.len() && s[s.len() - ext.len()..].eq_ignore_ascii_case(ext) {
            return &s[..s.len() - ext.len()];
        }
    }
    s
}

/// Extracts a release group either from leading `[SubGroup]` (anime style) or trailing `-GROUP`.
fn extract_release_group(raw_title: &str) -> Option<String> {
    let trimmed = strip_extension(raw_title.trim()).trim();
    if trimmed.is_empty() {
        return None;
    }

    // Leading [SubsPlease] style group.
    if trimmed.starts_with('[') {
        if let Some(end) = trimmed.find(']') {
            let grp = trimmed[1..end].trim();
            if !grp.is_empty() && grp.len() <= 40 && !grp.bytes().all(|b| b.is_ascii_digit()) {
                return Some(String::from(grp));
            }
        }
    }

    // Strip trailing bracketed checksums/tags like `[A1B2C3D4]` or `(1080p)`.
    let mut work = trimmed;
    while work.ends_with(']') {
        if let Some(open) = work.rfind('[') {
            work = work[..open].trim_end();
        } else {
            break;
        }
    }

    // Trailing `-GROUP` token (e.g. `...-NTb`, `...-FraMeSToR`, `...-FLUX`).
    if let Some(dash) = work.rfind('-') {
        let candidate = work[dash + 1..].trim();
        let lower = candidate.to_ascii_lowercase();
        // Reject technical tokens that happen to follow a hyphen (e.g. `WEB-DL`, `DTS-HD`, `H-264`).
        let is_tech = matches!(
            lower.as_str(),
            "dl" | "rip"
                | "hd"
                | "ma"
                | "264"
                | "265"
                | "bit"
                | "10bit"
                | "x264"
                | "x265"
                | "hevc"
                | "av1"
                | "aac"
                | "ac3"
                | "dts"
                | "flac"
                | "truehd"
                | "atmos"
                | "hdr"
                | "hdr10"
                | "dv"
                | "remux"
                | "bluray"
                | "web"
                | "hdtv"
                | "1080p"
                | "2160p"
                | "720p"
                | "480p"
        );
        if !candidate.is_empty()
            && candidate.len() <= 32
            && !is_tech
            && !candidate.contains(' ')
            && candidate
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'.')
            && candidate.bytes().any(|b| b.is_ascii_alphabetic())
        {
            return Some(String::from(candidate));
        }
    }
    None
}

fn is_year_token(tk: &str) -> Option<u16> {
    if tk.len() == 4 && tk.bytes().all(|b| b.is_ascii_digit()) {
        if let Ok(y) = tk.parse::<u16>() {
            if (1920..=2099).contains(&y) {
                return Some(y);
            }
        }
    }
    None
}

/// Parses a scene/P2P release title into a rich [`ParsedRelease`].
pub fn parse_arr_release(raw_title: &str) -> ParsedRelease {
    let base = rules::parse_release(raw_title);
    let stripped = strip_extension(raw_title.trim());
    let lower = stripped.to_ascii_lowercase();

    // Tokenize preserving dots/underscores/hyphens as separators.
    let toks: Vec<&str> = lower
        .split(|c: char| !c.is_ascii_alphanumeric() && c != '+')
        .filter(|s| !s.is_empty())
        .collect();

    let mut out = ParsedRelease {
        base: base.clone(),
        release_group: extract_release_group(raw_title),
        is_remux: base.source == Source::Remux,
        is_season_pack: base.season.is_some() && base.episodes.is_empty(),
        is_multi_episode: base.episodes.len() > 1,
        ..ParsedRelease::default()
    };

    // Detect HDR/DV, Audio, Bit depth, PROPER/REPACK, HC subs, 3D, Music lossless.
    let mut has_dv = false;
    let mut has_hdr10 = false;
    let mut has_hdr10plus = false;
    let mut has_hlg = false;
    let mut has_dts = false;
    let mut has_dts_hd = false;
    let mut has_flac = false;
    let mut has_mp3 = false;
    let mut has_music_hint = false;

    for (i, &tk) in toks.iter().enumerate() {
        let next = toks.get(i + 1).copied().unwrap_or("");
        match tk {
            "dv" | "dovi" | "dolbyvision" => has_dv = true,
            "dolby" if next == "vision" => has_dv = true,
            "hdr10+" | "hdr10plus" => has_hdr10plus = true,
            "hdr10" => has_hdr10 = true,
            "hdr" => {
                if next == "10+" || next == "10plus" {
                    has_hdr10plus = true;
                } else {
                    has_hdr10 = true;
                }
            }
            "hlg" => has_hlg = true,

            "atmos" => out.audio = out.audio.max(AudioCodec::Atmos),
            "truehd" => out.audio = out.audio.max(AudioCodec::TrueHd),
            "dts" => {
                has_dts = true;
                if next == "hd" || next == "x" {
                    has_dts_hd = true;
                }
            }
            "dtshd" | "dtshdma" | "dtsx" => {
                has_dts = true;
                has_dts_hd = true;
            }
            "ma" if has_dts_hd => out.audio = out.audio.max(AudioCodec::DtsHdMa),
            "ddp" | "ddp5" | "ddp2" | "ddp7" | "dd+" | "eac3" => {
                out.audio = out.audio.max(AudioCodec::Eac3)
            }
            "dd" if next == "5" || next == "2" || next == "7" => {
                out.audio = out.audio.max(AudioCodec::Ac3)
            }
            "ac3" | "dd5" | "dd2" => out.audio = out.audio.max(AudioCodec::Ac3),
            "aac" | "aac2" | "aac5" => out.audio = out.audio.max(AudioCodec::Aac),
            "opus" => out.audio = out.audio.max(AudioCodec::Opus),
            "flac" => {
                has_flac = true;
                out.is_lossless_audio = true;
                out.audio = out.audio.max(AudioCodec::Flac);
            }
            "alac" | "wav" => {
                out.is_lossless_audio = true;
                has_music_hint = true;
            }
            "mp3" | "v0" | "320kbps" => {
                has_mp3 = true;
                has_music_hint = true;
                out.audio = out.audio.max(AudioCodec::Mp3);
            }
            "cd" | "vinyl" | "webflac" | "lossless" => {
                has_music_hint = true;
            }

            "10bit" | "hi10p" => out.bit_depth = Some(10),
            "12bit" => out.bit_depth = Some(12),
            "8bit" => out.bit_depth = Some(8),
            "24bit" => {
                out.bit_depth = Some(24);
                out.is_24bit_audio = true;
                has_music_hint = true;
            }

            "proper" => out.is_proper = true,
            "repack" | "rerip" => out.is_repack = true,
            "hc" | "hardcoded" | "korsub" => out.is_hardcoded_subs = true,
            "3d" | "hsbs" | "hou" => out.is_3d = true,
            "remux" | "bdremux" => out.is_remux = true,
            _ => {}
        }

        // Check channel layout like `5.1`, `7.1`, `2.0` (tokenized as `"5"`, `"1"` or `"ddp5"`, `"1"`).
        if (tk == "7" || tk.ends_with("7")) && next == "1" {
            out.audio_channels = Some("7.1");
        } else if (tk == "5" || tk.ends_with("5")) && next == "1" && out.audio_channels.is_none() {
            out.audio_channels = Some("5.1");
        } else if (tk == "2" || tk.ends_with("2")) && next == "0" && out.audio_channels.is_none() {
            out.audio_channels = Some("2.0");
        }
    }

    if has_dts_hd && out.audio < AudioCodec::DtsHdMa {
        out.audio = AudioCodec::DtsHdMa;
    } else if has_dts && out.audio < AudioCodec::Dts {
        out.audio = AudioCodec::Dts;
    }

    out.hdr = match (has_dv, has_hdr10plus, has_hdr10, has_hlg) {
        (true, true, _, _) | (true, _, true, _) => HdrFormat::DolbyVisionHdr10,
        (true, false, false, _) => HdrFormat::DolbyVision,
        (false, true, _, _) => HdrFormat::Hdr10Plus,
        (false, false, true, _) => HdrFormat::Hdr10,
        (false, false, false, true) => HdrFormat::Hlg,
        _ => HdrFormat::None,
    };

    // Extract release year (skip index 0 so movies like "2001 A Space Odyssey (1968)" pick 1968).
    let mut year_tok_idx: Option<usize> = None;
    for (i, &tk) in toks.iter().enumerate() {
        if i == 0 {
            continue;
        }
        if let Some(y) = is_year_token(tk) {
            // Avoid matching daily show date YYYY.MM.DD as a movie year if base.date matched.
            if base.date.is_some_and(|(dy, _, _)| dy == y) {
                continue;
            }
            out.year = Some(y);
            year_tok_idx = Some(i);
            break;
        }
    }

    // Classify MediaKind.
    if base.season.is_some() || base.date.is_some() || base.absolute.is_some() {
        out.media_kind = MediaKind::Tv;
    } else if base.resolution.is_none()
        && base.codec == Codec::Unknown
        && matches!(base.source, Source::Unknown | Source::WebDl)
        && (has_music_hint || has_flac || has_mp3)
    {
        out.media_kind = MediaKind::Music;
    } else if out.year.is_some() || base.resolution.is_some() || base.source != Source::Unknown {
        out.media_kind = MediaKind::Movie;
    } else {
        out.media_kind = MediaKind::Unknown;
    }

    // Build normalized title: for movies with a year token, use everything before the year.
    out.title = if out.media_kind == MediaKind::Movie {
        if let Some(yi) = year_tok_idx {
            toks[..yi].join(" ")
        } else {
            base.show.clone()
        }
    } else if !base.show.is_empty() {
        base.show.clone()
    } else {
        toks.iter()
            .take_while(|&&t| is_year_token(t).is_none())
            .copied()
            .collect::<Vec<_>>()
            .join(" ")
    };

    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_4k_dv_atmos_remux_movie() {
        let p = parse_arr_release(
            "Dune.Part.Two.2024.2160p.UHD.BluRay.REMUX.DV.HDR10.TrueHD.Atmos.7.1.HEVC-FraMeSToR.mkv",
        );
        assert_eq!(p.media_kind, MediaKind::Movie);
        assert_eq!(p.title, "dune part two");
        assert_eq!(p.year, Some(2024));
        assert_eq!(p.resolution(), Some(2160));
        assert_eq!(p.source(), Source::Remux);
        assert_eq!(p.codec(), Codec::H265);
        assert_eq!(p.hdr, HdrFormat::DolbyVisionHdr10);
        assert_eq!(p.audio, AudioCodec::Atmos);
        assert_eq!(p.audio_channels, Some("7.1"));
        assert!(p.is_remux);
        assert_eq!(p.release_group.as_deref(), Some("FraMeSToR"));
    }

    #[test]
    fn parses_tv_multi_episode_and_repack() {
        let p = parse_arr_release(
            "Severance.S02E01-E02.1080p.ATVP.WEB-DL.DDP5.1.Atmos.H.264.REPACK-NTb",
        );
        assert_eq!(p.media_kind, MediaKind::Tv);
        assert_eq!(p.base.season, Some(2));
        assert_eq!(p.base.episodes, alloc::vec![1, 2]);
        assert!(p.is_multi_episode);
        assert!(p.is_repack);
        assert_eq!(p.resolution(), Some(1080));
        assert_eq!(p.source(), Source::WebDl);
        assert_eq!(p.codec(), Codec::H264);
        assert_eq!(p.audio, AudioCodec::Atmos);
        assert_eq!(p.audio_channels, Some("5.1"));
        assert_eq!(p.release_group.as_deref(), Some("NTb"));
    }

    #[test]
    fn parses_anime_and_lossless_music() {
        let anime = parse_arr_release("[SubsPlease] Frieren - 05 (1080p) [A1B2C3D4].mkv");
        assert_eq!(anime.media_kind, MediaKind::Tv);
        assert_eq!(anime.base.absolute, Some(5));
        assert_eq!(anime.release_group.as_deref(), Some("SubsPlease"));

        let music = parse_arr_release("Boards.of.Canada.-.Music.Has.the.Right.to.Children.1998.24bit.FLAC-WEB");
        assert_eq!(music.media_kind, MediaKind::Music);
        assert_eq!(music.year, Some(1998));
        assert!(music.is_lossless_audio);
        assert!(music.is_24bit_audio);
        assert_eq!(music.audio, AudioCodec::Flac);
    }

    #[test]
    fn handles_movie_with_year_in_title() {
        let p = parse_arr_release("2001.A.Space.Odyssey.1968.2160p.BluRay.AV1.10bit.DTS-HD.MA.5.1-GRP");
        assert_eq!(p.media_kind, MediaKind::Movie);
        assert_eq!(p.title, "2001 a space odyssey");
        assert_eq!(p.year, Some(1968));
        assert_eq!(p.codec(), Codec::Av1);
        assert_eq!(p.bit_depth, Some(10));
        assert_eq!(p.audio, AudioCodec::DtsHdMa);
        assert_eq!(p.release_group.as_deref(), Some("GRP"));
    }
}
