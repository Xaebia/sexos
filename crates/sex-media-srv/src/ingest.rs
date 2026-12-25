// SPDX-License-Identifier: GPL-3.0-only
//! Unified Upload, Auto-Classifier & Metadata/Library Scanner (`ingest`).
//!
//! Consolidates media ingestion across:
//! - Direct HTTP uploads (`POST /api/v1/upload`)
//! - Zero-copy CoW-reflink notifications from `sex-acquire` (`POST /api/v1/ingest/cow-reflink`)
//! - Filesystem / `sexfiles` library scans (`IngestPipeline::scan_entries`)
//!
//! Classifies files by magic bytes + container/extension into Movie, Episode, Music/FLAC,
//! Photo/HomeVideo, Book (EPUB/CBZ/FB2/PDF), Audiobook, or Document, parses structured
//! titles/years/seasons/artists, extracts artwork links, and indexes into [`MediaCatalog`].

use crate::catalog::{
    AudiobookChapter, AudiobookMeta, BookFormat, BookMeta, DocumentMeta, FileLendRef, ItemId,
    KindTag, MediaCatalog, MediaKind, MovieMeta, PhotoMeta, TrackMeta, UserId, VideoStreamInfo,
};
use crate::http::{HttpRequest, HttpResponse, Method};
use crate::json::{self, JsonBuf};
use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use sex_episodes::episodes as ep_parse;

/// High-level semantic media class produced by the auto-classifier.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MediaClass {
    Movie,
    Episode,
    Music,
    Photo,
    HomeVideo,
    Book,
    Audiobook,
    Document,
    Unknown,
}

impl MediaClass {
    pub fn as_str(self) -> &'static str {
        match self {
            MediaClass::Movie => "movie",
            MediaClass::Episode => "episode",
            MediaClass::Music => "music",
            MediaClass::Photo => "photo",
            MediaClass::HomeVideo => "home_video",
            MediaClass::Book => "book",
            MediaClass::Audiobook => "audiobook",
            MediaClass::Document => "document",
            MediaClass::Unknown => "unknown",
        }
    }

    pub fn from_hint(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "movie" | "movies" | "film" => Some(MediaClass::Movie),
            "episode" | "tv" | "series" | "show" => Some(MediaClass::Episode),
            "music" | "audio" | "track" | "flac" => Some(MediaClass::Music),
            "photo" | "photos" | "image" => Some(MediaClass::Photo),
            "home_video" | "video_clip" | "camera" => Some(MediaClass::HomeVideo),
            "book" | "books" | "ebook" | "comic" | "comics" => Some(MediaClass::Book),
            "audiobook" | "audiobooks" => Some(MediaClass::Audiobook),
            "document" | "documents" | "doc" | "docs" => Some(MediaClass::Document),
            _ => None,
        }
    }
}

/// Detected container/file format from magic bytes or extension.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ContainerFormat {
    Mkv,
    Mp4,
    Webm,
    Avi,
    MpegTs,
    Flac,
    Mp3,
    OggOpus,
    Wav,
    M4a,
    M4b,
    Jpeg,
    Png,
    Webp,
    Gif,
    Heic,
    Epub,
    Cbz,
    Fb2,
    Pdf,
    Docx,
    Markdown,
    PlainText,
    Unknown,
}

impl ContainerFormat {
    pub fn mime(self) -> &'static str {
        match self {
            ContainerFormat::Mkv => "video/x-matroska",
            ContainerFormat::Mp4 => "video/mp4",
            ContainerFormat::Webm => "video/webm",
            ContainerFormat::Avi => "video/x-msvideo",
            ContainerFormat::MpegTs => "video/mp2t",
            ContainerFormat::Flac => "audio/flac",
            ContainerFormat::Mp3 => "audio/mpeg",
            ContainerFormat::OggOpus => "audio/ogg",
            ContainerFormat::Wav => "audio/wav",
            ContainerFormat::M4a => "audio/mp4",
            ContainerFormat::M4b => "audio/mp4",
            ContainerFormat::Jpeg => "image/jpeg",
            ContainerFormat::Png => "image/png",
            ContainerFormat::Webp => "image/webp",
            ContainerFormat::Gif => "image/gif",
            ContainerFormat::Heic => "image/heic",
            ContainerFormat::Epub => "application/epub+zip",
            ContainerFormat::Cbz => "application/vnd.comicbook+zip",
            ContainerFormat::Fb2 => "application/x-fictionbook+xml",
            ContainerFormat::Pdf => "application/pdf",
            ContainerFormat::Docx => "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            ContainerFormat::Markdown => "text/markdown",
            ContainerFormat::PlainText => "text/plain",
            ContainerFormat::Unknown => "application/octet-stream",
        }
    }

    pub fn ext(self) -> &'static str {
        match self {
            ContainerFormat::Mkv => "mkv",
            ContainerFormat::Mp4 => "mp4",
            ContainerFormat::Webm => "webm",
            ContainerFormat::Avi => "avi",
            ContainerFormat::MpegTs => "ts",
            ContainerFormat::Flac => "flac",
            ContainerFormat::Mp3 => "mp3",
            ContainerFormat::OggOpus => "opus",
            ContainerFormat::Wav => "wav",
            ContainerFormat::M4a => "m4a",
            ContainerFormat::M4b => "m4b",
            ContainerFormat::Jpeg => "jpg",
            ContainerFormat::Png => "png",
            ContainerFormat::Webp => "webp",
            ContainerFormat::Gif => "gif",
            ContainerFormat::Heic => "heic",
            ContainerFormat::Epub => "epub",
            ContainerFormat::Cbz => "cbz",
            ContainerFormat::Fb2 => "fb2",
            ContainerFormat::Pdf => "pdf",
            ContainerFormat::Docx => "docx",
            ContainerFormat::Markdown => "md",
            ContainerFormat::PlainText => "txt",
            ContainerFormat::Unknown => "bin",
        }
    }

    pub fn is_video(self) -> bool {
        matches!(
            self,
            ContainerFormat::Mkv
                | ContainerFormat::Mp4
                | ContainerFormat::Webm
                | ContainerFormat::Avi
                | ContainerFormat::MpegTs
        )
    }

    pub fn is_audio(self) -> bool {
        matches!(
            self,
            ContainerFormat::Flac
                | ContainerFormat::Mp3
                | ContainerFormat::OggOpus
                | ContainerFormat::Wav
                | ContainerFormat::M4a
                | ContainerFormat::M4b
        )
    }

    pub fn is_image(self) -> bool {
        matches!(
            self,
            ContainerFormat::Jpeg
                | ContainerFormat::Png
                | ContainerFormat::Webp
                | ContainerFormat::Gif
                | ContainerFormat::Heic
        )
    }
}

/// Detect container format from leading magic bytes, falling back to extension.
pub fn detect_container(path: &str, magic: &[u8]) -> ContainerFormat {
    let ext = path
        .rsplit('.')
        .next()
        .unwrap_or("")
        .to_ascii_lowercase();

    if magic.len() >= 4 {
        if &magic[0..4] == b"fLaC" {
            return ContainerFormat::Flac;
        }
        if &magic[0..4] == b"OggS" {
            return ContainerFormat::OggOpus;
        }
        if &magic[0..4] == b"%PDF" {
            return ContainerFormat::Pdf;
        }
        if &magic[0..4] == b"\x89PNG" {
            return ContainerFormat::Png;
        }
        if &magic[0..4] == b"GIF8" {
            return ContainerFormat::Gif;
        }
        if magic[0] == 0xFF && magic[1] == 0xD8 && magic[2] == 0xFF {
            return ContainerFormat::Jpeg;
        }
        if &magic[0..3] == b"ID3" || (magic[0] == 0xFF && (magic[1] & 0xE0) == 0xE0) {
            return ContainerFormat::Mp3;
        }
        if &magic[0..4] == b"\x1A\x45\xDF\xA3" {
            return if ext == "webm" {
                ContainerFormat::Webm
            } else {
                ContainerFormat::Mkv
            };
        }
        if &magic[0..4] == b"RIFF" && magic.len() >= 12 {
            if &magic[8..12] == b"WEBP" {
                return ContainerFormat::Webp;
            }
            if &magic[8..12] == b"WAVE" {
                return ContainerFormat::Wav;
            }
            if &magic[8..12] == b"AVI " {
                return ContainerFormat::Avi;
            }
        }
        if magic.len() >= 12 && &magic[4..8] == b"ftyp" {
            let brand = &magic[8..12];
            if brand == b"M4B " || ext == "m4b" {
                return ContainerFormat::M4b;
            }
            if brand == b"M4A " || ext == "m4a" {
                return ContainerFormat::M4a;
            }
            if brand == b"heic" || brand == b"heix" || brand == b"mif1" || ext == "heic" {
                return ContainerFormat::Heic;
            }
            return ContainerFormat::Mp4;
        }
        if &magic[0..4] == b"PK\x03\x04" {
            return match ext.as_str() {
                "cbz" => ContainerFormat::Cbz,
                "docx" => ContainerFormat::Docx,
                _ => ContainerFormat::Epub,
            };
        }
    }

    match ext.as_str() {
        "mkv" => ContainerFormat::Mkv,
        "mp4" | "m4v" | "mov" => ContainerFormat::Mp4,
        "webm" => ContainerFormat::Webm,
        "avi" => ContainerFormat::Avi,
        "ts" | "m2ts" => ContainerFormat::MpegTs,
        "flac" => ContainerFormat::Flac,
        "mp3" => ContainerFormat::Mp3,
        "opus" | "ogg" | "oga" => ContainerFormat::OggOpus,
        "wav" => ContainerFormat::Wav,
        "m4a" | "aac" => ContainerFormat::M4a,
        "m4b" => ContainerFormat::M4b,
        "jpg" | "jpeg" => ContainerFormat::Jpeg,
        "png" => ContainerFormat::Png,
        "webp" => ContainerFormat::Webp,
        "gif" => ContainerFormat::Gif,
        "heic" | "heif" => ContainerFormat::Heic,
        "epub" => ContainerFormat::Epub,
        "cbz" | "cbr" => ContainerFormat::Cbz,
        "fb2" => ContainerFormat::Fb2,
        "pdf" => ContainerFormat::Pdf,
        "docx" | "odt" => ContainerFormat::Docx,
        "md" | "markdown" => ContainerFormat::Markdown,
        "txt" | "csv" | "rtf" => ContainerFormat::PlainText,
        _ => ContainerFormat::Unknown,
    }
}

/// Classification result with container format and inferred semantic class.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Classification {
    pub container: ContainerFormat,
    pub class: MediaClass,
    pub mime: &'static str,
}

/// Classify a media file by magic bytes, path conventions, and optional category hint.
pub fn classify_media(path: &str, magic: &[u8], hint: Option<&str>) -> Classification {
    let container = detect_container(path, magic);
    if let Some(h) = hint.and_then(MediaClass::from_hint) {
        return Classification {
            container,
            class: h,
            mime: container.mime(),
        };
    }

    let lower = path.to_ascii_lowercase();
    let filename = path.rsplit(['/', '\\']).next().unwrap_or(path);
    let fname_upper = filename.to_ascii_uppercase();

    let class = if container.is_image() {
        MediaClass::Photo
    } else if container.is_video() {
        if ep_parse::parse(path).is_some() {
            MediaClass::Episode
        } else if lower.contains("/photos/")
            || lower.contains("/dcim/")
            || lower.contains("/camera/")
            || fname_upper.starts_with("VID_")
            || fname_upper.starts_with("IMG_")
            || fname_upper.starts_with("PXL_")
        {
            MediaClass::HomeVideo
        } else {
            MediaClass::Movie
        }
    } else if container.is_audio() {
        if container == ContainerFormat::M4b
            || lower.contains("/audiobooks/")
            || lower.contains("/audiobook/")
        {
            MediaClass::Audiobook
        } else {
            MediaClass::Music
        }
    } else {
        match container {
            ContainerFormat::Epub | ContainerFormat::Cbz | ContainerFormat::Fb2 => MediaClass::Book,
            ContainerFormat::Pdf => {
                if lower.contains("/books/") || lower.contains("/ebooks/") || lower.contains("/comics/") {
                    MediaClass::Book
                } else {
                    MediaClass::Document
                }
            }
            ContainerFormat::Docx | ContainerFormat::Markdown | ContainerFormat::PlainText => {
                MediaClass::Document
            }
            _ => MediaClass::Unknown,
        }
    };

    Classification {
        container,
        class,
        mime: container.mime(),
    }
}

/// How an item entered the unified media catalog.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IngestSource {
    Upload,
    CowReflink,
    LibraryScan,
}

impl IngestSource {
    pub fn as_str(self) -> &'static str {
        match self {
            IngestSource::Upload => "upload",
            IngestSource::CowReflink => "cow_reflink",
            IngestSource::LibraryScan => "library_scan",
        }
    }
}

/// Zero-copy CoW-reflink import notification from `sex-acquire`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AcquireImportEvent {
    pub source_path: String,
    pub dest_path: String,
    pub inode: u64,
    pub size_bytes: u64,
    pub reflink_cow: bool,
    pub sha256_hex: Option<String>,
    pub release_title: Option<String>,
    pub category_hint: Option<String>,
    pub header_bytes: Vec<u8>,
    pub now_epoch: u64,
}

/// One filesystem / `sexfiles` entry presented to the library scanner.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScanEntry {
    pub path: String,
    pub inode: u64,
    pub size_bytes: u64,
    pub header_bytes: Vec<u8>,
    pub mtime_epoch: u64,
}

/// Summary of a library scan pass.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ScanReport {
    pub scanned: usize,
    pub indexed: usize,
    pub skipped_existing: usize,
    pub unsupported: usize,
    pub item_ids: Vec<ItemId>,
}

/// Record of an ingested media object.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IngestRecord {
    pub ingest_id: u64,
    pub item_id: ItemId,
    pub class: MediaClass,
    pub container: ContainerFormat,
    pub source: IngestSource,
    pub path: String,
    pub title: String,
    pub size_bytes: u64,
    pub reflink_cow: bool,
    pub artwork_url: String,
    pub ingested_epoch: u64,
}

/// Default virtual media roots permitted by [`IngestPipeline::new`].
/// Host daemons MUST override these via [`IngestPipeline::set_allowed_roots`] using
/// canonicalized operator `--media-dir` paths.
pub const DEFAULT_ALLOWED_ROOTS: &[&str] = &[
    "/srv/media",
    "/srv/tv",
    "/srv/movies",
    "/srv/music",
    "/srv/books",
    "/srv/audiobooks",
    "/srv/photos",
    "/srv/docs",
];

fn normalize_root(raw: &str) -> Option<String> {
    if raw.is_empty()
        || !raw.starts_with('/')
        || raw.bytes().any(|b| b == 0 || b < 0x20 || b == 0x7f || b == b'\\')
    {
        return None;
    }
    let trimmed = raw.trim_end_matches('/');
    if trimmed.is_empty() {
        // Refuse bare "/" so the root jail cannot be accidentally disabled.
        return None;
    }
    for seg in trimmed[1..].split('/') {
        if seg.is_empty() || seg == "." || seg == ".." {
            return None;
        }
    }
    Some(String::from(trimmed))
}

/// Strictly validate that `raw` is a clean absolute path without traversal (`..`/`.`),
/// NUL/control bytes, backslashes, or double slashes, and lies strictly inside one of
/// `allowed_roots`. Fails closed when `allowed_roots` is empty.
pub fn validate_jailed_path(raw: &str, allowed_roots: &[String]) -> Result<String, &'static str> {
    if allowed_roots.is_empty() {
        return Err("no allowed media roots configured");
    }
    if raw.is_empty() {
        return Err("empty path");
    }
    if raw.bytes().any(|b| b == 0 || b < 0x20 || b == 0x7f) {
        return Err("path contains NUL or control characters");
    }
    if raw.contains('\\') {
        return Err("path contains disallowed backslash");
    }
    if !raw.starts_with('/') {
        return Err("path must be absolute");
    }
    if raw.ends_with('/') {
        return Err("path must refer to a file, not a directory");
    }
    let mut seg_count = 0usize;
    for seg in raw[1..].split('/') {
        if seg.is_empty() || seg == "." || seg == ".." {
            return Err("path traversal or empty path segment rejected");
        }
        seg_count += 1;
    }
    if seg_count == 0 {
        return Err("path must refer to a file");
    }

    let contained = allowed_roots.iter().any(|root| {
        let r = root.trim_end_matches('/');
        !r.is_empty()
            && raw.starts_with(r)
            && raw.as_bytes().get(r.len()) == Some(&b'/')
    });
    if !contained {
        return Err("path escapes allowed media root");
    }
    Ok(String::from(raw))
}

/// Strictly validate a single-component upload filename (no directory separators,
/// traversal tokens, NUL, or control characters).
pub fn validate_upload_filename(name: &str) -> Result<&str, &'static str> {
    if name.is_empty() || name == "." || name == ".." || name.contains("..") {
        return Err("invalid upload filename");
    }
    if name
        .bytes()
        .any(|b| b == 0 || b < 0x20 || b == 0x7f || b == b'/' || b == b'\\')
    {
        return Err("upload filename contains disallowed characters");
    }
    Ok(name)
}

/// Unified Ingest, Classification, Artwork & Library Scanner state.
#[derive(Clone, Debug)]
pub struct IngestPipeline {
    next_ingest_id: u64,
    next_synthetic_inode: u64,
    allowed_roots: Vec<String>,
    indexed_paths: BTreeMap<String, ItemId>,
    artwork_links: BTreeMap<ItemId, String>,
    history: Vec<IngestRecord>,
}

impl Default for IngestPipeline {
    fn default() -> Self {
        Self::new()
    }
}

impl IngestPipeline {
    pub fn new() -> Self {
        Self {
            next_ingest_id: 1,
            next_synthetic_inode: 900_000,
            allowed_roots: DEFAULT_ALLOWED_ROOTS
                .iter()
                .map(|&s| String::from(s))
                .collect(),
            indexed_paths: BTreeMap::new(),
            artwork_links: BTreeMap::new(),
            history: Vec::new(),
        }
    }

    /// Return the configured media root-jail directories.
    pub fn allowed_roots(&self) -> &[String] {
        &self.allowed_roots
    }

    /// Replace the allowed media root-jail directories. Invalid roots (including `/`,
    /// relative paths, or paths with `..`/NUL) are silently discarded; passing an empty
    /// list fails closed for all path-based ingest.
    pub fn set_allowed_roots(&mut self, roots: Vec<String>) {
        self.allowed_roots = roots
            .into_iter()
            .filter_map(|r| normalize_root(&r))
            .collect();
    }

    /// Add one validated root-jail directory. Returns `false` if `root` is invalid.
    pub fn add_allowed_root(&mut self, root: impl Into<String>) -> bool {
        let raw = root.into();
        let Some(norm) = normalize_root(&raw) else {
            return false;
        };
        if !self.allowed_roots.contains(&norm) {
            self.allowed_roots.push(norm);
        }
        true
    }

    pub fn history(&self) -> &[IngestRecord] {
        &self.history
    }

    pub fn artwork_for(&self, item_id: ItemId) -> Option<&str> {
        self.artwork_links.get(&item_id).map(|s| s.as_str())
    }

    pub fn is_path_indexed(&self, path: &str) -> bool {
        self.indexed_paths.contains_key(path)
    }

    pub fn ingest_upload(
        &mut self,
        catalog: &mut MediaCatalog,
        path: &str,
        bytes: &[u8],
        mut file: FileLendRef,
        category_hint: Option<&str>,
        now_epoch: u64,
    ) -> Option<IngestRecord> {
        let jailed_file_path = validate_jailed_path(&file.path, &self.allowed_roots).ok()?;
        let jailed_parse_path = validate_jailed_path(path, &self.allowed_roots).ok()?;
        file.path = jailed_file_path;
        self.ingest_inner(
            catalog,
            &jailed_parse_path,
            bytes,
            file,
            category_hint,
            IngestSource::Upload,
            false,
            now_epoch,
        )
    }

    pub fn ingest_cow_reflink(
        &mut self,
        catalog: &mut MediaCatalog,
        mut event: AcquireImportEvent,
    ) -> Option<IngestRecord> {
        let jailed_dest = validate_jailed_path(&event.dest_path, &self.allowed_roots).ok()?;
        event.dest_path = jailed_dest;
        let cls = classify_media(
            &event.dest_path,
            &event.header_bytes,
            event.category_hint.as_deref(),
        );
        let file = FileLendRef::new(event.inode, event.size_bytes, cls.mime, event.dest_path.clone());
        let path_for_parse = event.release_title.as_deref().unwrap_or(&event.dest_path);
        let mut rec = self.ingest_inner(
            catalog,
            path_for_parse,
            &event.header_bytes,
            file,
            event.category_hint.as_deref(),
            IngestSource::CowReflink,
            event.reflink_cow,
            event.now_epoch,
        )?;
        rec.path = event.dest_path;
        Some(rec)
    }

    pub fn scan_entries(
        &mut self,
        catalog: &mut MediaCatalog,
        entries: &[ScanEntry],
        now_epoch: u64,
    ) -> ScanReport {
        let mut report = ScanReport::default();
        for e in entries {
            report.scanned += 1;
            let Ok(jailed_path) = validate_jailed_path(&e.path, &self.allowed_roots) else {
                report.unsupported += 1;
                continue;
            };
            if self.indexed_paths.contains_key(&jailed_path) {
                report.skipped_existing += 1;
                continue;
            }
            let cls = classify_media(&jailed_path, &e.header_bytes, None);
            if cls.class == MediaClass::Unknown {
                report.unsupported += 1;
                continue;
            }
            let file = FileLendRef::new(e.inode, e.size_bytes, cls.mime, jailed_path.clone());
            if let Some(rec) = self.ingest_inner(
                catalog,
                &jailed_path,
                &e.header_bytes,
                file,
                None,
                IngestSource::LibraryScan,
                false,
                if e.mtime_epoch > 0 { e.mtime_epoch } else { now_epoch },
            ) {
                report.indexed += 1;
                report.item_ids.push(rec.item_id);
            } else {
                report.unsupported += 1;
            }
        }
        report
    }

    #[allow(clippy::too_many_arguments)]
    fn ingest_inner(
        &mut self,
        catalog: &mut MediaCatalog,
        parse_path: &str,
        bytes: &[u8],
        mut file: FileLendRef,
        category_hint: Option<&str>,
        source: IngestSource,
        reflink_cow: bool,
        now_epoch: u64,
    ) -> Option<IngestRecord> {
        let cls = classify_media(parse_path, bytes, category_hint);
        if cls.class == MediaClass::Unknown {
            return None;
        }
        file.mime = cls.mime;
        let canonical_path = file.path.clone();
        let size_bytes = file.size_bytes;

        let (item_id, title) = match cls.class {
            MediaClass::Episode => {
                if let Some(id) = catalog.ingest_episode_file(file.clone(), 2_700_000, Vec::new()) {
                    let t = catalog
                        .get(id)
                        .map(|it| it.title.clone())
                        .unwrap_or_else(|| stem_title(parse_path));
                    (id, t)
                } else {
                    let (title, year, stream) = parse_movie_filename(parse_path, cls.container);
                    let id = catalog.add_movie(
                        title.clone(),
                        MovieMeta {
                            year,
                            overview: String::new(),
                            genres: Vec::new(),
                            runtime_ms: 5_400_000,
                            stream,
                            chapters: Vec::new(),
                            segments: Vec::new(),
                            file,
                        },
                    );
                    (id, title)
                }
            }
            MediaClass::Movie => {
                let (title, year, stream) = parse_movie_filename(parse_path, cls.container);
                let id = catalog.add_movie(
                    title.clone(),
                    MovieMeta {
                        year,
                        overview: String::new(),
                        genres: Vec::new(),
                        runtime_ms: 6_600_000,
                        stream,
                        chapters: Vec::new(),
                        segments: Vec::new(),
                        file,
                    },
                );
                (id, title)
            }
            MediaClass::Music => {
                let meta = parse_music_path(parse_path, cls.container, bytes);
                let artist_id = catalog.find_or_create_artist(&meta.artist, vec![meta.genre.clone()]);
                let cover_art_id = Some(format!("al-{}", artist_id.0));
                let album_id = catalog.find_or_create_album(
                    artist_id,
                    &meta.artist,
                    &meta.album,
                    meta.year,
                    &meta.genre,
                    cover_art_id,
                    now_epoch,
                );
                let id = catalog.add_track(
                    meta.title.clone(),
                    TrackMeta {
                        artist_id,
                        artist_name: meta.artist,
                        album_id,
                        album_title: meta.album,
                        track_number: meta.track_number,
                        disc_number: 1,
                        year: meta.year,
                        genre: meta.genre,
                        duration_secs: meta.duration_secs,
                        bitrate_kbps: meta.bitrate_kbps,
                        sample_rate_hz: meta.sample_rate_hz,
                        codec: String::from(cls.container.ext()),
                        play_count: 0,
                        starred: false,
                        file,
                    },
                );
                (id, meta.title)
            }
            MediaClass::Photo | MediaClass::HomeVideo => {
                let is_video = cls.class == MediaClass::HomeVideo || cls.container.is_video();
                let title = stem_title(parse_path);
                let album = parent_dir_name(parse_path).unwrap_or_else(|| String::from("Camera Roll"));
                let id = catalog.add_photo(
                    title.clone(),
                    PhotoMeta {
                        width: if is_video { 1920 } else { 4032 },
                        height: if is_video { 1080 } else { 3024 },
                        taken_epoch: now_epoch,
                        camera_model: String::from("SexOS Camera"),
                        location: None,
                        album,
                        is_video,
                        thumbnail_url: None,
                        file,
                    },
                );
                if let Some(it) = catalog.get_mut(id) {
                    if let MediaKind::Photo(p) = &mut it.kind {
                        p.thumbnail_url = Some(format!("/api/v1/artwork/{}", id.0));
                    }
                }
                (id, title)
            }
            MediaClass::Book => {
                let fname = parse_path.rsplit(['/', '\\']).next().unwrap_or(parse_path);
                if matches!(
                    cls.container,
                    ContainerFormat::Epub | ContainerFormat::Fb2 | ContainerFormat::Cbz
                ) && !bytes.is_empty()
                {
                    if let Ok(id) = catalog.ingest_ebook_bytes(fname, bytes, file.clone()) {
                        let t = catalog
                            .get(id)
                            .map(|it| it.title.clone())
                            .unwrap_or_else(|| stem_title(parse_path));
                        (id, t)
                    } else {
                        let (author, title) = parse_author_title(parse_path);
                        let fmt = book_format_for(cls.container);
                        let id = catalog.add_book(
                            title.clone(),
                            BookMeta {
                                author,
                                format: fmt,
                                language: String::from("en"),
                                identifier: format!("urn:sexos:book:{}", file.inode),
                                part_count: 1,
                                toc: Vec::new(),
                                file,
                            },
                        );
                        (id, title)
                    }
                } else {
                    let (author, title) = parse_author_title(parse_path);
                    let fmt = book_format_for(cls.container);
                    let id = catalog.add_book(
                        title.clone(),
                        BookMeta {
                            author,
                            format: fmt,
                            language: String::from("en"),
                            identifier: format!("urn:sexos:book:{}", file.inode),
                            part_count: 1,
                            toc: Vec::new(),
                            file,
                        },
                    );
                    (id, title)
                }
            }
            MediaClass::Audiobook => {
                let (author, title) = parse_author_title(parse_path);
                let id = catalog.add_audiobook(
                    title.clone(),
                    AudiobookMeta {
                        author,
                        narrator: String::from("Narrator"),
                        series: None,
                        language: String::from("en"),
                        duration_secs: 28_800,
                        bitrate_kbps: 128,
                        codec: String::from(cls.container.ext()),
                        chapters: vec![AudiobookChapter {
                            id: 1,
                            title: String::from("Chapter 1"),
                            start_secs: 0,
                            end_secs: 3600,
                        }],
                        file,
                    },
                );
                (id, title)
            }
            MediaClass::Document => {
                let (author, title) = parse_author_title(parse_path);
                let tag = parent_dir_name(parse_path).unwrap_or_else(|| String::from("inbox"));
                let id = catalog.add_document(
                    title.clone(),
                    DocumentMeta {
                        author,
                        format: String::from(cls.container.ext()),
                        page_count: 1,
                        tags: vec![tag],
                        summary: String::new(),
                        file,
                    },
                );
                (id, title)
            }
            MediaClass::Unknown => return None,
        };

        let artwork_url = derive_artwork_url(item_id, cls.class);
        self.artwork_links.insert(item_id, artwork_url.clone());
        self.indexed_paths.insert(canonical_path.clone(), item_id);

        let ingest_id = self.next_ingest_id;
        self.next_ingest_id += 1;
        let rec = IngestRecord {
            ingest_id,
            item_id,
            class: cls.class,
            container: cls.container,
            source,
            path: canonical_path,
            title,
            size_bytes,
            reflink_cow,
            artwork_url,
            ingested_epoch: now_epoch,
        };
        self.history.push(rec.clone());
        Some(rec)
    }

    fn alloc_inode(&mut self) -> u64 {
        let n = self.next_synthetic_inode;
        self.next_synthetic_inode += 1;
        n
    }
}

fn book_format_for(c: ContainerFormat) -> BookFormat {
    match c {
        ContainerFormat::Epub => BookFormat::Epub,
        ContainerFormat::Fb2 => BookFormat::Fb2,
        ContainerFormat::Cbz => BookFormat::Cbz,
        _ => BookFormat::Pdf,
    }
}

fn derive_artwork_url(item_id: ItemId, class: MediaClass) -> String {
    match class {
        MediaClass::Music => format!("/rest/getCoverArt?id=al-{}", item_id.0),
        MediaClass::Movie | MediaClass::Episode => format!("/Items/{}/Images/Primary", item_id.0),
        _ => format!("/api/v1/artwork/{}", item_id.0),
    }
}

fn stem_title(path: &str) -> String {
    let fname = path.rsplit(['/', '\\']).next().unwrap_or(path);
    let stem = match fname.rfind('.') {
        Some(idx) if idx > 0 => &fname[..idx],
        _ => fname,
    };
    clean_display_name(stem)
}

fn parent_dir_name(path: &str) -> Option<String> {
    let parts: Vec<&str> = path.split(['/', '\\']).filter(|s| !s.is_empty()).collect();
    if parts.len() >= 2 {
        Some(clean_display_name(parts[parts.len() - 2]))
    } else {
        None
    }
}

fn clean_display_name(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut prev_space = true;
    for ch in raw.chars() {
        let c = if ch == '.' || ch == '_' { ' ' } else { ch };
        if c.is_whitespace() {
            if !prev_space {
                out.push(' ');
                prev_space = true;
            }
        } else {
            out.push(c);
            prev_space = false;
        }
    }
    String::from(out.trim())
}

pub fn parse_movie_filename(path: &str, container: ContainerFormat) -> (String, u16, VideoStreamInfo) {
    let fname = path.rsplit(['/', '\\']).next().unwrap_or(path);
    let stem = match fname.rfind('.') {
        Some(idx) if idx > 0 => &fname[..idx],
        _ => fname,
    };
    let tokens: Vec<&str> = stem
        .split(|c: char| c == '.' || c == '_' || c == ' ' || c == '(' || c == ')' || c == '[' || c == ']')
        .filter(|t| !t.is_empty())
        .collect();

    let mut year: u16 = 0;
    let mut title_parts: Vec<&str> = Vec::new();
    for tok in &tokens {
        if tok.len() == 4 && tok.bytes().all(|b| b.is_ascii_digit()) {
            if let Ok(y) = tok.parse::<u16>() {
                if (1900..=2099).contains(&y) {
                    year = y;
                    break;
                }
            }
        }
        let low = tok.to_ascii_lowercase();
        if matches!(
            low.as_str(),
            "2160p" | "1080p" | "720p" | "480p" | "4k" | "uhd" | "bluray" | "web-dl" | "webrip" | "remux" | "hevc" | "x265" | "x264" | "av1"
        ) {
            break;
        }
        title_parts.push(tok);
    }

    let title = if title_parts.is_empty() {
        clean_display_name(stem)
    } else {
        title_parts.join(" ")
    };

    let height = ep_parse::resolution(path);
    let height = if height == 0 { 1080 } else { height };
    let width = match height {
        2160 => 3840,
        1440 => 2560,
        1080 => 1920,
        720 => 1280,
        _ => 854,
    };
    let vcodec = ep_parse::codec(path).unwrap_or("h264");
    let hdr = (ep_parse::flavours(path) & 0b11) != 0;

    let stream = VideoStreamInfo {
        container: String::from(container.ext()),
        video_codec: String::from(vcodec),
        width,
        height,
        bitrate_kbps: if height >= 2160 { 22_000 } else { 8_000 },
        hdr,
        audio_codec: String::from("aac"),
        audio_channels: 2,
        audio_bitrate_kbps: 192,
    };
    (title, year, stream)
}

struct ParsedMusic {
    artist: String,
    album: String,
    title: String,
    track_number: u32,
    year: u16,
    genre: String,
    duration_secs: u32,
    bitrate_kbps: u32,
    sample_rate_hz: u32,
}

fn parse_music_path(path: &str, container: ContainerFormat, magic: &[u8]) -> ParsedMusic {
    let parts: Vec<&str> = path.split(['/', '\\']).filter(|s| !s.is_empty()).collect();
    let stem = stem_title(path);

    let (track_number, mut title, mut artist) = parse_track_stem(&stem);
    let mut album = String::from("Unknown Album");

    if parts.len() >= 3 {
        let dir_album = clean_display_name(parts[parts.len() - 2]);
        let dir_artist = clean_display_name(parts[parts.len() - 3]);
        if !dir_album.is_empty() && !is_generic_root(&dir_album) {
            album = dir_album;
        }
        if artist.is_empty() && !dir_artist.is_empty() && !is_generic_root(&dir_artist) {
            artist = dir_artist;
        }
    } else if parts.len() == 2 && artist.is_empty() {
        let dir = clean_display_name(parts[0]);
        if !is_generic_root(&dir) {
            artist = dir;
        }
    }

    if artist.is_empty() {
        artist = String::from("Unknown Artist");
    }
    if title.is_empty() {
        title = stem;
    }

    let mut sample_rate_hz = 44_100;
    if container == ContainerFormat::Flac && magic.len() >= 22 && &magic[0..4] == b"fLaC" {
        let sr = ((magic[18] as u32) << 12) | ((magic[19] as u32) << 4) | ((magic[20] as u32) >> 4);
        if (8_000..=384_000).contains(&sr) {
            sample_rate_hz = sr;
        }
    }

    let bitrate_kbps = match container {
        ContainerFormat::Flac => 1050,
        ContainerFormat::Wav => 1411,
        ContainerFormat::Mp3 => 320,
        ContainerFormat::OggOpus => 192,
        _ => 256,
    };

    ParsedMusic {
        artist,
        album,
        title,
        track_number,
        year: 0,
        genre: String::from("Music"),
        duration_secs: 210,
        bitrate_kbps,
        sample_rate_hz,
    }
}

fn is_generic_root(s: &str) -> bool {
    matches!(
        s.to_ascii_lowercase().as_str(),
        "srv" | "media" | "music" | "audio" | "uploads" | "library" | "mnt" | "data"
    )
}

fn parse_track_stem(stem: &str) -> (u32, String, String) {
    let trimmed = stem.trim();
    let mut num = 1u32;
    let mut rest = trimmed;
    let digits_end = trimmed.bytes().take_while(|b| b.is_ascii_digit()).count();
    if digits_end > 0 && digits_end <= 3 {
        if let Ok(n) = trimmed[..digits_end].parse::<u32>() {
            let after = trimmed[digits_end..].trim_start();
            if let Some(stripped) = after
                .strip_prefix('-')
                .or_else(|| after.strip_prefix('.'))
            {
                num = n.max(1);
                rest = stripped.trim();
            } else if trimmed.as_bytes().get(digits_end) == Some(&b' ') {
                num = n.max(1);
                rest = after;
            }
        }
    }

    if let Some((a, t)) = rest.split_once(" - ") {
        (num, String::from(t.trim()), String::from(a.trim()))
    } else {
        (num, String::from(rest), String::new())
    }
}

fn parse_author_title(path: &str) -> (String, String) {
    let stem = stem_title(path);
    if let Some((author, title)) = stem.split_once(" - ") {
        return (String::from(author.trim()), String::from(title.trim()));
    }
    let author = parent_dir_name(path)
        .filter(|d| !is_generic_root(d))
        .unwrap_or_else(|| String::from("Unknown Author"));
    (author, stem)
}

fn forbidden(msg: &str) -> HttpResponse {
    let mut j = JsonBuf::new();
    j.begin_object();
    j.field_str("error", msg);
    j.end_object();
    HttpResponse::json(403, j.into_string())
}

fn require_user(catalog: &MediaCatalog, req: &HttpRequest) -> Result<UserId, HttpResponse> {
    req.auth_token()
        .and_then(|t| catalog.user_by_token(&t))
        .ok_or_else(|| HttpResponse::unauthorized("authentication required"))
}

fn require_admin(catalog: &MediaCatalog, req: &HttpRequest) -> Result<UserId, HttpResponse> {
    let uid = require_user(catalog, req)?;
    if !catalog.is_admin(uid) {
        return Err(forbidden("admin privileges required"));
    }
    Ok(uid)
}

pub fn handle_request(
    pipeline: &mut IngestPipeline,
    catalog: &mut MediaCatalog,
    req: &HttpRequest,
) -> Option<HttpResponse> {
    let path = req.path.trim_end_matches('/');

    if path == "/api/v1/upload" && req.method == Method::Post {
        if let Err(resp) = require_admin(catalog, req) {
            return Some(resp);
        }
        return Some(handle_upload(pipeline, catalog, req));
    }
    if path == "/api/v1/ingest/cow-reflink" && req.method == Method::Post {
        if let Err(resp) = require_admin(catalog, req) {
            return Some(resp);
        }
        return Some(handle_cow_reflink(pipeline, catalog, req));
    }
    if path == "/api/v1/ingest/history" && req.method == Method::Get {
        if let Err(resp) = require_admin(catalog, req) {
            return Some(resp);
        }
        return Some(handle_ingest_history(pipeline));
    }
    if path == "/api/v1/library/summary" && req.method == Method::Get {
        if let Err(resp) = require_user(catalog, req) {
            return Some(resp);
        }
        return Some(handle_library_summary(catalog, pipeline));
    }
    if path == "/api/v1/documents" && req.method == Method::Get {
        let uid = match require_user(catalog, req) {
            Ok(u) => u,
            Err(resp) => return Some(resp),
        };
        return Some(handle_documents(catalog, catalog.is_admin(uid)));
    }
    if path == "/api/v1/photos" && req.method == Method::Get {
        let uid = match require_user(catalog, req) {
            Ok(u) => u,
            Err(resp) => return Some(resp),
        };
        return Some(handle_photos(catalog, catalog.is_admin(uid)));
    }

    None
}

fn handle_upload(
    pipeline: &mut IngestPipeline,
    catalog: &mut MediaCatalog,
    req: &HttpRequest,
) -> HttpResponse {
    let body_str = req.body_str();
    let is_json = req
        .header("Content-Type")
        .map(|ct| ct.contains("application/json"))
        .unwrap_or(false)
        || body_str.trim_start().starts_with('{');

    let (filename, explicit_path, size_bytes, inode, hint, raw_bytes): (
        String,
        Option<String>,
        u64,
        u64,
        Option<String>,
        &[u8],
    ) = if is_json {
        let fname = json::extract_str(body_str, "filename")
            .or_else(|| req.header("X-Filename").map(String::from))
            .unwrap_or_default();
        let fpath = json::extract_str(body_str, "path")
            .or_else(|| req.header("X-File-Path").map(String::from));
        let size = json::extract_u64(body_str, "size_bytes").unwrap_or(req.body.len() as u64);
        let ino = json::extract_u64(body_str, "inode").unwrap_or_else(|| pipeline.alloc_inode());
        let hint = json::extract_str(body_str, "category")
            .or_else(|| req.header("X-Category").map(String::from));
        (fname, fpath, size, ino, hint, &[][..])
    } else {
        let fname = req
            .header("X-Filename")
            .map(String::from)
            .or_else(|| req.query_param("filename"))
            .unwrap_or_default();
        let fpath = req.header("X-File-Path").map(String::from);
        let size = req.body.len() as u64;
        let ino = pipeline.alloc_inode();
        let hint = req
            .header("X-Category")
            .map(String::from)
            .or_else(|| req.query_param("category"));
        (fname, fpath, size, ino, hint, req.body.as_slice())
    };

    let jailed_path = if let Some(raw_path) = explicit_path {
        match validate_jailed_path(&raw_path, &pipeline.allowed_roots) {
            Ok(p) => p,
            Err(msg) => return forbidden(msg),
        }
    } else {
        if filename.is_empty() {
            return HttpResponse::bad_request("missing filename or X-Filename header");
        }
        let safe_name = match validate_upload_filename(&filename) {
            Ok(n) => n,
            Err(msg) => return HttpResponse::bad_request(msg),
        };
        let Some(root) = pipeline.allowed_roots.first() else {
            return forbidden("no allowed media roots configured");
        };
        let candidate = format!("{}/uploads/{}", root.trim_end_matches('/'), safe_name);
        match validate_jailed_path(&candidate, &pipeline.allowed_roots) {
            Ok(p) => p,
            Err(msg) => return forbidden(msg),
        }
    };

    let file = FileLendRef::new(inode, size_bytes, "application/octet-stream", jailed_path.clone());
    match pipeline.ingest_upload(
        catalog,
        &jailed_path,
        raw_bytes,
        file,
        hint.as_deref(),
        req.now_epoch,
    ) {
        Some(rec) => render_ingest_record_response(201, &rec),
        None => HttpResponse::bad_request("unsupported media container or unknown file type"),
    }
}

fn handle_cow_reflink(
    pipeline: &mut IngestPipeline,
    catalog: &mut MediaCatalog,
    req: &HttpRequest,
) -> HttpResponse {
    let body = req.body_str();
    let Some(raw_dest_path) = json::extract_str(body, "dest_path") else {
        return HttpResponse::bad_request("missing dest_path");
    };
    let dest_path = match validate_jailed_path(&raw_dest_path, &pipeline.allowed_roots) {
        Ok(p) => p,
        Err(msg) => return forbidden(msg),
    };
    let source_path = match json::extract_str(body, "source_path") {
        Some(src) => {
            if src.is_empty()
                || !src.starts_with('/')
                || src.ends_with('/')
                || src.bytes().any(|b| b == 0 || b < 0x20 || b == 0x7f || b == b'\\')
                || src[1..].split('/').any(|seg| seg.is_empty() || seg == "." || seg == "..")
            {
                return HttpResponse::bad_request("invalid source_path");
            }
            src
        }
        None => dest_path.clone(),
    };
    let inode = json::extract_u64(body, "inode").unwrap_or_else(|| pipeline.alloc_inode());
    let size_bytes = json::extract_u64(body, "size_bytes").unwrap_or(0);
    let reflink_cow = json::extract_bool(body, "reflink_cow").unwrap_or(true);
    let sha256_hex = json::extract_str(body, "sha256");
    let release_title = json::extract_str(body, "release_title");
    let category_hint = json::extract_str(body, "category");

    let event = AcquireImportEvent {
        source_path,
        dest_path,
        inode,
        size_bytes,
        reflink_cow,
        sha256_hex,
        release_title,
        category_hint,
        header_bytes: Vec::new(),
        now_epoch: req.now_epoch,
    };

    match pipeline.ingest_cow_reflink(catalog, event) {
        Some(rec) => render_ingest_record_response(201, &rec),
        None => HttpResponse::bad_request("could not classify CoW-reflink media"),
    }
}

fn render_ingest_record_response(status: u16, rec: &IngestRecord) -> HttpResponse {
    let mut j = JsonBuf::new();
    j.begin_object();
    write_ingest_record_fields(&mut j, rec);
    j.end_object();
    HttpResponse::json(status, j.into_string())
}

fn write_ingest_record_fields(j: &mut JsonBuf, rec: &IngestRecord) {
    j.field_u64("ingest_id", rec.ingest_id);
    j.field_u64("item_id", rec.item_id.0);
    j.field_str("class", rec.class.as_str());
    j.field_str("container", rec.container.ext());
    j.field_str("mime", rec.container.mime());
    j.field_str("source", rec.source.as_str());
    j.field_str("path", &rec.path);
    j.field_str("title", &rec.title);
    j.field_u64("size_bytes", rec.size_bytes);
    j.field_bool("reflink_cow", rec.reflink_cow);
    j.field_str("artwork_url", &rec.artwork_url);
    j.field_u64("ingested_epoch", rec.ingested_epoch);
}

fn handle_ingest_history(pipeline: &IngestPipeline) -> HttpResponse {
    let mut j = JsonBuf::with_capacity(512);
    j.begin_object();
    j.field_u64("total", pipeline.history.len() as u64);
    j.field_array("records", |j| {
        for rec in pipeline.history.iter().rev().take(100) {
            j.elem_object(|j| write_ingest_record_fields(j, rec));
        }
    });
    j.end_object();
    HttpResponse::json(200, j.into_string())
}

fn handle_library_summary(catalog: &MediaCatalog, pipeline: &IngestPipeline) -> HttpResponse {
    let mut j = JsonBuf::new();
    j.begin_object();
    j.field_u64("total_items", catalog.len() as u64);
    j.field_u64("movies", catalog.items_by_kind(KindTag::Movie).count() as u64);
    j.field_u64("series", catalog.items_by_kind(KindTag::Series).count() as u64);
    j.field_u64("episodes", catalog.items_by_kind(KindTag::Episode).count() as u64);
    j.field_u64("artists", catalog.items_by_kind(KindTag::Artist).count() as u64);
    j.field_u64("albums", catalog.items_by_kind(KindTag::Album).count() as u64);
    j.field_u64("tracks", catalog.items_by_kind(KindTag::Track).count() as u64);
    j.field_u64("books", catalog.items_by_kind(KindTag::Book).count() as u64);
    j.field_u64("audiobooks", catalog.items_by_kind(KindTag::Audiobook).count() as u64);
    j.field_u64("photos", catalog.items_by_kind(KindTag::Photo).count() as u64);
    j.field_u64("documents", catalog.items_by_kind(KindTag::Document).count() as u64);
    j.field_u64("live_channels", catalog.items_by_kind(KindTag::LiveChannel).count() as u64);
    j.field_u64("scrobbles", catalog.scrobble_history().len() as u64);
    j.field_u64("ingested_total", pipeline.history.len() as u64);
    j.end_object();
    HttpResponse::json(200, j.into_string())
}

fn display_path_for_caller(path: &str, is_admin: bool) -> &str {
    if is_admin {
        path
    } else {
        path.rsplit('/').next().unwrap_or(path)
    }
}

fn handle_documents(catalog: &MediaCatalog, is_admin: bool) -> HttpResponse {
    let mut j = JsonBuf::with_capacity(512);
    j.begin_object();
    j.field_array("documents", |j| {
        for item in catalog.items_by_kind(KindTag::Document) {
            if let MediaKind::Document(d) = &item.kind {
                j.elem_object(|j| {
                    j.field_u64("id", item.id.0);
                    j.field_str("title", &item.title);
                    j.field_str("author", &d.author);
                    j.field_str("format", &d.format);
                    j.field_u64("page_count", d.page_count as u64);
                    j.field_u64("size_bytes", d.file.size_bytes);
                    j.field_str("path", display_path_for_caller(&d.file.path, is_admin));
                    j.field_array("tags", |j| {
                        for t in &d.tags {
                            j.str_val(t);
                        }
                    });
                });
            }
        }
    });
    j.end_object();
    HttpResponse::json(200, j.into_string())
}

fn handle_photos(catalog: &MediaCatalog, is_admin: bool) -> HttpResponse {
    let mut j = JsonBuf::with_capacity(512);
    j.begin_object();
    j.field_array("photos", |j| {
        for item in catalog.items_by_kind(KindTag::Photo) {
            if let MediaKind::Photo(p) = &item.kind {
                j.elem_object(|j| {
                    j.field_u64("id", item.id.0);
                    j.field_str("title", &item.title);
                    j.field_str("album", &p.album);
                    j.field_u64("width", p.width as u64);
                    j.field_u64("height", p.height as u64);
                    j.field_u64("taken_epoch", p.taken_epoch);
                    j.field_bool("is_video", p.is_video);
                    j.field_str("camera", &p.camera_model);
                    j.field_str("path", display_path_for_caller(&p.file.path, is_admin));
                    if let Some(thumb) = &p.thumbnail_url {
                        j.field_str("thumbnail_url", thumb);
                    }
                });
            }
        }
    });
    j.end_object();
    HttpResponse::json(200, j.into_string())
}
