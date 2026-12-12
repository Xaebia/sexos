// SPDX-License-Identifier: GPL-3.0-only
//! Unified Media Library & Playback State (`catalog`).
//!
//! Stores Movies, Series/Seasons/Episodes, Artists/Albums/Tracks (with play counts &
//! Koito-compatible scrobble history), Books/Comics (EPUB/FB2/CBZ/PDF), Audiobooks
//! (with chapters & per-user resume position), and Live TV channels in one compact
//! `#![no_std]` + `alloc` index.
//!
//! Media file payloads are NEVER duplicated into RAM: every playable or readable item
//! holds a zero-copy [`FileLendRef`] pointing at a `servers/sexfiles` DMA lend handle.

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use sex_ebook::layout::Position as EbookPosition;
use sex_ebook::{Format as EbookFormat, TocEntry};
use sex_episodes::episodes::{self as ep_parse};
use sex_episodes::segments::{self as ep_seg, Chapter as VideoChapter, Segment as MediaSegment};

/// Compact identifier for any item in the unified catalog.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ItemId(pub u64);

impl ItemId {
    pub fn to_id_string(self) -> String {
        format!("{}", self.0)
    }

    pub fn parse(s: &str) -> Option<Self> {
        s.trim().parse::<u64>().ok().map(ItemId)
    }
}

/// Compact identifier for a user account.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct UserId(pub u64);

impl UserId {
    pub fn to_id_string(self) -> String {
        format!("{}", self.0)
    }

    pub fn parse(s: &str) -> Option<Self> {
        s.trim().parse::<u64>().ok().map(UserId)
    }
}

/// Zero-copy handle referencing a media file in `servers/sexfiles` (DMA lend).
/// Holds only inode/extent metadata so media bytes stay out of engine heap.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FileLendRef {
    /// `sexfiles` / `SEXFS2` inode or capability handle id.
    pub inode: u64,
    /// Byte offset within the file (0 for full file).
    pub offset: u64,
    /// Length of the lent slice in bytes (0 means until `size_bytes`).
    pub len: u64,
    /// Total file size in bytes.
    pub size_bytes: u64,
    /// MIME type (e.g. `"video/x-matroska"`, `"audio/flac"`, `"application/epub+zip"`).
    pub mime: &'static str,
    /// Logical VFS path (e.g. `"/srv/media/movies/Dune.mkv"`).
    pub path: String,
}

impl FileLendRef {
    pub fn new(inode: u64, size_bytes: u64, mime: &'static str, path: impl Into<String>) -> Self {
        Self {
            inode,
            offset: 0,
            len: size_bytes,
            size_bytes,
            mime,
            path: path.into(),
        }
    }

    /// Derive a sub-slice lend handle without copying any payload bytes.
    pub fn slice(&self, offset: u64, len: u64) -> Self {
        let clamped_off = offset.min(self.size_bytes);
        let max_len = self.size_bytes.saturating_sub(clamped_off);
        Self {
            inode: self.inode,
            offset: clamped_off,
            len: len.min(max_len),
            size_bytes: self.size_bytes,
            mime: self.mime,
            path: self.path.clone(),
        }
    }
}

/// Container and codec metadata for video items (Movies & Episodes).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VideoStreamInfo {
    pub container: String,     // "mkv", "mp4", "webm", "ts"
    pub video_codec: String,   // "h264", "hevc", "av1", "vp9"
    pub width: u32,
    pub height: u32,
    pub bitrate_kbps: u32,
    pub hdr: bool,
    pub audio_codec: String,   // "aac", "opus", "eac3", "truehd", "flac"
    pub audio_channels: u8,
    pub audio_bitrate_kbps: u32,
}

impl Default for VideoStreamInfo {
    fn default() -> Self {
        Self {
            container: String::from("mkv"),
            video_codec: String::from("h264"),
            width: 1920,
            height: 1080,
            bitrate_kbps: 8_000,
            hdr: false,
            audio_codec: String::from("aac"),
            audio_channels: 2,
            audio_bitrate_kbps: 192,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MovieMeta {
    pub year: u16,
    pub overview: String,
    pub genres: Vec<String>,
    pub runtime_ms: u64,
    pub stream: VideoStreamInfo,
    pub chapters: Vec<VideoChapter>,
    pub segments: Vec<MediaSegment>,
    pub file: FileLendRef,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SeriesMeta {
    pub year: u16,
    pub overview: String,
    pub genres: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SeasonMeta {
    pub series_id: ItemId,
    pub season_number: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EpisodeMeta {
    pub series_id: ItemId,
    pub season_id: ItemId,
    pub season_number: u32,
    pub episode_number: u32,
    pub overview: String,
    pub runtime_ms: u64,
    pub stream: VideoStreamInfo,
    pub chapters: Vec<VideoChapter>,
    pub segments: Vec<MediaSegment>,
    pub release_group: Option<String>,
    pub file: FileLendRef,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ArtistMeta {
    pub genres: Vec<String>,
    pub starred: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AlbumMeta {
    pub artist_id: ItemId,
    pub artist_name: String,
    pub year: u16,
    pub genre: String,
    pub cover_art_id: Option<String>,
    pub created_epoch: u64,
    pub starred: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TrackMeta {
    pub artist_id: ItemId,
    pub artist_name: String,
    pub album_id: ItemId,
    pub album_title: String,
    pub track_number: u32,
    pub disc_number: u32,
    pub year: u16,
    pub genre: String,
    pub duration_secs: u32,
    pub bitrate_kbps: u32,
    pub sample_rate_hz: u32,
    pub codec: String, // "flac", "mp3", "opus", "aac"
    pub play_count: u64,
    pub starred: bool,
    pub file: FileLendRef,
}

/// Supported e-book / comic container formats (bridging `sex-ebook::Format` + PDF).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BookFormat {
    Epub,
    Fb2,
    Cbz,
    Pdf,
}

impl BookFormat {
    pub fn from_ebook(f: EbookFormat) -> Self {
        match f {
            EbookFormat::Epub => BookFormat::Epub,
            EbookFormat::Fb2 => BookFormat::Fb2,
            EbookFormat::Cbz => BookFormat::Cbz,
        }
    }

    pub fn mime(self) -> &'static str {
        match self {
            BookFormat::Epub => "application/epub+zip",
            BookFormat::Fb2 => "application/x-fictionbook+xml",
            BookFormat::Cbz => "application/vnd.comicbook+zip",
            BookFormat::Pdf => "application/pdf",
        }
    }

    pub fn ext(self) -> &'static str {
        match self {
            BookFormat::Epub => "epub",
            BookFormat::Fb2 => "fb2",
            BookFormat::Cbz => "cbz",
            BookFormat::Pdf => "pdf",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BookMeta {
    pub author: String,
    pub format: BookFormat,
    pub language: String,
    pub identifier: String,
    pub part_count: usize,
    pub toc: Vec<TocEntry>,
    pub file: FileLendRef,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AudiobookChapter {
    pub id: u32,
    pub title: String,
    pub start_secs: u64,
    pub end_secs: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AudiobookMeta {
    pub author: String,
    pub narrator: String,
    pub series: Option<String>,
    pub language: String,
    pub duration_secs: u64,
    pub bitrate_kbps: u32,
    pub codec: String,
    pub chapters: Vec<AudiobookChapter>,
    pub file: FileLendRef,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LiveChannelMeta {
    pub tvg_id: String,
    pub guide_number: String,
    pub group: String,
    pub logo_url: String,
    pub stream_url: String,
    pub hd: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PhotoMeta {
    pub width: u32,
    pub height: u32,
    pub taken_epoch: u64,
    pub camera_model: String,
    pub location: Option<String>,
    pub album: String,
    pub is_video: bool,
    pub thumbnail_url: Option<String>,
    pub file: FileLendRef,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DocumentMeta {
    pub author: String,
    pub format: String,
    pub page_count: u32,
    pub tags: Vec<String>,
    pub summary: String,
    pub file: FileLendRef,
}

/// Discriminant tag for filtering catalog queries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KindTag {
    Movie,
    Series,
    Season,
    Episode,
    Artist,
    Album,
    Track,
    Book,
    Audiobook,
    LiveChannel,
    Photo,
    Document,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MediaKind {
    Movie(MovieMeta),
    Series(SeriesMeta),
    Season(SeasonMeta),
    Episode(EpisodeMeta),
    Artist(ArtistMeta),
    Album(AlbumMeta),
    Track(TrackMeta),
    Book(BookMeta),
    Audiobook(AudiobookMeta),
    LiveChannel(LiveChannelMeta),
    Photo(PhotoMeta),
    Document(DocumentMeta),
}

impl MediaKind {
    pub fn tag(&self) -> KindTag {
        match self {
            MediaKind::Movie(_) => KindTag::Movie,
            MediaKind::Series(_) => KindTag::Series,
            MediaKind::Season(_) => KindTag::Season,
            MediaKind::Episode(_) => KindTag::Episode,
            MediaKind::Artist(_) => KindTag::Artist,
            MediaKind::Album(_) => KindTag::Album,
            MediaKind::Track(_) => KindTag::Track,
            MediaKind::Book(_) => KindTag::Book,
            MediaKind::Audiobook(_) => KindTag::Audiobook,
            MediaKind::LiveChannel(_) => KindTag::LiveChannel,
            MediaKind::Photo(_) => KindTag::Photo,
            MediaKind::Document(_) => KindTag::Document,
        }
    }

    pub fn jellyfin_type(&self) -> &'static str {
        match self {
            MediaKind::Movie(_) => "Movie",
            MediaKind::Series(_) => "Series",
            MediaKind::Season(_) => "Season",
            MediaKind::Episode(_) => "Episode",
            MediaKind::Artist(_) => "MusicArtist",
            MediaKind::Album(_) => "MusicAlbum",
            MediaKind::Track(_) => "Audio",
            MediaKind::Book(_) => "Book",
            MediaKind::Audiobook(_) => "AudioBook",
            MediaKind::LiveChannel(_) => "TvChannel",
            MediaKind::Photo(_) => "Photo",
            MediaKind::Document(_) => "Document",
        }
    }
}

/// One unified item entry in [`Catalog`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CatalogItem {
    pub id: ItemId,
    pub title: String,
    /// Lowercased searchable text (title + author/artist/series) for fast prefix/substring matching.
    pub search_key: String,
    pub kind: MediaKind,
}

impl CatalogItem {
    pub fn file_ref(&self) -> Option<&FileLendRef> {
        match &self.kind {
            MediaKind::Movie(m) => Some(&m.file),
            MediaKind::Episode(e) => Some(&e.file),
            MediaKind::Track(t) => Some(&t.file),
            MediaKind::Book(b) => Some(&b.file),
            MediaKind::Audiobook(a) => Some(&a.file),
            MediaKind::Photo(p) => Some(&p.file),
            MediaKind::Document(d) => Some(&d.file),
            _ => None,
        }
    }

    pub fn runtime_ms(&self) -> u64 {
        match &self.kind {
            MediaKind::Movie(m) => m.runtime_ms,
            MediaKind::Episode(e) => e.runtime_ms,
            MediaKind::Track(t) => (t.duration_secs as u64) * 1_000,
            MediaKind::Audiobook(a) => a.duration_secs * 1_000,
            _ => 0,
        }
    }
}

/// Per-(user, item) playback / reading resume state.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PlaybackState {
    pub position_ms: u64,
    pub duration_ms: u64,
    pub played: bool,
    pub play_count: u32,
    pub last_played_epoch: u64,
    pub starred: bool,
    pub ebook_pos: Option<EbookPosition>,
}

impl PlaybackState {
    pub fn progress_ratio(&self) -> f64 {
        if self.duration_ms == 0 {
            if self.played { 1.0 } else { 0.0 }
        } else {
            (self.position_ms as f64 / self.duration_ms as f64).clamp(0.0, 1.0)
        }
    }

    pub fn is_resumable(&self) -> bool {
        !self.played && self.position_ms > 0 && (self.duration_ms == 0 || self.position_ms < self.duration_ms)
    }
}

/// Koito / ListenBrainz compatible scrobble entry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScrobbleEvent {
    pub user_id: UserId,
    pub track_id: ItemId,
    pub artist: String,
    pub track: String,
    pub album: String,
    pub listened_at_epoch: u64,
    pub duration_secs: u32,
    /// `true` for a completed scrobble submission, `false` for "now playing".
    pub submission: bool,
}

/// User record for authentication and per-user state isolation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UserAccount {
    pub id: UserId,
    pub username: String,
    pub password: String,
    pub is_admin: bool,
    pub active_token: Option<String>,
}

/// Alias for [`Catalog`] used by the unified Brootlite / Qupid Media Cloud API.
pub type MediaCatalog = Catalog;

/// Unified Media Catalog & Playback State Store.
#[derive(Clone, Debug, Default)]
pub struct Catalog {
    next_item_id: u64,
    next_user_id: u64,
    items: BTreeMap<ItemId, CatalogItem>,
    users: BTreeMap<UserId, UserAccount>,
    tokens: BTreeMap<String, UserId>,
    playback: BTreeMap<(UserId, ItemId), PlaybackState>,
    scrobbles: Vec<ScrobbleEvent>,
}

impl Catalog {
    pub fn new() -> Self {
        Self {
            next_item_id: 1,
            next_user_id: 1,
            items: BTreeMap::new(),
            users: BTreeMap::new(),
            tokens: BTreeMap::new(),
            playback: BTreeMap::new(),
            scrobbles: Vec::new(),
        }
    }

    fn alloc_item_id(&mut self) -> ItemId {
        let id = ItemId(self.next_item_id);
        self.next_item_id += 1;
        id
    }

    pub fn add_user(&mut self, username: impl Into<String>, password: impl Into<String>, is_admin: bool) -> UserId {
        let id = UserId(self.next_user_id);
        self.next_user_id += 1;
        let user = UserAccount {
            id,
            username: username.into(),
            password: password.into(),
            is_admin,
            active_token: None,
        };
        self.users.insert(id, user);
        id
    }

    pub fn user(&self, id: UserId) -> Option<&UserAccount> {
        self.users.get(&id)
    }

    /// Authenticate by username + password and mint/return a session token.
    pub fn authenticate(&mut self, username: &str, password: &str) -> Option<(UserId, String)> {
        let uid = self
            .users
            .values()
            .find(|u| u.username.eq_ignore_ascii_case(username) && u.password == password)?
            .id;
        let token = format!("sexos-tok-{}-{:08x}", uid.0, fnv1a_32(username.as_bytes()) ^ fnv1a_32(password.as_bytes()));
        if let Some(u) = self.users.get_mut(&uid) {
            u.active_token = Some(token.clone());
        }
        self.tokens.insert(token.clone(), uid);
        Some((uid, token))
    }

    pub fn user_by_token(&self, token: &str) -> Option<UserId> {
        self.tokens.get(token).copied()
    }

    pub fn default_user_id(&self) -> UserId {
        self.users.keys().next().copied().unwrap_or(UserId(1))
    }

    pub fn len(&self) -> usize {
        self.items.len()
    }

    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    pub fn get(&self, id: ItemId) -> Option<&CatalogItem> {
        self.items.get(&id)
    }

    pub fn get_mut(&mut self, id: ItemId) -> Option<&mut CatalogItem> {
        self.items.get_mut(&id)
    }

    pub fn all_items(&self) -> impl Iterator<Item = &CatalogItem> {
        self.items.values()
    }

    pub fn items_by_kind(&self, tag: KindTag) -> impl Iterator<Item = &CatalogItem> {
        self.items.values().filter(move |it| it.kind.tag() == tag)
    }

    pub fn insert_item(&mut self, title: impl Into<String>, extra_search: &str, kind: MediaKind) -> ItemId {
        let id = self.alloc_item_id();
        let title = title.into();
        let mut search_key = title.to_ascii_lowercase();
        if !extra_search.is_empty() {
            search_key.push(' ');
            search_key.push_str(&extra_search.to_ascii_lowercase());
        }
        self.items.insert(id, CatalogItem { id, title, search_key, kind });
        id
    }

    pub fn add_movie(&mut self, title: impl Into<String>, meta: MovieMeta) -> ItemId {
        let extra = meta.genres.join(" ");
        self.insert_item(title, &extra, MediaKind::Movie(meta))
    }

    pub fn add_series(&mut self, title: impl Into<String>, meta: SeriesMeta) -> ItemId {
        let extra = meta.genres.join(" ");
        self.insert_item(title, &extra, MediaKind::Series(meta))
    }

    pub fn add_season(&mut self, series_id: ItemId, season_number: u32) -> ItemId {
        let title = format!("Season {}", season_number);
        self.insert_item(title, "", MediaKind::Season(SeasonMeta { series_id, season_number }))
    }

    pub fn add_episode(&mut self, title: impl Into<String>, mut meta: EpisodeMeta) -> ItemId {
        if meta.segments.is_empty() && !meta.chapters.is_empty() {
            meta.segments = ep_seg::from_chapters(&meta.chapters, meta.runtime_ms);
        }
        let extra = format!("S{:02}E{:02}", meta.season_number, meta.episode_number);
        self.insert_item(title, &extra, MediaKind::Episode(meta))
    }

    /// Ingest an episode file path using `sex_episodes::episodes` to parse show/season/episode,
    /// resolution, codec, and release group, automatically creating or linking Series & Season.
    pub fn ingest_episode_file(
        &mut self,
        file: FileLendRef,
        runtime_ms: u64,
        chapters: Vec<VideoChapter>,
    ) -> Option<ItemId> {
        let parsed = ep_parse::parse(&file.path)?;
        let show_title = title_case(&parsed.show);

        let series_id = self
            .items
            .values()
            .find(|it| matches!(it.kind, MediaKind::Series(_)) && it.title.eq_ignore_ascii_case(&show_title))
            .map(|it| it.id)
            .unwrap_or_else(|| {
                self.add_series(
                    show_title.clone(),
                    SeriesMeta {
                        year: 0,
                        overview: String::new(),
                        genres: Vec::new(),
                    },
                )
            });

        let season_id = self
            .items
            .values()
            .find(|it| {
                matches!(
                    &it.kind,
                    MediaKind::Season(s) if s.series_id == series_id && s.season_number == parsed.season
                )
            })
            .map(|it| it.id)
            .unwrap_or_else(|| self.add_season(series_id, parsed.season));

        let height = ep_parse::resolution(&file.path);
        let height = if height == 0 { 1080 } else { height };
        let width = match height {
            2160 => 3840,
            1440 => 2560,
            1080 => 1920,
            720 => 1280,
            _ => 854,
        };
        let vcodec = ep_parse::codec(&file.path).unwrap_or("h264");
        let container = file
            .path
            .rsplit('.')
            .next()
            .unwrap_or("mkv")
            .to_ascii_lowercase();
        let hdr = (ep_parse::flavours(&file.path) & 0b11) != 0;
        let release_group = ep_parse::release_group(&file.path);
        let segments = ep_seg::from_chapters(&chapters, runtime_ms);

        let ep_title = format!("{} {}", show_title, ep_parse::label(&parsed));
        let id = self.add_episode(
            ep_title,
            EpisodeMeta {
                series_id,
                season_id,
                season_number: parsed.season,
                episode_number: parsed.episode,
                overview: String::new(),
                runtime_ms,
                stream: VideoStreamInfo {
                    container,
                    video_codec: String::from(vcodec),
                    width,
                    height,
                    bitrate_kbps: if height >= 2160 { 22_000 } else { 8_000 },
                    hdr,
                    audio_codec: String::from("aac"),
                    audio_channels: 2,
                    audio_bitrate_kbps: 192,
                },
                chapters,
                segments,
                release_group,
                file,
            },
        );
        Some(id)
    }

    /// Find the next episode after `episode_id` using `sex_episodes::episodes::next_episode`
    /// release-similarity ranking.
    pub fn next_episode_for(&self, episode_id: ItemId) -> Option<ItemId> {
        let current = match &self.get(episode_id)?.kind {
            MediaKind::Episode(e) => e,
            _ => return None,
        };
        let mut cands: Vec<(ItemId, &str)> = Vec::new();
        for it in self.items.values() {
            if let MediaKind::Episode(ep) = &it.kind {
                if ep.series_id == current.series_id {
                    cands.push((it.id, ep.file.path.as_str()));
                }
            }
        }
        let paths: Vec<&str> = cands.iter().map(|(_, p)| *p).collect();
        let idx = ep_parse::next_episode(&current.file.path, &paths)?;
        Some(cands[idx].0)
    }

    pub fn add_artist(&mut self, name: impl Into<String>, genres: Vec<String>) -> ItemId {
        let extra = genres.join(" ");
        self.insert_item(name, &extra, MediaKind::Artist(ArtistMeta { genres, starred: false }))
    }

    pub fn add_album(&mut self, title: impl Into<String>, meta: AlbumMeta) -> ItemId {
        let extra = format!("{} {}", meta.artist_name, meta.genre);
        self.insert_item(title, &extra, MediaKind::Album(meta))
    }

    pub fn add_track(&mut self, title: impl Into<String>, meta: TrackMeta) -> ItemId {
        let extra = format!("{} {} {}", meta.artist_name, meta.album_title, meta.genre);
        self.insert_item(title, &extra, MediaKind::Track(meta))
    }

    pub fn add_book(&mut self, title: impl Into<String>, meta: BookMeta) -> ItemId {
        let extra = format!("{} {}", meta.author, meta.format.ext());
        self.insert_item(title, &extra, MediaKind::Book(meta))
    }

    /// Parse an EPUB/FB2/CBZ archive via `sex_ebook::open` to populate catalog metadata
    /// (title, author, format, parts, TOC) while storing only the zero-copy [`FileLendRef`].
    pub fn ingest_ebook_bytes(
        &mut self,
        file_name: &str,
        bytes: &[u8],
        file: FileLendRef,
    ) -> Result<ItemId, sex_ebook::Error> {
        let book = sex_ebook::open(file_name, bytes)?;
        let title = if book.title.is_empty() {
            String::from(file_name)
        } else {
            book.title.clone()
        };
        let format = BookFormat::from_ebook(book.format);
        let id = self.add_book(
            title,
            BookMeta {
                author: book.author.clone(),
                format,
                language: String::from("en"),
                identifier: format!("urn:sexos:book:{}", file.inode),
                part_count: book.parts(),
                toc: book.toc,
                file,
            },
        );
        Ok(id)
    }

    pub fn add_audiobook(&mut self, title: impl Into<String>, meta: AudiobookMeta) -> ItemId {
        let extra = format!("{} {}", meta.author, meta.narrator);
        self.insert_item(title, &extra, MediaKind::Audiobook(meta))
    }

    pub fn add_live_channel(&mut self, name: impl Into<String>, meta: LiveChannelMeta) -> ItemId {
        let extra = format!("{} {} {}", meta.guide_number, meta.group, meta.tvg_id);
        self.insert_item(name, &extra, MediaKind::LiveChannel(meta))
    }

    pub fn add_photo(&mut self, title: impl Into<String>, meta: PhotoMeta) -> ItemId {
        let extra = format!("{} {}", meta.album, meta.camera_model);
        self.insert_item(title, &extra, MediaKind::Photo(meta))
    }

    pub fn add_document(&mut self, title: impl Into<String>, meta: DocumentMeta) -> ItemId {
        let extra = format!("{} {} {}", meta.author, meta.format, meta.tags.join(" "));
        self.insert_item(title, &extra, MediaKind::Document(meta))
    }

    pub fn find_or_create_artist(&mut self, name: &str, genres: Vec<String>) -> ItemId {
        if let Some(it) = self
            .items
            .values()
            .find(|it| matches!(it.kind, MediaKind::Artist(_)) && it.title.eq_ignore_ascii_case(name))
        {
            return it.id;
        }
        self.add_artist(name, genres)
    }

    pub fn find_or_create_album(
        &mut self,
        artist_id: ItemId,
        artist_name: &str,
        album_title: &str,
        year: u16,
        genre: &str,
        cover_art_id: Option<String>,
        created_epoch: u64,
    ) -> ItemId {
        if let Some(it) = self.items.values().find(|it| {
            matches!(&it.kind, MediaKind::Album(a) if a.artist_id == artist_id)
                && it.title.eq_ignore_ascii_case(album_title)
        }) {
            return it.id;
        }
        self.add_album(
            album_title,
            AlbumMeta {
                artist_id,
                artist_name: String::from(artist_name),
                year,
                genre: String::from(genre),
                cover_art_id,
                created_epoch,
                starred: false,
            },
        )
    }

    pub fn all_users(&self) -> impl Iterator<Item = &UserAccount> {
        self.users.values()
    }

    /// Update per-user playback progress (movies, episodes, audiobooks, books).
    pub fn update_progress(
        &mut self,
        user_id: UserId,
        item_id: ItemId,
        position_ms: u64,
        duration_ms: u64,
        played_override: Option<bool>,
        now_epoch: u64,
    ) -> Option<&PlaybackState> {
        let item_duration = self.items.get(&item_id)?.runtime_ms();
        let effective_duration = if duration_ms > 0 { duration_ms } else { item_duration };
        let auto_played = effective_duration > 0 && position_ms * 100 >= effective_duration * 90;
        let played = played_override.unwrap_or(auto_played);

        let entry = self.playback.entry((user_id, item_id)).or_default();
        let was_played = entry.played;
        entry.position_ms = if played { 0 } else { position_ms };
        entry.duration_ms = effective_duration;
        entry.played = played;
        if played && !was_played {
            entry.play_count = entry.play_count.saturating_add(1);
        }
        entry.last_played_epoch = now_epoch;
        Some(entry)
    }

    /// Update e-book reading position using `sex_ebook::layout::Position`.
    pub fn update_ebook_position(
        &mut self,
        user_id: UserId,
        item_id: ItemId,
        pos: EbookPosition,
        now_epoch: u64,
    ) -> Option<&PlaybackState> {
        let _ = self.items.get(&item_id)?;
        let entry = self.playback.entry((user_id, item_id)).or_default();
        entry.ebook_pos = Some(pos);
        entry.last_played_epoch = now_epoch;
        Some(entry)
    }

    pub fn playback_state(&self, user_id: UserId, item_id: ItemId) -> Option<&PlaybackState> {
        self.playback.get(&(user_id, item_id))
    }

    /// Star or unstar an item (track, album, artist, etc.) both globally and in user state.
    pub fn set_starred(&mut self, user_id: UserId, item_id: ItemId, starred: bool) -> bool {
        let Some(item) = self.items.get_mut(&item_id) else {
            return false;
        };
        match &mut item.kind {
            MediaKind::Track(t) => t.starred = starred,
            MediaKind::Album(a) => a.starred = starred,
            MediaKind::Artist(a) => a.starred = starred,
            _ => {}
        }
        let state = self.playback.entry((user_id, item_id)).or_default();
        state.starred = starred;
        true
    }

    /// Record a Koito/OpenSubsonic scrobble event and increment track play count on submission.
    pub fn record_scrobble(
        &mut self,
        user_id: UserId,
        track_id: ItemId,
        listened_at_epoch: u64,
        submission: bool,
    ) -> Option<&ScrobbleEvent> {
        let (artist, track, album, duration_secs) = {
            let item = self.items.get_mut(&track_id)?;
            match &mut item.kind {
                MediaKind::Track(t) => {
                    if submission {
                        t.play_count = t.play_count.saturating_add(1);
                    }
                    (
                        t.artist_name.clone(),
                        item.title.clone(),
                        t.album_title.clone(),
                        t.duration_secs,
                    )
                }
                _ => return None,
            }
        };
        if submission {
            let st = self.playback.entry((user_id, track_id)).or_default();
            st.play_count = st.play_count.saturating_add(1);
            st.last_played_epoch = listened_at_epoch;
        }
        self.scrobbles.push(ScrobbleEvent {
            user_id,
            track_id,
            artist,
            track,
            album,
            listened_at_epoch,
            duration_secs,
            submission,
        });
        self.scrobbles.last()
    }

    pub fn scrobble_history(&self) -> &[ScrobbleEvent] {
        &self.scrobbles
    }

    /// Fast prefix + substring search across the catalog, ranked:
    /// exact title > prefix title > word-boundary match > substring match.
    pub fn search(&self, query: &str, filter: Option<KindTag>, limit: usize) -> Vec<&CatalogItem> {
        let q = query.trim().to_ascii_lowercase();
        let mut scored: Vec<(u8, &CatalogItem)> = Vec::new();
        for item in self.items.values() {
            if let Some(tag) = filter {
                if item.kind.tag() != tag {
                    continue;
                }
            }
            if q.is_empty() {
                scored.push((4, item));
                continue;
            }
            let title_lower = item.title.to_ascii_lowercase();
            let rank = if title_lower == q {
                0
            } else if title_lower.starts_with(&q) {
                1
            } else if item.search_key.split_whitespace().any(|w| w.starts_with(&q)) {
                2
            } else if item.search_key.contains(&q) {
                3
            } else {
                continue;
            };
            scored.push((rank, item));
        }
        scored.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.title.cmp(&b.1.title)));
        scored.into_iter().take(limit).map(|(_, it)| it).collect()
    }

    /// Continue-watching queue (Movies & Episodes) ordered by most recently played.
    pub fn continue_watching(&self, user_id: UserId, limit: usize) -> Vec<(&CatalogItem, &PlaybackState)> {
        self.resume_queue(user_id, limit, |tag| matches!(tag, KindTag::Movie | KindTag::Episode))
    }

    /// Continue-listening / reading queue (Audiobooks & Books) ordered by most recently active.
    pub fn continue_listening(&self, user_id: UserId, limit: usize) -> Vec<(&CatalogItem, &PlaybackState)> {
        self.resume_queue(user_id, limit, |tag| matches!(tag, KindTag::Audiobook | KindTag::Book))
    }

    fn resume_queue<F: Fn(KindTag) -> bool>(
        &self,
        user_id: UserId,
        limit: usize,
        pred: F,
    ) -> Vec<(&CatalogItem, &PlaybackState)> {
        let mut rows: Vec<(&CatalogItem, &PlaybackState)> = self
            .playback
            .iter()
            .filter_map(|((uid, iid), st)| {
                if *uid != user_id {
                    return None;
                }
                if !st.is_resumable() && st.ebook_pos.is_none() {
                    return None;
                }
                let item = self.items.get(iid)?;
                if !pred(item.kind.tag()) {
                    return None;
                }
                Some((item, st))
            })
            .collect();
        rows.sort_by(|a, b| b.1.last_played_epoch.cmp(&a.1.last_played_epoch));
        rows.truncate(limit);
        rows
    }

    /// List tracks belonging to an album, ordered by (disc_number, track_number).
    pub fn album_tracks(&self, album_id: ItemId) -> Vec<&CatalogItem> {
        let mut tracks: Vec<&CatalogItem> = self
            .items
            .values()
            .filter(|it| matches!(&it.kind, MediaKind::Track(t) if t.album_id == album_id))
            .collect();
        tracks.sort_by_key(|it| match &it.kind {
            MediaKind::Track(t) => (t.disc_number, t.track_number),
            _ => (0, 0),
        });
        tracks
    }

    /// List albums belonging to an artist.
    pub fn artist_albums(&self, artist_id: ItemId) -> Vec<&CatalogItem> {
        self.items
            .values()
            .filter(|it| matches!(&it.kind, MediaKind::Album(a) if a.artist_id == artist_id))
            .collect()
    }
}

fn title_case(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for (idx, word) in s.split_whitespace().enumerate() {
        if idx > 0 {
            out.push(' ');
        }
        let mut chars = word.chars();
        if let Some(first) = chars.next() {
            for up in first.to_uppercase() {
                out.push(up);
            }
            out.push_str(chars.as_str());
        }
    }
    out
}

fn fnv1a_32(bytes: &[u8]) -> u32 {
    let mut h: u32 = 0x811c_9dc5;
    for &b in bytes {
        h ^= b as u32;
        h = h.wrapping_mul(0x0100_0193);
    }
    h
}
