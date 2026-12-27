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
            MediaKind::Track(t) => (t.duration_secs as u64).saturating_mul(1_000),
            MediaKind::Audiobook(a) => a.duration_secs.saturating_mul(1_000),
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

/// PBKDF2-HMAC-SHA256 iteration count for user password hashing.
pub const PASSWORD_KDF_ITERATIONS: u32 = 10_000;

/// Maximum concurrent active session tokens retained in [`Catalog`].
const MAX_ACTIVE_TOKENS: usize = 256;

/// Domain-separated dummy salt used to equalize timing when a username does not exist.
const DUMMY_USER_SALT: [u8; 16] = *b"sexos-dummy-salt";
const DUMMY_USER_HASH: [u8; 32] = [0xA5; 32];

/// User record for authentication and per-user state isolation.
/// Passwords are never stored in plaintext; only a per-user salt and PBKDF2-HMAC-SHA256 digest are retained.
#[derive(Clone, PartialEq, Eq)]
pub struct UserAccount {
    pub id: UserId,
    pub username: String,
    password_salt: [u8; 16],
    password_hash: [u8; 32],
    pub is_admin: bool,
}

impl UserAccount {
    /// Verify a candidate password against the stored salted PBKDF2-HMAC-SHA256 hash
    /// using constant-time comparison.
    pub fn verify_password(&self, password: &str) -> bool {
        let derived = pbkdf2_hmac_sha256(
            password.as_bytes(),
            &self.password_salt,
            PASSWORD_KDF_ITERATIONS,
        );
        ct_eq(&self.password_hash, &derived)
    }

    /// Return the per-user 128-bit password salt.
    pub fn password_salt(&self) -> &[u8; 16] {
        &self.password_salt
    }

    /// Return the derived 256-bit password digest.
    pub fn password_hash(&self) -> &[u8; 32] {
        &self.password_hash
    }
}

impl core::fmt::Debug for UserAccount {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("UserAccount")
            .field("id", &self.id)
            .field("username", &self.username)
            .field("is_admin", &self.is_admin)
            .field("password_hash", &"<redacted>")
            .finish()
    }
}

/// Internal `#![no_std]` HMAC-SHA256 DRBG with forward-secrecy key ratcheting.
/// Fails closed (refuses to mint tokens) until explicitly seeded with external CSPRNG entropy.
#[derive(Clone, Default)]
struct TokenCsprng {
    key: [u8; 32],
    counter: u64,
    seeded: bool,
}

impl TokenCsprng {
    fn seed(&mut self, entropy: [u8; 32]) -> bool {
        if entropy.iter().all(|&b| b == 0) {
            return false;
        }
        let mut h = Sha256::new();
        h.update(b"sex-media-srv:csprng:seed:v1");
        h.update(&self.key);
        h.update(&self.counter.to_le_bytes());
        h.update(&entropy);
        self.key = h.finalize();
        self.counter = self.counter.wrapping_add(1);
        self.seeded = true;
        true
    }

    fn next_bytes_32(&mut self) -> Option<[u8; 32]> {
        if !self.seeded {
            return None;
        }
        let mut out_msg = [0u8; 24];
        out_msg[..16].copy_from_slice(b"sexos:tok:gen:v1");
        out_msg[16..24].copy_from_slice(&self.counter.to_le_bytes());
        let out = hmac_sha256(&self.key, &out_msg);
        self.counter = self.counter.wrapping_add(1);

        // Forward-secrecy ratchet: past outputs cannot be derived from future state.
        let mut ratchet_msg = [0u8; 24];
        ratchet_msg[..16].copy_from_slice(b"sexos:tok:rat:v1");
        ratchet_msg[16..24].copy_from_slice(&self.counter.to_le_bytes());
        self.key = hmac_sha256(&self.key, &ratchet_msg);
        Some(out)
    }
}

impl core::fmt::Debug for TokenCsprng {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("TokenCsprng")
            .field("seeded", &self.seeded)
            .finish()
    }
}

/// Immutable snapshot of password verification material so expensive PBKDF2-HMAC-SHA256
/// verification can execute outside any global lock (preventing login-induced lock convoy DoS).
#[derive(Clone)]
pub struct PasswordCheckSnapshot {
    user_id: Option<UserId>,
    username: String,
    is_admin: bool,
    salt: [u8; 16],
    expected_hash: [u8; 32],
}

impl PasswordCheckSnapshot {
    /// Execute PBKDF2-HMAC-SHA256 + constant-time verification without holding any Catalog lock.
    /// Returns `Some((user_id, canonical_username, is_admin))` only on valid credentials.
    pub fn verify(&self, password: &str) -> Option<(UserId, &str, bool)> {
        let derived = pbkdf2_hmac_sha256(password.as_bytes(), &self.salt, PASSWORD_KDF_ITERATIONS);
        let ok = ct_eq(&self.expected_hash, &derived);
        if ok {
            self.user_id.map(|uid| (uid, self.username.as_str(), self.is_admin))
        } else {
            None
        }
    }
}

impl core::fmt::Debug for PasswordCheckSnapshot {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("PasswordCheckSnapshot")
            .field("user_id", &self.user_id)
            .field("username", &self.username)
            .field("expected_hash", &"<redacted>")
            .finish()
    }
}

/// Alias for [`Catalog`] used by the unified Brootlite / Qupid Media Cloud API.
pub type MediaCatalog = Catalog;

/// Unified Media Catalog & Playback State Store.
#[derive(Clone, Debug)]
pub struct Catalog {
    next_item_id: u64,
    next_user_id: u64,
    salt_seq: u64,
    csprng: TokenCsprng,
    items: BTreeMap<ItemId, CatalogItem>,
    users: BTreeMap<UserId, UserAccount>,
    /// Stored as `(SHA-256(token), UserId)` so raw bearer tokens never reside in memory.
    tokens: Vec<([u8; 32], UserId)>,
    playback: BTreeMap<(UserId, ItemId), PlaybackState>,
    scrobbles: Vec<ScrobbleEvent>,
}

impl Default for Catalog {
    fn default() -> Self {
        Self::new()
    }
}

impl Catalog {
    pub fn new() -> Self {
        Self {
            next_item_id: 1,
            next_user_id: 1,
            salt_seq: 1,
            csprng: TokenCsprng::default(),
            items: BTreeMap::new(),
            users: BTreeMap::new(),
            tokens: Vec::new(),
            playback: BTreeMap::new(),
            scrobbles: Vec::new(),
        }
    }

    /// Seed (or reseed) the catalog's CSPRNG with 256 bits of external OS entropy.
    /// Rejects all-zero entropy and returns `false`.
    pub fn seed_entropy(&mut self, entropy: [u8; 32]) -> bool {
        self.csprng.seed(entropy)
    }

    /// Returns `true` once the catalog CSPRNG has been seeded with non-zero entropy.
    pub fn is_entropy_seeded(&self) -> bool {
        self.csprng.seeded
    }

    fn alloc_item_id(&mut self) -> ItemId {
        let id = ItemId(self.next_item_id);
        self.next_item_id += 1;
        id
    }

    fn derive_user_salt(&mut self, id: UserId, username: &str) -> [u8; 16] {
        let mut h = Sha256::new();
        h.update(b"sex-media-srv:pwd-salt:v1");
        h.update(&id.0.to_le_bytes());
        h.update(&self.salt_seq.to_le_bytes());
        h.update(username.as_bytes());
        self.salt_seq = self.salt_seq.wrapping_add(1);
        if let Some(rand_bytes) = self.csprng.next_bytes_32() {
            h.update(&rand_bytes);
        }
        let digest = h.finalize();
        let mut salt = [0u8; 16];
        salt.copy_from_slice(&digest[..16]);
        salt
    }

    pub fn add_user(&mut self, username: impl Into<String>, password: impl Into<String>, is_admin: bool) -> UserId {
        let id = UserId(self.next_user_id);
        self.next_user_id += 1;
        let username = username.into();
        let password = password.into();
        let password_salt = self.derive_user_salt(id, &username);
        let password_hash = pbkdf2_hmac_sha256(
            password.as_bytes(),
            &password_salt,
            PASSWORD_KDF_ITERATIONS,
        );
        let user = UserAccount {
            id,
            username,
            password_salt,
            password_hash,
            is_admin,
        };
        self.users.insert(id, user);
        id
    }

    pub fn user(&self, id: UserId) -> Option<&UserAccount> {
        self.users.get(&id)
    }

    pub fn is_admin(&self, id: UserId) -> bool {
        self.users.get(&id).is_some_and(|u| u.is_admin)
    }

    /// Snapshot password verification material for `username` (or dummy material when the
    /// account does not exist, equalizing timing) so PBKDF2 can run outside a global lock.
    pub fn snapshot_password_check(&self, username: &str) -> PasswordCheckSnapshot {
        match self
            .users
            .values()
            .find(|u| u.username.eq_ignore_ascii_case(username))
        {
            Some(u) => PasswordCheckSnapshot {
                user_id: Some(u.id),
                username: u.username.clone(),
                is_admin: u.is_admin,
                salt: u.password_salt,
                expected_hash: u.password_hash,
            },
            None => PasswordCheckSnapshot {
                user_id: None,
                username: String::new(),
                is_admin: false,
                salt: DUMMY_USER_SALT,
                expected_hash: DUMMY_USER_HASH,
            },
        }
    }

    /// Mint an unpredictable 256-bit CSPRNG session token for an already-verified `uid`.
    /// Fails closed (returns `None`) if the CSPRNG is unseeded or `uid` does not exist.
    pub fn mint_session_token(&mut self, uid: UserId) -> Option<String> {
        if !self.csprng.seeded || !self.users.contains_key(&uid) {
            return None;
        }
        let raw_bytes = self.csprng.next_bytes_32()?;
        let token = format!("sexos-tok-{}", encode_hex_lower(&raw_bytes));
        let token_hash = sha256(token.as_bytes());
        if self.tokens.len() >= MAX_ACTIVE_TOKENS {
            self.tokens.remove(0);
        }
        self.tokens.push((token_hash, uid));
        Some(token)
    }

    /// Authenticate by username + password and mint an unpredictable 256-bit session token.
    ///
    /// Fails closed (returns `None`) if the CSPRNG has not been seeded via [`Self::seed_entropy`],
    /// or if the username/password verification fails.
    pub fn authenticate(&mut self, username: &str, password: &str) -> Option<(UserId, String)> {
        if !self.csprng.seeded {
            return None;
        }
        let snap = self.snapshot_password_check(username);
        let (uid, _, _) = snap.verify(password)?;
        let token = self.mint_session_token(uid)?;
        Some((uid, token))
    }

    /// Reseed the CSPRNG with fresh per-login OS entropy and authenticate.
    pub fn authenticate_with_entropy(
        &mut self,
        username: &str,
        password: &str,
        entropy: [u8; 32],
    ) -> Option<(UserId, String)> {
        if !self.seed_entropy(entropy) && !self.csprng.seeded {
            return None;
        }
        self.authenticate(username, password)
    }

    /// Look up a user by bearer token using SHA-256 hashing and constant-time comparison
    /// across all active session digests (no early exit on mismatch).
    pub fn user_by_token(&self, token: &str) -> Option<UserId> {
        if token.is_empty() {
            return None;
        }
        let candidate_hash = sha256(token.as_bytes());
        let mut matched: Option<UserId> = None;
        for (stored_hash, uid) in &self.tokens {
            if ct_eq(stored_hash, &candidate_hash) {
                matched = Some(*uid);
            }
        }
        matched
    }

    /// Revoke an active bearer token.
    pub fn revoke_token(&mut self, token: &str) -> bool {
        if token.is_empty() {
            return false;
        }
        let candidate_hash = sha256(token.as_bytes());
        let before = self.tokens.len();
        self.tokens.retain(|(h, _)| !ct_eq(h, &candidate_hash));
        self.tokens.len() != before
    }

    /// Display-only default user lookup (NEVER use for authentication or authorization).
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
        let auto_played = effective_duration > 0
            && (position_ms as u128) * 100 >= (effective_duration as u128) * 90;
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

/// Constant-time byte-slice equality with `core::hint::black_box` barrier to resist
/// compiler short-circuiting and timing side-channels.
#[inline(never)]
pub fn ct_eq(a: &[u8], b: &[u8]) -> bool {
    let len_diff = a.len() ^ b.len();
    let max_len = a.len().max(b.len());
    let mut acc: usize = core::hint::black_box(len_diff);
    for i in 0..max_len {
        let ba = if i < a.len() { a[i] } else { 0 };
        let bb = if i < b.len() { b[i] } else { 0 };
        acc |= core::hint::black_box((ba ^ bb) as usize);
    }
    core::hint::black_box(acc) == 0
}

fn encode_hex_lower(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

/// Pure-Rust `#![no_std]` FIPS 180-4 SHA-256 hasher.
#[derive(Clone)]
struct Sha256 {
    state: [u32; 8],
    block: [u8; 64],
    block_len: usize,
    total_len: u64,
}

impl Sha256 {
    const INIT: [u32; 8] = [
        0x6a09_e667, 0xbb67_ae85, 0x3c6e_f372, 0xa54f_f53a,
        0x510e_527f, 0x9b05_688c, 0x1f83_d9ab, 0x5be0_cd19,
    ];

    const K: [u32; 64] = [
        0x428a_2f98, 0x7137_4491, 0xb5c0_fbcf, 0xe9b5_dba5, 0x3956_c25b, 0x59f1_11f1, 0x923f_82a4, 0xab1c_5ed5,
        0xd807_aa98, 0x1283_5b01, 0x2431_85be, 0x550c_7dc3, 0x72be_5d74, 0x80de_b1fe, 0x9bdc_06a7, 0xc19b_f174,
        0xe49b_69c1, 0xefbe_4786, 0x0fc1_9dc6, 0x240c_a1cc, 0x2de9_2c6f, 0x4a74_84aa, 0x5cb0_a9dc, 0x76f9_88da,
        0x983e_5152, 0xa831_c66d, 0xb003_27c8, 0xbf59_7fc7, 0xc6e0_0bf3, 0xd5a7_9147, 0x06ca_6351, 0x1429_2967,
        0x27b7_0a85, 0x2e1b_2138, 0x4d2c_6dfc, 0x5338_0d13, 0x650a_7354, 0x766a_0abb, 0x81c2_c92e, 0x9272_2c85,
        0xa2bf_e8a1, 0xa81a_664b, 0xc24b_8b70, 0xc76c_51a3, 0xd192_e819, 0xd699_0624, 0xf40e_3585, 0x106a_a070,
        0x19a4_c116, 0x1e37_6c08, 0x2748_774c, 0x34b0_bcb5, 0x391c_0cb3, 0x4ed8_aa4a, 0x5b9c_ca4f, 0x682e_6ff3,
        0x748f_82ee, 0x78a5_636f, 0x84c8_7814, 0x8cc7_0208, 0x90be_fffa, 0xa450_6ceb, 0xbef9_a3f7, 0xc671_78f2,
    ];

    fn new() -> Self {
        Self {
            state: Self::INIT,
            block: [0u8; 64],
            block_len: 0,
            total_len: 0,
        }
    }

    fn compress(state: &mut [u32; 8], block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            let o = i * 4;
            w[i] = u32::from_be_bytes([block[o], block[o + 1], block[o + 2], block[o + 3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(Self::K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }

        state[0] = state[0].wrapping_add(a);
        state[1] = state[1].wrapping_add(b);
        state[2] = state[2].wrapping_add(c);
        state[3] = state[3].wrapping_add(d);
        state[4] = state[4].wrapping_add(e);
        state[5] = state[5].wrapping_add(f);
        state[6] = state[6].wrapping_add(g);
        state[7] = state[7].wrapping_add(h);
    }

    fn update(&mut self, mut data: &[u8]) {
        self.total_len = self.total_len.wrapping_add(data.len() as u64);
        if self.block_len > 0 {
            let need = 64 - self.block_len;
            if data.len() < need {
                self.block[self.block_len..self.block_len + data.len()].copy_from_slice(data);
                self.block_len += data.len();
                return;
            }
            self.block[self.block_len..64].copy_from_slice(&data[..need]);
            Self::compress(&mut self.state, &self.block);
            self.block_len = 0;
            data = &data[need..];
        }
        while data.len() >= 64 {
            let mut blk = [0u8; 64];
            blk.copy_from_slice(&data[..64]);
            Self::compress(&mut self.state, &blk);
            data = &data[64..];
        }
        if !data.is_empty() {
            self.block[..data.len()].copy_from_slice(data);
            self.block_len = data.len();
        }
    }

    fn finalize(mut self) -> [u8; 32] {
        let bit_len = self.total_len.wrapping_mul(8);
        self.block[self.block_len] = 0x80;
        self.block_len += 1;
        if self.block_len > 56 {
            for b in &mut self.block[self.block_len..64] {
                *b = 0;
            }
            Self::compress(&mut self.state, &self.block);
            self.block_len = 0;
        }
        for b in &mut self.block[self.block_len..56] {
            *b = 0;
        }
        self.block[56..64].copy_from_slice(&bit_len.to_be_bytes());
        Self::compress(&mut self.state, &self.block);

        let mut out = [0u8; 32];
        for (i, &word) in self.state.iter().enumerate() {
            out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
        }
        out
    }
}

/// Compute FIPS 180-4 SHA-256 digest of `data`.
pub fn sha256(data: &[u8]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(data);
    h.finalize()
}

fn hmac_sha256_pads(key: &[u8]) -> (Sha256, Sha256) {
    let mut k_block = [0u8; 64];
    if key.len() > 64 {
        k_block[..32].copy_from_slice(&sha256(key));
    } else {
        k_block[..key.len()].copy_from_slice(key);
    }
    let mut ipad = [0x36u8; 64];
    let mut opad = [0x5cu8; 64];
    for i in 0..64 {
        ipad[i] ^= k_block[i];
        opad[i] ^= k_block[i];
    }
    let mut inner = Sha256::new();
    inner.update(&ipad);
    let mut outer = Sha256::new();
    outer.update(&opad);
    (inner, outer)
}

fn hmac_sha256(key: &[u8], data: &[u8]) -> [u8; 32] {
    let (mut inner, mut outer) = hmac_sha256_pads(key);
    inner.update(data);
    let inner_digest = inner.finalize();
    outer.update(&inner_digest);
    outer.finalize()
}

/// RFC 2898 PBKDF2-HMAC-SHA256 (32-byte derived key).
pub fn pbkdf2_hmac_sha256(password: &[u8], salt: &[u8], iterations: u32) -> [u8; 32] {
    let iters = iterations.max(1);
    let (inner_base, outer_base) = hmac_sha256_pads(password);

    let mut inner = inner_base.clone();
    inner.update(salt);
    inner.update(&1u32.to_be_bytes());
    let mut outer = outer_base.clone();
    outer.update(&inner.finalize());
    let mut u = outer.finalize();
    let mut t = u;

    for _ in 1..iters {
        let mut i_hash = inner_base.clone();
        i_hash.update(&u);
        let mut o_hash = outer_base.clone();
        o_hash.update(&i_hash.finalize());
        u = o_hash.finalize();
        for (dst, &src) in t.iter_mut().zip(u.iter()) {
            *dst ^= src;
        }
    }
    t
}

#[cfg(test)]
mod crypto_tests {
    use super::*;

    #[test]
    fn sha256_and_pbkdf2_nist_rfc_vectors() {
        // FIPS 180-4 SHA-256("abc")
        assert_eq!(
            encode_hex_lower(&sha256(b"abc")),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        // RFC 6070-style PBKDF2-HMAC-SHA256("password", "salt", 1, 32)
        assert_eq!(
            encode_hex_lower(&pbkdf2_hmac_sha256(b"password", b"salt", 1)),
            "120fb6cffcf8b32c43e7225256c4f837a86548c92ccc35480805987cb70be17b"
        );
        // PBKDF2-HMAC-SHA256("password", "salt", 2, 32)
        assert_eq!(
            encode_hex_lower(&pbkdf2_hmac_sha256(b"password", b"salt", 2)),
            "ae4d0c95af6b46d32d0adff928f06dd02a303f8ef3c251dfd6e2d85a95474c43"
        );
    }

    #[test]
    fn ct_eq_matches_exact_and_rejects_diff() {
        assert!(ct_eq(b"secret-digest", b"secret-digest"));
        assert!(!ct_eq(b"secret-digest", b"secret-digesu"));
        assert!(!ct_eq(b"short", b"shorter"));
        assert!(ct_eq(b"", b""));
    }
}
