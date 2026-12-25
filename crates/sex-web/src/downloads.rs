// SPDX-License-Identifier: GPL-3.0-only
//! Resumable download manager (`#![no_std]` + `alloc`).
//!
//! Tracks active, paused, completed, and failed downloads with:
//! - HTTP `Range: bytes=N-` resume offset generation and `206`/`200` response handling
//! - Integer EWMA transfer speed (bytes/sec) and ETA estimation
//! - Strict filename sanitization (blocks path traversal, control chars, reserved names)
//! - Built-in incremental FNV-1a 64-bit and FIPS 180-4 SHA-256 digest verification + custom hook

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

/// Unique identifier for a tracked download.
pub type DownloadId = u64;

/// Lifecycle state of a download.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DownloadState {
    Active,
    Paused,
    Completed,
    Cancelled,
    Failed,
}

/// Failure reason for a download operation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DownloadError {
    NotFound,
    InvalidState,
    DigestMismatch,
    SizeMismatch { expected: u64, actual: u64 },
    Network(String),
}

/// Expected cryptographic or non-cryptographic digest for integrity verification.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExpectedDigest {
    Fnv1a64(u64),
    Sha256([u8; 32]),
}

/// Outcome of digest verification at download completion.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DigestStatus {
    Verified,
    Mismatch,
    NotConfigured,
}

/// Incremental 64-bit FNV-1a hasher.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Fnv1a64Hasher {
    state: u64,
}

impl Default for Fnv1a64Hasher {
    fn default() -> Self {
        Self::new()
    }
}

impl Fnv1a64Hasher {
    const OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0000_0100_0000_01b3;

    pub const fn new() -> Self {
        Self {
            state: Self::OFFSET_BASIS,
        }
    }

    pub fn update(&mut self, data: &[u8]) {
        for &b in data {
            self.state ^= b as u64;
            self.state = self.state.wrapping_mul(Self::PRIME);
        }
    }

    pub const fn finish(&self) -> u64 {
        self.state
    }
}

/// Incremental FIPS 180-4 SHA-256 hasher (`#![no_std]`).
#[derive(Debug, Clone)]
pub struct Sha256Hasher(sha2::Sha256);

impl PartialEq for Sha256Hasher {
    fn eq(&self, other: &Self) -> bool {
        self.finish() == other.finish()
    }
}

impl Eq for Sha256Hasher {}

impl Default for Sha256Hasher {
    fn default() -> Self {
        Self::new()
    }
}

impl Sha256Hasher {
    pub fn new() -> Self {
        use sha2::Digest;
        Self(sha2::Sha256::new())
    }

    pub fn update(&mut self, data: &[u8]) {
        use sha2::Digest;
        self.0.update(data);
    }

    /// Computes the SHA-256 digest of all bytes fed so far without mutating `self`.
    pub fn finish(&self) -> [u8; 32] {
        use sha2::Digest;
        self.0.clone().finalize().into()
    }
}

/// Percent-decodes `%XX` escapes (up to 3 passes) so `%2e%2e`, `%2f`, `%5c`, `%00`
/// cannot smuggle traversal sequences past path sanitization.
fn decode_percent_passes(raw: &str) -> String {
    let mut cur = String::from(raw);
    for _ in 0..3 {
        let bytes = cur.as_bytes();
        let mut next = Vec::with_capacity(bytes.len());
        let mut changed = false;
        let mut i = 0;
        while i < bytes.len() {
            if bytes[i] == b'%' && i + 2 < bytes.len() {
                let hex = |b: u8| match b {
                    b'0'..=b'9' => Some(b - b'0'),
                    b'a'..=b'f' => Some(b - b'a' + 10),
                    b'A'..=b'F' => Some(b - b'A' + 10),
                    _ => None,
                };
                if let (Some(hi), Some(lo)) = (hex(bytes[i + 1]), hex(bytes[i + 2])) {
                    let byte = (hi << 4) | lo;
                    next.push(if byte == 0 { b'_' } else { byte });
                    changed = true;
                    i += 3;
                    continue;
                }
            }
            next.push(bytes[i]);
            i += 1;
        }
        if !changed {
            break;
        }
        cur = String::from_utf8(next).unwrap_or_else(|e| String::from_utf8_lossy(e.as_bytes()).into_owned());
    }
    cur
}

/// Sanitizes a suggested download filename to prevent path traversal, control-character
/// injection, hidden dotfiles, and OS-reserved filenames.
pub fn sanitize_filename(raw: &str) -> String {
    let decoded = decode_percent_passes(raw);
    // Strip URL query/fragment if a URL or query string (`?k=v`) was supplied.
    let without_frag = decoded.split('#').next().unwrap_or("");
    let without_query = if let Some((head, query)) = without_frag.split_once('?') {
        if decoded.contains("://") || query.contains('=') {
            head
        } else {
            without_frag
        }
    } else {
        without_frag
    };
    // Take only the final path segment across both POSIX and Windows separators.
    let tail = without_query
        .rsplit(['/', '\\'])
        .find(|seg| !seg.is_empty())
        .unwrap_or("");

    let mut clean = String::new();
    for ch in tail.chars() {
        let forbidden = ch.is_control()
            || matches!(ch, '<' | '>' | ':' | '"' | '/' | '\\' | '|' | '?' | '*');
        if forbidden {
            if !clean.ends_with('_') {
                clean.push('_');
            }
        } else {
            clean.push(ch);
        }
    }

    // Collapse any remaining ".." runs to prevent traversal tricks.
    while clean.contains("..") {
        clean = clean.replace("..", "_");
    }

    // Trim leading/trailing dots, spaces, and underscores-from-dots that leave empty names.
    let trimmed = clean.trim_matches(|c: char| c == '.' || c.is_ascii_whitespace());
    let mut name = String::from(trimmed);

    if name.is_empty() || name.chars().all(|c| c == '_') {
        return String::from("download");
    }

    // Guard Windows/DOS reserved device stems (CON, PRN, AUX, NUL, COM1..9, LPT1..9).
    let stem = name.split('.').next().unwrap_or("");
    let stem_upper = stem.to_ascii_uppercase();
    let is_reserved = matches!(
        stem_upper.as_str(),
        "CON"
            | "PRN"
            | "AUX"
            | "NUL"
            | "COM1"
            | "COM2"
            | "COM3"
            | "COM4"
            | "COM5"
            | "COM6"
            | "COM7"
            | "COM8"
            | "COM9"
            | "LPT1"
            | "LPT2"
            | "LPT3"
            | "LPT4"
            | "LPT5"
            | "LPT6"
            | "LPT7"
            | "LPT8"
            | "LPT9"
    );
    if is_reserved {
        name.insert(0, '_');
    }

    // Cap filename length to 180 bytes while preserving a short extension if present.
    const MAX_LEN: usize = 180;
    if name.len() > MAX_LEN {
        if let Some(dot) = name.rfind('.') {
            let ext = &name[dot..];
            if ext.len() <= 16 && dot > 0 {
                let mut prefix_end = MAX_LEN - ext.len();
                while prefix_end > 0 && !name.is_char_boundary(prefix_end) {
                    prefix_end -= 1;
                }
                // Drop dots at the cut so the prefix and `ext` cannot form `..`.
                let mut shortened = String::from(name[..prefix_end].trim_end_matches('.'));
                shortened.push_str(ext);
                return shortened;
            }
        }
        let mut end = MAX_LEN;
        while end > 0 && !name.is_char_boundary(end) {
            end -= 1;
        }
        name.truncate(end);
        let kept = name.trim_end_matches('.').len();
        name.truncate(kept);
    }

    name
}

/// Quarantine origin marker attached to downloaded programs and scripts.
pub const INTERNET_QUARANTINE_ATTR: &str = "from the internet";

/// Picks a free file path inside `dir` for `name`: `{dir}/{name}` if unused,
/// otherwise `{dir}/{stem} (1){ext}`, `{dir}/{stem} (2){ext}`, etc., never
/// overwriting an existing file or active `.part`.
pub fn resolve_collision_path<F>(dir: &str, name: &str, fallback_tag: u64, mut exists: F) -> String
where
    F: FnMut(&str) -> bool,
{
    let first = format!("{dir}/{name}");
    if !exists(&first) {
        return first;
    }
    let (stem, ext) = match name.rfind('.') {
        Some(i) if i > 0 => (&name[..i], &name[i..]),
        _ => (name, ""),
    };
    // The second copy is `name (2)`, as Files and phone transfers number them.
    for n in 2..1000u32 {
        let candidate = format!("{dir}/{stem} ({n}){ext}");
        if !exists(&candidate) {
            return candidate;
        }
    }
    format!("{dir}/{stem}-{fallback_tag}{ext}")
}

/// Returns `true` when `filename` or leading content `head_bytes` indicates an
/// executable program or script that should be quarantined as `"from the internet"`.
pub fn is_executable_or_script(filename: &str, head_bytes: Option<&[u8]>) -> bool {
    let tail = filename.rsplit(['/', '\\']).next().unwrap_or(filename);
    if let Some((_, ext)) = tail.rsplit_once('.') {
        let lower = ext.to_ascii_lowercase();
        if matches!(
            lower.as_str(),
            "elf"
                | "exe"
                | "msi"
                | "bat"
                | "cmd"
                | "com"
                | "sh"
                | "bash"
                | "zsh"
                | "py"
                | "js"
                | "mjs"
                | "cjs"
                | "wasm"
                | "so"
                | "dylib"
                | "dll"
                | "bin"
                | "run"
                | "app"
                | "pkg"
                | "deb"
                | "rpm"
                | "dmg"
                | "ps1"
                | "vbs"
                | "scr"
                | "jar"
        ) {
            return true;
        }
    }
    if let Some(b) = head_bytes {
        if b.starts_with(b"\x7fELF")
            || b.starts_with(b"#!")
            || b.starts_with(b"\0asm")
            || b.starts_with(b"MZ")
            || b.starts_with(&[0xcf, 0xfa, 0xed, 0xfe])
            || b.starts_with(&[0xfe, 0xed, 0xfa, 0xcf])
            || b.starts_with(&[0xca, 0xfe, 0xba, 0xbe])
        {
            return true;
        }
    }
    false
}

/// Returns `true` when opening/running `path` requires explicit user confirmation
/// because it is a downloaded program or script marked `"from the internet"`.
pub fn requires_internet_confirmation(
    path: &str,
    record_from_internet: bool,
    head_bytes: Option<&[u8]>,
    confirmed: bool,
) -> bool {
    if confirmed {
        return false;
    }
    record_from_internet || (path.starts_with("Downloads/") && is_executable_or_script(path, head_bytes))
}

/// State and telemetry for a single tracked download.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DownloadItem {
    pub id: DownloadId,
    pub url: String,
    pub filename: String,
    pub state: DownloadState,
    pub bytes_received: u64,
    pub total_bytes: Option<u64>,
    /// Smoothed transfer speed in bytes per second (EWMA, alpha = 1/4).
    pub speed_bps: u64,
    pub accepts_ranges: bool,
    pub expected_digest: Option<ExpectedDigest>,
    pub last_error: Option<DownloadError>,
    last_sample_ms: u64,
    fnv1a: Fnv1a64Hasher,
    sha256: Sha256Hasher,
}

impl DownloadItem {
    /// Byte offset `N` from which this download can resume.
    pub fn resume_offset(&self) -> u64 {
        self.bytes_received
    }

    /// Formats the HTTP `Range: bytes=N-` header if the download has partial bytes
    /// and is not yet completed; returns `None` for fresh or completed downloads.
    pub fn resume_header(&self) -> Option<String> {
        if self.bytes_received == 0 || self.state == DownloadState::Completed {
            return None;
        }
        Some(format!("Range: bytes={}-", self.bytes_received))
    }

    /// Estimated seconds remaining based on `total_bytes` and EWMA `speed_bps`.
    pub fn eta_seconds(&self) -> Option<u64> {
        let total = self.total_bytes?;
        if self.bytes_received >= total {
            return Some(0);
        }
        if self.speed_bps == 0 {
            return None;
        }
        let remaining = total - self.bytes_received;
        Some((remaining + self.speed_bps - 1) / self.speed_bps)
    }

    /// Progress in permille (`0..=1000`), or `None` if `total_bytes` is unknown or zero.
    pub fn progress_permille(&self) -> Option<u16> {
        let total = self.total_bytes.filter(|&t| t > 0)?;
        let clamped = self.bytes_received.min(total) as u128;
        Some(((clamped * 1000) / (total as u128)) as u16)
    }

    /// Current FNV-1a 64-bit digest of all received bytes.
    pub fn fnv1a64(&self) -> u64 {
        self.fnv1a.finish()
    }

    /// Current SHA-256 digest of all received bytes.
    pub fn sha256(&self) -> [u8; 32] {
        self.sha256.finish()
    }
}

/// Manages a collection of resumable downloads.
#[derive(Debug, Default)]
pub struct DownloadManager {
    next_id: DownloadId,
    items: Vec<DownloadItem>,
}

impl DownloadManager {
    pub const fn new() -> Self {
        Self {
            next_id: 1,
            items: Vec::new(),
        }
    }

    /// Starts tracking a new download and returns its [`DownloadId`].
    pub fn start(
        &mut self,
        url: &str,
        suggested_filename: &str,
        total_bytes: Option<u64>,
        expected_digest: Option<ExpectedDigest>,
        now_ms: u64,
    ) -> DownloadId {
        let id = self.next_id;
        self.next_id += 1;
        let filename = sanitize_filename(suggested_filename);
        self.items.push(DownloadItem {
            id,
            url: String::from(url),
            filename,
            state: DownloadState::Active,
            bytes_received: 0,
            total_bytes,
            speed_bps: 0,
            accepts_ranges: true,
            expected_digest,
            last_error: None,
            last_sample_ms: now_ms,
            fnv1a: Fnv1a64Hasher::new(),
            sha256: Sha256Hasher::new(),
        });
        id
    }

    /// Applies HTTP response headers after starting or resuming a download.
    ///
    /// - `206 Partial Content`: preserves `bytes_received` and updates `total_bytes` to
    ///   `bytes_received + content_length` (if `content_length` is provided).
    /// - `200 OK`: if resuming from a non-zero offset, resets `bytes_received` and hashers
    ///   because the server ignored `Range` and is sending the full entity from byte 0.
    pub fn apply_server_response(
        &mut self,
        id: DownloadId,
        status_code: u16,
        content_length: Option<u64>,
        accepts_ranges: bool,
    ) -> Result<(), DownloadError> {
        let item = self.get_mut(id).ok_or(DownloadError::NotFound)?;
        item.accepts_ranges = accepts_ranges;
        match status_code {
            206 => {
                if let Some(rem) = content_length {
                    item.total_bytes = Some(item.bytes_received.saturating_add(rem));
                }
                Ok(())
            }
            200 => {
                if item.bytes_received > 0 {
                    item.bytes_received = 0;
                    item.fnv1a = Fnv1a64Hasher::new();
                    item.sha256 = Sha256Hasher::new();
                    item.speed_bps = 0;
                }
                if content_length.is_some() {
                    item.total_bytes = content_length;
                }
                Ok(())
            }
            _ => {
                let err = DownloadError::Network(format!("unexpected HTTP status {}", status_code));
                item.state = DownloadState::Failed;
                item.last_error = Some(err.clone());
                Err(err)
            }
        }
    }

    /// Feeds a received byte chunk into an active download, updating byte counts,
    /// incremental FNV-1a/SHA-256 hashers, and EWMA transfer speed.
    pub fn on_chunk(
        &mut self,
        id: DownloadId,
        data: &[u8],
        now_ms: u64,
    ) -> Result<(), DownloadError> {
        let item = self.get_mut(id).ok_or(DownloadError::NotFound)?;
        if item.state != DownloadState::Active {
            return Err(DownloadError::InvalidState);
        }
        if !data.is_empty() {
            item.bytes_received = item.bytes_received.saturating_add(data.len() as u64);
            item.fnv1a.update(data);
            item.sha256.update(data);
        }

        let dt_ms = now_ms.saturating_sub(item.last_sample_ms);
        if dt_ms > 0 && !data.is_empty() {
            let inst_bps = ((data.len() as u128) * 1000 / (dt_ms as u128)) as u64;
            item.speed_bps = if item.speed_bps == 0 {
                inst_bps
            } else {
                // Integer EWMA with alpha = 1/4: 0.75 * old + 0.25 * inst
                ((item.speed_bps as u128 * 3 + inst_bps as u128) / 4) as u64
            };
            item.last_sample_ms = now_ms;
        }
        Ok(())
    }

    /// Pauses an active download, preserving its byte offset and incremental hash state.
    pub fn pause(&mut self, id: DownloadId) -> bool {
        let Some(item) = self.get_mut(id) else {
            return false;
        };
        if item.state != DownloadState::Active {
            return false;
        }
        item.state = DownloadState::Paused;
        item.speed_bps = 0;
        true
    }

    /// Resumes a paused or failed download, resetting the speed sample clock to `now_ms`.
    /// Returns `Ok(Some("Range: bytes=N-"))` if resuming from a non-zero offset,
    /// or `Ok(None)` if starting from byte 0.
    pub fn resume(
        &mut self,
        id: DownloadId,
        now_ms: u64,
    ) -> Result<Option<String>, DownloadError> {
        let item = self.get_mut(id).ok_or(DownloadError::NotFound)?;
        if !matches!(item.state, DownloadState::Paused | DownloadState::Failed) {
            return Err(DownloadError::InvalidState);
        }
        item.state = DownloadState::Active;
        item.last_error = None;
        item.last_sample_ms = now_ms;
        Ok(item.resume_header())
    }

    /// Marks an active download as completed after validating total length (if known)
    /// and any configured [`ExpectedDigest`].
    pub fn finish(&mut self, id: DownloadId) -> Result<DigestStatus, DownloadError> {
        let item = self.get_mut(id).ok_or(DownloadError::NotFound)?;
        if item.state != DownloadState::Active {
            return Err(DownloadError::InvalidState);
        }
        if let Some(expected_total) = item.total_bytes {
            if item.bytes_received != expected_total {
                let err = DownloadError::SizeMismatch {
                    expected: expected_total,
                    actual: item.bytes_received,
                };
                item.state = DownloadState::Failed;
                item.last_error = Some(err.clone());
                return Err(err);
            }
        }

        let status = match item.expected_digest {
            None => DigestStatus::NotConfigured,
            Some(ExpectedDigest::Fnv1a64(expected)) => {
                if item.fnv1a.finish() == expected {
                    DigestStatus::Verified
                } else {
                    DigestStatus::Mismatch
                }
            }
            Some(ExpectedDigest::Sha256(expected)) => {
                if item.sha256.finish() == expected {
                    DigestStatus::Verified
                } else {
                    DigestStatus::Mismatch
                }
            }
        };

        if status == DigestStatus::Mismatch {
            item.state = DownloadState::Failed;
            item.last_error = Some(DownloadError::DigestMismatch);
            return Err(DownloadError::DigestMismatch);
        }

        item.state = DownloadState::Completed;
        item.speed_bps = 0;
        Ok(status)
    }

    /// Finalizes a download using a custom digest verification hook `verifier(fnv1a64, sha256)`.
    pub fn finish_with_verifier<F>(
        &mut self,
        id: DownloadId,
        verifier: F,
    ) -> Result<DigestStatus, DownloadError>
    where
        F: FnOnce(u64, [u8; 32]) -> bool,
    {
        let (fnv, sha) = {
            let item = self.get(id).ok_or(DownloadError::NotFound)?;
            if item.state != DownloadState::Active {
                return Err(DownloadError::InvalidState);
            }
            (item.fnv1a64(), item.sha256())
        };
        if !verifier(fnv, sha) {
            self.fail(id, DownloadError::DigestMismatch);
            return Err(DownloadError::DigestMismatch);
        }
        self.finish(id).map(|_| DigestStatus::Verified)
    }

    /// Transitions a download to [`DownloadState::Failed`] with `err`.
    pub fn fail(&mut self, id: DownloadId, err: DownloadError) -> bool {
        let Some(item) = self.get_mut(id) else {
            return false;
        };
        item.state = DownloadState::Failed;
        item.speed_bps = 0;
        item.last_error = Some(err);
        true
    }

    /// Cancels an active, paused, or failed download and resets partial progress.
    pub fn cancel(&mut self, id: DownloadId) -> bool {
        let Some(item) = self.get_mut(id) else {
            return false;
        };
        if matches!(item.state, DownloadState::Completed | DownloadState::Cancelled) {
            return false;
        }
        item.state = DownloadState::Cancelled;
        item.speed_bps = 0;
        item.bytes_received = 0;
        item.fnv1a = Fnv1a64Hasher::new();
        item.sha256 = Sha256Hasher::new();
        item.last_error = None;
        true
    }

    /// Retries a failed or cancelled download from byte 0 (or partial offset if failed & resumable).
    pub fn retry(&mut self, id: DownloadId, now_ms: u64) -> Result<Option<String>, DownloadError> {
        let item = self.get_mut(id).ok_or(DownloadError::NotFound)?;
        match item.state {
            DownloadState::Failed => {
                item.state = DownloadState::Active;
                item.last_error = None;
                item.last_sample_ms = now_ms;
                Ok(item.resume_header())
            }
            DownloadState::Cancelled => {
                item.state = DownloadState::Active;
                item.bytes_received = 0;
                item.speed_bps = 0;
                item.fnv1a = Fnv1a64Hasher::new();
                item.sha256 = Sha256Hasher::new();
                item.last_error = None;
                item.last_sample_ms = now_ms;
                Ok(None)
            }
            _ => Err(DownloadError::InvalidState),
        }
    }

    pub fn get(&self, id: DownloadId) -> Option<&DownloadItem> {
        self.items.iter().find(|i| i.id == id)
    }

    fn get_mut(&mut self, id: DownloadId) -> Option<&mut DownloadItem> {
        self.items.iter_mut().find(|i| i.id == id)
    }

    pub fn list(&self) -> &[DownloadItem] {
        &self.items
    }

    pub fn count_by_state(&self, state: DownloadState) -> usize {
        self.items.iter().filter(|i| i.state == state).count()
    }

    pub fn remove(&mut self, id: DownloadId) -> Option<DownloadItem> {
        let pos = self.items.iter().position(|i| i.id == id)?;
        Some(self.items.remove(pos))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sanitizes_traversal_control_chars_and_reserved_names() {
        assert_eq!(sanitize_filename("../../etc/passwd"), "passwd");
        assert_eq!(sanitize_filename("..\\..\\windows\\system32\\cmd.exe"), "cmd.exe");
        assert_eq!(sanitize_filename("%2e%2e%2fetc%2fpasswd"), "passwd");
        assert_eq!(sanitize_filename("%2E%2E%5Csecret.txt"), "secret.txt");
        assert_eq!(sanitize_filename("%2e%2e"), "download");
        assert_eq!(sanitize_filename("%252e%252e%252fshadow"), "shadow");
        assert_eq!(sanitize_filename("bad%00name.pdf"), "bad_name.pdf");
        assert_eq!(sanitize_filename("archive.tar.gz?token=secret#frag"), "archive.tar.gz");
        assert_eq!(sanitize_filename("..."), "download");
        assert_eq!(sanitize_filename("   \r\n\t  "), "download");
        assert_eq!(sanitize_filename(".env"), "env");
        assert_eq!(sanitize_filename("CON.txt"), "_CON.txt");
        assert_eq!(sanitize_filename("nul"), "_nul");
        assert_eq!(sanitize_filename("bad\0name:with*chars?.pdf"), "bad_name_with_chars_.pdf");

        let huge = format!("{}.zip", "a".repeat(250));
        let sanitized = sanitize_filename(&huge);
        assert!(sanitized.len() <= 180);
        assert!(sanitized.ends_with(".zip"));
    }

    #[test]
    fn pause_and_range_resume_handles_206_and_200_fallback() {
        let mut mgr = DownloadManager::new();
        let id = mgr.start("https://example.com/os.iso", "os.iso", Some(100), None, 0);

        mgr.on_chunk(id, &[1u8; 40], 1000).unwrap();
        assert!(mgr.pause(id));
        assert_eq!(mgr.get(id).unwrap().state, DownloadState::Paused);
        assert_eq!(mgr.get(id).unwrap().resume_offset(), 40);

        // Resuming emits Range: bytes=40-
        let range = mgr.resume(id, 2000).unwrap();
        assert_eq!(range.as_deref(), Some("Range: bytes=40-"));
        assert_eq!(mgr.get(id).unwrap().state, DownloadState::Active);

        // Server responds 206 Partial Content with remaining 60 bytes
        mgr.apply_server_response(id, 206, Some(60), true).unwrap();
        assert_eq!(mgr.get(id).unwrap().bytes_received, 40);
        assert_eq!(mgr.get(id).unwrap().total_bytes, Some(100));

        // Pause again and simulate server ignoring Range with 200 OK
        assert!(mgr.pause(id));
        let range2 = mgr.resume(id, 3000).unwrap();
        assert_eq!(range2.as_deref(), Some("Range: bytes=40-"));
        mgr.apply_server_response(id, 200, Some(100), false).unwrap();
        assert_eq!(mgr.get(id).unwrap().bytes_received, 0);
        assert!(!mgr.get(id).unwrap().accepts_ranges);
    }

    #[test]
    fn ewma_speed_and_eta_estimation() {
        let mut mgr = DownloadManager::new();
        let id = mgr.start("https://example.com/file.bin", "file.bin", Some(10_000), None, 0);

        // 2,000 bytes in 1,000 ms => initial speed = 2,000 B/s, remaining = 8,000 => ETA = 4s
        mgr.on_chunk(id, &[0u8; 2000], 1000).unwrap();
        let item = mgr.get(id).unwrap();
        assert_eq!(item.speed_bps, 2000);
        assert_eq!(item.eta_seconds(), Some(4));
        assert_eq!(item.progress_permille(), Some(200));

        // Next 4,000 bytes in 1,000 ms => inst = 4,000 B/s
        // EWMA = (2000 * 3 + 4000) / 4 = 2500 B/s, remaining = 4,000 => ceil(4000/2500) = 2s
        mgr.on_chunk(id, &[0u8; 4000], 2000).unwrap();
        let item = mgr.get(id).unwrap();
        assert_eq!(item.speed_bps, 2500);
        assert_eq!(item.eta_seconds(), Some(2));
        assert_eq!(item.progress_permille(), Some(600));

        // Complete remaining 4,000 bytes
        mgr.on_chunk(id, &[0u8; 4000], 3000).unwrap();
        assert_eq!(mgr.get(id).unwrap().eta_seconds(), Some(0));
        assert_eq!(mgr.finish(id), Ok(DigestStatus::NotConfigured));
        assert_eq!(mgr.get(id).unwrap().state, DownloadState::Completed);
        assert_eq!(mgr.count_by_state(DownloadState::Completed), 1);
    }

    #[test]
    fn sha256_nist_vector_fnv1a_and_custom_verifier_hook() {
        // FIPS 180-4 test vector: SHA-256("abc")
        let expected_abc_sha256: [u8; 32] = [
            0xba, 0x78, 0x16, 0xbf, 0x8f, 0x01, 0xcf, 0xea,
            0x41, 0x41, 0x40, 0xde, 0x5d, 0xae, 0x22, 0x23,
            0xb0, 0x03, 0x61, 0xa3, 0x96, 0x17, 0x7a, 0x9c,
            0xb4, 0x10, 0xff, 0x61, 0xf2, 0x00, 0x15, 0xad,
        ];

        let mut mgr = DownloadManager::new();
        let ok_id = mgr.start(
            "https://example.com/abc.txt",
            "abc.txt",
            Some(3),
            Some(ExpectedDigest::Sha256(expected_abc_sha256)),
            0,
        );
        mgr.on_chunk(ok_id, b"a", 100).unwrap();
        mgr.on_chunk(ok_id, b"bc", 200).unwrap();
        assert_eq!(mgr.finish(ok_id), Ok(DigestStatus::Verified));

        // Corrupted download fails digest verification
        let bad_id = mgr.start(
            "https://example.com/bad.txt",
            "bad.txt",
            Some(3),
            Some(ExpectedDigest::Sha256(expected_abc_sha256)),
            0,
        );
        mgr.on_chunk(bad_id, b"abd", 100).unwrap();
        assert_eq!(mgr.finish(bad_id), Err(DownloadError::DigestMismatch));
        assert_eq!(mgr.get(bad_id).unwrap().state, DownloadState::Failed);

        // FNV-1a + custom verification hook
        let mut fnv = Fnv1a64Hasher::new();
        fnv.update(b"hello world");
        let expected_fnv = fnv.finish();

        let hook_id = mgr.start(
            "https://example.com/hello.txt",
            "hello.txt",
            Some(11),
            Some(ExpectedDigest::Fnv1a64(expected_fnv)),
            0,
        );
        mgr.on_chunk(hook_id, b"hello ", 100).unwrap();
        mgr.on_chunk(hook_id, b"world", 200).unwrap();
        let res = mgr.finish_with_verifier(hook_id, |f, _s| f == expected_fnv);
        assert_eq!(res, Ok(DigestStatus::Verified));
    }

    #[test]
    fn truncated_long_names_never_form_dot_dot_before_the_extension() {
        // Found by fuzz_reader_downloads: the cut landed on a dot, giving "..bin".
        let raw = format!("{}.{}", "\u{20ac}".repeat(59), "x.bin");
        let raw = raw.replace("x.bin", ".bin");
        let clean = sanitize_filename(&format!("{}{}", "a".repeat(177), "..bin"));
        assert!(!clean.contains(".."), "{clean}");
        let clean = sanitize_filename(&format!("{}{}", "a".repeat(176), "._.bin"));
        assert!(!clean.contains(".."), "{clean}");
        let clean = sanitize_filename(&raw);
        assert!(!clean.contains("..") && clean.len() <= 180, "{clean}");
        let long_dot = format!("{}.", "b".repeat(179)) + &"c".repeat(40);
        let clean = sanitize_filename(&long_dot);
        assert!(!clean.ends_with('.') && clean.len() <= 180, "{clean}");
    }

    #[test]
    fn queue_cancel_and_retry_reset_or_resume_cleanly() {
        let mut mgr = DownloadManager::new();
        let id = mgr.start("https://example.com/archive.tar.gz", "archive.tar.gz", Some(100), None, 0);
        mgr.on_chunk(id, &[9u8; 25], 500).unwrap();
        assert!(mgr.cancel(id));
        assert_eq!(mgr.get(id).unwrap().state, DownloadState::Cancelled);
        assert_eq!(mgr.get(id).unwrap().bytes_received, 0);
        assert!(!mgr.cancel(id));
        // Retrying a cancelled download starts fresh at byte 0.
        assert_eq!(mgr.retry(id, 1000), Ok(None));
        assert_eq!(mgr.get(id).unwrap().state, DownloadState::Active);

        // Retrying a failed download preserves partial offset for Range resume.
        mgr.on_chunk(id, &[7u8; 30], 1500).unwrap();
        assert!(mgr.fail(id, DownloadError::Network(String::from("reset"))));
        assert_eq!(mgr.retry(id, 2000).unwrap().as_deref(), Some("Range: bytes=30-"));
    }

    #[test]
    fn collision_resolution_numbers_the_second_copy_two() {
        let mut taken: Vec<String> = Vec::new();
        let p0 = resolve_collision_path("Downloads", "report.pdf", 99, |p| taken.iter().any(|x| x == p));
        assert_eq!(p0, "Downloads/report.pdf");
        taken.push(p0);

        let p1 = resolve_collision_path("Downloads", "report.pdf", 99, |p| taken.iter().any(|x| x == p));
        assert_eq!(p1, "Downloads/report (2).pdf");
        taken.push(p1);

        let p2 = resolve_collision_path("Downloads", "report.pdf", 99, |p| taken.iter().any(|x| x == p));
        assert_eq!(p2, "Downloads/report (3).pdf");

        let no_ext = resolve_collision_path("Downloads", "README", 99, |p| p == "Downloads/README");
        assert_eq!(no_ext, "Downloads/README (2)");
    }

    #[test]
    fn executable_and_script_downloads_require_internet_confirmation() {
        assert_eq!(INTERNET_QUARANTINE_ATTR, "from the internet");
        assert!(is_executable_or_script("Downloads/installer.sh", None));
        assert!(is_executable_or_script("Downloads/app.elf", None));
        assert!(is_executable_or_script("Downloads/tool", Some(b"\x7fELF\x02\x01")));
        assert!(is_executable_or_script("Downloads/runme", Some(b"#!/bin/sh\necho hi")));
        assert!(!is_executable_or_script("Downloads/notes.txt", Some(b"hello world")));

        assert!(requires_internet_confirmation("Downloads/installer.sh", true, None, false));
        assert!(requires_internet_confirmation("Downloads/unknown_bin", false, Some(b"\x7fELF"), false));
        assert!(!requires_internet_confirmation("Downloads/installer.sh", true, None, true));
        assert!(!requires_internet_confirmation("Downloads/notes.txt", false, Some(b"plain text"), false));
    }
}
