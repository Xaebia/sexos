// SPDX-License-Identifier: GPL-3.0-only
//! Host-boundary bridges for Linux apps in Crossdress:
//! 1. Confined `/home` & `/loom` mount mapping (pure path-confinement helper blocking `..`
//!    escapes and host path traversal).
//! 2. Bidirectional UTF-8 + MIME clipboard sync (bounded to `program_clipboard::MAX_BYTES`
//!    with pure MIME sanitization).
//! 3. PulseAudio / ALSA-PCM 48 kHz stereo frame ring bridge -> `sexbell` (`SoundSink`,
//!    with guaranteed clean teardown and ZERO hung audio slots on app exit).

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

// ── 1. Confined /home & Loom Mount Mapping ───────────────────────────────────

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum MountKind {
    Home,
    Loom,
    Temp,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PathError {
    Empty,
    NullByte,
    Backslash,
    ControlChar,
    Escape,
    OutsideMount,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ConfinedMount {
    pub guest_prefix: String,
    pub host_root: String,
    pub kind: MountKind,
    pub read_only: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResolvedGuestPath {
    pub kind: MountKind,
    pub guest_path: String,
    pub host_path: String,
    pub read_only: bool,
}

#[derive(Clone, Debug)]
pub struct MountTable {
    pub mounts: Vec<ConfinedMount>,
}

impl Default for MountTable {
    fn default() -> Self {
        Self {
            mounts: alloc::vec![
                ConfinedMount {
                    guest_prefix: String::from("/home"),
                    host_root: String::from("/home"),
                    kind: MountKind::Home,
                    read_only: false,
                },
                ConfinedMount {
                    guest_prefix: String::from("/loom"),
                    host_root: String::from("/data/loom"),
                    kind: MountKind::Loom,
                    read_only: false,
                },
                ConfinedMount {
                    guest_prefix: String::from("/tmp"),
                    host_root: String::from("/tmp"),
                    kind: MountKind::Temp,
                    read_only: false,
                },
            ],
        }
    }
}

/// Pure path-confinement resolver for guest Linux paths.
///
/// - Rejects NUL bytes, backslashes, and ASCII control characters.
/// - Normalizes `.` and `..` **lexically per mount**: any `..` attempting to climb
///   above a mount root (or `/` itself) is immediately rejected with [`PathError::Escape`].
/// - Rejects any path outside configured confined mounts with [`PathError::OutsideMount`].
pub fn resolve_confined_path(
    cwd: &str,
    raw_path: &str,
    mounts: &MountTable,
) -> Result<ResolvedGuestPath, PathError> {
    if raw_path.is_empty() {
        return Err(PathError::Empty);
    }
    for b in raw_path.bytes().chain(cwd.bytes()) {
        if b == 0 {
            return Err(PathError::NullByte);
        }
        if b == b'\\' {
            return Err(PathError::Backslash);
        }
        if b < 0x20 || b == 0x7F {
            return Err(PathError::ControlChar);
        }
    }

    // Check if `cwd` itself escapes or lies outside configured mounts before resolution.
    if !raw_path.starts_with('/') {
        let mut cwd_depth = 0usize;
        let mut cwd_mount: Option<&ConfinedMount> = None;
        for m in &mounts.mounts {
            let p = m.guest_prefix.trim_end_matches('/');
            if cwd == p || cwd.starts_with(&format!("{p}/")) {
                if cwd_mount.map_or(true, |b| p.len() > b.guest_prefix.len()) {
                    cwd_mount = Some(m);
                }
            }
        }
        let Some(cm) = cwd_mount else {
            return Err(PathError::Escape);
        };
        let min_d = cm.guest_prefix.trim_end_matches('/').split('/').filter(|s| !s.is_empty()).count();
        for seg in cwd.split('/') {
            match seg {
                "" | "." => {}
                ".." => {
                    if cwd_depth <= min_d {
                        return Err(PathError::Escape);
                    }
                    cwd_depth -= 1;
                }
                _ => cwd_depth += 1,
            }
        }
    }

    // Build raw combined path before lexical normalization so `..` at mount boundaries
    // cannot escape even when starting from a relative `cwd`.
    let combined = if raw_path.starts_with('/') {
        String::from(raw_path)
    } else if cwd.ends_with('/') {
        format!("{cwd}{raw_path}")
    } else {
        format!("{cwd}/{raw_path}")
    };

    // Normalize combined path and find its initial mount prefix BEFORE allowing any `..` traversal.
    let mut initial_mount: Option<&ConfinedMount> = None;
    for m in &mounts.mounts {
        let p = m.guest_prefix.trim_end_matches('/');
        if combined == p || combined.starts_with(&format!("{p}/")) {
            if initial_mount.map_or(true, |b| p.len() > b.guest_prefix.len()) {
                initial_mount = Some(m);
            }
        }
    }

    let mut parts: Vec<&str> = Vec::new();
    let mount_depth = initial_mount
        .map(|m| m.guest_prefix.trim_end_matches('/').split('/').filter(|s| !s.is_empty()).count());
    for seg in combined.split('/') {
        match seg {
            "" | "." => {}
            ".." => {
                if let Some(min_depth) = mount_depth {
                    if parts.len() <= min_depth {
                        return Err(PathError::Escape);
                    }
                }
                if parts.pop().is_none() {
                    return Err(PathError::Escape);
                }
            }
            s => parts.push(s),
        }
    }

    let normalized = if parts.is_empty() {
        String::from("/")
    } else {
        format!("/{}", parts.join("/"))
    };

    // Find longest matching confined mount and enforce it did not cross out of `initial_mount`.
    let mut best: Option<&ConfinedMount> = None;
    for m in &mounts.mounts {
        let p = m.guest_prefix.trim_end_matches('/');
        if normalized == p || normalized.starts_with(&format!("{p}/")) {
            if best.map_or(true, |b| p.len() > b.guest_prefix.len()) {
                best = Some(m);
            }
        }
    }

    let Some(mount) = best else {
        return Err(PathError::OutsideMount);
    };
    if let Some(init) = initial_mount {
        if init.guest_prefix != mount.guest_prefix {
            return Err(PathError::Escape);
        }
    }

    let prefix = mount.guest_prefix.trim_end_matches('/');

    let rel = normalized.strip_prefix(prefix).unwrap_or("");
    let host_root = mount.host_root.trim_end_matches('/');
    let host_path = if rel.is_empty() {
        String::from(host_root)
    } else {
        format!("{host_root}{rel}")
    };

    Ok(ResolvedGuestPath {
        kind: mount.kind,
        guest_path: normalized,
        host_path,
        read_only: mount.read_only,
    })
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FsStat {
    pub is_dir: bool,
    pub size: u64,
    pub inode: u64,
    pub mtime_sec: i64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FsDirEntry {
    pub name: String,
    pub is_dir: bool,
    pub inode: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FsError {
    NotFound,
    AlreadyExists,
    IsDir,
    NotDir,
    PermissionDenied,
    Invalid,
    Io,
}

/// Host filesystem backend invoked only with already-confined paths.
pub trait GuestFsBackend {
    fn stat(&self, host_path: &str) -> Result<FsStat, FsError>;
    fn read_at(&self, host_path: &str, offset: u64, out: &mut [u8]) -> Result<usize, FsError>;
    fn write_at(&mut self, host_path: &str, offset: u64, data: &[u8]) -> Result<usize, FsError>;
    fn create_file(&mut self, host_path: &str, truncate: bool, excl: bool) -> Result<(), FsError>;
    fn truncate(&mut self, host_path: &str, size: u64) -> Result<(), FsError>;
    fn mkdir(&mut self, host_path: &str) -> Result<(), FsError>;
    fn unlink(&mut self, host_path: &str) -> Result<(), FsError>;
    fn rmdir(&mut self, host_path: &str) -> Result<(), FsError>;
    fn rename(&mut self, from_host: &str, to_host: &str) -> Result<(), FsError>;
    fn list_dir(&self, host_path: &str) -> Result<Vec<FsDirEntry>, FsError>;
}

/// Deterministic in-memory VFS for host unit & multi-session integration tests.
#[derive(Clone, Debug)]
pub struct InMemoryFs {
    dirs: BTreeMap<String, u64>,
    files: BTreeMap<String, (u64, Vec<u8>)>,
    symlinks: BTreeMap<String, String>,
    next_ino: u64,
}

impl Default for InMemoryFs {
    fn default() -> Self {
        let mut dirs = BTreeMap::new();
        dirs.insert(String::from("/"), 1);
        dirs.insert(String::from("/home"), 2);
        dirs.insert(String::from("/data"), 3);
        dirs.insert(String::from("/data/loom"), 4);
        dirs.insert(String::from("/tmp"), 5);
        Self {
            dirs,
            files: BTreeMap::new(),
            symlinks: BTreeMap::new(),
            next_ino: 100,
        }
    }
}

impl InMemoryFs {
    fn alloc_ino(&mut self) -> u64 {
        let i = self.next_ino;
        self.next_ino += 1;
        i
    }

    pub fn add_symlink(&mut self, link_path: &str, target: &str) {
        self.symlinks.insert(String::from(link_path), String::from(target));
    }

    fn reject_if_symlink(&self, host_path: &str) -> Result<(), FsError> {
        for (link, _) in &self.symlinks {
            if host_path == link || host_path.starts_with(&format!("{link}/")) {
                return Err(FsError::PermissionDenied);
            }
        }
        Ok(())
    }

    fn parent_exists(&self, path: &str) -> bool {
        let parent = match path.rsplit_once('/') {
            Some(("", _)) | None => "/",
            Some((p, _)) => p,
        };
        self.dirs.contains_key(parent)
    }
}

impl GuestFsBackend for InMemoryFs {
    fn stat(&self, host_path: &str) -> Result<FsStat, FsError> {
        self.reject_if_symlink(host_path)?;
        if let Some(&ino) = self.dirs.get(host_path) {
            return Ok(FsStat {
                is_dir: true,
                size: 0,
                inode: ino,
                mtime_sec: 1_767_225_600,
            });
        }
        if let Some((ino, data)) = self.files.get(host_path) {
            return Ok(FsStat {
                is_dir: false,
                size: data.len() as u64,
                inode: *ino,
                mtime_sec: 1_767_225_600,
            });
        }
        Err(FsError::NotFound)
    }

    fn read_at(&self, host_path: &str, offset: u64, out: &mut [u8]) -> Result<usize, FsError> {
        self.reject_if_symlink(host_path)?;
        if self.dirs.contains_key(host_path) {
            return Err(FsError::IsDir);
        }
        let (_, data) = self.files.get(host_path).ok_or(FsError::NotFound)?;
        let off = offset as usize;
        if off >= data.len() {
            return Ok(0);
        }
        let n = out.len().min(data.len() - off);
        out[..n].copy_from_slice(&data[off..off + n]);
        Ok(n)
    }

    fn write_at(&mut self, host_path: &str, offset: u64, data: &[u8]) -> Result<usize, FsError> {
        self.reject_if_symlink(host_path)?;
        if self.dirs.contains_key(host_path) {
            return Err(FsError::IsDir);
        }
        let (_, buf) = self.files.get_mut(host_path).ok_or(FsError::NotFound)?;
        let end = (offset as usize).saturating_add(data.len());
        if end > (64 << 20) {
            return Err(FsError::Io);
        }
        if buf.len() < end {
            buf.resize(end, 0);
        }
        buf[offset as usize..end].copy_from_slice(data);
        Ok(data.len())
    }

    fn create_file(&mut self, host_path: &str, truncate: bool, excl: bool) -> Result<(), FsError> {
        self.reject_if_symlink(host_path)?;
        if self.dirs.contains_key(host_path) {
            return Err(FsError::IsDir);
        }
        if let Some((_, buf)) = self.files.get_mut(host_path) {
            if excl {
                return Err(FsError::AlreadyExists);
            }
            if truncate {
                buf.clear();
            }
            return Ok(());
        }
        if !self.parent_exists(host_path) {
            return Err(FsError::NotFound);
        }
        let ino = self.alloc_ino();
        self.files.insert(String::from(host_path), (ino, Vec::new()));
        Ok(())
    }

    fn truncate(&mut self, host_path: &str, size: u64) -> Result<(), FsError> {
        const MAX_TRUNCATE_BYTES: usize = 64 << 20;
        self.reject_if_symlink(host_path)?;
        let new_len = usize::try_from(size).map_err(|_| FsError::Io)?;
        if new_len > MAX_TRUNCATE_BYTES {
            return Err(FsError::Io);
        }
        let (_, buf) = self.files.get_mut(host_path).ok_or(FsError::NotFound)?;
        if new_len > buf.len() {
            buf.try_reserve(new_len - buf.len()).map_err(|_| FsError::Io)?;
        }
        buf.resize(new_len, 0);
        Ok(())
    }

    fn mkdir(&mut self, host_path: &str) -> Result<(), FsError> {
        self.reject_if_symlink(host_path)?;
        if self.dirs.contains_key(host_path) || self.files.contains_key(host_path) {
            return Err(FsError::AlreadyExists);
        }
        if !self.parent_exists(host_path) {
            return Err(FsError::NotFound);
        }
        let ino = self.alloc_ino();
        self.dirs.insert(String::from(host_path), ino);
        Ok(())
    }

    fn unlink(&mut self, host_path: &str) -> Result<(), FsError> {
        self.reject_if_symlink(host_path)?;
        if self.dirs.contains_key(host_path) {
            return Err(FsError::IsDir);
        }
        self.files.remove(host_path).map(|_| ()).ok_or(FsError::NotFound)
    }

    fn rmdir(&mut self, host_path: &str) -> Result<(), FsError> {
        self.reject_if_symlink(host_path)?;
        if !self.dirs.contains_key(host_path) {
            return Err(FsError::NotFound);
        }
        let prefix = format!("{host_path}/");
        if self.dirs.keys().any(|k| k.starts_with(&prefix))
            || self.files.keys().any(|k| k.starts_with(&prefix))
        {
            return Err(FsError::PermissionDenied);
        }
        self.dirs.remove(host_path);
        Ok(())
    }

    fn rename(&mut self, from_host: &str, to_host: &str) -> Result<(), FsError> {
        self.reject_if_symlink(from_host)?;
        self.reject_if_symlink(to_host)?;
        if !self.parent_exists(to_host) {
            return Err(FsError::NotFound);
        }
        if let Some(entry) = self.files.remove(from_host) {
            self.files.insert(String::from(to_host), entry);
            return Ok(());
        }
        Err(FsError::NotFound)
    }

    fn list_dir(&self, host_path: &str) -> Result<Vec<FsDirEntry>, FsError> {
        self.reject_if_symlink(host_path)?;
        let Some(&self_ino) = self.dirs.get(host_path) else {
            return Err(if self.files.contains_key(host_path) {
                FsError::NotDir
            } else {
                FsError::NotFound
            });
        };
        let mut out = alloc::vec![
            FsDirEntry {
                name: String::from("."),
                is_dir: true,
                inode: self_ino,
            },
            FsDirEntry {
                name: String::from(".."),
                is_dir: true,
                inode: 1,
            },
        ];
        let prefix = if host_path == "/" {
            String::from("/")
        } else {
            format!("{host_path}/")
        };
        for (p, &ino) in &self.dirs {
            if let Some(rest) = p.strip_prefix(&prefix) {
                if !rest.is_empty() && !rest.contains('/') {
                    out.push(FsDirEntry {
                        name: String::from(rest),
                        is_dir: true,
                        inode: ino,
                    });
                }
            }
        }
        for (p, (ino, _)) in &self.files {
            if let Some(rest) = p.strip_prefix(&prefix) {
                if !rest.is_empty() && !rest.contains('/') {
                    out.push(FsDirEntry {
                        name: String::from(rest),
                        is_dir: false,
                        inode: *ino,
                    });
                }
            }
        }
        Ok(out)
    }
}

// ── 2. Bidirectional UTF-8 + MIME Clipboard Bridge ───────────────────────────

/// Matches `sex_pdx::program_clipboard::MAX_BYTES` (12 KiB).
pub const MAX_CLIPBOARD_BYTES: usize = sex_pdx::program_clipboard::MAX_BYTES;
pub const MAX_MIME_LEN: usize = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ClipboardError {
    Empty,
    TooLarge,
    InvalidUtf8,
    UnsafeMime,
    Denied,
    Backend,
}

/// Pure MIME sanitizer for Wayland `wl_data_source` / X11 selection offers.
/// Rejects control chars, CR/LF, NUL, whitespace/header injection, and unapproved types.
pub fn sanitize_mime(raw: &str) -> Result<String, ClipboardError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.len() > MAX_MIME_LEN {
        return Err(ClipboardError::UnsafeMime);
    }
    if trimmed.bytes().any(|b| b < 0x20 || b >= 0x7F || b == b' ') {
        return Err(ClipboardError::UnsafeMime);
    }
    match trimmed {
        "text/plain;charset=utf-8" | "TEXT/PLAIN;CHARSET=UTF-8" => {
            Ok(String::from("text/plain;charset=utf-8"))
        }
        "text/plain" | "UTF8_STRING" | "STRING" | "TEXT" => Ok(String::from(trimmed)),
        "text/uri-list" | "application/json" | "text/html" => Ok(String::from(trimmed)),
        _ => Err(ClipboardError::UnsafeMime),
    }
}

pub trait HostClipboard {
    fn copy_utf8(&mut self, text: &str) -> Result<(), ClipboardError>;
    fn paste_utf8(&mut self) -> Result<String, ClipboardError>;
}

#[derive(Clone, Debug, Default)]
pub struct MemoryHostClipboard {
    pub text: Option<String>,
    pub copies: u64,
    pub pastes: u64,
}

impl HostClipboard for MemoryHostClipboard {
    fn copy_utf8(&mut self, text: &str) -> Result<(), ClipboardError> {
        if text.is_empty() || text.len() > MAX_CLIPBOARD_BYTES {
            return Err(ClipboardError::TooLarge);
        }
        self.text = Some(String::from(text));
        self.copies += 1;
        Ok(())
    }

    fn paste_utf8(&mut self) -> Result<String, ClipboardError> {
        self.pastes += 1;
        self.text.clone().ok_or(ClipboardError::Empty)
    }
}

#[derive(Clone, Debug, Default)]
pub struct ClipboardBridge {
    pub mime: String,
    pub payload: Vec<u8>,
    pub serial: u32,
    user_paste_armed: bool,
}

impl ClipboardBridge {
    /// Arms one explicit user-initiated paste read (e.g., Ctrl+V / host Paste).
    /// Without arming, guest clipboard reads are denied without touching `HostClipboard`.
    pub fn arm_user_paste(&mut self) {
        self.user_paste_armed = true;
    }

    pub fn push_from_guest(
        &mut self,
        mime: &str,
        bytes: &[u8],
        host: &mut (impl HostClipboard + ?Sized),
    ) -> Result<u32, ClipboardError> {
        let clean_mime = sanitize_mime(mime)?;
        if bytes.is_empty() || bytes.len() > MAX_CLIPBOARD_BYTES {
            return Err(ClipboardError::TooLarge);
        }
        let text = core::str::from_utf8(bytes).map_err(|_| ClipboardError::InvalidUtf8)?;
        host.copy_utf8(text)?;
        self.mime = clean_mime;
        self.payload = bytes.to_vec();
        self.serial = self.serial.wrapping_add(1);
        Ok(self.serial)
    }

    pub fn pull_to_guest(
        &mut self,
        requested_mime: &str,
        host: &mut (impl HostClipboard + ?Sized),
    ) -> Result<(&str, &[u8]), ClipboardError> {
        if !self.user_paste_armed {
            return Err(ClipboardError::Denied);
        }
        self.user_paste_armed = false;
        let clean_mime = sanitize_mime(requested_mime)?;
        let text = host.paste_utf8()?;
        if text.len() > MAX_CLIPBOARD_BYTES {
            return Err(ClipboardError::TooLarge);
        }
        self.mime = clean_mime;
        self.payload = text.into_bytes();
        self.serial = self.serial.wrapping_add(1);
        Ok((&self.mime, &self.payload))
    }
}

// ── 3. PulseAudio / ALSA-PCM 48 kHz Stereo Frame Ring Bridge -> sexbell ──────

pub const BELL_RATE_HZ: u32 = sex_pdx::sound_ring::RATE;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SampleFormat {
    S16Le,
    F32Le,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AudioSpec {
    pub rate_hz: u32,
    pub channels: u8,
    pub format: SampleFormat,
}

impl Default for AudioSpec {
    fn default() -> Self {
        Self {
            rate_hz: BELL_RATE_HZ,
            channels: 2,
            format: SampleFormat::S16Le,
        }
    }
}

pub trait SoundSink {
    fn open(&mut self) -> bool;
    fn set_rate(&mut self, hz: u32);
    fn write_frames(&mut self, frames: &[[i16; 2]]) -> usize;
    fn close(&mut self);
    fn active_slots(&self) -> usize;
}

/// Host-testable Bell sound-ring model verifying 48 kHz stereo delivery & 0 hung slots on close.
#[derive(Clone, Debug, Default)]
pub struct MemorySoundSink {
    pub is_open: bool,
    pub rate_hz: u32,
    pub frames: Vec<[i16; 2]>,
    pub opens: u32,
    pub closes: u32,
}

impl SoundSink for MemorySoundSink {
    fn open(&mut self) -> bool {
        self.is_open = true;
        self.rate_hz = BELL_RATE_HZ;
        self.opens += 1;
        true
    }

    fn set_rate(&mut self, hz: u32) {
        self.rate_hz = hz;
    }

    fn write_frames(&mut self, frames: &[[i16; 2]]) -> usize {
        if !self.is_open {
            return 0;
        }
        self.frames.extend_from_slice(frames);
        frames.len()
    }

    fn close(&mut self) {
        if self.is_open {
            self.is_open = false;
            self.closes += 1;
        }
    }

    fn active_slots(&self) -> usize {
        usize::from(self.is_open)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AudioBackendKind {
    AlsaPcm,
    PulseNative,
}

#[derive(Clone, Debug)]
pub struct AudioStream {
    pub id: u32,
    pub kind: AudioBackendKind,
    pub spec: AudioSpec,
    pub frames_submitted: u64,
}

#[derive(Default)]
pub struct AudioRingBridge {
    next_id: u32,
    streams: Vec<AudioStream>,
}

impl AudioRingBridge {
    pub fn open_stream(
        &mut self,
        kind: AudioBackendKind,
        spec: AudioSpec,
        sink: &mut (impl SoundSink + ?Sized),
    ) -> Result<u32, &'static str> {
        if !(8_000..=192_000).contains(&spec.rate_hz) || (spec.channels != 1 && spec.channels != 2) {
            return Err("invalid audio spec");
        }
        if self.streams.is_empty() {
            if !sink.open() {
                return Err("bell ring unavailable");
            }
            sink.set_rate(BELL_RATE_HZ);
        }
        self.next_id += 1;
        let id = self.next_id;
        self.streams.push(AudioStream {
            id,
            kind,
            spec,
            frames_submitted: 0,
        });
        Ok(id)
    }

    pub fn get_stream_mut(&mut self, id: u32) -> Option<&mut AudioStream> {
        self.streams.iter_mut().find(|s| s.id == id)
    }

    pub fn write_pcm(
        &mut self,
        id: u32,
        pcm_bytes: &[u8],
        sink: &mut (impl SoundSink + ?Sized),
    ) -> Result<usize, &'static str> {
        let spec = self
            .streams
            .iter()
            .find(|s| s.id == id)
            .map(|s| s.spec)
            .ok_or("unknown audio stream")?;

        let stereo = convert_to_48k_stereo(spec, pcm_bytes);
        if stereo.is_empty() {
            return Ok(0);
        }
        let written = sink.write_frames(&stereo);
        if let Some(st) = self.streams.iter_mut().find(|s| s.id == id) {
            st.frames_submitted += written as u64;
        }
        Ok(pcm_bytes.len())
    }

    pub fn close_stream(&mut self, id: u32, sink: &mut (impl SoundSink + ?Sized)) -> bool {
        let Some(pos) = self.streams.iter().position(|s| s.id == id) else {
            return false;
        };
        self.streams.swap_remove(pos);
        if self.streams.is_empty() {
            sink.close();
        }
        true
    }

    pub fn teardown_all(&mut self, sink: &mut (impl SoundSink + ?Sized)) {
        self.streams.clear();
        sink.close();
    }

    pub fn active_stream_count(&self) -> usize {
        self.streams.len()
    }
}

/// Converts guest PCM (`S16_LE` or `F32_LE`, mono or stereo, 8..192 kHz) into `48_000 Hz`
/// stereo `i16` frames for `sexbell`'s ring buffer.
pub fn convert_to_48k_stereo(spec: AudioSpec, pcm: &[u8]) -> Vec<[i16; 2]> {
    let sample_bytes = match spec.format {
        SampleFormat::S16Le => 2,
        SampleFormat::F32Le => 4,
    };
    let frame_bytes = sample_bytes * spec.channels as usize;
    if frame_bytes == 0 {
        return Vec::new();
    }
    let in_frames = pcm.len() / frame_bytes;
    if in_frames == 0 {
        return Vec::new();
    }

    let read_i16 = |idx: usize, ch: usize| -> i16 {
        let off = idx * frame_bytes + ch * sample_bytes;
        match spec.format {
            SampleFormat::S16Le => i16::from_le_bytes([pcm[off], pcm[off + 1]]),
            SampleFormat::F32Le => {
                let f = f32::from_le_bytes(pcm[off..off + 4].try_into().unwrap());
                (f.clamp(-1.0, 1.0) * 32767.0) as i16
            }
        }
    };

    let mut raw_stereo = Vec::with_capacity(in_frames);
    for i in 0..in_frames {
        let l = read_i16(i, 0);
        let r = if spec.channels == 2 { read_i16(i, 1) } else { l };
        raw_stereo.push([l, r]);
    }

    if spec.rate_hz == BELL_RATE_HZ {
        return raw_stereo;
    }

    // Linear-stepped resample to 48 kHz.
    let out_frames = ((in_frames as u64 * BELL_RATE_HZ as u64) / spec.rate_hz as u64).max(1) as usize;
    let mut out = Vec::with_capacity(out_frames);
    for o in 0..out_frames {
        let idx = ((o as u64 * spec.rate_hz as u64) / BELL_RATE_HZ as u64) as usize;
        out.push(raw_stereo[idx.min(raw_stereo.len() - 1)]);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    #[test]
    fn path_confinement_blocks_dotdot_escapes_and_host_traversal() {
        let table = MountTable::default();
        let ok = resolve_confined_path("/home", "docs/../notes/todo.txt", &table).unwrap();
        assert_eq!(ok.kind, MountKind::Home);
        assert_eq!(ok.guest_path, "/home/notes/todo.txt");
        assert_eq!(ok.host_path, "/home/notes/todo.txt");

        let loom = resolve_confined_path("/loom", "./renders/out.png", &table).unwrap();
        assert_eq!(loom.kind, MountKind::Loom);
        assert_eq!(loom.host_path, "/data/loom/renders/out.png");

        // Escape attempts must be strictly blocked.
        assert_eq!(resolve_confined_path("/home", "../../etc/passwd", &table), Err(PathError::Escape));
        assert_eq!(resolve_confined_path("/home", "/home/../../etc/shadow", &table), Err(PathError::Escape));
        assert_eq!(resolve_confined_path("/home", "/home/../loom/secret", &table), Err(PathError::Escape));
        assert_eq!(resolve_confined_path("/home", "/etc/passwd", &table), Err(PathError::OutsideMount));
        assert_eq!(resolve_confined_path("/home", "bad\\win\\path", &table), Err(PathError::Backslash));
        assert_eq!(resolve_confined_path("/home", "bad\0path", &table), Err(PathError::NullByte));

        // Symlinks inside /home pointing out to host files are strictly refused.
        let mut fs = InMemoryFs::default();
        fs.add_symlink("/home/host_etc", "/etc/passwd");
        assert_eq!(fs.stat("/home/host_etc"), Err(FsError::PermissionDenied));
        let mut tmp = [0u8; 32];
        assert_eq!(fs.read_at("/home/host_etc", 0, &mut tmp), Err(FsError::PermissionDenied));
        assert_eq!(fs.read_at("/home/host_etc/sub", 0, &mut tmp), Err(FsError::PermissionDenied));
    }

    #[test]
    fn clipboard_bridge_syncs_utf8_and_sanitizes_mime() {
        let mut host = MemoryHostClipboard::default();
        let mut bridge = ClipboardBridge::default();

        assert_eq!(sanitize_mime("text/plain;charset=utf-8\r\nX-Inject: 1"), Err(ClipboardError::UnsafeMime));
        assert_eq!(sanitize_mime("application/x-evil-exec"), Err(ClipboardError::UnsafeMime));
        assert_eq!(sanitize_mime("TEXT/PLAIN;CHARSET=UTF-8").unwrap(), "text/plain;charset=utf-8");

        // Native SexOS -> Linux guest MUST be denied when no user paste gesture occurred!
        host.copy_utf8("hello from SilkShell").unwrap();
        assert_eq!(bridge.pull_to_guest("text/plain;charset=utf-8", &mut host), Err(ClipboardError::Denied));
        assert_eq!(host.pastes, 0);

        // Armed after explicit user paste gesture -> single read succeeds, then disarms.
        bridge.arm_user_paste();
        let (mime, data) = bridge.pull_to_guest("text/plain;charset=utf-8", &mut host).unwrap();
        assert_eq!(mime, "text/plain;charset=utf-8");
        assert_eq!(data, b"hello from SilkShell");
        assert_eq!(host.pastes, 1);
        assert_eq!(bridge.pull_to_guest("text/plain;charset=utf-8", &mut host), Err(ClipboardError::Denied));
        assert_eq!(host.pastes, 1);

        // Linux guest -> Native SexOS
        bridge.push_from_guest("UTF8_STRING", "reply from Linux 🦀".as_bytes(), &mut host).unwrap();
        assert_eq!(host.paste_utf8().unwrap(), "reply from Linux 🦀");

        // Oversized payload is refused.
        let huge = vec![b'a'; MAX_CLIPBOARD_BYTES + 1];
        assert_eq!(bridge.push_from_guest("text/plain", &huge, &mut host), Err(ClipboardError::TooLarge));
    }

    #[test]
    fn audio_ring_bridge_delivers_48k_stereo_and_leaves_zero_hung_slots() {
        let mut sink = MemorySoundSink::default();
        let mut audio = AudioRingBridge::default();
        let s = audio.open_stream(AudioBackendKind::AlsaPcm, AudioSpec::default(), &mut sink).unwrap();
        assert_eq!(sink.active_slots(), 1);
        assert_eq!(sink.rate_hz, 48_000);

        // 4 frames of 48 kHz S16_LE stereo PCM
        let mut pcm = Vec::new();
        for i in 0..4i16 {
            pcm.extend_from_slice(&(i * 1000).to_le_bytes());
            pcm.extend_from_slice(&(-i * 1000).to_le_bytes());
        }
        assert_eq!(audio.write_pcm(s, &pcm, &mut sink).unwrap(), pcm.len());
        assert_eq!(sink.frames.len(), 4);
        assert_eq!(sink.frames[2], [2000, -2000]);

        assert!(audio.close_stream(s, &mut sink));
        assert_eq!(audio.active_stream_count(), 0);
        assert_eq!(sink.active_slots(), 0);
        assert_eq!(sink.closes, 1);
    }
}
