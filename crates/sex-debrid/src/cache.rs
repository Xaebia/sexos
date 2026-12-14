// SPDX-License-Identifier: GPL-3.0-only
//! LRU Debrid cache, byte-quota eviction manager, and Denim power-state hints.
//!
//! Tracks cached info-hashes, file layouts, piece completion bitmaps, last-accessed
//! timestamps, and `SEXFS2` CoW promotion status. When no streams or active swarms
//! are running, emits `DenimPowerHint::AggressiveIdle` so SexOS power management can
//! park CPUs and spin down media disks.

use alloc::collections::BTreeMap;
use alloc::string::{String, ToString};
use alloc::vec;
use alloc::vec::Vec;

use crate::streamer::mime_type_for_filename;

/// Power-management hint exported to SexOS's `Denim` daemon.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DenimPowerHint {
    /// Active HTTP byte-range playback in progress.
    ActiveStreaming,
    /// Background swarm downloading pieces, no active player.
    BackgroundSwarm,
    /// Zero active streams and zero active swarms — safe for deep sleep / disk standby.
    AggressiveIdle,
}

impl DenimPowerHint {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ActiveStreaming => "ActiveStreaming",
            Self::BackgroundSwarm => "BackgroundSwarm",
            Self::AggressiveIdle => "AggressiveIdle",
        }
    }
}

/// One file inside a cached or active torrent (1-based ID matching Real-Debrid).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CachedFile {
    /// 1-based file ID (Real-Debrid convention).
    pub id: u32,
    /// Path starting with `/` (Real-Debrid convention, e.g. `/Movie.2160p.mkv`).
    pub path: String,
    /// File length in bytes.
    pub bytes: u64,
    /// Byte offset of this file inside the torrent's piece space.
    pub offset: u64,
    /// Whether this file is selected for download/streaming.
    pub selected: bool,
    pub mime_type: String,
}

impl CachedFile {
    pub fn new(id: u32, path: &str, bytes: u64, offset: u64, selected: bool) -> Self {
        let normalized = if path.starts_with('/') {
            path.to_string()
        } else {
            let mut s = String::with_capacity(path.len() + 1);
            s.push('/');
            s.push_str(path);
            s
        };
        let filename = normalized.rsplit('/').next().unwrap_or(&normalized);
        let mime_type = mime_type_for_filename(filename).to_string();
        Self {
            id,
            path: normalized,
            bytes,
            offset,
            selected,
            mime_type,
        }
    }

    pub fn filename(&self) -> &str {
        self.path.rsplit('/').next().unwrap_or(&self.path)
    }
}

/// A torrent tracked in the local `SEXFS2` Debrid LRU cache.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CachedTorrent {
    /// Lowercase 40-char hex v1 info-hash (or truncated v2 wire hash).
    pub info_hash: String,
    pub name: String,
    pub total_bytes: u64,
    pub piece_length: u32,
    pub piece_count: u32,
    pub files: Vec<CachedFile>,
    /// Per-piece availability bitmap (`true` = verified piece on local cache).
    pub have_pieces: Vec<bool>,
    pub added_ms: u64,
    pub last_accessed_ms: u64,
    /// Pinned entries (e.g. active stream or promoted) are skipped by LRU eviction.
    pub pinned: bool,
    /// Relative path inside `--cache-dir` (e.g. `<info_hash>/<filename>`).
    pub storage_rel_path: Option<String>,
    /// True once promoted into Brootlite / `sex-media-srv` via `SEXFS2` CoW reflink.
    pub promoted_to_library: bool,
}

impl CachedTorrent {
    pub fn new_complete(
        info_hash: &str,
        name: &str,
        piece_length: u32,
        files: Vec<CachedFile>,
        now_ms: u64,
    ) -> Self {
        let total_bytes: u64 = files.iter().map(|f| f.bytes).sum();
        let pl = piece_length.max(16 * 1024) as u64;
        let piece_count = if total_bytes == 0 {
            1
        } else {
            total_bytes.div_ceil(pl) as u32
        };
        Self {
            info_hash: info_hash.to_ascii_lowercase(),
            name: name.to_string(),
            total_bytes,
            piece_length: pl as u32,
            piece_count,
            files,
            have_pieces: vec![true; piece_count as usize],
            added_ms: now_ms,
            last_accessed_ms: now_ms,
            pinned: false,
            storage_rel_path: None,
            promoted_to_library: false,
        }
    }

    pub fn new_empty(
        info_hash: &str,
        name: &str,
        piece_length: u32,
        files: Vec<CachedFile>,
        now_ms: u64,
    ) -> Self {
        let mut t = Self::new_complete(info_hash, name, piece_length, files, now_ms);
        t.have_pieces.fill(false);
        t
    }

    pub fn has_piece(&self, piece: u32) -> bool {
        self.have_pieces
            .get(piece as usize)
            .copied()
            .unwrap_or(false)
    }

    pub fn mark_piece(&mut self, piece: u32, have: bool) {
        if let Some(slot) = self.have_pieces.get_mut(piece as usize) {
            *slot = have;
        }
    }

    pub fn mark_all_pieces(&mut self, have: bool) {
        self.have_pieces.fill(have);
    }

    pub fn completed_pieces(&self) -> u32 {
        self.have_pieces.iter().filter(|&&b| b).count() as u32
    }

    pub fn is_complete(&self) -> bool {
        !self.have_pieces.is_empty() && self.have_pieces.iter().all(|&b| b)
    }

    pub fn progress_pct(&self) -> u8 {
        if self.have_pieces.is_empty() {
            return 0;
        }
        let done = self.completed_pieces() as u64;
        let total = self.have_pieces.len() as u64;
        ((done * 100) / total).min(100) as u8
    }

    pub fn cached_bytes(&self) -> u64 {
        if self.is_complete() {
            return self.total_bytes;
        }
        let approx = self.completed_pieces() as u64 * self.piece_length as u64;
        approx.min(self.total_bytes)
    }

    pub fn file_by_id(&self, file_id: u32) -> Option<&CachedFile> {
        self.files.iter().find(|f| f.id == file_id)
    }

    pub fn primary_video_file(&self) -> Option<&CachedFile> {
        self.files
            .iter()
            .filter(|f| f.selected)
            .max_by_key(|f| f.bytes)
            .or_else(|| self.files.iter().max_by_key(|f| f.bytes))
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EvictionRecord {
    pub info_hash: String,
    pub name: String,
    pub freed_bytes: u64,
    pub evicted_at_ms: u64,
}

/// LRU Debrid cache and byte-budget quota manager.
#[derive(Clone, Debug)]
pub struct DebridCache {
    pub max_bytes: u64,
    entries: BTreeMap<String, CachedTorrent>,
    eviction_log: Vec<EvictionRecord>,
}

impl DebridCache {
    pub fn new(max_bytes: u64) -> Self {
        Self {
            max_bytes,
            entries: BTreeMap::new(),
            eviction_log: Vec::new(),
        }
    }

    pub fn insert_or_update(&mut self, mut entry: CachedTorrent, now_ms: u64) -> Vec<EvictionRecord> {
        entry.info_hash = entry.info_hash.to_ascii_lowercase();
        entry.last_accessed_ms = now_ms;
        self.entries.insert(entry.info_hash.clone(), entry);
        self.enforce_quota(now_ms)
    }

    pub fn touch(&mut self, info_hash: &str, now_ms: u64) -> bool {
        let key = info_hash.to_ascii_lowercase();
        if let Some(entry) = self.entries.get_mut(&key) {
            entry.last_accessed_ms = now_ms;
            true
        } else {
            false
        }
    }

    pub fn get(&self, info_hash: &str) -> Option<&CachedTorrent> {
        self.entries.get(&info_hash.to_ascii_lowercase())
    }

    pub fn get_mut(&mut self, info_hash: &str) -> Option<&mut CachedTorrent> {
        self.entries.get_mut(&info_hash.to_ascii_lowercase())
    }

    pub fn remove(&mut self, info_hash: &str) -> Option<CachedTorrent> {
        self.entries.remove(&info_hash.to_ascii_lowercase())
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn iter(&self) -> impl Iterator<Item = (&String, &CachedTorrent)> {
        self.entries.iter()
    }

    pub fn used_bytes(&self) -> u64 {
        self.entries.values().map(|e| e.cached_bytes()).sum()
    }

    pub fn eviction_log(&self) -> &[EvictionRecord] {
        &self.eviction_log
    }

    /// Evicts least-recently-used unpinned entries until `used_bytes() <= max_bytes`.
    pub fn enforce_quota(&mut self, now_ms: u64) -> Vec<EvictionRecord> {
        let mut evicted = Vec::new();
        while self.used_bytes() > self.max_bytes {
            let candidate = self
                .entries
                .values()
                .filter(|e| !e.pinned)
                .min_by_key(|e| (e.last_accessed_ms, e.info_hash.clone()))
                .map(|e| e.info_hash.clone());
            let Some(hash) = candidate else {
                break;
            };
            if let Some(removed) = self.entries.remove(&hash) {
                let freed_bytes = removed.cached_bytes();
                let rec = EvictionRecord {
                    info_hash: removed.info_hash,
                    name: removed.name,
                    freed_bytes,
                    evicted_at_ms: now_ms,
                };
                self.eviction_log.push(rec.clone());
                evicted.push(rec);
            }
        }
        evicted
    }

    /// Returns instant-availability file entries for Real-Debrid `/instantAvailability`
    /// if the torrent is locally cached (or has completed pieces ready to stream).
    pub fn instant_files(&self, info_hash: &str) -> Option<Vec<&CachedFile>> {
        let entry = self.get(info_hash)?;
        if entry.files.is_empty() || entry.completed_pieces() == 0 {
            return None;
        }
        Some(entry.files.iter().collect())
    }

    /// Emits `DenimPowerHint::AggressiveIdle` whenever no streams or active swarms exist.
    pub fn denim_hint(&self, active_streams: usize, active_swarms: usize) -> DenimPowerHint {
        if active_streams > 0 {
            DenimPowerHint::ActiveStreaming
        } else if active_swarms > 0 {
            DenimPowerHint::BackgroundSwarm
        } else {
            DenimPowerHint::AggressiveIdle
        }
    }
}
