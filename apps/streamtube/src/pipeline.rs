// SPDX-License-Identifier: GPL-3.0-only
//! High-throughput, zero-stutter 4K60 playback pipeline primitives for Stream Tube.
//!
//! Re-exports the unified `sex-scanout-pacing` crate (`FramePacer`, `FrameRing`,
//! `SharedPresentGate`, `PlaybackTelemetry`, fast NV12/YUV->RGBA converters, and
//! `blit_contained_fast`) so Stream Tube, `qupid-player`, Qupid, and Kaleidoscope
//! share a single decode -> frame queue -> scanout pacing -> present path.

#![allow(dead_code)]

use alloc::vec::Vec;
pub use sex_scanout_pacing::{
    blit_contained_fast, downscale_2x2_bgr0, nv12_downscale_2x2_to_pixel, nv12_to_bgr0_fast,
    nv12_to_pixel_reference, nv12_to_rgba_fast, yuv420p_downscale_2x2_to_bgr0,
    yuv420p_to_bgr0_fast, FramePacer, FrameRing, FrameSlot, HwDecodeBackend, HwDecodeProbe,
    PaceDecision, PlaybackTelemetry, PresentAction, SharedPresentGate, DEFAULT_FRAME_PERIOD_US,
    MAX_SKIP_GAP_US,
};

/// 512 KiB HTTP Range pieces: halves round-trip overhead vs 256 KiB for 4K60 streams.
pub const STREAM_PIECE: u64 = 512 * 1024;
/// 48 MiB read-ahead cache: holds ~8-12 seconds of 4K60 (30-45 Mbps) video.
pub const STREAM_CACHE_BYTES: usize = 48 * 1024 * 1024;
/// 24 MiB prefetch window: keeps 4-6 seconds ahead of the decoder so Wi-Fi jitter
/// never starves mid-GOP.
pub const STREAM_PREFETCH_BYTES: u64 = 24 * 1024 * 1024;

/// Legacy 5-byte `settings` configuration persisted on upgraded Stream Tube machines.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StreamTubeSettings {
    pub sponsorblock: bool,
    pub dearrow: bool,
    pub audio_only: bool,
    pub quality: u16,
    pub high_resolution: bool,
}

impl StreamTubeSettings {
    pub const QUALITY_LADDER: [u16; 7] = [240, 360, 480, 720, 1080, 1440, 2160];

    /// Parse Stream Tube's existing 5-byte `settings` file without migration or breakage.
    pub fn parse_legacy(bytes: &[u8]) -> Self {
        let len = bytes.len();
        let quality = bytes
            .get(3)
            .and_then(|&b| Self::QUALITY_LADDER.get(b.wrapping_sub(b'0') as usize))
            .copied()
            .unwrap_or(1080);
        Self {
            sponsorblock: len >= 2 && bytes[0] == b'1',
            dearrow: len >= 2 && bytes[1] == b'1',
            audio_only: len >= 3 && bytes[2] == b'1',
            quality,
            high_resolution: len >= 5 && bytes[4] == b'1',
        }
    }
}

/// A downloaded byte range in [`ChunkCache`].
pub struct CachedChunk {
    pub start: u64,
    pub bytes: Vec<u8>,
}

impl CachedChunk {
    #[inline]
    pub fn end(&self) -> u64 {
        self.start + self.bytes.len() as u64
    }
}

/// Sorted `O(log N)` read-ahead byte cache supporting pipelined Range downloads.
pub struct ChunkCache {
    pieces: Vec<CachedChunk>,
    bytes: usize,
    max_bytes: usize,
    piece_size: u64,
    prefetch_bytes: u64,
    pub total: Option<u64>,
    pub hint: u64,
    pub wanted: Option<u64>,
    pub live: bool,
    pub short: bool,
}

impl ChunkCache {
    pub fn new(live: bool, total: Option<u64>) -> Self {
        Self::with_limits(
            live,
            total,
            STREAM_CACHE_BYTES,
            STREAM_PIECE,
            STREAM_PREFETCH_BYTES,
        )
    }

    pub fn with_limits(
        live: bool,
        total: Option<u64>,
        max_bytes: usize,
        piece_size: u64,
        prefetch_bytes: u64,
    ) -> Self {
        Self {
            pieces: Vec::with_capacity(128),
            bytes: 0,
            max_bytes,
            piece_size: piece_size.max(4096),
            prefetch_bytes,
            total,
            hint: 0,
            wanted: Some(0),
            live,
            short: false,
        }
    }

    pub fn cached_bytes(&self) -> usize {
        self.bytes
    }

    pub fn piece_size(&self) -> u64 {
        self.piece_size
    }

    /// Binary-search lookup for the chunk containing `at` in `O(log N)`.
    pub fn find(&self, at: u64) -> Option<&CachedChunk> {
        let idx = match self.pieces.binary_search_by_key(&at, |c| c.start) {
            Ok(i) => i,
            Err(0) => return None,
            Err(i) => i - 1,
        };
        let chunk = &self.pieces[idx];
        (chunk.start <= at && at < chunk.end()).then_some(chunk)
    }

    /// Contiguous cached byte frontier starting from `at` in `O(log N + k)`.
    pub fn reach(&self, at: u64) -> u64 {
        let mut idx = match self.pieces.binary_search_by_key(&at, |c| c.start) {
            Ok(i) => i,
            Err(0) => return at,
            Err(i) => i - 1,
        };
        let mut end = at;
        while idx < self.pieces.len() {
            let chunk = &self.pieces[idx];
            if chunk.start <= end && end < chunk.end() {
                end = chunk.end();
                idx += 1;
            } else if chunk.start < end {
                idx += 1;
            } else {
                break;
            }
        }
        end
    }

    pub fn want(&mut self, at: u64) {
        if self.total.is_none_or(|total| at < total) {
            self.wanted = Some(at);
        }
    }

    /// Inserts a downloaded range while keeping `pieces` sorted by `start`.
    pub fn insert(&mut self, start: u64, bytes: Vec<u8>) {
        if bytes.is_empty() {
            return;
        }
        match self.pieces.binary_search_by_key(&start, |c| c.start) {
            Ok(idx) => {
                self.bytes -= self.pieces[idx].bytes.len();
                self.bytes += bytes.len();
                self.pieces[idx].bytes = bytes;
            }
            Err(idx) => {
                self.bytes += bytes.len();
                self.pieces.insert(idx, CachedChunk { start, bytes });
            }
        }
        while self.bytes > self.max_bytes && self.pieces.len() > 2 {
            // Keep the container header (start == 0) and the pieces closest to `hint`.
            let furthest = self
                .pieces
                .iter()
                .enumerate()
                .filter(|(_, chunk)| chunk.start != 0 && chunk.start != start)
                .max_by_key(|(_, chunk)| chunk.start.abs_diff(self.hint))
                .map(|(index, _)| index)
                .unwrap_or(0);
            self.bytes -= self.pieces.remove(furthest).bytes.len();
        }
    }

    /// Returns the next byte offset to fetch, skipping any offsets already covered by `in_flight`.
    pub fn next_needed(&mut self, in_flight: &[u64]) -> Option<u64> {
        let is_in_flight = |offset: u64| {
            in_flight
                .iter()
                .any(|&f| offset >= f && offset < f.saturating_add(self.piece_size))
        };

        if let Some(at) = self.wanted.take() {
            let start = if self.live {
                at
            } else {
                at / self.piece_size * self.piece_size
            };
            if self.find(at).is_none()
                && !is_in_flight(start)
                && self.total.is_none_or(|total| start < total)
            {
                return Some(start);
            }
        }

        let mut cursor = self.reach(self.hint);
        let limit = self.hint.saturating_add(self.prefetch_bytes);
        while cursor < limit && self.total.is_none_or(|total| cursor < total) {
            let aligned = if self.live {
                cursor
            } else {
                cursor / self.piece_size * self.piece_size
            };
            if self.find(cursor).is_none() && !is_in_flight(aligned) {
                return Some(aligned);
            }
            let next = aligned.saturating_add(self.piece_size);
            if next <= cursor {
                break;
            }
            cursor = self.reach(next);
        }
        None
    }

    /// Convenience single-request variant.
    pub fn needed(&mut self) -> Option<u64> {
        self.next_needed(&[])
    }
}
