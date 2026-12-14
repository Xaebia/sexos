// SPDX-License-Identifier: GPL-3.0-only
//! `rqbit`-style Sequential Piece Streaming, HTTP `Range` (`206 Partial Content`)
//! planner, and zero-copy `FileLendRef` / `SEXFS2` CoW reflink promotion hook.
//!
//! Built directly on top of `sex_torrent::stream::{FileSpan, Planner}`:
//! - Prioritizes the first 4 MiB (head: MP4 `ftyp`/`moov`, MKV EBML/`SeekHead`)
//!   and last 2 MiB (tail: MP4 trailing `moov`, MKV `Cues`) so Brootlite seeks
//!   instantaneously without waiting for the full torrent.
//! - Maintains a sliding sequential read-ahead window that adapts to the current
//!   HTTP `Range` cursor and reacts immediately to seek jumps.
//! - Plans zero-copy `SEXFS2` CoW reflink promotions (`FileLendRef`) to promote a
//!   cached Debrid movie straight into Brootlite / `sex-media-srv`'s permanent
//!   library with zero extra disk writes.

use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;
use core::ops::Range;

use sex_torrent::stream::{FileSpan, Planner};

use crate::cache::CachedTorrent;

/// First 4 MiB of media file prioritized for container headers / front `moov` atom.
pub const HEAD_PRIORITY_BYTES: u64 = 4 * 1024 * 1024;
/// Last 2 MiB of media file prioritized for trailing MP4 `moov` / MKV `Cues`.
pub const TAIL_PRIORITY_BYTES: u64 = 2 * 1024 * 1024;
/// Default sliding sequential read-ahead window ahead of the active HTTP `Range` cursor.
pub const DEFAULT_READAHEAD_BYTES: u64 = 16 * 1024 * 1024;
/// Minimum jump distance from current cursor treated as an explicit player seek.
const SEEK_JUMP_THRESHOLD: u64 = 2 * 1024 * 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RangeError {
    Malformed,
    Unsatisfiable { total_length: u64 },
}

/// Inclusive HTTP byte range (`bytes=start-end`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ByteRange {
    pub start: u64,
    pub end: u64,
}

impl ByteRange {
    pub fn full(total_length: u64) -> Self {
        if total_length == 0 {
            Self { start: 0, end: 0 }
        } else {
            Self {
                start: 0,
                end: total_length - 1,
            }
        }
    }

    pub fn len(&self) -> u64 {
        if self.end < self.start {
            0
        } else {
            self.end - self.start + 1
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn content_range_header(&self, total_length: u64) -> String {
        format!("bytes {}-{}/{}", self.start, self.end, total_length)
    }
}

/// Pure `#![no_std]` HTTP `Range` header parser (RFC 9110 §14.1.2).
/// Supports `bytes=start-end`, `bytes=start-`, and suffix ranges `bytes=-suffix`.
pub fn parse_http_range(header: &str, total_length: u64) -> Result<ByteRange, RangeError> {
    if total_length == 0 {
        return Err(RangeError::Unsatisfiable { total_length: 0 });
    }
    let trimmed = header.trim();
    let spec = if trimmed.len() >= 6 && trimmed[..6].eq_ignore_ascii_case("bytes=") {
        &trimmed[6..]
    } else {
        return Err(RangeError::Malformed);
    };
    // Take the first range-spec if multiple are comma-separated.
    let first = spec.split(',').next().unwrap_or("").trim();
    let (start_s, end_s) = first.split_once('-').ok_or(RangeError::Malformed)?;
    let start_s = start_s.trim();
    let end_s = end_s.trim();

    if start_s.is_empty() {
        // Suffix range: `bytes=-N`
        let suffix: u64 = end_s.parse().map_err(|_| RangeError::Malformed)?;
        if suffix == 0 {
            return Err(RangeError::Unsatisfiable { total_length });
        }
        let start = total_length.saturating_sub(suffix);
        return Ok(ByteRange {
            start,
            end: total_length - 1,
        });
    }

    let start: u64 = start_s.parse().map_err(|_| RangeError::Malformed)?;
    if start >= total_length {
        return Err(RangeError::Unsatisfiable { total_length });
    }

    let end = if end_s.is_empty() {
        total_length - 1
    } else {
        let parsed_end: u64 = end_s.parse().map_err(|_| RangeError::Malformed)?;
        if parsed_end < start {
            return Err(RangeError::Malformed);
        }
        parsed_end.min(total_length - 1)
    };

    Ok(ByteRange { start, end })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum PiecePriority {
    HeadCritical = 0,
    TailCritical = 1,
    CursorImmediate = 2,
    SequentialWindow = 3,
    Background = 4,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PrioritizedPiece {
    pub piece: u32,
    pub priority: PiecePriority,
    pub deadline_ms: u64,
}

/// Result of planning an HTTP `GET`/`HEAD` byte-range request against a torrent file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RangePlan {
    pub status: u16,
    pub range: ByteRange,
    pub total_length: u64,
    pub content_range: Option<String>,
    pub content_type: &'static str,
    pub required_pieces: Range<u32>,
    pub ready_now: bool,
    pub missing_pieces: Vec<u32>,
}

/// Active sequential streaming session for one torrent file.
#[derive(Clone, Debug)]
pub struct StreamSession {
    pub stream_id: String,
    pub info_hash: String,
    pub file_id: u32,
    pub filename: String,
    pub span: FileSpan,
    pub planner: Planner,
    pub cursor: u64,
    pub readahead_bytes: u64,
    pub seek_count: u64,
    pub bytes_served: u64,
    pub last_active_ms: u64,
}

impl StreamSession {
    pub fn new(
        stream_id: &str,
        info_hash: &str,
        file_id: u32,
        filename: &str,
        file_offset: u64,
        file_length: u64,
        piece_length: u32,
        now_ms: u64,
    ) -> Self {
        let span = FileSpan {
            offset: file_offset,
            length: file_length,
            piece_length: piece_length.max(16 * 1024),
        };
        let planner = Planner::new(span, now_ms);
        Self {
            stream_id: stream_id.to_string(),
            info_hash: info_hash.to_ascii_lowercase(),
            file_id,
            filename: filename.to_string(),
            span,
            planner,
            cursor: 0,
            readahead_bytes: DEFAULT_READAHEAD_BYTES,
            seek_count: 0,
            bytes_served: 0,
            last_active_ms: now_ms,
        }
    }

    /// Plans an HTTP `200 OK` or `206 Partial Content` response, advancing the
    /// sequential cursor and recording seek jumps when the player jumps ahead/back.
    pub fn plan_http_range(
        &mut self,
        range_header: Option<&str>,
        have: &dyn Fn(u32) -> bool,
        now_ms: u64,
    ) -> Result<RangePlan, RangeError> {
        let total_length = self.span.length;
        let (status, range, content_range) = match range_header {
            Some(hdr) => {
                let r = parse_http_range(hdr, total_length)?;
                (206u16, r, Some(r.content_range_header(total_length)))
            }
            None => (200u16, ByteRange::full(total_length), None),
        };

        let delta = range.start.abs_diff(self.cursor);
        if delta >= SEEK_JUMP_THRESHOLD {
            self.seek_count = self.seek_count.saturating_add(1);
        }
        self.cursor = range.start;
        self.last_active_ms = now_ms;
        self.planner.set_position(range.start, 0, now_ms);

        let end_exclusive = range.end.saturating_add(1).min(total_length);
        let required_pieces = self.span.pieces(range.start, end_exclusive);
        let mut missing_pieces = Vec::new();
        for p in required_pieces.clone() {
            if !have(p) {
                missing_pieces.push(p);
            }
        }
        let ready_now = missing_pieces.is_empty();
        if ready_now {
            self.bytes_served = self.bytes_served.saturating_add(range.len());
        }

        Ok(RangePlan {
            status,
            range,
            total_length,
            content_range,
            content_type: mime_type_for_filename(&self.filename),
            required_pieces,
            ready_now,
            missing_pieces,
        })
    }

    /// Computes prioritized piece download order combining:
    /// 1. First 4 MiB (`HeadCritical`) for MP4 `moov` / MKV `SeekHead`
    /// 2. Last 2 MiB (`TailCritical`) for MP4 trailing `moov` / MKV `Cues`
    /// 3. Active cursor pieces (`CursorImmediate`)
    /// 4. Sliding sequential read-ahead window + `sex_torrent::stream::Planner` deadlines
    pub fn prioritized_pieces(&self, have: &dyn Fn(u32) -> bool) -> Vec<PrioritizedPiece> {
        let mut out: Vec<PrioritizedPiece> = Vec::new();
        let len = self.span.length;
        let now = self.last_active_ms;

        let mut push_piece = |piece: u32, priority: PiecePriority, deadline_ms: u64| {
            if have(piece) {
                return;
            }
            if let Some(existing) = out.iter_mut().find(|e| e.piece == piece) {
                if priority < existing.priority {
                    existing.priority = priority;
                }
                if deadline_ms < existing.deadline_ms {
                    existing.deadline_ms = deadline_ms;
                }
            } else {
                out.push(PrioritizedPiece {
                    piece,
                    priority,
                    deadline_ms,
                });
            }
        };

        // 1. Head 4 MiB
        for p in self.span.pieces(0, HEAD_PRIORITY_BYTES.min(len)) {
            push_piece(p, PiecePriority::HeadCritical, now);
        }

        // 2. Tail 2 MiB
        let tail_start = len.saturating_sub(TAIL_PRIORITY_BYTES);
        for p in self.span.pieces(tail_start, len) {
            push_piece(p, PiecePriority::TailCritical, now);
        }

        // 3. Immediate cursor piece(s)
        let cursor_end = self
            .cursor
            .saturating_add(self.span.piece_length as u64)
            .min(len);
        for p in self.span.pieces(self.cursor, cursor_end) {
            push_piece(p, PiecePriority::CursorImmediate, now);
        }

        // 4. Sliding sequential read-ahead window + sex-torrent Planner deadlines
        let window_end = self.cursor.saturating_add(self.readahead_bytes).min(len);
        for (idx, p) in self.span.pieces(self.cursor, window_end).enumerate() {
            let due = now.saturating_add((idx as u64) * 250);
            push_piece(p, PiecePriority::SequentialWindow, due);
        }
        for d in self.planner.deadlines(have) {
            push_piece(d.piece, PiecePriority::SequentialWindow, d.due);
        }

        out.sort_by_key(|p| (p.priority, p.deadline_ms, p.piece));
        out
    }

    /// Computes a fixed-bucket piece availability bar (0..=100 per bucket) for the WebUI.
    pub fn buffer_bitmap(&self, have: &dyn Fn(u32) -> bool, buckets: usize) -> Vec<u8> {
        let buckets = buckets.max(1);
        let pieces = self.span.pieces(0, self.span.length);
        let total = (pieces.end - pieces.start) as usize;
        if total == 0 {
            return alloc::vec![0; buckets];
        }
        let mut bar = Vec::with_capacity(buckets);
        for b in 0..buckets {
            let start = pieces.start as usize + (b * total) / buckets;
            let end = (pieces.start as usize + ((b + 1) * total) / buckets).max(start + 1);
            let mut present = 0usize;
            let mut count = 0usize;
            for p in start..end.min(pieces.end as usize) {
                count += 1;
                if have(p as u32) {
                    present += 1;
                }
            }
            let pct = if count == 0 {
                0
            } else {
                ((present * 100) / count) as u8
            };
            bar.push(pct);
        }
        bar
    }
}

/// Zero-copy `SEXFS2` CoW reflink descriptor (`FileLendRef`) used to lend or
/// promote a cached Debrid file into Brootlite / `sex-media-srv` with zero extra writes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FileLendRef {
    pub source_path: String,
    pub info_hash: String,
    pub file_id: u32,
    pub byte_offset: u64,
    pub byte_length: u64,
    pub cow_generation: u64,
}

/// Promotion plan returned when promoting a cached Debrid file into the permanent library.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LibraryPromotionPlan {
    pub lend_ref: FileLendRef,
    pub target_library_path: String,
    pub media_kind: String,
    pub zero_copy_reflink: bool,
    /// Guaranteed `0` bytes of extra disk writes via `SEXFS2` CoW reflink.
    pub extra_disk_bytes: u64,
}

/// Plans a zero-copy `SEXFS2` CoW reflink promotion from the Debrid cache into
/// Brootlite / `sex-media-srv`'s permanent media library.
pub fn plan_cow_promotion(
    cached: &CachedTorrent,
    file_id: u32,
    library_root: &str,
    media_kind: &str,
    cow_generation: u64,
) -> Result<LibraryPromotionPlan, &'static str> {
    let file = cached
        .file_by_id(file_id)
        .ok_or("file_id not found in cached torrent")?;
    let source_path = cached
        .storage_rel_path
        .clone()
        .unwrap_or_else(|| format!("{}/{}", cached.info_hash, file.filename()));
    let root = library_root.trim_end_matches('/');
    let kind_dir = if media_kind.eq_ignore_ascii_case("series") {
        "Series"
    } else {
        "Movies"
    };
    let target_library_path = format!("{}/{}/{}", root, kind_dir, file.filename());

    Ok(LibraryPromotionPlan {
        lend_ref: FileLendRef {
            source_path,
            info_hash: cached.info_hash.clone(),
            file_id,
            byte_offset: file.offset,
            byte_length: file.bytes,
            cow_generation,
        },
        target_library_path,
        media_kind: kind_dir.to_string(),
        zero_copy_reflink: true,
        extra_disk_bytes: 0,
    })
}

pub fn mime_type_for_filename(name: &str) -> &'static str {
    let lower = name.rsplit('.').next().unwrap_or("").to_ascii_lowercase();
    match lower.as_str() {
        "mkv" => "video/x-matroska",
        "mp4" | "m4v" => "video/mp4",
        "webm" => "video/webm",
        "avi" => "video/x-msvideo",
        "mov" => "video/quicktime",
        "ts" | "m2ts" => "video/mp2t",
        "mp3" => "audio/mpeg",
        "flac" => "audio/flac",
        "srt" => "application/x-subrip",
        "vtt" => "text/vtt",
        "ass" | "ssa" => "text/plain",
        _ => "application/octet-stream",
    }
}
