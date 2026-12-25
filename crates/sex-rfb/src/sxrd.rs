// SPDX-License-Identifier: GPL-3.0-only
//! Native SexOS `SXRD` (delta-XOR + RLE tile framebuffer) and `SXIN` (24-byte
//! low-latency input) remote desktop transport (`#![no_std]` + `alloc`).
//!
//! Wire-compatible with SexOS Tether / X9 remote display (`tether_screen.rs` /
//! `remote_display.rs`) and canonical `SXP9` stream framing (`x9_proto.rs`):
//! - **Display (`SXRD`)**: 20-byte little-endian [`DamageFrameHeader`] followed
//!   by `tile_count` tile records (`tx`, `ty`, `payload_len`, RLE-encoded
//!   RGBA8888 pixels). Keyframes write directly; delta frames XOR-apply against
//!   the previous RGBA8888 framebuffer and blit only dirty tiles into
//!   [`Framebuffer`] (`0x00RRGGBB`).
//! - **Input (`SXIN`)**: fixed 24-byte little-endian header with an 8-bit
//!   FNV-1a integrity byte (plus optional UTF-8 payload for `TextUtf8`).
//! - **Multiplexing (`SXP9`)**: optional 32-byte little-endian `SXP9` envelope
//!   with 64-bit FNV-1a checksum carrying `SXRD` on [`STREAM_DISPLAY`] (`3`)
//!   and `SXIN` on [`STREAM_INPUT`] (`1`).

use crate::{Framebuffer, Rect, MAX_SIDE};
use alloc::collections::VecDeque;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

/// Default TCP port for native SexOS X9 / Tether `SXRD` peers.
pub const DEFAULT_PORT: u16 = 7178;

/// Wire magic for remote display damage frames (`"SXRD"`).
pub const DISPLAY_MAGIC: [u8; 4] = *b"SXRD";
/// Wire version for remote display damage frames.
pub const DISPLAY_VERSION: u16 = 1;
/// Exact byte length of [`DamageFrameHeader`].
pub const DAMAGE_HEADER_LEN: usize = 20;
/// Exact byte length of each tile record header (`tx: u16, ty: u16, payload_len: u32`).
pub const TILE_RECORD_HEADER_LEN: usize = 8;

/// Frame flag: keyframe (pixels overwrite target instead of delta-XOR).
pub const DISPLAY_FLAG_KEYFRAME: u8 = 1 << 0;
/// Frame flag: payload tiles are delta-XORed against previous frame.
pub const DISPLAY_FLAG_DELTA_XOR: u8 = 1 << 1;
/// Frame flag: frame accompanies an `SXUI` presentation overlay.
pub const DISPLAY_FLAG_SXUI_OVERLAY: u8 = 1 << 2;
/// Mask of all defined `SXRD` header flags.
pub const DISPLAY_ALLOWED_FLAGS: u8 =
    DISPLAY_FLAG_KEYFRAME | DISPLAY_FLAG_DELTA_XOR | DISPLAY_FLAG_SXUI_OVERLAY;

/// Wire magic for remote pointer/keyboard input events (`"SXIN"`).
pub const INPUT_MAGIC: [u8; 4] = *b"SXIN";
/// Wire version for remote input events.
pub const INPUT_VERSION: u8 = 1;
/// Exact fixed header length of an encoded [`RemoteInputEvent`].
pub const INPUT_EVENT_HEADER_LEN: usize = 24;
/// Maximum UTF-8 bytes carried in a single `TextUtf8` input event.
pub const MAX_INPUT_TEXT_BYTES: usize = 256;

/// Canonical `SXP9` frame magic bytes (`"SXP9"`).
pub const SXP_MAGIC: [u8; 4] = *b"SXP9";
/// Current `SXP9` wire protocol version.
pub const SXP_VERSION: u16 = 1;
/// Exact encoded byte size of [`Sxp9Header`].
pub const SXP_HEADER_LEN: usize = 32;

/// `SXP9` flag: payload is a compound batch.
pub const SXP_FLAG_COMPOUND: u16 = 1 << 0;
/// `SXP9` flag: frame is a response.
pub const SXP_FLAG_RESPONSE: u16 = 1 << 1;
/// `SXP9` flag: PKU handoff hint.
pub const SXP_FLAG_PKU_HANDOFF: u16 = 1 << 2;
/// `SXP9` flag: server-initiated stream push.
pub const SXP_FLAG_STREAM_PUSH: u16 = 1 << 3;
/// `SXP9` flag: payload is AEAD-encrypted.
pub const SXP_FLAG_ENCRYPTED: u16 = 1 << 4;
/// `SXP9` flag: payload is compressed.
pub const SXP_FLAG_COMPRESSED: u16 = 1 << 5;
/// Mask of all known `SXP9` frame flags.
pub const SXP_KNOWN_FLAGS: u16 = SXP_FLAG_COMPOUND
    | SXP_FLAG_RESPONSE
    | SXP_FLAG_PKU_HANDOFF
    | SXP_FLAG_STREAM_PUSH
    | SXP_FLAG_ENCRYPTED
    | SXP_FLAG_COMPRESSED;

/// Canonical `SXP9` stream ID for fabric session control frames.
pub const STREAM_CONTROL: u32 = 0;
/// Canonical `SXP9` stream ID for `SXIN` remote input frames (QoS Tier 0).
pub const STREAM_INPUT: u32 = 1;
/// Canonical `SXP9` stream ID for `XA` remote audio frames (QoS Tier 1).
pub const STREAM_AUDIO: u32 = 2;
/// Canonical `SXP9` stream ID for `SXRD` tile display frames (QoS Tier 2).
pub const STREAM_DISPLAY: u32 = 3;

/// Maximum permitted `SXRD` or `SXP9` frame size (16 MiB) to bound memory usage.
pub const MAX_FRAME_BYTES: usize = 16 * 1024 * 1024;

/// 64-bit FNV-1a offset basis.
pub const FNV1A64_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
/// 64-bit FNV-1a prime.
pub const FNV1A64_PRIME: u64 = 0x0000_0100_0000_01b3;

const _: () = assert!(DAMAGE_HEADER_LEN == 20);
const _: () = assert!(TILE_RECORD_HEADER_LEN == 8);
const _: () = assert!(INPUT_EVENT_HEADER_LEN == 24);
const _: () = assert!(SXP_HEADER_LEN == 32);

/// Computes incremental 64-bit FNV-1a over `bytes` starting from `state`.
#[inline]
pub const fn fnv1a64_update(mut state: u64, bytes: &[u8]) -> u64 {
    let mut i = 0;
    while i < bytes.len() {
        state ^= bytes[i] as u64;
        state = state.wrapping_mul(FNV1A64_PRIME);
        i += 1;
    }
    state
}

/// Computes 64-bit FNV-1a over `bytes`.
#[inline]
pub const fn fnv1a64(bytes: &[u8]) -> u64 {
    fnv1a64_update(FNV1A64_OFFSET, bytes)
}

/// Errors returned by the zero-panic `SXRD` / `SXIN` / `SXP9` codecs and client.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SxrdError {
    Truncated,
    BufferTooSmall,
    InvalidMagic,
    UnsupportedVersion(u16),
    InvalidFlags(u16),
    NonZeroReserved,
    InvalidTileSize(u8),
    InvalidDimensions,
    TooLarge,
    BufferLengthMismatch,
    TileOutOfBounds,
    CorruptRleStream,
    InvalidInputKind(u8),
    InvalidUtf8,
    ChecksumMismatch,
    LengthOverflow,
    FrameTooLarge(usize),
    DeltaWithoutKeyframe,
    UnexpectedLegacyRfb,
}

/// Supported dirty-tile grid dimensions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum TileSize {
    Tile16 = 16,
    Tile32 = 32,
}

impl TileSize {
    #[inline]
    pub const fn pixels(self) -> usize {
        self as usize
    }

    #[inline]
    pub const fn from_u8(raw: u8) -> Result<Self, SxrdError> {
        match raw {
            16 => Ok(Self::Tile16),
            32 => Ok(Self::Tile32),
            other => Err(SxrdError::InvalidTileSize(other)),
        }
    }
}

/// A dirty tile decoded from an `SXRD` frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DirtyTile {
    pub tx: u16,
    pub ty: u16,
    pub x: u16,
    pub y: u16,
    pub width: u16,
    pub height: u16,
}

impl DirtyTile {
    #[inline]
    pub const fn rect(self) -> Rect {
        Rect {
            x: self.x,
            y: self.y,
            w: self.width,
            h: self.height,
        }
    }
}

#[inline]
fn validate_dimensions(width: u16, height: u16) -> Result<(), SxrdError> {
    if width == 0 || height == 0 {
        return Err(SxrdError::InvalidDimensions);
    }
    if (width as usize) > MAX_SIDE || (height as usize) > MAX_SIDE {
        return Err(SxrdError::TooLarge);
    }
    Ok(())
}

/// Exact RGBA8888 byte length for a `width` by `height` framebuffer.
#[inline]
pub fn framebuffer_byte_len(width: u16, height: u16) -> Result<usize, SxrdError> {
    validate_dimensions(width, height)?;
    (width as usize)
        .checked_mul(height as usize)
        .and_then(|px| px.checked_mul(4))
        .ok_or(SxrdError::LengthOverflow)
}

/// Computes the bounding [`Rect`] covering all `tiles`, or `None` when empty.
pub fn bounding_rect(tiles: &[DirtyTile]) -> Option<Rect> {
    let first = tiles.first()?;
    let mut area = first.rect();
    for tile in &tiles[1..] {
        area = area.union(tile.rect());
    }
    Some(area)
}

#[inline]
fn quality_channel_mask(quality_level: u8) -> u8 {
    match quality_level {
        90..=100 => 0xFF,
        70..=89 => 0xFE,
        45..=69 => 0xFC,
        20..=44 => 0xF8,
        _ => 0xF0,
    }
}

#[inline]
fn quantize_rgba(px: [u8; 4], mask: u8) -> [u8; 4] {
    if mask == 0xFF {
        px
    } else {
        [px[0] & mask, px[1] & mask, px[2] & mask, px[3]]
    }
}

/// Run-length encodes packed RGBA8888 pixel bytes (4 bytes per pixel).
///
/// Control byte encoding:
/// - High bit set (`0x80 | (run - 1)`): repeat the following 4-byte pixel `run` times (`1..=128`).
/// - High bit clear (`lit_len - 1`): copy `lit_len` literal 4-byte pixels (`1..=128`).
pub fn rle_encode_rgba(pixels: &[u8], out: &mut Vec<u8>) -> Result<(), SxrdError> {
    if pixels.len() % 4 != 0 {
        return Err(SxrdError::BufferLengthMismatch);
    }
    let count = pixels.len() / 4;
    let mut i = 0usize;
    while i < count {
        let cur = &pixels[i * 4..(i + 1) * 4];
        let mut run = 1usize;
        while i + run < count && run < 128 && &pixels[(i + run) * 4..(i + run + 1) * 4] == cur {
            run += 1;
        }
        if run >= 2 {
            out.push(0x80 | ((run - 1) as u8));
            out.extend_from_slice(cur);
            i += run;
        } else {
            let start = i;
            i += 1;
            while i < count && (i - start) < 128 {
                if i + 1 < count
                    && pixels[i * 4..(i + 1) * 4] == pixels[(i + 1) * 4..(i + 2) * 4]
                {
                    break;
                }
                i += 1;
            }
            let lit_len = i - start;
            out.push((lit_len - 1) as u8);
            out.extend_from_slice(&pixels[start * 4..i * 4]);
        }
    }
    Ok(())
}

/// Decodes an RLE-encoded RGBA8888 tile payload into `out`, validating that
/// exactly `expected_pixels` 4-byte pixels are produced.
pub fn rle_decode_rgba(
    encoded: &[u8],
    expected_pixels: usize,
    out: &mut Vec<u8>,
) -> Result<(), SxrdError> {
    out.clear();
    let expected_bytes = expected_pixels
        .checked_mul(4)
        .ok_or(SxrdError::LengthOverflow)?;
    if expected_bytes > MAX_FRAME_BYTES {
        return Err(SxrdError::FrameTooLarge(expected_bytes));
    }
    // Every RLE token takes at least 5 bytes on the wire and expands to at most 128 pixels (512 bytes).
    let wire_cap = (encoded.len() / 5).saturating_mul(512);
    let initial_cap = expected_bytes.min(wire_cap);
    out.try_reserve(initial_cap)
        .map_err(|_| SxrdError::LengthOverflow)?;

    let mut cursor = 0usize;
    let mut produced = 0usize;
    if expected_bytes <= wire_cap {
        // Valid-size fast path: allocate/resize once and fill via slice writes without per-token Vec checks.
        out.resize(expected_bytes, 0);
        let mut out_pos = 0usize;
        while cursor < encoded.len() {
            let ctrl = encoded[cursor];
            cursor += 1;
            let run = ((ctrl & 0x7F) as usize) + 1;
            if produced
                .checked_add(run)
                .is_none_or(|n| n > expected_pixels)
            {
                out.clear();
                return Err(SxrdError::CorruptRleStream);
            }
            let bytes = run * 4;
            let dst = &mut out[out_pos..out_pos + bytes];
            if (ctrl & 0x80) != 0 {
                if encoded.len().saturating_sub(cursor) < 4 {
                    out.clear();
                    return Err(SxrdError::Truncated);
                }
                let px = [
                    encoded[cursor],
                    encoded[cursor + 1],
                    encoded[cursor + 2],
                    encoded[cursor + 3],
                ];
                cursor += 4;
                if run <= 4 {
                    for chunk in dst.chunks_exact_mut(4) {
                        chunk.copy_from_slice(&px);
                    }
                } else {
                    let pat = [
                        px[0], px[1], px[2], px[3], px[0], px[1], px[2], px[3],
                        px[0], px[1], px[2], px[3], px[0], px[1], px[2], px[3],
                    ];
                    let mut chunks = dst.chunks_exact_mut(16);
                    for chunk in chunks.by_ref() {
                        chunk.copy_from_slice(&pat);
                    }
                    for chunk in chunks.into_remainder().chunks_exact_mut(4) {
                        chunk.copy_from_slice(&px);
                    }
                }
            } else {
                if encoded.len().saturating_sub(cursor) < bytes {
                    out.clear();
                    return Err(SxrdError::Truncated);
                }
                dst.copy_from_slice(&encoded[cursor..cursor + bytes]);
                cursor += bytes;
            }
            out_pos += bytes;
            produced += run;
        }
        if produced != expected_pixels {
            out.clear();
            return Err(SxrdError::CorruptRleStream);
        }
        return Ok(());
    }

    while cursor < encoded.len() {
        let ctrl = encoded[cursor];
        cursor += 1;
        let run = ((ctrl & 0x7F) as usize) + 1;
        if produced
            .checked_add(run)
            .is_none_or(|n| n > expected_pixels)
        {
            out.clear();
            return Err(SxrdError::CorruptRleStream);
        }
        let bytes = run * 4;
        if out.capacity() - out.len() < bytes {
            if out.try_reserve(bytes).is_err() {
                out.clear();
                return Err(SxrdError::LengthOverflow);
            }
        }
        if (ctrl & 0x80) != 0 {
            if encoded.len().saturating_sub(cursor) < 4 {
                out.clear();
                return Err(SxrdError::Truncated);
            }
            let px = [
                encoded[cursor],
                encoded[cursor + 1],
                encoded[cursor + 2],
                encoded[cursor + 3],
            ];
            cursor += 4;
            let start = out.len();
            out.resize(start + bytes, 0);
            for chunk in out[start..start + bytes].chunks_exact_mut(4) {
                chunk.copy_from_slice(&px);
            }
        } else {
            if encoded.len().saturating_sub(cursor) < bytes {
                out.clear();
                return Err(SxrdError::Truncated);
            }
            out.extend_from_slice(&encoded[cursor..cursor + bytes]);
            cursor += bytes;
        }
        produced += run;
    }

    if produced != expected_pixels {
        out.clear();
        return Err(SxrdError::CorruptRleStream);
    }
    Ok(())
}

fn validate_rle_rgba(encoded: &[u8], expected_pixels: usize) -> Result<(), SxrdError> {
    let expected_bytes = expected_pixels
        .checked_mul(4)
        .ok_or(SxrdError::LengthOverflow)?;
    if expected_bytes > MAX_FRAME_BYTES {
        return Err(SxrdError::FrameTooLarge(expected_bytes));
    }
    let mut cursor = 0usize;
    let mut produced = 0usize;
    while cursor < encoded.len() {
        let ctrl = encoded[cursor];
        cursor += 1;
        let run = ((ctrl & 0x7F) as usize) + 1;
        if produced
            .checked_add(run)
            .is_none_or(|n| n > expected_pixels)
        {
            return Err(SxrdError::CorruptRleStream);
        }
        if (ctrl & 0x80) != 0 {
            if encoded.len().saturating_sub(cursor) < 4 {
                return Err(SxrdError::Truncated);
            }
            cursor += 4;
        } else {
            let bytes = run * 4;
            if encoded.len().saturating_sub(cursor) < bytes {
                return Err(SxrdError::Truncated);
            }
            cursor += bytes;
        }
        produced += run;
    }
    if produced != expected_pixels {
        return Err(SxrdError::CorruptRleStream);
    }
    Ok(())
}

/// 20-byte little-endian `SXRD` damage frame header.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DamageFrameHeader {
    pub magic: [u8; 4],
    pub version: u16,
    pub flags: u8,
    pub tile_size: TileSize,
    pub frame_width: u16,
    pub frame_height: u16,
    pub frame_seq: u32,
    pub tile_count: u16,
    pub quality_level: u8,
    pub reserved: u8,
}

impl DamageFrameHeader {
    pub fn encode(&self, out: &mut [u8]) -> Result<usize, SxrdError> {
        if out.len() < DAMAGE_HEADER_LEN {
            return Err(SxrdError::BufferTooSmall);
        }
        if self.magic != DISPLAY_MAGIC {
            return Err(SxrdError::InvalidMagic);
        }
        if self.version != DISPLAY_VERSION {
            return Err(SxrdError::UnsupportedVersion(self.version));
        }
        if (self.flags & !DISPLAY_ALLOWED_FLAGS) != 0 {
            return Err(SxrdError::InvalidFlags(self.flags as u16));
        }
        if self.reserved != 0 {
            return Err(SxrdError::NonZeroReserved);
        }
        validate_dimensions(self.frame_width, self.frame_height)?;

        out[0..4].copy_from_slice(&self.magic);
        out[4..6].copy_from_slice(&self.version.to_le_bytes());
        out[6] = self.flags;
        out[7] = self.tile_size as u8;
        out[8..10].copy_from_slice(&self.frame_width.to_le_bytes());
        out[10..12].copy_from_slice(&self.frame_height.to_le_bytes());
        out[12..16].copy_from_slice(&self.frame_seq.to_le_bytes());
        out[16..18].copy_from_slice(&self.tile_count.to_le_bytes());
        out[18] = self.quality_level;
        out[19] = self.reserved;
        Ok(DAMAGE_HEADER_LEN)
    }

    pub fn decode(buf: &[u8]) -> Result<Self, SxrdError> {
        if buf.len() < DAMAGE_HEADER_LEN {
            return Err(SxrdError::Truncated);
        }
        let magic = [buf[0], buf[1], buf[2], buf[3]];
        if magic != DISPLAY_MAGIC {
            return Err(SxrdError::InvalidMagic);
        }
        let version = u16::from_le_bytes([buf[4], buf[5]]);
        if version != DISPLAY_VERSION {
            return Err(SxrdError::UnsupportedVersion(version));
        }
        let flags = buf[6];
        if (flags & !DISPLAY_ALLOWED_FLAGS) != 0 {
            return Err(SxrdError::InvalidFlags(flags as u16));
        }
        let tile_size = TileSize::from_u8(buf[7])?;
        let frame_width = u16::from_le_bytes([buf[8], buf[9]]);
        let frame_height = u16::from_le_bytes([buf[10], buf[11]]);
        validate_dimensions(frame_width, frame_height)?;
        let frame_seq = u32::from_le_bytes([buf[12], buf[13], buf[14], buf[15]]);
        let tile_count = u16::from_le_bytes([buf[16], buf[17]]);
        let quality_level = buf[18];
        let reserved = buf[19];
        if reserved != 0 {
            return Err(SxrdError::NonZeroReserved);
        }
        Ok(Self {
            magic,
            version,
            flags,
            tile_size,
            frame_width,
            frame_height,
            frame_seq,
            tile_count,
            quality_level,
            reserved,
        })
    }
}

/// Summary of a decoded `SXRD` damage frame.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DecodedDamageFrame {
    pub frame_seq: u32,
    pub keyframe: bool,
    pub sxui_overlay: bool,
    pub tile_size: TileSize,
    pub quality_level: u8,
    pub dirty_tiles: Vec<DirtyTile>,
    pub bounding_rect: Option<Rect>,
}

fn tile_differs(
    prev: &[u8],
    curr: &[u8],
    stride_px: usize,
    x0: usize,
    y0: usize,
    tw: usize,
    th: usize,
) -> bool {
    let row_bytes = tw * 4;
    for row in 0..th {
        let off = ((y0 + row) * stride_px + x0) * 4;
        if prev[off..off + row_bytes] != curr[off..off + row_bytes] {
            return true;
        }
    }
    false
}

/// Detects dirty tiles between `prev_rgba` (`None` = all tiles dirty) and `curr_rgba`.
pub fn detect_dirty_tiles(
    prev_rgba: Option<&[u8]>,
    curr_rgba: &[u8],
    width: u16,
    height: u16,
    tile_size: TileSize,
) -> Result<Vec<DirtyTile>, SxrdError> {
    let expected = framebuffer_byte_len(width, height)?;
    if curr_rgba.len() != expected {
        return Err(SxrdError::BufferLengthMismatch);
    }
    if let Some(prev) = prev_rgba {
        if prev.len() != expected {
            return Err(SxrdError::BufferLengthMismatch);
        }
    }

    let ts = tile_size.pixels();
    let w = width as usize;
    let h = height as usize;
    let tiles_x = w.div_ceil(ts);
    let tiles_y = h.div_ceil(ts);
    let mut dirty = Vec::new();

    for ty in 0..tiles_y {
        let y0 = ty * ts;
        let th = (h - y0).min(ts);
        for tx in 0..tiles_x {
            let x0 = tx * ts;
            let tw = (w - x0).min(ts);
            let is_dirty = match prev_rgba {
                None => true,
                Some(prev) => tile_differs(prev, curr_rgba, w, x0, y0, tw, th),
            };
            if is_dirty {
                dirty.push(DirtyTile {
                    tx: tx as u16,
                    ty: ty as u16,
                    x: x0 as u16,
                    y: y0 as u16,
                    width: tw as u16,
                    height: th as u16,
                });
            }
        }
    }
    Ok(dirty)
}

/// Encodes an `SXRD` damage frame (keyframe when `prev_rgba` is `None`,
/// delta-XOR when `Some`). Lossless at `quality_level` `90..=100`.
pub fn encode_damage_frame(
    prev_rgba: Option<&[u8]>,
    curr_rgba: &[u8],
    width: u16,
    height: u16,
    tile_size: TileSize,
    frame_seq: u32,
    quality_level: u8,
) -> Result<Vec<u8>, SxrdError> {
    let dirty = detect_dirty_tiles(prev_rgba, curr_rgba, width, height, tile_size)?;
    if dirty.len() > u16::MAX as usize {
        return Err(SxrdError::LengthOverflow);
    }

    let keyframe = prev_rgba.is_none();
    let flags = if keyframe {
        DISPLAY_FLAG_KEYFRAME
    } else {
        DISPLAY_FLAG_DELTA_XOR
    };
    let clamped_q = quality_level.min(100);
    let mask = quality_channel_mask(clamped_q);

    let header = DamageFrameHeader {
        magic: DISPLAY_MAGIC,
        version: DISPLAY_VERSION,
        flags,
        tile_size,
        frame_width: width,
        frame_height: height,
        frame_seq,
        tile_count: dirty.len() as u16,
        quality_level: clamped_q,
        reserved: 0,
    };

    let mut out = vec![0u8; DAMAGE_HEADER_LEN];
    header.encode(&mut out[..DAMAGE_HEADER_LEN])?;

    let w = width as usize;
    let mut tile_buf = Vec::new();
    let mut rle_buf = Vec::new();

    for tile in &dirty {
        let tw = tile.width as usize;
        let th = tile.height as usize;
        let x0 = tile.x as usize;
        let y0 = tile.y as usize;
        tile_buf.clear();
        tile_buf.reserve(tw * th * 4);

        for row in 0..th {
            let row_off = ((y0 + row) * w + x0) * 4;
            for col in 0..tw {
                let off = row_off + col * 4;
                let c = quantize_rgba(
                    [
                        curr_rgba[off],
                        curr_rgba[off + 1],
                        curr_rgba[off + 2],
                        curr_rgba[off + 3],
                    ],
                    mask,
                );
                if let Some(prev) = prev_rgba {
                    tile_buf.push(c[0] ^ prev[off]);
                    tile_buf.push(c[1] ^ prev[off + 1]);
                    tile_buf.push(c[2] ^ prev[off + 2]);
                    tile_buf.push(c[3] ^ prev[off + 3]);
                } else {
                    tile_buf.extend_from_slice(&c);
                }
            }
        }

        rle_buf.clear();
        rle_encode_rgba(&tile_buf, &mut rle_buf)?;
        let payload_len = u32::try_from(rle_buf.len()).map_err(|_| SxrdError::LengthOverflow)?;

        out.extend_from_slice(&tile.tx.to_le_bytes());
        out.extend_from_slice(&tile.ty.to_le_bytes());
        out.extend_from_slice(&payload_len.to_le_bytes());
        out.extend_from_slice(&rle_buf);
    }

    Ok(out)
}

/// Blits a single rectangle `(x, y, w, h)` from an RGBA8888 framebuffer (`rgba`,
/// stride `fb.width`) into `fb` (`0x00RRGGBB` `u32` pixels).
pub fn blit_rgba_rect_to_fb(
    rgba: &[u8],
    fb: &mut Framebuffer,
    x: usize,
    y: usize,
    w: usize,
    h: usize,
) -> Result<(), SxrdError> {
    let expected = fb
        .width
        .checked_mul(fb.height)
        .and_then(|px| px.checked_mul(4))
        .ok_or(SxrdError::LengthOverflow)?;
    if rgba.len() != expected || fb.pixels.len() != fb.width * fb.height {
        return Err(SxrdError::BufferLengthMismatch);
    }
    if !fb.contains(x, y, w, h) {
        return Err(SxrdError::TileOutOfBounds);
    }
    let stride = fb.width;
    for row in 0..h {
        let src_row = ((y + row) * stride + x) * 4;
        let dst_row = (y + row) * stride + x;
        for col in 0..w {
            let off = src_row + col * 4;
            let r = rgba[off] as u32;
            let g = rgba[off + 1] as u32;
            let b = rgba[off + 2] as u32;
            fb.pixels[dst_row + col] = (r << 16) | (g << 8) | b;
        }
    }
    Ok(())
}

/// Decodes a complete `SXRD` wire frame into `target_rgba` (RGBA8888),
/// optionally blitting every updated tile into `fb` (`0x00RRGGBB`).
pub fn decode_damage_frame_with_blit(
    wire: &[u8],
    target_rgba: &mut [u8],
    mut fb: Option<&mut Framebuffer>,
    width: u16,
    height: u16,
    scratch_tile: &mut Vec<u8>,
) -> Result<DecodedDamageFrame, SxrdError> {
    let header = DamageFrameHeader::decode(wire)?;
    if header.frame_width != width || header.frame_height != height {
        return Err(SxrdError::InvalidDimensions);
    }
    let expected_len = framebuffer_byte_len(width, height)?;
    if target_rgba.len() != expected_len {
        return Err(SxrdError::BufferLengthMismatch);
    }
    if let Some(ref fb_ref) = fb {
        if fb_ref.width != width as usize
            || fb_ref.height != height as usize
            || fb_ref.pixels.len() != (width as usize) * (height as usize)
        {
            return Err(SxrdError::BufferLengthMismatch);
        }
    }

    let ts = header.tile_size.pixels();
    let w = width as usize;
    let h = height as usize;
    let tiles_x = w.div_ceil(ts);
    let tiles_y = h.div_ceil(ts);
    let max_tiles = tiles_x
        .checked_mul(tiles_y)
        .ok_or(SxrdError::LengthOverflow)?;
    let tile_count = header.tile_count as usize;
    if tile_count > max_tiles {
        return Err(SxrdError::TileOutOfBounds);
    }
    let remaining = wire.len().saturating_sub(DAMAGE_HEADER_LEN);
    let needed_headers = tile_count
        .checked_mul(TILE_RECORD_HEADER_LEN)
        .ok_or(SxrdError::LengthOverflow)?;
    if needed_headers > remaining {
        return Err(SxrdError::Truncated);
    }

    let keyframe = (header.flags & DISPLAY_FLAG_KEYFRAME) != 0;
    let sxui_overlay = (header.flags & DISPLAY_FLAG_SXUI_OVERLAY) != 0;

    // Pass 1: validate every tile header, RLE payload, and exact wire consumption
    // before mutating `target_rgba` or `fb` so failures leave caller buffers untouched.
    let mut dirty_tiles = Vec::new();
    dirty_tiles
        .try_reserve_exact(tile_count)
        .map_err(|_| SxrdError::LengthOverflow)?;

    let mut probe = DAMAGE_HEADER_LEN;
    for _ in 0..tile_count {
        if wire.len().saturating_sub(probe) < TILE_RECORD_HEADER_LEN {
            return Err(SxrdError::Truncated);
        }
        let tx = u16::from_le_bytes([wire[probe], wire[probe + 1]]);
        let ty = u16::from_le_bytes([wire[probe + 2], wire[probe + 3]]);
        let payload_len = u32::from_le_bytes([
            wire[probe + 4],
            wire[probe + 5],
            wire[probe + 6],
            wire[probe + 7],
        ]) as usize;
        probe += TILE_RECORD_HEADER_LEN;

        if (tx as usize) >= tiles_x || (ty as usize) >= tiles_y {
            return Err(SxrdError::TileOutOfBounds);
        }
        let end = probe
            .checked_add(payload_len)
            .ok_or(SxrdError::LengthOverflow)?;
        if end > wire.len() {
            return Err(SxrdError::Truncated);
        }

        let x0 = (tx as usize) * ts;
        let y0 = (ty as usize) * ts;
        let tw = (w - x0).min(ts);
        let th = (h - y0).min(ts);
        validate_rle_rgba(&wire[probe..end], tw * th)?;
        probe = end;

        dirty_tiles.push(DirtyTile {
            tx,
            ty,
            x: x0 as u16,
            y: y0 as u16,
            width: tw as u16,
            height: th as u16,
        });
    }

    if probe != wire.len() {
        return Err(SxrdError::CorruptRleStream);
    }

    // Pass 2: decode and apply validated tiles.
    let mut cursor = DAMAGE_HEADER_LEN;
    for tile in &dirty_tiles {
        let payload_len = u32::from_le_bytes([
            wire[cursor + 4],
            wire[cursor + 5],
            wire[cursor + 6],
            wire[cursor + 7],
        ]) as usize;
        cursor += TILE_RECORD_HEADER_LEN;
        let end = cursor + payload_len;
        let x0 = tile.x as usize;
        let y0 = tile.y as usize;
        let tw = tile.width as usize;
        let th = tile.height as usize;

        rle_decode_rgba(&wire[cursor..end], tw * th, scratch_tile)?;
        cursor = end;

        let mut src_off = 0usize;
        for row in 0..th {
            let dst_row = ((y0 + row) * w + x0) * 4;
            let row_bytes = tw * 4;
            let src_row = &scratch_tile[src_off..src_off + row_bytes];
            let dst_slice = &mut target_rgba[dst_row..dst_row + row_bytes];
            if let Some(fb_mut) = fb.as_deref_mut() {
                let fb_row = (y0 + row) * w + x0;
                let fb_slice = &mut fb_mut.pixels[fb_row..fb_row + tw];
                if keyframe {
                    dst_slice.copy_from_slice(src_row);
                    for (s, p) in src_row.chunks_exact(4).zip(fb_slice.iter_mut()) {
                        *p = ((s[0] as u32) << 16) | ((s[1] as u32) << 8) | (s[2] as u32);
                    }
                } else {
                    for ((d, s), p) in dst_slice
                        .chunks_exact_mut(4)
                        .zip(src_row.chunks_exact(4))
                        .zip(fb_slice.iter_mut())
                    {
                        let r = d[0] ^ s[0];
                        let g = d[1] ^ s[1];
                        let b = d[2] ^ s[2];
                        let a = d[3] ^ s[3];
                        d[0] = r;
                        d[1] = g;
                        d[2] = b;
                        d[3] = a;
                        *p = ((r as u32) << 16) | ((g as u32) << 8) | (b as u32);
                    }
                }
            } else if keyframe {
                dst_slice.copy_from_slice(src_row);
            } else {
                for (d, &s) in dst_slice.iter_mut().zip(src_row.iter()) {
                    *d ^= s;
                }
            }
            src_off += row_bytes;
        }
    }

    let area = bounding_rect(&dirty_tiles);
    Ok(DecodedDamageFrame {
        frame_seq: header.frame_seq,
        keyframe,
        sxui_overlay,
        tile_size: header.tile_size,
        quality_level: header.quality_level,
        dirty_tiles,
        bounding_rect: area,
    })
}

/// Decodes an `SXRD` wire frame directly into `target_rgba` (RGBA8888).
pub fn decode_damage_frame(
    wire: &[u8],
    target_rgba: &mut [u8],
    width: u16,
    height: u16,
) -> Result<DecodedDamageFrame, SxrdError> {
    let mut scratch = Vec::new();
    decode_damage_frame_with_blit(wire, target_rgba, None, width, height, &mut scratch)
}

// ============================================================================
// `SXIN` 24-Byte Low-Latency Input Wire Codec
// ============================================================================

/// Wire discriminant for [`RemoteInputEvent`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum InputEventKind {
    PointerMove = 1,
    PointerButton = 2,
    PointerScroll = 3,
    KeyDown = 4,
    KeyUp = 5,
    TextUtf8 = 6,
}

impl InputEventKind {
    pub const fn from_u8(raw: u8) -> Result<Self, SxrdError> {
        match raw {
            1 => Ok(Self::PointerMove),
            2 => Ok(Self::PointerButton),
            3 => Ok(Self::PointerScroll),
            4 => Ok(Self::KeyDown),
            5 => Ok(Self::KeyUp),
            6 => Ok(Self::TextUtf8),
            other => Err(SxrdError::InvalidInputKind(other)),
        }
    }
}

/// Canonical `SXIN` input event carried between Lurk and SexOS peers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RemoteInputEvent {
    PointerMove {
        timestamp_us: u64,
        x: i32,
        y: i32,
        buttons_mask: u8,
    },
    PointerButton {
        timestamp_us: u64,
        x: i32,
        y: i32,
        button: u8,
        pressed: bool,
    },
    PointerScroll {
        timestamp_us: u64,
        dx: i16,
        dy: i16,
    },
    KeyDown {
        timestamp_us: u64,
        keycode: u32,
        modifiers: u16,
        repeat: bool,
    },
    KeyUp {
        timestamp_us: u64,
        keycode: u32,
        modifiers: u16,
    },
    TextUtf8 {
        timestamp_us: u64,
        text: String,
    },
}

#[inline]
fn input_checksum8(hdr_prefix: &[u8], payload: &[u8]) -> u8 {
    let h1 = fnv1a64(hdr_prefix);
    let h2 = fnv1a64(payload);
    ((h1 ^ h2) & 0xFF) as u8
}

/// Encodes a [`RemoteInputEvent`] into `out` (24-byte header + optional UTF-8 payload).
///
/// Layout:
/// - `[0..4]`:   `INPUT_MAGIC` (`"SXIN"`)
/// - `[4]`:      `INPUT_VERSION` (`1`)
/// - `[5]`:      `kind` ([`InputEventKind`])
/// - `[6..8]`:   `payload_len: u16` (LE; non-zero only for `TextUtf8`)
/// - `[8..16]`:  `timestamp_us: u64` (LE)
/// - `[16..20]`: `arg0: u32` (LE)
/// - `[20..22]`: `arg1: u16` (LE)
/// - `[22]`:     `arg2: u8`
/// - `[23]`:     `checksum8: u8` (`((fnv1a64(&out[..23]) ^ fnv1a64(extra)) & 0xFF)`)
pub fn encode_input_event(event: &RemoteInputEvent, out: &mut [u8]) -> Result<usize, SxrdError> {
    let (kind, ts, arg0, arg1, arg2, extra): (InputEventKind, u64, u32, u16, u8, &[u8]) =
        match event {
            RemoteInputEvent::PointerMove {
                timestamp_us,
                x,
                y,
                buttons_mask,
            } => (
                InputEventKind::PointerMove,
                *timestamp_us,
                ((*x as i16 as u16) as u32) | (((*y as i16 as u16) as u32) << 16),
                0,
                *buttons_mask,
                &[],
            ),
            RemoteInputEvent::PointerButton {
                timestamp_us,
                x,
                y,
                button,
                pressed,
            } => (
                InputEventKind::PointerButton,
                *timestamp_us,
                ((*x as i16 as u16) as u32) | (((*y as i16 as u16) as u32) << 16),
                if *pressed { 1 } else { 0 },
                *button,
                &[],
            ),
            RemoteInputEvent::PointerScroll {
                timestamp_us,
                dx,
                dy,
            } => (
                InputEventKind::PointerScroll,
                *timestamp_us,
                ((*dx as u16) as u32) | (((*dy as u16) as u32) << 16),
                0,
                0,
                &[],
            ),
            RemoteInputEvent::KeyDown {
                timestamp_us,
                keycode,
                modifiers,
                repeat,
            } => (
                InputEventKind::KeyDown,
                *timestamp_us,
                *keycode,
                *modifiers,
                if *repeat { 1 } else { 0 },
                &[],
            ),
            RemoteInputEvent::KeyUp {
                timestamp_us,
                keycode,
                modifiers,
            } => (
                InputEventKind::KeyUp,
                *timestamp_us,
                *keycode,
                *modifiers,
                0,
                &[],
            ),
            RemoteInputEvent::TextUtf8 { timestamp_us, text } => {
                let bytes = text.as_bytes();
                if bytes.len() > MAX_INPUT_TEXT_BYTES {
                    return Err(SxrdError::BufferTooSmall);
                }
                (InputEventKind::TextUtf8, *timestamp_us, 0, 0, 0, bytes)
            }
        };

    let total = INPUT_EVENT_HEADER_LEN + extra.len();
    if out.len() < total {
        return Err(SxrdError::BufferTooSmall);
    }

    out[0..4].copy_from_slice(&INPUT_MAGIC);
    out[4] = INPUT_VERSION;
    out[5] = kind as u8;
    out[6..8].copy_from_slice(&(extra.len() as u16).to_le_bytes());
    out[8..16].copy_from_slice(&ts.to_le_bytes());
    out[16..20].copy_from_slice(&arg0.to_le_bytes());
    out[20..22].copy_from_slice(&arg1.to_le_bytes());
    out[22] = arg2;
    if !extra.is_empty() {
        out[INPUT_EVENT_HEADER_LEN..total].copy_from_slice(extra);
    }
    out[23] = input_checksum8(&out[..23], extra);
    Ok(total)
}

/// Decodes a [`RemoteInputEvent`] from `buf`, returning `(event, bytes_consumed)`.
pub fn decode_input_event(buf: &[u8]) -> Result<(RemoteInputEvent, usize), SxrdError> {
    if buf.len() < INPUT_EVENT_HEADER_LEN {
        return Err(SxrdError::Truncated);
    }
    if buf[0..4] != INPUT_MAGIC {
        return Err(SxrdError::InvalidMagic);
    }
    if buf[4] != INPUT_VERSION {
        return Err(SxrdError::UnsupportedVersion(buf[4] as u16));
    }
    let kind = InputEventKind::from_u8(buf[5])?;
    let payload_len = u16::from_le_bytes([buf[6], buf[7]]) as usize;
    if payload_len > MAX_INPUT_TEXT_BYTES {
        return Err(SxrdError::BufferTooSmall);
    }
    let total = INPUT_EVENT_HEADER_LEN + payload_len;
    if buf.len() < total {
        return Err(SxrdError::Truncated);
    }
    let extra = &buf[INPUT_EVENT_HEADER_LEN..total];
    let expected_cksum = input_checksum8(&buf[..23], extra);
    if buf[23] != expected_cksum {
        return Err(SxrdError::ChecksumMismatch);
    }

    let timestamp_us = u64::from_le_bytes([
        buf[8], buf[9], buf[10], buf[11], buf[12], buf[13], buf[14], buf[15],
    ]);
    let arg0 = u32::from_le_bytes([buf[16], buf[17], buf[18], buf[19]]);
    let arg1 = u16::from_le_bytes([buf[20], buf[21]]);
    let arg2 = buf[22];

    let event = match kind {
        InputEventKind::PointerMove => RemoteInputEvent::PointerMove {
            timestamp_us,
            x: (arg0 as u16 as i16) as i32,
            y: ((arg0 >> 16) as u16 as i16) as i32,
            buttons_mask: arg2,
        },
        InputEventKind::PointerButton => RemoteInputEvent::PointerButton {
            timestamp_us,
            x: (arg0 as u16 as i16) as i32,
            y: ((arg0 >> 16) as u16 as i16) as i32,
            button: arg2,
            pressed: arg1 != 0,
        },
        InputEventKind::PointerScroll => RemoteInputEvent::PointerScroll {
            timestamp_us,
            dx: (arg0 as u16) as i16,
            dy: ((arg0 >> 16) as u16) as i16,
        },
        InputEventKind::KeyDown => RemoteInputEvent::KeyDown {
            timestamp_us,
            keycode: arg0,
            modifiers: arg1,
            repeat: arg2 != 0,
        },
        InputEventKind::KeyUp => RemoteInputEvent::KeyUp {
            timestamp_us,
            keycode: arg0,
            modifiers: arg1,
        },
        InputEventKind::TextUtf8 => {
            let s = core::str::from_utf8(extra).map_err(|_| SxrdError::InvalidUtf8)?;
            RemoteInputEvent::TextUtf8 {
                timestamp_us,
                text: String::from(s),
            }
        }
    };

    Ok((event, total))
}

// ============================================================================
// Canonical 32-Byte `SXP9` Stream Frame Envelope
// ============================================================================

/// Canonical 32-byte little-endian `SXP9` frame header.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Sxp9Header {
    pub magic: [u8; 4],
    pub version: u16,
    pub flags: u16,
    pub seq: u32,
    pub stream_id: u32,
    pub payload_len: u32,
    pub reserved: u32,
    pub fnv1a_checksum: u64,
}

impl Sxp9Header {
    pub const fn new(flags: u16, seq: u32, stream_id: u32, payload_len: u32) -> Self {
        Self {
            magic: SXP_MAGIC,
            version: SXP_VERSION,
            flags,
            seq,
            stream_id,
            payload_len,
            reserved: 0,
            fnv1a_checksum: 0,
        }
    }

    fn write_prefix(&self, prefix: &mut [u8; 24]) {
        prefix[0..4].copy_from_slice(&self.magic);
        prefix[4..6].copy_from_slice(&self.version.to_le_bytes());
        prefix[6..8].copy_from_slice(&self.flags.to_le_bytes());
        prefix[8..12].copy_from_slice(&self.seq.to_le_bytes());
        prefix[12..16].copy_from_slice(&self.stream_id.to_le_bytes());
        prefix[16..20].copy_from_slice(&self.payload_len.to_le_bytes());
        prefix[20..24].copy_from_slice(&self.reserved.to_le_bytes());
    }

    /// Computes the 64-bit FNV-1a checksum over header bytes `[0..24]` and `payload`.
    pub fn compute_checksum(&self, payload: &[u8]) -> u64 {
        let mut prefix = [0u8; 24];
        self.write_prefix(&mut prefix);
        let h = fnv1a64_update(FNV1A64_OFFSET, &prefix);
        fnv1a64_update(h, payload)
    }

    pub fn decode(buf: &[u8]) -> Result<Self, SxrdError> {
        if buf.len() < SXP_HEADER_LEN {
            return Err(SxrdError::Truncated);
        }
        let magic = [buf[0], buf[1], buf[2], buf[3]];
        if magic != SXP_MAGIC {
            return Err(SxrdError::InvalidMagic);
        }
        let version = u16::from_le_bytes([buf[4], buf[5]]);
        if version != SXP_VERSION {
            return Err(SxrdError::UnsupportedVersion(version));
        }
        let flags = u16::from_le_bytes([buf[6], buf[7]]);
        if (flags & !SXP_KNOWN_FLAGS) != 0 {
            return Err(SxrdError::InvalidFlags(flags));
        }
        let seq = u32::from_le_bytes([buf[8], buf[9], buf[10], buf[11]]);
        let stream_id = u32::from_le_bytes([buf[12], buf[13], buf[14], buf[15]]);
        let payload_len = u32::from_le_bytes([buf[16], buf[17], buf[18], buf[19]]);
        let reserved = u32::from_le_bytes([buf[20], buf[21], buf[22], buf[23]]);
        if reserved != 0 {
            return Err(SxrdError::NonZeroReserved);
        }
        if (payload_len as usize) > MAX_FRAME_BYTES {
            return Err(SxrdError::FrameTooLarge(payload_len as usize));
        }
        let fnv1a_checksum = u64::from_le_bytes([
            buf[24], buf[25], buf[26], buf[27], buf[28], buf[29], buf[30], buf[31],
        ]);
        Ok(Self {
            magic,
            version,
            flags,
            seq,
            stream_id,
            payload_len,
            reserved,
            fnv1a_checksum,
        })
    }
}

/// Encodes `payload` into a canonical `SXP9` frame appended to `out`.
pub fn encode_sxp9_frame(
    flags: u16,
    seq: u32,
    stream_id: u32,
    payload: &[u8],
    out: &mut Vec<u8>,
) -> Result<usize, SxrdError> {
    if (flags & !SXP_KNOWN_FLAGS) != 0 {
        return Err(SxrdError::InvalidFlags(flags));
    }
    if payload.len() > MAX_FRAME_BYTES {
        return Err(SxrdError::FrameTooLarge(payload.len()));
    }
    let payload_len = u32::try_from(payload.len()).map_err(|_| SxrdError::LengthOverflow)?;
    let mut hdr = Sxp9Header::new(flags, seq, stream_id, payload_len);
    hdr.fnv1a_checksum = hdr.compute_checksum(payload);

    let mut prefix = [0u8; 24];
    hdr.write_prefix(&mut prefix);
    out.reserve(SXP_HEADER_LEN + payload.len());
    out.extend_from_slice(&prefix);
    out.extend_from_slice(&hdr.fnv1a_checksum.to_le_bytes());
    out.extend_from_slice(payload);
    Ok(SXP_HEADER_LEN + payload.len())
}

/// Decodes one `SXP9` frame from the start of `buf`, returning `(header, payload, total_bytes)`.
pub fn decode_sxp9_frame(buf: &[u8]) -> Result<(Sxp9Header, &[u8], usize), SxrdError> {
    let hdr = Sxp9Header::decode(buf)?;
    let total = SXP_HEADER_LEN
        .checked_add(hdr.payload_len as usize)
        .ok_or(SxrdError::LengthOverflow)?;
    if buf.len() < total {
        return Err(SxrdError::Truncated);
    }
    let payload = &buf[SXP_HEADER_LEN..total];
    if hdr.compute_checksum(payload) != hdr.fnv1a_checksum {
        return Err(SxrdError::ChecksumMismatch);
    }
    Ok((hdr, payload, total))
}

// ============================================================================
// Sans-I/O Streaming `SxrdClient`
// ============================================================================

/// Wire framing mode for outbound `SXIN` packets (`SxrdClient` always accepts
/// both raw `SXRD` and `SXP9`-wrapped `SXRD` frames on the receive stream).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SxrdFraming {
    /// Direct self-delimiting `SXRD` / `SXIN` records over the stream (`sxrd://`).
    Raw,
    /// Multiplexed 32-byte `SXP9` envelope carrying `SXRD` (`stream_id = 3`) and
    /// `SXIN` (`stream_id = 1`) (`x9://`).
    Sxp9,
}

/// Events produced by [`SxrdClient::next_event`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SxrdEvent {
    /// First keyframe established the remote framebuffer dimensions.
    Connected { width: usize, height: usize },
    /// A subsequent keyframe resized the remote framebuffer.
    Resized { width: usize, height: usize },
    /// A complete `SXRD` frame was decoded and blitted into [`SxrdClient::fb`].
    Frame {
        frame_seq: u32,
        keyframe: bool,
        dirty_tiles: usize,
        area: Option<Rect>,
        sxui_overlay: bool,
    },
}

/// Sans-I/O native SexOS `SXRD` + `SXIN` remote desktop client.
///
/// Feed incoming transport bytes with [`SxrdClient::feed`], drain decoded
/// screen updates with [`SxrdClient::next_event`], enqueue low-latency 24-byte
/// `SXIN` input events, and transmit [`SxrdClient::take_output`].
pub struct SxrdClient {
    pub framing: SxrdFraming,
    input: Vec<u8>,
    input_pos: usize,
    output: Vec<u8>,
    events: VecDeque<SxrdEvent>,
    rgba: Vec<u8>,
    pub fb: Framebuffer,
    pub updates: u64,
    pub last_frame_seq: u32,
    tx_seq: u32,
    connected: bool,
    scratch_tile: Vec<u8>,
}

impl SxrdClient {
    /// Creates a new `SXRD`/`SXIN` client with the given outbound [`SxrdFraming`].
    pub fn new(framing: SxrdFraming) -> Self {
        Self {
            framing,
            input: Vec::new(),
            input_pos: 0,
            output: Vec::new(),
            events: VecDeque::new(),
            rgba: Vec::new(),
            fb: Framebuffer::default(),
            updates: 0,
            last_frame_seq: 0,
            tx_seq: 0,
            connected: false,
            scratch_tile: Vec::new(),
        }
    }

    /// True once at least one keyframe has established the framebuffer.
    #[inline]
    pub fn connected(&self) -> bool {
        self.connected
    }

    /// Authoritative RGBA8888 backing buffer (4 bytes/pixel, row-major).
    #[inline]
    pub fn rgba(&self) -> &[u8] {
        &self.rgba
    }

    /// Appends received transport bytes to the internal receive buffer.
    pub fn feed(&mut self, bytes: &[u8]) {
        if self.input_pos == self.input.len() {
            self.input.clear();
            self.input_pos = 0;
        } else if self.input_pos >= 4096 && self.input_pos >= self.input.len() - self.input_pos {
            self.input.drain(..self.input_pos);
            self.input_pos = 0;
        }
        self.input.extend_from_slice(bytes);
    }

    fn compact_input(&mut self) {
        if self.input_pos == self.input.len() {
            self.input.clear();
            self.input_pos = 0;
        } else if self.input_pos > 0 {
            self.input.drain(..self.input_pos);
            self.input_pos = 0;
        }
    }

    /// Takes queued outbound `SXIN` bytes to transmit to the peer.
    pub fn take_output(&mut self) -> Vec<u8> {
        core::mem::take(&mut self.output)
    }

    /// Inspects queued outbound bytes without draining.
    pub fn output(&self) -> &[u8] {
        &self.output
    }

    /// Encodes and queues a [`RemoteInputEvent`] (`SXIN` 24-byte header + optional UTF-8).
    pub fn send_input(&mut self, event: &RemoteInputEvent) -> Result<usize, SxrdError> {
        let mut buf = [0u8; INPUT_EVENT_HEADER_LEN + MAX_INPUT_TEXT_BYTES];
        let n = encode_input_event(event, &mut buf)?;
        match self.framing {
            SxrdFraming::Raw => {
                self.output.extend_from_slice(&buf[..n]);
                Ok(n)
            }
            SxrdFraming::Sxp9 => {
                self.tx_seq = self.tx_seq.wrapping_add(1);
                encode_sxp9_frame(0, self.tx_seq, STREAM_INPUT, &buf[..n], &mut self.output)
            }
        }
    }

    /// Queues a 24-byte `SXIN` pointer motion event.
    pub fn pointer_move(&mut self, timestamp_us: u64, x: i32, y: i32, buttons_mask: u8) {
        let _ = self.send_input(&RemoteInputEvent::PointerMove {
            timestamp_us,
            x,
            y,
            buttons_mask,
        });
    }

    /// Queues a 24-byte `SXIN` pointer button event.
    pub fn pointer_button(
        &mut self,
        timestamp_us: u64,
        x: i32,
        y: i32,
        button: u8,
        pressed: bool,
    ) {
        let _ = self.send_input(&RemoteInputEvent::PointerButton {
            timestamp_us,
            x,
            y,
            button,
            pressed,
        });
    }

    /// Queues a 24-byte `SXIN` pointer scroll event.
    pub fn pointer_scroll(&mut self, timestamp_us: u64, dx: i16, dy: i16) {
        let _ = self.send_input(&RemoteInputEvent::PointerScroll {
            timestamp_us,
            dx,
            dy,
        });
    }

    /// Queues a 24-byte `SXIN` key-down event.
    pub fn key_down(&mut self, timestamp_us: u64, keycode: u32, modifiers: u16, repeat: bool) {
        let _ = self.send_input(&RemoteInputEvent::KeyDown {
            timestamp_us,
            keycode,
            modifiers,
            repeat,
        });
    }

    /// Queues a 24-byte `SXIN` key-up event.
    pub fn key_up(&mut self, timestamp_us: u64, keycode: u32, modifiers: u16) {
        let _ = self.send_input(&RemoteInputEvent::KeyUp {
            timestamp_us,
            keycode,
            modifiers,
        });
    }

    /// Queues a UTF-8 text input event (`SXIN` 24-byte header + UTF-8 bytes).
    pub fn text_utf8(&mut self, timestamp_us: u64, text: &str) -> Result<(), SxrdError> {
        let _ = self.send_input(&RemoteInputEvent::TextUtf8 {
            timestamp_us,
            text: String::from(text),
        })?;
        Ok(())
    }

    /// Advances the state machine and returns the next [`SxrdEvent`], or `Ok(None)`
    /// when more stream bytes are needed.
    pub fn next_event(&mut self) -> Result<Option<SxrdEvent>, SxrdError> {
        loop {
            if let Some(ev) = self.events.pop_front() {
                return Ok(Some(ev));
            }
            let avail = &self.input[self.input_pos..];
            if avail.len() < 4 {
                self.compact_input();
                return Ok(None);
            }
            let magic = [avail[0], avail[1], avail[2], avail[3]];
            if magic == *b"RFB " {
                return Err(SxrdError::UnexpectedLegacyRfb);
            }
            let consumed = if magic == SXP_MAGIC {
                match self.step_sxp9()? {
                    Some(n) => n,
                    None => {
                        self.compact_input();
                        return Ok(None);
                    }
                }
            } else if magic == DISPLAY_MAGIC {
                match self.step_raw_sxrd()? {
                    Some(n) => n,
                    None => {
                        self.compact_input();
                        return Ok(None);
                    }
                }
            } else {
                return Err(SxrdError::InvalidMagic);
            };
            self.input_pos += consumed;
            if self.input_pos == self.input.len() {
                self.input.clear();
                self.input_pos = 0;
            }
        }
    }

    fn step_sxp9(&mut self) -> Result<Option<usize>, SxrdError> {
        let start = self.input_pos;
        let rem = &self.input[start..];
        if rem.len() < SXP_HEADER_LEN {
            return Ok(None);
        }
        let hdr = Sxp9Header::decode(rem)?;
        let total = SXP_HEADER_LEN
            .checked_add(hdr.payload_len as usize)
            .ok_or(SxrdError::LengthOverflow)?;
        if rem.len() < total {
            return Ok(None);
        }
        // Take input temporarily so we can borrow payload cleanly without copying.
        let buf = core::mem::take(&mut self.input);
        let result = (|| -> Result<usize, SxrdError> {
            let payload = &buf[start + SXP_HEADER_LEN..start + total];
            if hdr.compute_checksum(payload) != hdr.fnv1a_checksum {
                return Err(SxrdError::ChecksumMismatch);
            }
            // Peer speaks SXP9: align outbound SXIN framing with the peer.
            self.framing = SxrdFraming::Sxp9;
            if hdr.stream_id == STREAM_DISPLAY
                || (payload.len() >= 4 && payload[0..4] == DISPLAY_MAGIC)
            {
                self.apply_sxrd_payload(payload)?;
            }
            Ok(total)
        })();
        self.input = buf;
        result.map(Some)
    }

    fn step_raw_sxrd(&mut self) -> Result<Option<usize>, SxrdError> {
        let start = self.input_pos;
        let Some(frame_len) = probe_raw_sxrd_frame_len(&self.input[start..])? else {
            return Ok(None);
        };
        let buf = core::mem::take(&mut self.input);
        let result = self.apply_sxrd_payload(&buf[start..start + frame_len]);
        self.input = buf;
        result?;
        Ok(Some(frame_len))
    }

    fn apply_sxrd_payload(&mut self, wire: &[u8]) -> Result<(), SxrdError> {
        let header = DamageFrameHeader::decode(wire)?;
        let keyframe = (header.flags & DISPLAY_FLAG_KEYFRAME) != 0;
        let w = header.frame_width as usize;
        let h = header.frame_height as usize;

        if !self.connected {
            if !keyframe {
                return Err(SxrdError::DeltaWithoutKeyframe);
            }
            let byte_len = framebuffer_byte_len(header.frame_width, header.frame_height)?;
            self.rgba = vec![0u8; byte_len];
            self.fb = Framebuffer::new(w, h);
            let decoded = decode_damage_frame_with_blit(
                wire,
                &mut self.rgba,
                Some(&mut self.fb),
                header.frame_width,
                header.frame_height,
                &mut self.scratch_tile,
            )?;
            self.connected = true;
            self.updates = self.updates.saturating_add(1);
            self.last_frame_seq = decoded.frame_seq;
            self.events.push_back(SxrdEvent::Connected {
                width: w,
                height: h,
            });
            self.events.push_back(SxrdEvent::Frame {
                frame_seq: decoded.frame_seq,
                keyframe: decoded.keyframe,
                dirty_tiles: decoded.dirty_tiles.len(),
                area: decoded.bounding_rect,
                sxui_overlay: decoded.sxui_overlay,
            });
            return Ok(());
        }

        let resized = self.fb.width != w || self.fb.height != h;
        if resized {
            if !keyframe {
                return Err(SxrdError::InvalidDimensions);
            }
            let byte_len = framebuffer_byte_len(header.frame_width, header.frame_height)?;
            self.rgba = vec![0u8; byte_len];
            self.fb = Framebuffer::new(w, h);
        }

        let decoded = decode_damage_frame_with_blit(
            wire,
            &mut self.rgba,
            Some(&mut self.fb),
            header.frame_width,
            header.frame_height,
            &mut self.scratch_tile,
        )?;
        self.updates = self.updates.saturating_add(1);
        self.last_frame_seq = decoded.frame_seq;

        if resized {
            self.events.push_back(SxrdEvent::Resized {
                width: w,
                height: h,
            });
        }
        self.events.push_back(SxrdEvent::Frame {
            frame_seq: decoded.frame_seq,
            keyframe: decoded.keyframe,
            dirty_tiles: decoded.dirty_tiles.len(),
            area: decoded.bounding_rect,
            sxui_overlay: decoded.sxui_overlay,
        });
        Ok(())
    }
}

/// Probes the exact byte length of a self-delimiting raw `SXRD` frame at the
/// start of `buf`. Returns `Ok(None)` when more bytes must arrive.
pub fn probe_raw_sxrd_frame_len(buf: &[u8]) -> Result<Option<usize>, SxrdError> {
    if buf.len() < DAMAGE_HEADER_LEN {
        return Ok(None);
    }
    let header = DamageFrameHeader::decode(buf)?;
    let ts = header.tile_size.pixels();
    let tiles_x = (header.frame_width as usize).div_ceil(ts);
    let tiles_y = (header.frame_height as usize).div_ceil(ts);
    let max_tiles = tiles_x
        .checked_mul(tiles_y)
        .ok_or(SxrdError::LengthOverflow)?;
    if (header.tile_count as usize) > max_tiles {
        return Err(SxrdError::TileOutOfBounds);
    }

    let mut cursor = DAMAGE_HEADER_LEN;
    for _ in 0..header.tile_count {
        if buf.len().saturating_sub(cursor) < TILE_RECORD_HEADER_LEN {
            return Ok(None);
        }
        let tx = u16::from_le_bytes([buf[cursor], buf[cursor + 1]]);
        let ty = u16::from_le_bytes([buf[cursor + 2], buf[cursor + 3]]);
        let payload_len = u32::from_le_bytes([
            buf[cursor + 4],
            buf[cursor + 5],
            buf[cursor + 6],
            buf[cursor + 7],
        ]) as usize;
        if (tx as usize) >= tiles_x || (ty as usize) >= tiles_y {
            return Err(SxrdError::TileOutOfBounds);
        }
        cursor = cursor
            .checked_add(TILE_RECORD_HEADER_LEN)
            .and_then(|c| c.checked_add(payload_len))
            .ok_or(SxrdError::LengthOverflow)?;
        if cursor > MAX_FRAME_BYTES {
            return Err(SxrdError::FrameTooLarge(cursor));
        }
        if cursor > buf.len() {
            return Ok(None);
        }
    }
    Ok(Some(cursor))
}
