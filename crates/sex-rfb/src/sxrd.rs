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
    let len = bytes.len();
    while i + 4 <= len {
        state ^= bytes[i] as u64;
        state = state.wrapping_mul(FNV1A64_PRIME);
        state ^= bytes[i + 1] as u64;
        state = state.wrapping_mul(FNV1A64_PRIME);
        state ^= bytes[i + 2] as u64;
        state = state.wrapping_mul(FNV1A64_PRIME);
        state ^= bytes[i + 3] as u64;
        state = state.wrapping_mul(FNV1A64_PRIME);
        i += 4;
    }
    while i < len {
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
fn read_px32(pixels: &[u8], idx: usize) -> u32 {
    let off = idx * 4;
    u32::from_ne_bytes([pixels[off], pixels[off + 1], pixels[off + 2], pixels[off + 3]])
}

#[inline]
fn fill_rgba_pattern(dst: &mut [u8], px: [u8; 4]) {
    if dst.len() <= 16 {
        for chunk in dst.chunks_exact_mut(4) {
            chunk.copy_from_slice(&px);
        }
        return;
    }
    let pat = [
        px[0], px[1], px[2], px[3], px[0], px[1], px[2], px[3],
        px[0], px[1], px[2], px[3], px[0], px[1], px[2], px[3],
        px[0], px[1], px[2], px[3], px[0], px[1], px[2], px[3],
        px[0], px[1], px[2], px[3], px[0], px[1], px[2], px[3],
    ];
    let mut chunks = dst.chunks_exact_mut(32);
    for chunk in chunks.by_ref() {
        chunk.copy_from_slice(&pat);
    }
    for chunk in chunks.into_remainder().chunks_exact_mut(4) {
        chunk.copy_from_slice(&px);
    }
}

/// Bulk converts packed RGBA8888 bytes into `0x00RRGGBB` `u32` pixels (4-pixel SWAR/SIMD).
#[inline]
fn blit_rgba_row_to_rgb32(src: &[u8], dst: &mut [u32]) {
    debug_assert_eq!(src.len(), dst.len() * 4);
    let mut s_chunks = src.chunks_exact(16);
    let mut d_chunks = dst.chunks_exact_mut(4);
    for (s, d) in s_chunks.by_ref().zip(d_chunks.by_ref()) {
        d[0] = u32::from_be_bytes([s[0], s[1], s[2], s[3]]) >> 8;
        d[1] = u32::from_be_bytes([s[4], s[5], s[6], s[7]]) >> 8;
        d[2] = u32::from_be_bytes([s[8], s[9], s[10], s[11]]) >> 8;
        d[3] = u32::from_be_bytes([s[12], s[13], s[14], s[15]]) >> 8;
    }
    for (s, d) in s_chunks
        .remainder()
        .chunks_exact(4)
        .zip(d_chunks.into_remainder().iter_mut())
    {
        *d = u32::from_be_bytes([s[0], s[1], s[2], s[3]]) >> 8;
    }
}

/// Bulk XORs `src` into `dst` (RGBA8888) and simultaneously blits `0x00RRGGBB` into `fb_dst`.
#[inline]
fn xor_rgba_row_and_blit(dst: &mut [u8], src: &[u8], fb_dst: &mut [u32]) {
    debug_assert_eq!(dst.len(), src.len());
    debug_assert_eq!(dst.len(), fb_dst.len() * 4);
    let mut d_chunks = dst.chunks_exact_mut(16);
    let mut s_chunks = src.chunks_exact(16);
    let mut f_chunks = fb_dst.chunks_exact_mut(4);
    for ((d, s), f) in d_chunks.by_ref().zip(s_chunks.by_ref()).zip(f_chunks.by_ref()) {
        let v0 = u32::from_ne_bytes([d[0], d[1], d[2], d[3]])
            ^ u32::from_ne_bytes([s[0], s[1], s[2], s[3]]);
        let v1 = u32::from_ne_bytes([d[4], d[5], d[6], d[7]])
            ^ u32::from_ne_bytes([s[4], s[5], s[6], s[7]]);
        let v2 = u32::from_ne_bytes([d[8], d[9], d[10], d[11]])
            ^ u32::from_ne_bytes([s[8], s[9], s[10], s[11]]);
        let v3 = u32::from_ne_bytes([d[12], d[13], d[14], d[15]])
            ^ u32::from_ne_bytes([s[12], s[13], s[14], s[15]]);
        d[0..4].copy_from_slice(&v0.to_ne_bytes());
        d[4..8].copy_from_slice(&v1.to_ne_bytes());
        d[8..12].copy_from_slice(&v2.to_ne_bytes());
        d[12..16].copy_from_slice(&v3.to_ne_bytes());
        f[0] = v0.to_be() >> 8;
        f[1] = v1.to_be() >> 8;
        f[2] = v2.to_be() >> 8;
        f[3] = v3.to_be() >> 8;
    }
    for ((d, s), f) in d_chunks
        .into_remainder()
        .chunks_exact_mut(4)
        .zip(s_chunks.remainder().chunks_exact(4))
        .zip(f_chunks.into_remainder().iter_mut())
    {
        let v = u32::from_ne_bytes([d[0], d[1], d[2], d[3]])
            ^ u32::from_ne_bytes([s[0], s[1], s[2], s[3]]);
        d.copy_from_slice(&v.to_ne_bytes());
        *f = v.to_be() >> 8;
    }
}

/// Bulk XORs `src` into `dst` (RGBA8888) using 32-byte / 8-byte `u64` SWAR.
#[inline]
fn xor_rgba_row_only(dst: &mut [u8], src: &[u8]) {
    debug_assert_eq!(dst.len(), src.len());
    let mut d32 = dst.chunks_exact_mut(32);
    let mut s32 = src.chunks_exact(32);
    for (d, s) in d32.by_ref().zip(s32.by_ref()) {
        for off in [0usize, 8, 16, 24] {
            let v = u64::from_ne_bytes(d[off..off + 8].try_into().unwrap())
                ^ u64::from_ne_bytes(s[off..off + 8].try_into().unwrap());
            d[off..off + 8].copy_from_slice(&v.to_ne_bytes());
        }
    }
    let mut d8 = d32.into_remainder().chunks_exact_mut(8);
    let mut s8 = s32.remainder().chunks_exact(8);
    for (d, s) in d8.by_ref().zip(s8.by_ref()) {
        let v = u64::from_ne_bytes(d.try_into().unwrap()) ^ u64::from_ne_bytes(s.try_into().unwrap());
        d.copy_from_slice(&v.to_ne_bytes());
    }
    for (d, &s) in d8.into_remainder().iter_mut().zip(s8.remainder().iter()) {
        *d ^= s;
    }
}

/// Bulk XORs a constant 4-byte pixel `px32` into `dst` (and blits into `fb_dst` when present).
#[inline]
fn xor_rgba_const_row(dst: &mut [u8], px32: u32, fb_dst: Option<&mut [u32]>) {
    if let Some(fb) = fb_dst {
        let mut d_chunks = dst.chunks_exact_mut(16);
        let mut f_chunks = fb.chunks_exact_mut(4);
        for (d, f) in d_chunks.by_ref().zip(f_chunks.by_ref()) {
            let v0 = u32::from_ne_bytes([d[0], d[1], d[2], d[3]]) ^ px32;
            let v1 = u32::from_ne_bytes([d[4], d[5], d[6], d[7]]) ^ px32;
            let v2 = u32::from_ne_bytes([d[8], d[9], d[10], d[11]]) ^ px32;
            let v3 = u32::from_ne_bytes([d[12], d[13], d[14], d[15]]) ^ px32;
            d[0..4].copy_from_slice(&v0.to_ne_bytes());
            d[4..8].copy_from_slice(&v1.to_ne_bytes());
            d[8..12].copy_from_slice(&v2.to_ne_bytes());
            d[12..16].copy_from_slice(&v3.to_ne_bytes());
            f[0] = v0.to_be() >> 8;
            f[1] = v1.to_be() >> 8;
            f[2] = v2.to_be() >> 8;
            f[3] = v3.to_be() >> 8;
        }
        for (d, f) in d_chunks
            .into_remainder()
            .chunks_exact_mut(4)
            .zip(f_chunks.into_remainder().iter_mut())
        {
            let v = u32::from_ne_bytes([d[0], d[1], d[2], d[3]]) ^ px32;
            d.copy_from_slice(&v.to_ne_bytes());
            *f = v.to_be() >> 8;
        }
    } else {
        let px64 = (px32 as u64) | ((px32 as u64) << 32);
        let mut d8 = dst.chunks_exact_mut(8);
        for d in d8.by_ref() {
            let v = u64::from_ne_bytes(d.try_into().unwrap()) ^ px64;
            d.copy_from_slice(&v.to_ne_bytes());
        }
        for d in d8.into_remainder().chunks_exact_mut(4) {
            let v = u32::from_ne_bytes([d[0], d[1], d[2], d[3]]) ^ px32;
            d.copy_from_slice(&v.to_ne_bytes());
        }
    }
}

/// Encodes a slice of native-endian RGBA8888 `u32` pixels into `dst` (must be >= `px.len()*4 + px.len()/128 + 2`),
/// returning the exact byte count written.
#[inline]
fn rle_encode_u32_into(px: &[u32], dst: &mut [u8]) -> usize {
    let count = px.len();
    let mut i = 0usize;
    let mut out_pos = 0usize;
    while i < count {
        let cur = px[i];
        let max_run = (count - i).min(128);
        if max_run >= 2 && px[i + 1] == cur {
            let mut run = 2usize;
            while run + 4 <= max_run
                && px[i + run] == cur
                && px[i + run + 1] == cur
                && px[i + run + 2] == cur
                && px[i + run + 3] == cur
            {
                run += 4;
            }
            while run < max_run && px[i + run] == cur {
                run += 1;
            }
            dst[out_pos] = 0x80 | ((run - 1) as u8);
            dst[out_pos + 1..out_pos + 5].copy_from_slice(&cur.to_ne_bytes());
            out_pos += 5;
            i += run;
        } else {
            let start = i;
            let limit = (start + 128).min(count);
            i += 1;
            if i < limit {
                let mut prev = px[i];
                while i + 1 < limit {
                    let next = px[i + 1];
                    if prev == next {
                        break;
                    }
                    prev = next;
                    i += 1;
                }
                if i + 1 == limit && (limit == count || px[limit] != prev) {
                    i = limit;
                }
            }
            let lit_len = i - start;
            dst[out_pos] = (lit_len - 1) as u8;
            out_pos += 1;
            for &p in &px[start..i] {
                dst[out_pos..out_pos + 4].copy_from_slice(&p.to_ne_bytes());
                out_pos += 4;
            }
        }
    }
    out_pos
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
    if count == 0 {
        return Ok(());
    }
    if count <= 1024 {
        let mut px_u32 = [0u32; 1024];
        for (dst, s) in px_u32[..count].iter_mut().zip(pixels.chunks_exact(4)) {
            *dst = u32::from_ne_bytes([s[0], s[1], s[2], s[3]]);
        }
        let mut enc_buf = [0u8; 1024 * 4 + 16];
        let written = rle_encode_u32_into(&px_u32[..count], &mut enc_buf);
        out.extend_from_slice(&enc_buf[..written]);
        return Ok(());
    }
    let mut i = 0usize;
    while i < count {
        let cur = read_px32(pixels, i);
        let max_run = (count - i).min(128);
        if max_run >= 2 && read_px32(pixels, i + 1) == cur {
            let mut run = 2usize;
            let cur64 = (cur as u64) | ((cur as u64) << 32);
            while run + 2 <= max_run {
                let off = (i + run) * 4;
                let pair = u64::from_ne_bytes([
                    pixels[off],
                    pixels[off + 1],
                    pixels[off + 2],
                    pixels[off + 3],
                    pixels[off + 4],
                    pixels[off + 5],
                    pixels[off + 6],
                    pixels[off + 7],
                ]);
                if pair != cur64 {
                    break;
                }
                run += 2;
            }
            if run < max_run && read_px32(pixels, i + run) == cur {
                run += 1;
            }
            out.reserve(5);
            out.push(0x80 | ((run - 1) as u8));
            out.extend_from_slice(&pixels[i * 4..i * 4 + 4]);
            i += run;
        } else {
            let start = i;
            let limit = (start + 128).min(count);
            i += 1;
            if i < limit {
                let mut prev = read_px32(pixels, i);
                while i + 1 < limit {
                    let next = read_px32(pixels, i + 1);
                    if prev == next {
                        break;
                    }
                    prev = next;
                    i += 1;
                }
                if i + 1 == limit && (limit == count || read_px32(pixels, limit) != prev) {
                    i = limit;
                }
            }
            let lit_len = i - start;
            let byte_len = lit_len * 4;
            out.reserve(1 + byte_len);
            out.push((lit_len - 1) as u8);
            out.extend_from_slice(&pixels[start * 4..start * 4 + byte_len]);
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
    let expected_bytes = expected_pixels
        .checked_mul(4)
        .ok_or(SxrdError::LengthOverflow)?;
    if expected_bytes > MAX_FRAME_BYTES {
        out.clear();
        return Err(SxrdError::FrameTooLarge(expected_bytes));
    }
    // Every RLE token takes at least 5 bytes on the wire and expands to at most 128 pixels (512 bytes).
    let wire_cap = (encoded.len() / 5).saturating_mul(512);

    let mut cursor = 0usize;
    let mut produced = 0usize;
    if expected_bytes <= wire_cap {
        if out.len() < expected_bytes {
            out.try_reserve(expected_bytes - out.len())
                .map_err(|_| {
                    out.clear();
                    SxrdError::LengthOverflow
                })?;
            out.resize(expected_bytes, 0);
        } else {
            out.truncate(expected_bytes);
        }
        let mut out_pos = 0usize;
        while cursor < encoded.len() {
            let ctrl = encoded[cursor];
            cursor += 1;
            let run = ((ctrl & 0x7F) as usize) + 1;
            if run > expected_pixels - produced {
                out.clear();
                return Err(SxrdError::CorruptRleStream);
            }
            let bytes = run * 4;
            let dst = &mut out[out_pos..out_pos + bytes];
            if (ctrl & 0x80) != 0 {
                if encoded.len() - cursor < 4 {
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
                fill_rgba_pattern(dst, px);
            } else {
                if encoded.len() - cursor < bytes {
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

    out.clear();
    out.try_reserve(expected_bytes.min(wire_cap))
        .map_err(|_| SxrdError::LengthOverflow)?;

    while cursor < encoded.len() {
        let ctrl = encoded[cursor];
        cursor += 1;
        let run = ((ctrl & 0x7F) as usize) + 1;
        if run > expected_pixels - produced {
            out.clear();
            return Err(SxrdError::CorruptRleStream);
        }
        let bytes = run * 4;
        if out.capacity() - out.len() < bytes && out.try_reserve(bytes).is_err() {
            out.clear();
            return Err(SxrdError::LengthOverflow);
        }
        if (ctrl & 0x80) != 0 {
            if encoded.len() - cursor < 4 {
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
            fill_rgba_pattern(&mut out[start..start + bytes], px);
        } else {
            if encoded.len() - cursor < bytes {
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
    let len = encoded.len();
    while cursor < len {
        let ctrl = encoded[cursor];
        cursor += 1;
        let run = ((ctrl & 0x7F) as usize) + 1;
        if run > expected_pixels - produced {
            return Err(SxrdError::CorruptRleStream);
        }
        let step = if (ctrl & 0x80) != 0 { 4 } else { run * 4 };
        if len - cursor < step {
            return Err(SxrdError::Truncated);
        }
        cursor += step;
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

/// Compares two equal-length byte slices using 32-byte / 8-byte `u64` SWAR XOR-accumulate.
#[inline]
fn slice_differs_u64(a: &[u8], b: &[u8]) -> bool {
    debug_assert_eq!(a.len(), b.len());
    let mut ac = a.chunks_exact(32);
    let mut bc = b.chunks_exact(32);
    for (x, y) in ac.by_ref().zip(bc.by_ref()) {
        let d0 = u64::from_ne_bytes(x[0..8].try_into().unwrap())
            ^ u64::from_ne_bytes(y[0..8].try_into().unwrap());
        let d1 = u64::from_ne_bytes(x[8..16].try_into().unwrap())
            ^ u64::from_ne_bytes(y[8..16].try_into().unwrap());
        let d2 = u64::from_ne_bytes(x[16..24].try_into().unwrap())
            ^ u64::from_ne_bytes(y[16..24].try_into().unwrap());
        let d3 = u64::from_ne_bytes(x[24..32].try_into().unwrap())
            ^ u64::from_ne_bytes(y[24..32].try_into().unwrap());
        if (d0 | d1 | d2 | d3) != 0 {
            return true;
        }
    }
    let mut a8 = ac.remainder().chunks_exact(8);
    let mut b8 = bc.remainder().chunks_exact(8);
    for (x, y) in a8.by_ref().zip(b8.by_ref()) {
        if u64::from_ne_bytes(x.try_into().unwrap()) != u64::from_ne_bytes(y.try_into().unwrap()) {
            return true;
        }
    }
    a8.remainder() != b8.remainder()
}

/// Detects dirty tiles between `prev_rgba` (`None` = all tiles dirty) and `curr_rgba`.
/// Scans in row-major strips using `u64` SWAR 8-byte comparisons for linear cache streaming.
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

    let Some(prev) = prev_rgba else {
        let mut dirty = Vec::with_capacity(tiles_x * tiles_y);
        for ty in 0..tiles_y {
            let y0 = ty * ts;
            let th = (h - y0).min(ts);
            for tx in 0..tiles_x {
                let x0 = tx * ts;
                let tw = (w - x0).min(ts);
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
        return Ok(dirty);
    };

    // MAX_SIDE (4096) / Tile16 (16) == 256 max tiles per row -> fits in [u64; 4].
    let mut dirty = Vec::new();
    let row_stride = w * 4;
    let tile_row_bytes = ts * 4;

    for ty in 0..tiles_y {
        let y0 = ty * ts;
        let th = (h - y0).min(ts);
        let strip_start = y0 * row_stride;
        let strip_end = (y0 + th) * row_stride;
        if prev[strip_start..strip_end] == curr_rgba[strip_start..strip_end] {
            continue;
        }

        let mut dirty_bits = [0u64; 4];
        let mut dirty_count = 0usize;

        for row in 0..th {
            if dirty_count == tiles_x {
                break;
            }
            let row_off = (y0 + row) * row_stride;
            let prev_row = &prev[row_off..row_off + row_stride];
            let curr_row = &curr_rgba[row_off..row_off + row_stride];
            if prev_row == curr_row {
                continue;
            }

            let mut byte_x = 0usize;
            for tx in 0..tiles_x {
                let end_x = (byte_x + tile_row_bytes).min(row_stride);
                let word = tx >> 6;
                let bit = 1u64 << (tx & 63);
                if (dirty_bits[word] & bit) == 0
                    && slice_differs_u64(&prev_row[byte_x..end_x], &curr_row[byte_x..end_x])
                {
                    dirty_bits[word] |= bit;
                    dirty_count += 1;
                }
                byte_x = end_x;
            }
        }

        if dirty_count > 0 {
            dirty.reserve(dirty_count);
            for (w_idx, &word_val) in dirty_bits.iter().enumerate() {
                let mut bits = word_val;
                while bits != 0 {
                    let tz = bits.trailing_zeros() as usize;
                    let tx = (w_idx << 6) | tz;
                    let x0 = tx * ts;
                    let tw = (w - x0).min(ts);
                    dirty.push(DirtyTile {
                        tx: tx as u16,
                        ty: ty as u16,
                        x: x0 as u16,
                        y: y0 as u16,
                        width: tw as u16,
                        height: th as u16,
                    });
                    bits &= bits - 1;
                }
            }
        }
    }
    Ok(dirty)
}

#[inline]
fn prepare_tile_row_u32(dst: &mut [u32], curr: &[u8], prev: Option<&[u8]>, mask: u8) {
    debug_assert_eq!(dst.len() * 4, curr.len());
    if mask == 0xFF {
        match prev {
            None => {
                let mut d4 = dst.chunks_exact_mut(4);
                let mut c16 = curr.chunks_exact(16);
                for (d, c) in d4.by_ref().zip(c16.by_ref()) {
                    d[0] = u32::from_ne_bytes([c[0], c[1], c[2], c[3]]);
                    d[1] = u32::from_ne_bytes([c[4], c[5], c[6], c[7]]);
                    d[2] = u32::from_ne_bytes([c[8], c[9], c[10], c[11]]);
                    d[3] = u32::from_ne_bytes([c[12], c[13], c[14], c[15]]);
                }
                for (d, c) in d4.into_remainder().iter_mut().zip(c16.remainder().chunks_exact(4)) {
                    *d = u32::from_ne_bytes([c[0], c[1], c[2], c[3]]);
                }
            }
            Some(p) => {
                let mut d4 = dst.chunks_exact_mut(4);
                let mut c16 = curr.chunks_exact(16);
                let mut p16 = p.chunks_exact(16);
                for ((d, c), pv) in d4.by_ref().zip(c16.by_ref()).zip(p16.by_ref()) {
                    d[0] = u32::from_ne_bytes([c[0], c[1], c[2], c[3]])
                        ^ u32::from_ne_bytes([pv[0], pv[1], pv[2], pv[3]]);
                    d[1] = u32::from_ne_bytes([c[4], c[5], c[6], c[7]])
                        ^ u32::from_ne_bytes([pv[4], pv[5], pv[6], pv[7]]);
                    d[2] = u32::from_ne_bytes([c[8], c[9], c[10], c[11]])
                        ^ u32::from_ne_bytes([pv[8], pv[9], pv[10], pv[11]]);
                    d[3] = u32::from_ne_bytes([c[12], c[13], c[14], c[15]])
                        ^ u32::from_ne_bytes([pv[12], pv[13], pv[14], pv[15]]);
                }
                for ((d, c), pv) in d4
                    .into_remainder()
                    .iter_mut()
                    .zip(c16.remainder().chunks_exact(4))
                    .zip(p16.remainder().chunks_exact(4))
                {
                    *d = u32::from_ne_bytes([c[0], c[1], c[2], c[3]])
                        ^ u32::from_ne_bytes([pv[0], pv[1], pv[2], pv[3]]);
                }
            }
        }
        return;
    }

    let mask32 = u32::from_ne_bytes([mask, mask, mask, 0xFF]);
    match prev {
        None => {
            for (d, c) in dst.iter_mut().zip(curr.chunks_exact(4)) {
                *d = u32::from_ne_bytes([c[0], c[1], c[2], c[3]]) & mask32;
            }
        }
        Some(p) => {
            for ((d, c), pv) in dst
                .iter_mut()
                .zip(curr.chunks_exact(4))
                .zip(p.chunks_exact(4))
            {
                *d = (u32::from_ne_bytes([c[0], c[1], c[2], c[3]]) & mask32)
                    ^ u32::from_ne_bytes([pv[0], pv[1], pv[2], pv[3]]);
            }
        }
    }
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

    let init_cap = if keyframe {
        DAMAGE_HEADER_LEN + (curr_rgba.len() / 2).max(dirty.len() * 64)
    } else {
        DAMAGE_HEADER_LEN + dirty.len() * 256
    };
    let mut out = Vec::with_capacity(init_cap);
    out.resize(DAMAGE_HEADER_LEN, 0);
    header.encode(&mut out[..DAMAGE_HEADER_LEN])?;

    let w = width as usize;
    let row_stride = w * 4;
    // Max tile is 32x32 pixels: stack-resident (zero internal heap alloc).
    let mut tile_u32 = [0u32; 32 * 32];
    let mut enc_buf = [0u8; 32 * 32 * 4 + 16];

    for tile in &dirty {
        let tw = tile.width as usize;
        let th = tile.height as usize;
        let x0 = tile.x as usize;
        let y0 = tile.y as usize;
        let row_bytes = tw * 4;
        let total_px = tw * th;

        for row in 0..th {
            let src_off = (y0 + row) * row_stride + x0 * 4;
            let curr_slice = &curr_rgba[src_off..src_off + row_bytes];
            let prev_slice = prev_rgba.map(|p| &p[src_off..src_off + row_bytes]);
            prepare_tile_row_u32(
                &mut tile_u32[row * tw..row * tw + tw],
                curr_slice,
                prev_slice,
                mask,
            );
        }

        let written = rle_encode_u32_into(&tile_u32[..total_px], &mut enc_buf);
        let payload_len = u32::try_from(written).map_err(|_| SxrdError::LengthOverflow)?;

        out.reserve(TILE_RECORD_HEADER_LEN + written);
        out.extend_from_slice(&tile.tx.to_le_bytes());
        out.extend_from_slice(&tile.ty.to_le_bytes());
        out.extend_from_slice(&payload_len.to_le_bytes());
        out.extend_from_slice(&enc_buf[..written]);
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
    if w == 0 || h == 0 {
        return Ok(());
    }
    let stride = fb.width;
    if x == 0 && w == stride {
        let start = y * stride;
        let px_count = h * stride;
        blit_rgba_row_to_rgb32(
            &rgba[start * 4..(start + px_count) * 4],
            &mut fb.pixels[start..start + px_count],
        );
        return Ok(());
    }
    let row_bytes = w * 4;
    for row in 0..h {
        let src_row = ((y + row) * stride + x) * 4;
        let dst_row = (y + row) * stride + x;
        blit_rgba_row_to_rgb32(
            &rgba[src_row..src_row + row_bytes],
            &mut fb.pixels[dst_row..dst_row + w],
        );
    }
    Ok(())
}

/// Decodes a Pass-1-validated keyframe tile into a contiguous L1-hot stack buffer
/// (zero per-tile memset, zero row-wrapping branches during RLE), then blits rows via NEON/SWAR.
#[inline]
#[allow(clippy::too_many_arguments)]
fn apply_validated_keyframe_tile(
    encoded: &[u8],
    tile_buf: &mut [u8; 32 * 32 * 4],
    target_rgba: &mut [u8],
    mut fb: Option<&mut Framebuffer>,
    w: usize,
    x0: usize,
    y0: usize,
    tw: usize,
    th: usize,
) {
    // Fast path for solid-color keyframe tiles (all tokens are runs of the same pixel).
    if encoded.len() >= 5 && encoded.len() <= 45 && encoded.len() % 5 == 0 {
        let px = [encoded[1], encoded[2], encoded[3], encoded[4]];
        let mut all_same = (encoded[0] & 0x80) != 0;
        let mut k = 5usize;
        while all_same && k < encoded.len() {
            if (encoded[k] & 0x80) == 0 || encoded[k + 1..k + 5] != px {
                all_same = false;
            }
            k += 5;
        }
        if all_same {
            let rgb32 = u32::from_be_bytes(px) >> 8;
            let row_bytes = tw * 4;
            for row in 0..th {
                let px_off = (y0 + row) * w + x0;
                fill_rgba_pattern(&mut target_rgba[px_off * 4..px_off * 4 + row_bytes], px);
                if let Some(fb_mut) = fb.as_deref_mut() {
                    fb_mut.pixels[px_off..px_off + tw].fill(rgb32);
                }
            }
            return;
        }
    }

    // General keyframe tile: linear RLE decode into 4 KiB L1-resident stack buffer.
    let mut cursor = 0usize;
    let mut out_pos = 0usize;
    let len = encoded.len();
    while cursor < len {
        let ctrl = encoded[cursor];
        cursor += 1;
        let run = ((ctrl & 0x7F) as usize) + 1;
        let bytes = run * 4;
        if (ctrl & 0x80) != 0 {
            let px = [
                encoded[cursor],
                encoded[cursor + 1],
                encoded[cursor + 2],
                encoded[cursor + 3],
            ];
            cursor += 4;
            fill_rgba_pattern(&mut tile_buf[out_pos..out_pos + bytes], px);
        } else {
            tile_buf[out_pos..out_pos + bytes].copy_from_slice(&encoded[cursor..cursor + bytes]);
            cursor += bytes;
        }
        out_pos += bytes;
    }

    // Row-wise bulk copy + vectorized RGBA -> 0x00RRGGBB blit.
    let row_bytes = tw * 4;
    let mut src_off = 0usize;
    if let Some(fb_mut) = fb {
        for row in 0..th {
            let px_off = (y0 + row) * w + x0;
            let src_row = &tile_buf[src_off..src_off + row_bytes];
            target_rgba[px_off * 4..px_off * 4 + row_bytes].copy_from_slice(src_row);
            blit_rgba_row_to_rgb32(src_row, &mut fb_mut.pixels[px_off..px_off + tw]);
            src_off += row_bytes;
        }
    } else {
        for row in 0..th {
            let byte_off = ((y0 + row) * w + x0) * 4;
            target_rgba[byte_off..byte_off + row_bytes]
                .copy_from_slice(&tile_buf[src_off..src_off + row_bytes]);
            src_off += row_bytes;
        }
    }
}

/// Applies a Pass-1-validated delta-XOR RLE tile stream directly into `target_rgba` and optional `fb`,
/// skipping zero-XOR delta runs in O(1) when safe.
#[inline]
#[allow(clippy::too_many_arguments)]
fn apply_validated_delta_tile(
    encoded: &[u8],
    target_rgba: &mut [u8],
    mut fb: Option<&mut Framebuffer>,
    w: usize,
    x0: usize,
    y0: usize,
    tw: usize,
    fb_synced: bool,
) {
    let mut cursor = 0usize;
    let mut row = 0usize;
    let mut col = 0usize;
    let len = encoded.len();

    while cursor < len {
        let ctrl = encoded[cursor];
        cursor += 1;
        let mut rem = ((ctrl & 0x7F) as usize) + 1;

        if (ctrl & 0x80) != 0 {
            let px = [
                encoded[cursor],
                encoded[cursor + 1],
                encoded[cursor + 2],
                encoded[cursor + 3],
            ];
            cursor += 4;

            if px == [0, 0, 0, 0] {
                if fb.is_none() || fb_synced {
                    let adv = col + rem;
                    if adv < tw {
                        col = adv;
                    } else {
                        row += adv / tw;
                        col = adv % tw;
                    }
                } else if let Some(fb_mut) = fb.as_deref_mut() {
                    while rem > 0 {
                        let take = rem.min(tw - col);
                        let px_off = (y0 + row) * w + x0 + col;
                        let byte_off = px_off * 4;
                        blit_rgba_row_to_rgb32(
                            &target_rgba[byte_off..byte_off + take * 4],
                            &mut fb_mut.pixels[px_off..px_off + take],
                        );
                        col += take;
                        if col == tw {
                            col = 0;
                            row += 1;
                        }
                        rem -= take;
                    }
                }
                continue;
            }

            let px32 = u32::from_ne_bytes(px);
            while rem > 0 {
                let take = rem.min(tw - col);
                let px_off = (y0 + row) * w + x0 + col;
                let byte_off = px_off * 4;
                let fb_slice = fb
                    .as_deref_mut()
                    .map(|fb_mut| &mut fb_mut.pixels[px_off..px_off + take]);
                xor_rgba_const_row(
                    &mut target_rgba[byte_off..byte_off + take * 4],
                    px32,
                    fb_slice,
                );
                col += take;
                if col == tw {
                    col = 0;
                    row += 1;
                }
                rem -= take;
            }
        } else {
            let mut lit_pos = cursor;
            cursor += rem * 4;
            while rem > 0 {
                let take = rem.min(tw - col);
                let byte_len = take * 4;
                let src_slice = &encoded[lit_pos..lit_pos + byte_len];
                let px_off = (y0 + row) * w + x0 + col;
                let byte_off = px_off * 4;
                let dst_slice = &mut target_rgba[byte_off..byte_off + byte_len];
                if let Some(fb_mut) = fb.as_deref_mut() {
                    xor_rgba_row_and_blit(
                        dst_slice,
                        src_slice,
                        &mut fb_mut.pixels[px_off..px_off + take],
                    );
                } else {
                    xor_rgba_row_only(dst_slice, src_slice);
                }
                lit_pos += byte_len;
                col += take;
                if col == tw {
                    col = 0;
                    row += 1;
                }
                rem -= take;
            }
        }
    }
}

/// Decodes a complete `SXRD` wire frame into `target_rgba` (RGBA8888),
/// optionally blitting every updated tile into `fb` (`0x00RRGGBB`).
pub fn decode_damage_frame_with_blit(
    wire: &[u8],
    target_rgba: &mut [u8],
    fb: Option<&mut Framebuffer>,
    width: u16,
    height: u16,
    _scratch_tile: &mut Vec<u8>,
) -> Result<DecodedDamageFrame, SxrdError> {
    decode_damage_frame_with_blit_inner(wire, target_rgba, fb, width, height, false)
}

fn decode_damage_frame_with_blit_inner(
    wire: &[u8],
    target_rgba: &mut [u8],
    mut fb: Option<&mut Framebuffer>,
    width: u16,
    height: u16,
    fb_synced: bool,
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

    // Pass 2: apply validated tiles (keyframe uses L1-hot stack tile + solid fast path;
    // delta-XOR applies directly with O(1) zero-run skip).
    let mut cursor = DAMAGE_HEADER_LEN;
    if keyframe {
        let mut tile_buf = [0u8; 32 * 32 * 4];
        for tile in &dirty_tiles {
            let payload_len = u32::from_le_bytes([
                wire[cursor + 4],
                wire[cursor + 5],
                wire[cursor + 6],
                wire[cursor + 7],
            ]) as usize;
            cursor += TILE_RECORD_HEADER_LEN;
            let end = cursor + payload_len;

            apply_validated_keyframe_tile(
                &wire[cursor..end],
                &mut tile_buf,
                target_rgba,
                fb.as_deref_mut(),
                w,
                tile.x as usize,
                tile.y as usize,
                tile.width as usize,
                tile.height as usize,
            );
            cursor = end;
        }
    } else {
        for tile in &dirty_tiles {
            let payload_len = u32::from_le_bytes([
                wire[cursor + 4],
                wire[cursor + 5],
                wire[cursor + 6],
                wire[cursor + 7],
            ]) as usize;
            cursor += TILE_RECORD_HEADER_LEN;
            let end = cursor + payload_len;

            apply_validated_delta_tile(
                &wire[cursor..end],
                target_rgba,
                fb.as_deref_mut(),
                w,
                tile.x as usize,
                tile.y as usize,
                tile.width as usize,
                fb_synced,
            );
            cursor = end;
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
    decode_damage_frame_with_blit_inner(wire, target_rgba, None, width, height, true)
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
        self.compact_input();
        self.input.extend_from_slice(bytes);
    }

    fn compact_input(&mut self) {
        const COMPACT_THRESHOLD: usize = 64 * 1024;
        if self.input_pos == self.input.len() {
            self.input.clear();
            self.input_pos = 0;
        } else if self.input_pos >= COMPACT_THRESHOLD && self.input_pos * 2 >= self.input.len() {
            let rem = self.input.len() - self.input_pos;
            self.input.copy_within(self.input_pos.., 0);
            self.input.truncate(rem);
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
            let decoded = decode_damage_frame_with_blit_inner(
                wire,
                &mut self.rgba,
                Some(&mut self.fb),
                header.frame_width,
                header.frame_height,
                true,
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

        let decoded = decode_damage_frame_with_blit_inner(
            wire,
            &mut self.rgba,
            Some(&mut self.fb),
            header.frame_width,
            header.frame_height,
            true,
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
