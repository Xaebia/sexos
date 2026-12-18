// SPDX-License-Identifier: GPL-3.0-only
//! Pure `#![no_std]` + `alloc` (`#![forbid(unsafe_code)]`) Tether Remote Screen &
//! Audio Transport (`SXRD`, `SXIN` 24 B, `XA`), plus `ScreenShareBank` (`960x540`,
//! `4 MiB` seqlock bank, `INTERVAL_MS = 66`, `WRITER_SLOT = 1015`, `CLIENT_SLOT = 264`)
//! and `TetherScreenShareSimulator` for `live://tether/screen`.

use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::sync::atomic::{fence, AtomicU32, Ordering};

// ============================================================================
// Constants matching `sex_pdx::screen_share` and Tether wire codecs
// ============================================================================

/// Display's write-capable slot for the screen-share bank.
pub const WRITER_SLOT: u64 = 1015;
/// Program rows' read-only slot for the screen-share bank.
pub const CLIENT_SLOT: u64 = 264;
/// Total size of the shared `ScreenShareBank` (4 MiB).
pub const SCREEN_SHARE_BANK_BYTES: usize = 4 * 1024 * 1024;
/// Maximum shared picture width (`960`).
pub const SCREEN_SHARE_MAX_W: usize = 960;
/// Maximum shared picture height (`540`).
pub const SCREEN_SHARE_MAX_H: usize = 540;
/// Maximum pixel count per slot (`960 * 540`).
pub const SCREEN_SHARE_MAX_PIXELS: usize = SCREEN_SHARE_MAX_W * SCREEN_SHARE_MAX_H;
/// Bank header size in bytes (4 KiB page).
pub const SCREEN_SHARE_HEADER_BYTES: usize = 4096;
/// Double-buffered slot count.
pub const SCREEN_SHARE_SLOTS: usize = 2;
/// Pixel payload byte length per slot (`960 * 540 * 4`).
pub const SCREEN_SHARE_SLOT_BYTES: usize = SCREEN_SHARE_MAX_PIXELS * 4;
/// Minimum interval in milliseconds between Display screen-share publishes (`66 ms`).
pub const INTERVAL_MS: u64 = 66;
/// Maximum window title length stored in the bank header.
pub const TITLE_BYTES: usize = 64;

pub const SHARE_KIND_SCREEN: u64 = 1;
pub const SHARE_KIND_WINDOW: u64 = 2;

const _: () = assert!(
    SCREEN_SHARE_HEADER_BYTES + SCREEN_SHARE_SLOTS * SCREEN_SHARE_SLOT_BYTES
        <= SCREEN_SHARE_BANK_BYTES
);

const BANK_MAGIC_VAL: u32 = 0x5348_5253; // "SRHS"
const W_MAGIC: usize = 0;
const W_ACTIVE: usize = 1;
const W_SEQ: usize = 2;
const W_ACTIVE_SLOT: usize = 3;
const W_TARGET: usize = 4;
const W_KIND: usize = 5;
const W_SESSION: usize = 6;
const W_TITLE_LEN: usize = 7;
const W_TITLE_BASE: usize = 16; // byte offset 64 -> word 16 (16 words = 64 bytes)
const W_SLOT_META_BASE: usize = 64; // byte offset 256 -> word 64
const W_SLOT_META_WORDS: usize = 4; // 16 bytes per slot meta
const W_HEADER_WORDS: usize = SCREEN_SHARE_HEADER_BYTES / 4;
const W_SLOT_WORDS: usize = SCREEN_SHARE_SLOT_BYTES / 4;

/// 64-bit FNV-1a offset basis.
pub const FNV1A64_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
/// 64-bit FNV-1a prime.
pub const FNV1A64_PRIME: u64 = 0x0000_0100_0000_01b3;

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

#[inline]
pub const fn fnv1a64(bytes: &[u8]) -> u64 {
    fnv1a64_update(FNV1A64_OFFSET, bytes)
}

// ============================================================================
// Safe 4 MiB Seqlock `ScreenShareBank` (zero unsafe!)
// ============================================================================

/// Metadata describing an active screen share stored in [`ScreenShareBank`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ScreenShareInfo {
    pub target: u32,
    pub kind: u64,
    pub session: u32,
    pub title: [u8; TITLE_BYTES],
    pub title_len: usize,
}

impl ScreenShareInfo {
    pub fn title(&self) -> &[u8] {
        &self.title[..self.title_len]
    }
}

/// Decoded frame metadata read from [`ScreenShareBank::read`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ScreenShareFrame {
    pub seq: u32,
    pub width: usize,
    pub height: usize,
}

/// Safe `#![forbid(unsafe_code)]` 4 MiB double-buffered seqlock bank mirroring
/// `sex_pdx::screen_share::Bank` (`960x540`, `INTERVAL_MS = 66`, `WRITER_SLOT = 1015`,
/// `CLIENT_SLOT = 264`).
pub struct ScreenShareBank {
    words: Vec<AtomicU32>,
}

impl Default for ScreenShareBank {
    fn default() -> Self {
        Self::new()
    }
}

impl ScreenShareBank {
    /// Allocates a zeroed 4 MiB [`ScreenShareBank`].
    pub fn new() -> Self {
        let total_words = SCREEN_SHARE_BANK_BYTES / 4;
        let mut words = Vec::with_capacity(total_words);
        for _ in 0..total_words {
            words.push(AtomicU32::new(0));
        }
        Self { words }
    }

    #[inline]
    pub const fn byte_len(&self) -> usize {
        SCREEN_SHARE_BANK_BYTES
    }

    #[inline]
    fn load(&self, word_idx: usize) -> u32 {
        self.words[word_idx].load(Ordering::Acquire)
    }

    #[inline]
    fn store(&self, word_idx: usize, val: u32) {
        self.words[word_idx].store(val, Ordering::Release);
    }

    /// Display: begins a screen share session for `target` PD.
    pub fn start(&self, target: u32, kind: u64, session: u32, title: &[u8]) {
        self.store(W_ACTIVE, 0);
        let n = title.len().min(TITLE_BYTES);
        let mut title_words = [0u32; TITLE_BYTES / 4];
        for (i, &b) in title[..n].iter().enumerate() {
            title_words[i / 4] |= (b as u32) << ((i % 4) * 8);
        }
        for (idx, w) in title_words.iter().enumerate() {
            self.store(W_TITLE_BASE + idx, *w);
        }
        self.store(W_TITLE_LEN, n as u32);
        self.store(W_TARGET, target);
        self.store(W_KIND, kind as u32);
        self.store(W_SESSION, session);
        self.store(W_MAGIC, BANK_MAGIC_VAL);
        self.store(W_ACTIVE, 1);
    }

    /// Display: stops the share and scrubs both pixel slots.
    pub fn stop(&self) {
        self.store(W_ACTIVE, 0);
        self.store(W_TARGET, 0);
        self.store(W_SESSION, 0);
        for slot in 0..SCREEN_SHARE_SLOTS {
            let meta = W_SLOT_META_BASE + slot * W_SLOT_META_WORDS;
            self.store(meta, 0);
            self.store(meta + 1, 0);
            let px_base = W_HEADER_WORDS + slot * W_SLOT_WORDS;
            for i in 0..SCREEN_SHARE_MAX_PIXELS {
                self.words[px_base + i].store(0, Ordering::Relaxed);
            }
        }
        self.store(W_SEQ, 0);
    }

    /// Reads the active share header if active and initialized.
    pub fn info(&self) -> Option<ScreenShareInfo> {
        if self.load(W_MAGIC) != BANK_MAGIC_VAL || self.load(W_ACTIVE) != 1 {
            return None;
        }
        let mut title = [0u8; TITLE_BYTES];
        for w_idx in 0..(TITLE_BYTES / 4) {
            let w = self.load(W_TITLE_BASE + w_idx);
            let bytes = w.to_le_bytes();
            title[w_idx * 4..w_idx * 4 + 4].copy_from_slice(&bytes);
        }
        let title_len = (self.load(W_TITLE_LEN) as usize).min(TITLE_BYTES);
        Some(ScreenShareInfo {
            target: self.load(W_TARGET),
            kind: self.load(W_KIND) as u64,
            session: self.load(W_SESSION),
            title,
            title_len,
        })
    }

    /// Display: publishes a `w` x `h` (`<= 960x540`) packed pixel frame into the
    /// inactive seqlock slot and flips `ACTIVE_SLOT`.
    pub fn publish_pixels(&self, w: usize, h: usize, pixels: &[u32]) -> Option<u32> {
        if w == 0
            || h == 0
            || w > SCREEN_SHARE_MAX_W
            || h > SCREEN_SHARE_MAX_H
            || pixels.len() < w * h
            || self.load(W_ACTIVE) != 1
        {
            return None;
        }
        let slot = ((self.load(W_ACTIVE_SLOT) ^ 1) & 1) as usize;
        let meta = W_SLOT_META_BASE + slot * W_SLOT_META_WORDS;
        let next = self.load(W_SEQ).wrapping_add(1).max(1);
        // Mark odd sequence while writing pixels.
        self.store(meta, next.wrapping_mul(2) | 1);
        fence(Ordering::Release);

        let px_base = W_HEADER_WORDS + slot * W_SLOT_WORDS;
        for (i, &px) in pixels[..w * h].iter().enumerate() {
            self.words[px_base + i].store(px, Ordering::Relaxed);
        }

        self.store(meta + 1, (w as u32) | ((h as u32) << 16));
        self.store(meta, next.wrapping_mul(2));
        self.store(W_ACTIVE_SLOT, slot as u32);
        self.store(W_SEQ, next);
        Some(next)
    }

    /// Display: publishes a `w` x `h` RGBA8888 frame into the inactive seqlock slot.
    pub fn publish_rgba8(&self, w: usize, h: usize, rgba8: &[u8]) -> Option<u32> {
        let count = w.checked_mul(h)?;
        let needed_bytes = count.checked_mul(4)?;
        if w == 0
            || h == 0
            || w > SCREEN_SHARE_MAX_W
            || h > SCREEN_SHARE_MAX_H
            || rgba8.len() < needed_bytes
            || self.load(W_ACTIVE) != 1
        {
            return None;
        }
        let slot = ((self.load(W_ACTIVE_SLOT) ^ 1) & 1) as usize;
        let meta = W_SLOT_META_BASE + slot * W_SLOT_META_WORDS;
        let next = self.load(W_SEQ).wrapping_add(1).max(1);
        self.store(meta, next.wrapping_mul(2) | 1);
        fence(Ordering::Release);

        let px_base = W_HEADER_WORDS + slot * W_SLOT_WORDS;
        for (i, px) in rgba8[..needed_bytes].chunks_exact(4).enumerate() {
            self.words[px_base + i].store(u32::from_le_bytes([px[0], px[1], px[2], px[3]]), Ordering::Relaxed);
        }

        self.store(meta + 1, (w as u32) | ((h as u32) << 16));
        self.store(meta, next.wrapping_mul(2));
        self.store(W_ACTIVE_SLOT, slot as u32);
        self.store(W_SEQ, next);
        Some(next)
    }

    /// Client: reads the newest frame into `out` when `seq > last`, verifying seqlock stability.
    pub fn read(&self, last: u32, out: &mut [u32]) -> Option<ScreenShareFrame> {
        if self.load(W_ACTIVE) != 1 {
            return None;
        }
        let seq = self.load(W_SEQ);
        if seq == 0 || seq == last {
            return None;
        }
        for _ in 0..4 {
            let slot = (self.load(W_ACTIVE_SLOT) & 1) as usize;
            let meta = W_SLOT_META_BASE + slot * W_SLOT_META_WORDS;
            let s0 = self.load(meta);
            if s0 == 0 || (s0 & 1) != 0 {
                continue;
            }
            let dims = self.load(meta + 1);
            let (w, h) = ((dims & 0xFFFF) as usize, (dims >> 16) as usize);
            if w == 0
                || h == 0
                || w > SCREEN_SHARE_MAX_W
                || h > SCREEN_SHARE_MAX_H
                || out.len() < w * h
            {
                return None;
            }
            let px_base = W_HEADER_WORDS + slot * W_SLOT_WORDS;
            for (i, dst) in out[..w * h].iter_mut().enumerate() {
                *dst = self.words[px_base + i].load(Ordering::Relaxed);
            }
            fence(Ordering::Acquire);
            if self.load(meta) == s0 {
                let frame_seq = s0 / 2;
                if frame_seq == last {
                    return None;
                }
                return Some(ScreenShareFrame {
                    seq: frame_seq,
                    width: w,
                    height: h,
                });
            }
        }
        None
    }

    /// Client: reads the newest frame as RGBA8888 bytes into `out_rgba`.
    pub fn read_rgba8(&self, last: u32, out_rgba: &mut [u8]) -> Option<ScreenShareFrame> {
        if self.load(W_ACTIVE) != 1 {
            return None;
        }
        let seq = self.load(W_SEQ);
        if seq == 0 || seq == last {
            return None;
        }
        for _ in 0..4 {
            let slot = (self.load(W_ACTIVE_SLOT) & 1) as usize;
            let meta = W_SLOT_META_BASE + slot * W_SLOT_META_WORDS;
            let s0 = self.load(meta);
            if s0 == 0 || (s0 & 1) != 0 {
                continue;
            }
            let dims = self.load(meta + 1);
            let (w, h) = ((dims & 0xFFFF) as usize, (dims >> 16) as usize);
            if w == 0 || h == 0 || w > SCREEN_SHARE_MAX_W || h > SCREEN_SHARE_MAX_H {
                return None;
            }
            let needed = w * h * 4;
            if out_rgba.len() < needed {
                return None;
            }
            let px_base = W_HEADER_WORDS + slot * W_SLOT_WORDS;
            for (i, dst) in out_rgba[..needed].chunks_exact_mut(4).enumerate() {
                let word = self.words[px_base + i].load(Ordering::Relaxed);
                dst.copy_from_slice(&word.to_le_bytes());
            }
            fence(Ordering::Acquire);
            if self.load(meta) == s0 {
                let frame_seq = s0 / 2;
                if frame_seq == last {
                    return None;
                }
                return Some(ScreenShareFrame {
                    seq: frame_seq,
                    width: w,
                    height: h,
                });
            }
        }
        None
    }
}

// ============================================================================
// `SXRD` Remote Display Damage Codec & `SXIN` (24 B) Input Wire Codec
// ============================================================================

/// Wire magic for remote display damage frames (`"SXRD"`).
pub const DISPLAY_MAGIC: [u8; 4] = *b"SXRD";
/// Wire version for remote display damage frames.
pub const DISPLAY_VERSION: u16 = 1;
/// Exact byte length of [`DamageFrameHeader`].
pub const DAMAGE_HEADER_LEN: usize = 20;
/// Exact byte length of each tile record header (`tx: u16, ty: u16, payload_len: u32`).
pub const TILE_RECORD_HEADER_LEN: usize = 8;

/// Frame flag: keyframe.
pub const DISPLAY_FLAG_KEYFRAME: u8 = 1 << 0;
/// Frame flag: payload tiles are delta-XORed against previous frame.
pub const DISPLAY_FLAG_DELTA_XOR: u8 = 1 << 1;
/// Frame flag: frame accompanies an `SXUI` presentation overlay.
pub const DISPLAY_FLAG_SXUI_OVERLAY: u8 = 1 << 2;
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
/// Maximum permitted framebuffer dimension.
pub const MAX_DISPLAY_DIM: u16 = 8192;

const _: () = assert!(DAMAGE_HEADER_LEN == 20);
const _: () = assert!(INPUT_EVENT_HEADER_LEN == 24);

/// Errors returned by the zero-panic remote display codec and input framer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DisplayError {
    Truncated,
    BufferTooSmall,
    InvalidMagic,
    UnsupportedVersion(u16),
    InvalidFlags(u8),
    InvalidTileSize(u8),
    InvalidDimensions,
    BufferLengthMismatch,
    TileOutOfBounds,
    CorruptRleStream,
    InvalidInputKind(u8),
    InvalidUtf8,
    ChecksumMismatch,
    LengthOverflow,
}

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
    pub const fn from_u8(raw: u8) -> Result<Self, DisplayError> {
        match raw {
            16 => Ok(Self::Tile16),
            32 => Ok(Self::Tile32),
            other => Err(DisplayError::InvalidTileSize(other)),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DamageRect {
    pub x: u16,
    pub y: u16,
    pub width: u16,
    pub height: u16,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DirtyTile {
    pub tx: u16,
    pub ty: u16,
    pub x: u16,
    pub y: u16,
    pub width: u16,
    pub height: u16,
}

#[inline]
pub fn framebuffer_byte_len(width: u16, height: u16) -> Result<usize, DisplayError> {
    validate_dimensions(width, height)?;
    (width as usize)
        .checked_mul(height as usize)
        .and_then(|px| px.checked_mul(4))
        .ok_or(DisplayError::LengthOverflow)
}

#[inline]
fn validate_dimensions(width: u16, height: u16) -> Result<(), DisplayError> {
    if width == 0 || height == 0 || width > MAX_DISPLAY_DIM || height > MAX_DISPLAY_DIM {
        return Err(DisplayError::InvalidDimensions);
    }
    Ok(())
}

#[derive(Clone, Debug)]
pub struct TileDamageDetector {
    width: u16,
    height: u16,
    tile_size: TileSize,
    prev_rgba: Option<Vec<u8>>,
}

impl TileDamageDetector {
    pub fn new(width: u16, height: u16, tile_size: TileSize) -> Result<Self, DisplayError> {
        validate_dimensions(width, height)?;
        Ok(Self {
            width,
            height,
            tile_size,
            prev_rgba: None,
        })
    }

    #[inline]
    pub const fn width(&self) -> u16 {
        self.width
    }

    #[inline]
    pub const fn height(&self) -> u16 {
        self.height
    }

    #[inline]
    pub const fn tile_size(&self) -> TileSize {
        self.tile_size
    }

    pub fn set_tile_size(&mut self, tile_size: TileSize) {
        self.tile_size = tile_size;
    }

    pub fn reset(&mut self) {
        self.prev_rgba = None;
    }

    pub fn detect_dirty_tiles(&self, curr_rgba: &[u8]) -> Result<Vec<DirtyTile>, DisplayError> {
        detect_dirty_tiles(
            self.prev_rgba.as_deref(),
            curr_rgba,
            self.width,
            self.height,
            self.tile_size,
        )
    }

    pub fn encode_next_frame(
        &mut self,
        curr_rgba: &[u8],
        frame_seq: u32,
        quality_level: u8,
    ) -> Result<Vec<u8>, DisplayError> {
        let encoded = encode_damage_frame(
            self.prev_rgba.as_deref(),
            curr_rgba,
            self.width,
            self.height,
            self.tile_size,
            frame_seq,
            quality_level,
        )?;
        let expected_len = framebuffer_byte_len(self.width, self.height)?;
        if self.prev_rgba.is_none() {
            self.prev_rgba = Some(vec![0u8; expected_len]);
        }
        if let Some(ref mut prev) = self.prev_rgba {
            let _ = decode_damage_frame(&encoded, prev, self.width, self.height)?;
        }
        Ok(encoded)
    }
}

pub fn detect_dirty_tiles(
    prev_rgba: Option<&[u8]>,
    curr_rgba: &[u8],
    width: u16,
    height: u16,
    tile_size: TileSize,
) -> Result<Vec<DirtyTile>, DisplayError> {
    let expected = framebuffer_byte_len(width, height)?;
    if curr_rgba.len() != expected {
        return Err(DisplayError::BufferLengthMismatch);
    }
    if let Some(prev) = prev_rgba {
        if prev.len() != expected {
            return Err(DisplayError::BufferLengthMismatch);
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

pub fn bounding_damage_rect(tiles: &[DirtyTile]) -> Option<DamageRect> {
    let first = tiles.first()?;
    let mut min_x = first.x;
    let mut min_y = first.y;
    let mut max_x = first.x.saturating_add(first.width);
    let mut max_y = first.y.saturating_add(first.height);

    for t in &tiles[1..] {
        if t.x < min_x {
            min_x = t.x;
        }
        if t.y < min_y {
            min_y = t.y;
        }
        let rx = t.x.saturating_add(t.width);
        let ry = t.y.saturating_add(t.height);
        if rx > max_x {
            max_x = rx;
        }
        if ry > max_y {
            max_y = ry;
        }
    }

    Some(DamageRect {
        x: min_x,
        y: min_y,
        width: max_x.saturating_sub(min_x),
        height: max_y.saturating_sub(min_y),
    })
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

pub fn rle_encode_rgba(pixels: &[u8], out: &mut Vec<u8>) -> Result<(), DisplayError> {
    if pixels.len() % 4 != 0 {
        return Err(DisplayError::BufferLengthMismatch);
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

pub fn rle_decode_rgba(
    encoded: &[u8],
    expected_pixels: usize,
    out: &mut Vec<u8>,
) -> Result<(), DisplayError> {
    out.clear();
    let expected_bytes = expected_pixels
        .checked_mul(4)
        .ok_or(DisplayError::LengthOverflow)?;
    out.reserve(expected_bytes);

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
            return Err(DisplayError::CorruptRleStream);
        }
        if (ctrl & 0x80) != 0 {
            if encoded.len().saturating_sub(cursor) < 4 {
                return Err(DisplayError::Truncated);
            }
            let px = &encoded[cursor..cursor + 4];
            cursor += 4;
            for _ in 0..run {
                out.extend_from_slice(px);
            }
        } else {
            let bytes = run * 4;
            if encoded.len().saturating_sub(cursor) < bytes {
                return Err(DisplayError::Truncated);
            }
            out.extend_from_slice(&encoded[cursor..cursor + bytes]);
            cursor += bytes;
        }
        produced += run;
    }

    if produced != expected_pixels {
        return Err(DisplayError::CorruptRleStream);
    }
    Ok(())
}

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
    pub fn encode(&self, out: &mut [u8]) -> Result<usize, DisplayError> {
        if out.len() < DAMAGE_HEADER_LEN {
            return Err(DisplayError::BufferTooSmall);
        }
        if self.magic != DISPLAY_MAGIC {
            return Err(DisplayError::InvalidMagic);
        }
        if self.version != DISPLAY_VERSION {
            return Err(DisplayError::UnsupportedVersion(self.version));
        }
        if (self.flags & !DISPLAY_ALLOWED_FLAGS) != 0 {
            return Err(DisplayError::InvalidFlags(self.flags));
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

    pub fn decode(buf: &[u8]) -> Result<Self, DisplayError> {
        if buf.len() < DAMAGE_HEADER_LEN {
            return Err(DisplayError::Truncated);
        }
        let magic = [buf[0], buf[1], buf[2], buf[3]];
        if magic != DISPLAY_MAGIC {
            return Err(DisplayError::InvalidMagic);
        }
        let version = u16::from_le_bytes([buf[4], buf[5]]);
        if version != DISPLAY_VERSION {
            return Err(DisplayError::UnsupportedVersion(version));
        }
        let flags = buf[6];
        if (flags & !DISPLAY_ALLOWED_FLAGS) != 0 {
            return Err(DisplayError::InvalidFlags(flags));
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
            return Err(DisplayError::InvalidFlags(reserved));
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

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DecodedDamageFrame {
    pub frame_seq: u32,
    pub keyframe: bool,
    pub tile_size: TileSize,
    pub quality_level: u8,
    pub dirty_tiles: Vec<DirtyTile>,
    pub bounding_rect: Option<DamageRect>,
}

pub fn encode_damage_frame(
    prev_rgba: Option<&[u8]>,
    curr_rgba: &[u8],
    width: u16,
    height: u16,
    tile_size: TileSize,
    frame_seq: u32,
    quality_level: u8,
) -> Result<Vec<u8>, DisplayError> {
    let dirty = detect_dirty_tiles(prev_rgba, curr_rgba, width, height, tile_size)?;
    if dirty.len() > u16::MAX as usize {
        return Err(DisplayError::LengthOverflow);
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
        let payload_len = u32::try_from(rle_buf.len()).map_err(|_| DisplayError::LengthOverflow)?;

        out.extend_from_slice(&tile.tx.to_le_bytes());
        out.extend_from_slice(&tile.ty.to_le_bytes());
        out.extend_from_slice(&payload_len.to_le_bytes());
        out.extend_from_slice(&rle_buf);
    }

    Ok(out)
}

pub fn decode_damage_frame(
    wire: &[u8],
    target_rgba: &mut [u8],
    width: u16,
    height: u16,
) -> Result<DecodedDamageFrame, DisplayError> {
    let header = DamageFrameHeader::decode(wire)?;
    if header.frame_width != width || header.frame_height != height {
        return Err(DisplayError::InvalidDimensions);
    }
    let expected_len = framebuffer_byte_len(width, height)?;
    if target_rgba.len() != expected_len {
        return Err(DisplayError::BufferLengthMismatch);
    }

    let ts = header.tile_size.pixels();
    let w = width as usize;
    let h = height as usize;
    let tiles_x = w.div_ceil(ts);
    let tiles_y = h.div_ceil(ts);
    let keyframe = (header.flags & DISPLAY_FLAG_KEYFRAME) != 0;

    let mut cursor = DAMAGE_HEADER_LEN;
    let mut dirty_tiles = Vec::with_capacity(header.tile_count as usize);
    let mut decoded_tile = Vec::new();

    for _ in 0..header.tile_count {
        if wire.len().saturating_sub(cursor) < TILE_RECORD_HEADER_LEN {
            return Err(DisplayError::Truncated);
        }
        let tx = u16::from_le_bytes([wire[cursor], wire[cursor + 1]]);
        let ty = u16::from_le_bytes([wire[cursor + 2], wire[cursor + 3]]);
        let payload_len = u32::from_le_bytes([
            wire[cursor + 4],
            wire[cursor + 5],
            wire[cursor + 6],
            wire[cursor + 7],
        ]) as usize;
        cursor += TILE_RECORD_HEADER_LEN;

        if (tx as usize) >= tiles_x || (ty as usize) >= tiles_y {
            return Err(DisplayError::TileOutOfBounds);
        }
        let end = cursor
            .checked_add(payload_len)
            .ok_or(DisplayError::LengthOverflow)?;
        if end > wire.len() {
            return Err(DisplayError::Truncated);
        }

        let x0 = (tx as usize) * ts;
        let y0 = (ty as usize) * ts;
        let tw = (w - x0).min(ts);
        let th = (h - y0).min(ts);
        let tile_pixels = tw * th;

        rle_decode_rgba(&wire[cursor..end], tile_pixels, &mut decoded_tile)?;
        cursor = end;

        let mut src_off = 0usize;
        for row in 0..th {
            let dst_row = ((y0 + row) * w + x0) * 4;
            let row_bytes = tw * 4;
            if keyframe {
                target_rgba[dst_row..dst_row + row_bytes]
                    .copy_from_slice(&decoded_tile[src_off..src_off + row_bytes]);
            } else {
                for b in 0..row_bytes {
                    target_rgba[dst_row + b] ^= decoded_tile[src_off + b];
                }
            }
            src_off += row_bytes;
        }

        dirty_tiles.push(DirtyTile {
            tx,
            ty,
            x: x0 as u16,
            y: y0 as u16,
            width: tw as u16,
            height: th as u16,
        });
    }

    if cursor != wire.len() {
        return Err(DisplayError::CorruptRleStream);
    }

    let bounding_rect = bounding_damage_rect(&dirty_tiles);
    Ok(DecodedDamageFrame {
        frame_seq: header.frame_seq,
        keyframe,
        tile_size: header.tile_size,
        quality_level: header.quality_level,
        dirty_tiles,
        bounding_rect,
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GovernorDecision {
    pub quality: u8,
    pub target_fps: u8,
    pub tile_size: TileSize,
    pub request_keyframe: bool,
}

#[derive(Clone, Debug)]
pub struct BandwidthGovernor {
    target_bps: u32,
    min_quality: u8,
    max_quality: u8,
    current_quality: u8,
    min_fps: u8,
    max_fps: u8,
    current_fps: u8,
    high_rtt_us: u32,
    ewma_rtt_us: u32,
    ewma_frame_bytes: u32,
    congested_streak: u8,
    clean_streak: u8,
}

impl BandwidthGovernor {
    pub const fn new(target_bps: u32, max_fps: u8) -> Self {
        let clamped_fps = if max_fps == 0 { 30 } else { max_fps };
        Self {
            target_bps,
            min_quality: 25,
            max_quality: 100,
            current_quality: 95,
            min_fps: 15,
            max_fps: clamped_fps,
            current_fps: clamped_fps,
            high_rtt_us: 45_000,
            ewma_rtt_us: 10_000,
            ewma_frame_bytes: 0,
            congested_streak: 0,
            clean_streak: 0,
        }
    }

    #[inline]
    pub const fn current_quality(&self) -> u8 {
        self.current_quality
    }

    #[inline]
    pub const fn current_fps(&self) -> u8 {
        self.current_fps
    }

    #[inline]
    pub const fn ewma_rtt_us(&self) -> u32 {
        self.ewma_rtt_us
    }

    pub fn on_frame_ack(
        &mut self,
        encoded_bytes: usize,
        rtt_us: u32,
        loss_permille: u16,
    ) -> GovernorDecision {
        let bytes_u32 = encoded_bytes.min(u32::MAX as usize) as u32;
        if self.ewma_frame_bytes == 0 {
            self.ewma_frame_bytes = bytes_u32;
            self.ewma_rtt_us = rtt_us;
        } else {
            self.ewma_frame_bytes = (self.ewma_frame_bytes * 3 + bytes_u32) / 4;
            self.ewma_rtt_us = (self.ewma_rtt_us * 3 + rtt_us) / 4;
        }

        let est_bps = (self.ewma_frame_bytes as u64)
            .saturating_mul(8)
            .saturating_mul(self.current_fps as u64);
        let over_budget = est_bps > self.target_bps as u64;
        let high_rtt = self.ewma_rtt_us > self.high_rtt_us;
        let heavy_loss = loss_permille >= 50;
        let mild_loss = loss_permille >= 15;

        if over_budget || high_rtt || mild_loss {
            self.congested_streak = self.congested_streak.saturating_add(1);
            self.clean_streak = 0;
            let drop_step = if heavy_loss || self.congested_streak >= 3 {
                15
            } else {
                8
            };
            self.current_quality = self
                .current_quality
                .saturating_sub(drop_step)
                .max(self.min_quality);
            if self.congested_streak >= 3 && self.current_fps > self.min_fps {
                self.current_fps = self.current_fps.saturating_sub(5).max(self.min_fps);
            }
        } else {
            self.congested_streak = 0;
            self.clean_streak = self.clean_streak.saturating_add(1);
            if self.clean_streak >= 3 {
                self.current_quality = self.current_quality.saturating_add(5).min(self.max_quality);
                if self.current_fps < self.max_fps {
                    self.current_fps = self.current_fps.saturating_add(5).min(self.max_fps);
                }
            }
        }

        let tile_size = if self.current_quality < 60 {
            TileSize::Tile32
        } else {
            TileSize::Tile16
        };

        GovernorDecision {
            quality: self.current_quality,
            target_fps: self.current_fps,
            tile_size,
            request_keyframe: heavy_loss,
        }
    }
}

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
    pub const fn from_u8(raw: u8) -> Result<Self, DisplayError> {
        match raw {
            1 => Ok(Self::PointerMove),
            2 => Ok(Self::PointerButton),
            3 => Ok(Self::PointerScroll),
            4 => Ok(Self::KeyDown),
            5 => Ok(Self::KeyUp),
            6 => Ok(Self::TextUtf8),
            other => Err(DisplayError::InvalidInputKind(other)),
        }
    }
}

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

pub fn encode_input_event(event: &RemoteInputEvent, out: &mut [u8]) -> Result<usize, DisplayError> {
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
                    return Err(DisplayError::BufferTooSmall);
                }
                (InputEventKind::TextUtf8, *timestamp_us, 0, 0, 0, bytes)
            }
        };

    let total = INPUT_EVENT_HEADER_LEN + extra.len();
    if out.len() < total {
        return Err(DisplayError::BufferTooSmall);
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
    let cksum = input_checksum8(&out[..23], extra);
    out[23] = cksum;
    Ok(total)
}

pub fn decode_input_event(buf: &[u8]) -> Result<(RemoteInputEvent, usize), DisplayError> {
    if buf.len() < INPUT_EVENT_HEADER_LEN {
        return Err(DisplayError::Truncated);
    }
    if buf[0..4] != INPUT_MAGIC {
        return Err(DisplayError::InvalidMagic);
    }
    if buf[4] != INPUT_VERSION {
        return Err(DisplayError::UnsupportedVersion(buf[4] as u16));
    }
    let kind = InputEventKind::from_u8(buf[5])?;
    let payload_len = u16::from_le_bytes([buf[6], buf[7]]) as usize;
    if payload_len > MAX_INPUT_TEXT_BYTES {
        return Err(DisplayError::BufferTooSmall);
    }
    let total = INPUT_EVENT_HEADER_LEN + payload_len;
    if buf.len() < total {
        return Err(DisplayError::Truncated);
    }
    let extra = &buf[INPUT_EVENT_HEADER_LEN..total];
    let expected_cksum = input_checksum8(&buf[..23], extra);
    if buf[23] != expected_cksum {
        return Err(DisplayError::ChecksumMismatch);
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
            let s = core::str::from_utf8(extra).map_err(|_| DisplayError::InvalidUtf8)?;
            RemoteInputEvent::TextUtf8 {
                timestamp_us,
                text: String::from(s),
            }
        }
    };

    Ok((event, total))
}

#[inline]
fn input_checksum8(hdr_prefix: &[u8], payload: &[u8]) -> u8 {
    let h1 = fnv1a64(hdr_prefix);
    let h2 = fnv1a64(payload);
    ((h1 ^ h2) & 0xFF) as u8
}

// ============================================================================
// `XA` Remote Audio Codec (IMA-ADPCM 4:1 + RTP-lite + JitterBuffer)
// ============================================================================

pub const RTP_LITE_MAGIC: [u8; 2] = *b"XA";
pub const RTP_LITE_VERSION: u8 = 1;
pub const RTP_LITE_HEADER_LEN: usize = 16;
pub const ADPCM_FRAME_HEADER_LEN: usize = 8;
pub const MAX_RTP_LITE_PAYLOAD: usize = 4096;

pub const AUDIO_FLAG_ADPCM: u8 = 1 << 0;
pub const AUDIO_FLAG_SILENCE: u8 = 1 << 1;
pub const AUDIO_FLAG_MARKER: u8 = 1 << 2;
pub const AUDIO_ALLOWED_FLAGS: u8 = AUDIO_FLAG_ADPCM | AUDIO_FLAG_SILENCE | AUDIO_FLAG_MARKER;

const _: () = assert!(RTP_LITE_HEADER_LEN == 16);
const _: () = assert!(ADPCM_FRAME_HEADER_LEN == 8);

const IMA_STEP_TABLE: [i32; 89] = [
    7, 8, 9, 10, 11, 12, 13, 14, 16, 17, 19, 21, 23, 25, 28, 31, 34, 37, 41, 45, 50, 55, 60, 66,
    73, 80, 88, 97, 107, 118, 130, 143, 157, 173, 190, 209, 230, 253, 279, 307, 337, 371, 408,
    449, 494, 544, 598, 658, 724, 796, 876, 963, 1060, 1166, 1282, 1411, 1552, 1707, 1878, 2066,
    2272, 2499, 2749, 3024, 3327, 3660, 4026, 4428, 4871, 5358, 5894, 6484, 7132, 7845, 8630,
    9493, 10442, 11487, 12635, 13899, 15289, 16818, 18500, 20350, 22385, 24623, 27086, 29794,
    32767,
];

const IMA_INDEX_TABLE: [i8; 16] = [
    -1, -1, -1, -1, 2, 4, 6, 8, -1, -1, -1, -1, 2, 4, 6, 8,
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AudioError {
    Truncated,
    BufferTooSmall,
    InvalidMagic,
    UnsupportedVersion(u8),
    InvalidFlags(u8),
    PayloadTooLarge(usize),
    ChecksumMismatch,
    OddStereoSampleCount,
    FrameTooLarge,
    InvalidStepIndex(u8),
    LengthMismatch,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AdpcmChannelState {
    pub predictor: i16,
    pub step_index: u8,
}

impl AdpcmChannelState {
    #[inline]
    pub const fn new() -> Self {
        Self {
            predictor: 0,
            step_index: 0,
        }
    }

    #[inline]
    pub fn encode_sample(&mut self, sample: i16) -> u8 {
        let idx = (self.step_index as usize).min(IMA_STEP_TABLE.len() - 1);
        let step = IMA_STEP_TABLE[idx];
        let mut diff = (sample as i32) - (self.predictor as i32);

        let mut nibble: u8 = 0;
        if diff < 0 {
            nibble = 8;
            diff = -diff;
        }

        let mut delta = step >> 3;
        if diff >= step {
            nibble |= 4;
            diff -= step;
            delta += step;
        }
        if diff >= (step >> 1) {
            nibble |= 2;
            diff -= step >> 1;
            delta += step >> 1;
        }
        if diff >= (step >> 2) {
            nibble |= 1;
            delta += step >> 2;
        }

        let pred = if (nibble & 8) != 0 {
            (self.predictor as i32) - delta
        } else {
            (self.predictor as i32) + delta
        };
        self.predictor = pred.clamp(i16::MIN as i32, i16::MAX as i32) as i16;

        let next_idx = (idx as i32) + (IMA_INDEX_TABLE[(nibble & 0x0F) as usize] as i32);
        self.step_index = next_idx.clamp(0, (IMA_STEP_TABLE.len() - 1) as i32) as u8;
        nibble & 0x0F
    }

    #[inline]
    pub fn decode_nibble(&mut self, nibble: u8) -> i16 {
        let n = nibble & 0x0F;
        let idx = (self.step_index as usize).min(IMA_STEP_TABLE.len() - 1);
        let step = IMA_STEP_TABLE[idx];

        let mut delta = step >> 3;
        if (n & 4) != 0 {
            delta += step;
        }
        if (n & 2) != 0 {
            delta += step >> 1;
        }
        if (n & 1) != 0 {
            delta += step >> 2;
        }

        let pred = if (n & 8) != 0 {
            (self.predictor as i32) - delta
        } else {
            (self.predictor as i32) + delta
        };
        self.predictor = pred.clamp(i16::MIN as i32, i16::MAX as i32) as i16;

        let next_idx = (idx as i32) + (IMA_INDEX_TABLE[n as usize] as i32);
        self.step_index = next_idx.clamp(0, (IMA_STEP_TABLE.len() - 1) as i32) as u8;
        self.predictor
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AdpcmStereoState {
    pub left: AdpcmChannelState,
    pub right: AdpcmChannelState,
}

impl AdpcmStereoState {
    pub const fn new() -> Self {
        Self {
            left: AdpcmChannelState::new(),
            right: AdpcmChannelState::new(),
        }
    }
}

pub fn encode_adpcm_frame(
    pcm_interleaved: &[i16],
    state: &mut AdpcmStereoState,
) -> Result<Vec<u8>, AudioError> {
    if pcm_interleaved.len() % 2 != 0 {
        return Err(AudioError::OddStereoSampleCount);
    }
    let sample_frames = pcm_interleaved.len() / 2;
    if sample_frames > u16::MAX as usize {
        return Err(AudioError::FrameTooLarge);
    }

    let mut out = Vec::with_capacity(ADPCM_FRAME_HEADER_LEN + sample_frames);
    out.extend_from_slice(&state.left.predictor.to_le_bytes());
    out.push(state.left.step_index.min(88));
    out.push(state.right.step_index.min(88));
    out.extend_from_slice(&state.right.predictor.to_le_bytes());
    out.extend_from_slice(&(sample_frames as u16).to_le_bytes());

    for pair in pcm_interleaved.chunks_exact(2) {
        let l_nib = state.left.encode_sample(pair[0]);
        let r_nib = state.right.encode_sample(pair[1]);
        out.push((l_nib & 0x0F) | ((r_nib & 0x0F) << 4));
    }

    Ok(out)
}

pub fn decode_adpcm_frame(encoded: &[u8]) -> Result<(Vec<i16>, AdpcmStereoState), AudioError> {
    if encoded.len() < ADPCM_FRAME_HEADER_LEN {
        return Err(AudioError::Truncated);
    }
    let left_pred = i16::from_le_bytes([encoded[0], encoded[1]]);
    let left_idx = encoded[2];
    let right_idx = encoded[3];
    let right_pred = i16::from_le_bytes([encoded[4], encoded[5]]);
    let sample_frames = u16::from_le_bytes([encoded[6], encoded[7]]) as usize;

    if left_idx as usize >= IMA_STEP_TABLE.len() {
        return Err(AudioError::InvalidStepIndex(left_idx));
    }
    if right_idx as usize >= IMA_STEP_TABLE.len() {
        return Err(AudioError::InvalidStepIndex(right_idx));
    }
    let expected_len = ADPCM_FRAME_HEADER_LEN + sample_frames;
    if encoded.len() != expected_len {
        return Err(AudioError::LengthMismatch);
    }

    let mut state = AdpcmStereoState {
        left: AdpcmChannelState {
            predictor: left_pred,
            step_index: left_idx,
        },
        right: AdpcmChannelState {
            predictor: right_pred,
            step_index: right_idx,
        },
    };

    let mut pcm = Vec::with_capacity(sample_frames * 2);
    for &byte in &encoded[ADPCM_FRAME_HEADER_LEN..] {
        let l = state.left.decode_nibble(byte & 0x0F);
        let r = state.right.decode_nibble((byte >> 4) & 0x0F);
        pcm.push(l);
        pcm.push(r);
    }

    Ok((pcm, state))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RtpLiteHeader {
    pub magic: [u8; 2],
    pub version: u8,
    pub flags: u8,
    pub seq: u16,
    pub sample_rate_div100: u16,
    pub timestamp_samples: u32,
    pub payload_len: u16,
    pub checksum16: u16,
}

impl RtpLiteHeader {
    pub const fn new(
        flags: u8,
        seq: u16,
        sample_rate_hz: u32,
        timestamp_samples: u32,
        payload_len: u16,
    ) -> Self {
        Self {
            magic: RTP_LITE_MAGIC,
            version: RTP_LITE_VERSION,
            flags,
            seq,
            sample_rate_div100: (sample_rate_hz / 100) as u16,
            timestamp_samples,
            payload_len,
            checksum16: 0,
        }
    }

    #[inline]
    pub const fn sample_rate_hz(&self) -> u32 {
        (self.sample_rate_div100 as u32) * 100
    }

    fn write_prefix(&self, prefix: &mut [u8; 14]) {
        prefix[0..2].copy_from_slice(&self.magic);
        prefix[2] = self.version;
        prefix[3] = self.flags;
        prefix[4..6].copy_from_slice(&self.seq.to_le_bytes());
        prefix[6..8].copy_from_slice(&self.sample_rate_div100.to_le_bytes());
        prefix[8..12].copy_from_slice(&self.timestamp_samples.to_le_bytes());
        prefix[12..14].copy_from_slice(&self.payload_len.to_le_bytes());
    }

    pub fn compute_checksum16(&self, payload: &[u8]) -> u16 {
        let mut prefix = [0u8; 14];
        self.write_prefix(&mut prefix);
        let h = fnv1a64(&prefix) ^ fnv1a64(payload);
        ((h ^ (h >> 16) ^ (h >> 32) ^ (h >> 48)) & 0xFFFF) as u16
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RtpLitePacket {
    pub header: RtpLiteHeader,
    pub payload: Vec<u8>,
}

impl RtpLitePacket {
    pub fn new_adpcm(
        seq: u16,
        sample_rate_hz: u32,
        timestamp_samples: u32,
        payload: Vec<u8>,
    ) -> Result<Self, AudioError> {
        if payload.len() > MAX_RTP_LITE_PAYLOAD {
            return Err(AudioError::PayloadTooLarge(payload.len()));
        }
        let mut header = RtpLiteHeader::new(
            AUDIO_FLAG_ADPCM,
            seq,
            sample_rate_hz,
            timestamp_samples,
            payload.len() as u16,
        );
        header.checksum16 = header.compute_checksum16(&payload);
        Ok(Self { header, payload })
    }

    pub fn encode(&self, out: &mut [u8]) -> Result<usize, AudioError> {
        if self.payload.len() > MAX_RTP_LITE_PAYLOAD {
            return Err(AudioError::PayloadTooLarge(self.payload.len()));
        }
        if (self.header.flags & !AUDIO_ALLOWED_FLAGS) != 0 {
            return Err(AudioError::InvalidFlags(self.header.flags));
        }
        let total = RTP_LITE_HEADER_LEN + self.payload.len();
        if out.len() < total {
            return Err(AudioError::BufferTooSmall);
        }
        let mut hdr = self.header;
        hdr.payload_len = self.payload.len() as u16;
        hdr.checksum16 = hdr.compute_checksum16(&self.payload);

        let mut prefix = [0u8; 14];
        hdr.write_prefix(&mut prefix);
        out[0..14].copy_from_slice(&prefix);
        out[14..16].copy_from_slice(&hdr.checksum16.to_le_bytes());
        out[RTP_LITE_HEADER_LEN..total].copy_from_slice(&self.payload);
        Ok(total)
    }

    pub fn decode(buf: &[u8]) -> Result<(Self, usize), AudioError> {
        if buf.len() < RTP_LITE_HEADER_LEN {
            return Err(AudioError::Truncated);
        }
        let magic = [buf[0], buf[1]];
        if magic != RTP_LITE_MAGIC {
            return Err(AudioError::InvalidMagic);
        }
        let version = buf[2];
        if version != RTP_LITE_VERSION {
            return Err(AudioError::UnsupportedVersion(version));
        }
        let flags = buf[3];
        if (flags & !AUDIO_ALLOWED_FLAGS) != 0 {
            return Err(AudioError::InvalidFlags(flags));
        }
        let seq = u16::from_le_bytes([buf[4], buf[5]]);
        let sample_rate_div100 = u16::from_le_bytes([buf[6], buf[7]]);
        let timestamp_samples = u32::from_le_bytes([buf[8], buf[9], buf[10], buf[11]]);
        let payload_len = u16::from_le_bytes([buf[12], buf[13]]) as usize;
        let checksum16 = u16::from_le_bytes([buf[14], buf[15]]);

        if payload_len > MAX_RTP_LITE_PAYLOAD {
            return Err(AudioError::PayloadTooLarge(payload_len));
        }
        let total = RTP_LITE_HEADER_LEN + payload_len;
        if buf.len() < total {
            return Err(AudioError::Truncated);
        }
        let payload = buf[RTP_LITE_HEADER_LEN..total].to_vec();
        let header = RtpLiteHeader {
            magic,
            version,
            flags,
            seq,
            sample_rate_div100,
            timestamp_samples,
            payload_len: payload_len as u16,
            checksum16,
        };
        if header.compute_checksum16(&payload) != checksum16 {
            return Err(AudioError::ChecksumMismatch);
        }
        Ok((Self { header, payload }, total))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct JitterBufferConfig {
    pub min_depth: usize,
    pub max_depth: usize,
    pub initial_depth: usize,
    pub frame_samples_per_ch: usize,
    pub nominal_interval_us: u32,
}

impl Default for JitterBufferConfig {
    fn default() -> Self {
        Self {
            min_depth: 2,
            max_depth: 12,
            initial_depth: 3,
            frame_samples_per_ch: 480,
            nominal_interval_us: 10_000,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PushOutcome {
    Queued,
    DroppedLate,
    DroppedDuplicate,
    DroppedOverflow,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PopAudioFrame {
    pub seq: u16,
    pub pcm: Vec<i16>,
    pub concealed: bool,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct JitterStats {
    pub packets_received: u64,
    pub packets_dropped_late: u64,
    pub packets_dropped_dup: u64,
    pub plc_frames_generated: u64,
    pub jitter_ewma_us: u32,
    pub target_depth: usize,
}

#[derive(Clone, Debug)]
pub struct JitterBuffer {
    cfg: JitterBufferConfig,
    queue: Vec<RtpLitePacket>,
    next_seq: u16,
    initialized_seq: bool,
    primed: bool,
    target_depth: usize,
    jitter_ewma_us: u32,
    last_arrival_us: Option<u64>,
    last_good_pcm: Vec<i16>,
    consecutive_plc: u8,
    stats: JitterStats,
}

impl JitterBuffer {
    pub fn new(cfg: JitterBufferConfig) -> Self {
        let min_d = cfg.min_depth.max(1);
        let max_d = cfg.max_depth.max(min_d);
        let init_d = cfg.initial_depth.clamp(min_d, max_d);
        let mut stats = JitterStats::default();
        stats.target_depth = init_d;
        Self {
            cfg: JitterBufferConfig {
                min_depth: min_d,
                max_depth: max_d,
                initial_depth: init_d,
                ..cfg
            },
            queue: Vec::with_capacity(max_d),
            next_seq: 0,
            initialized_seq: false,
            primed: false,
            target_depth: init_d,
            jitter_ewma_us: 0,
            last_arrival_us: None,
            last_good_pcm: vec![0i16; cfg.frame_samples_per_ch * 2],
            consecutive_plc: 0,
            stats,
        }
    }

    #[inline]
    pub fn queued_packets(&self) -> usize {
        self.queue.len()
    }

    #[inline]
    pub fn stats(&self) -> JitterStats {
        let mut s = self.stats;
        s.jitter_ewma_us = self.jitter_ewma_us;
        s.target_depth = self.target_depth;
        s
    }

    pub fn push_packet(&mut self, pkt: RtpLitePacket, arrival_us: u64) -> PushOutcome {
        self.stats.packets_received = self.stats.packets_received.saturating_add(1);

        if let Some(prev_us) = self.last_arrival_us {
            let delta = arrival_us.saturating_sub(prev_us) as i64;
            let nominal = self.cfg.nominal_interval_us as i64;
            let inst_jitter = (delta - nominal).unsigned_abs().min(u32::MAX as u64) as u32;
            self.jitter_ewma_us = (self.jitter_ewma_us * 15 + inst_jitter) / 16;
            self.adapt_target_depth();
        }
        self.last_arrival_us = Some(arrival_us);

        let seq = pkt.header.seq;
        if !self.initialized_seq {
            self.next_seq = seq;
            self.initialized_seq = true;
        }

        let mut dist = seq.wrapping_sub(self.next_seq) as i16;
        if dist < 0 {
            if !self.primed && dist >= -32 {
                self.next_seq = seq;
                dist = 0;
            } else {
                self.stats.packets_dropped_late = self.stats.packets_dropped_late.saturating_add(1);
                return PushOutcome::DroppedLate;
            }
        }

        if self.queue.iter().any(|p| p.header.seq == seq) {
            self.stats.packets_dropped_dup = self.stats.packets_dropped_dup.saturating_add(1);
            return PushOutcome::DroppedDuplicate;
        }

        if self.queue.len() >= self.cfg.max_depth {
            return PushOutcome::DroppedOverflow;
        }

        let pos = self
            .queue
            .iter()
            .position(|p| (p.header.seq.wrapping_sub(self.next_seq) as i16) > dist)
            .unwrap_or(self.queue.len());
        self.queue.insert(pos, pkt);
        PushOutcome::Queued
    }

    fn adapt_target_depth(&mut self) {
        let interval = self.cfg.nominal_interval_us.max(1);
        let needed = ((self.jitter_ewma_us.saturating_mul(2)) / interval) as usize + 1;
        self.target_depth = needed.clamp(self.cfg.min_depth, self.cfg.max_depth);
    }

    pub fn pop_audio(&mut self) -> Result<PopAudioFrame, AudioError> {
        let stereo_len = self.cfg.frame_samples_per_ch * 2;
        if !self.primed {
            if self.queue.len() < self.target_depth {
                return Ok(PopAudioFrame {
                    seq: self.next_seq,
                    pcm: vec![0i16; stereo_len],
                    concealed: true,
                });
            }
            self.primed = true;
        }

        let seq = self.next_seq;
        if self.queue.first().is_some_and(|p| p.header.seq == seq) {
            let pkt = self.queue.remove(0);
            self.next_seq = self.next_seq.wrapping_add(1);
            self.consecutive_plc = 0;

            let pcm = if (pkt.header.flags & AUDIO_FLAG_SILENCE) != 0 {
                vec![0i16; stereo_len]
            } else {
                let (decoded, _st) = decode_adpcm_frame(&pkt.payload)?;
                decoded
            };
            self.last_good_pcm = pcm.clone();
            Ok(PopAudioFrame {
                seq,
                pcm,
                concealed: false,
            })
        } else {
            self.next_seq = self.next_seq.wrapping_add(1);
            self.consecutive_plc = self.consecutive_plc.saturating_add(1);
            self.stats.plc_frames_generated = self.stats.plc_frames_generated.saturating_add(1);

            let plc_pcm = synthesize_plc_fade(&self.last_good_pcm, self.consecutive_plc);
            Ok(PopAudioFrame {
                seq,
                pcm: plc_pcm,
                concealed: true,
            })
        }
    }
}

fn synthesize_plc_fade(last_good: &[i16], consecutive_loss: u8) -> Vec<i16> {
    let gain_num: i32 = match consecutive_loss {
        1 => 3,
        2 => 2,
        3 => 1,
        _ => 0,
    };
    if gain_num == 0 {
        return vec![0i16; last_good.len()];
    }

    let n = last_good.len();
    let mut out = Vec::with_capacity(n);
    for (i, &s) in last_good.iter().enumerate() {
        let scaled = ((s as i32) * gain_num) / 4;
        let sample = if n >= 4 && i >= (n * 3) / 4 {
            let rem = (n - i) as i32;
            let tail = (n - (n * 3) / 4) as i32;
            (scaled * rem) / tail.max(1)
        } else {
            scaled
        };
        out.push(sample.clamp(i16::MIN as i32, i16::MAX as i32) as i16);
    }
    out
}

// ============================================================================
// `TetherScreenShareSimulator` (Host-Runnable `live://tether/screen` Harness)
// ============================================================================

/// Deterministic host simulator for `live://tether/screen`, coupling
/// [`ScreenShareBank`] (`960x540`, `INTERVAL_MS = 66`), `SXRD` tile-delta frames,
/// `SXIN` 24 B input events, and `XA` IMA-ADPCM audio.
pub struct TetherScreenShareSimulator {
    bank: ScreenShareBank,
    detector: TileDamageDetector,
    governor: BandwidthGovernor,
    adpcm_enc: AdpcmStereoState,
    jitter: JitterBuffer,
    last_bank_seq: u32,
    last_publish_ms: Option<u64>,
    frame_seq: u32,
    input_log: Vec<RemoteInputEvent>,
    scratch_rgba: Vec<u8>,
}

impl TetherScreenShareSimulator {
    pub fn new(width: u16, height: u16) -> Result<Self, DisplayError> {
        if width == 0
            || height == 0
            || (width as usize) > SCREEN_SHARE_MAX_W
            || (height as usize) > SCREEN_SHARE_MAX_H
        {
            return Err(DisplayError::InvalidDimensions);
        }
        let fb_len = framebuffer_byte_len(width, height)?;
        Ok(Self {
            bank: ScreenShareBank::new(),
            detector: TileDamageDetector::new(width, height, TileSize::Tile16)?,
            governor: BandwidthGovernor::new(10_000_000, 30),
            adpcm_enc: AdpcmStereoState::new(),
            jitter: JitterBuffer::new(JitterBufferConfig {
                min_depth: 1,
                max_depth: 8,
                initial_depth: 1,
                frame_samples_per_ch: 480,
                nominal_interval_us: 10_000,
            }),
            last_bank_seq: 0,
            last_publish_ms: None,
            frame_seq: 0,
            input_log: Vec::new(),
            scratch_rgba: vec![0u8; fb_len],
        })
    }

    pub fn start_share(&mut self, target_pd: u32, session_id: u32, title: &[u8]) {
        self.bank
            .start(target_pd, SHARE_KIND_SCREEN, session_id, title);
        self.last_bank_seq = 0;
        self.last_publish_ms = None;
        self.frame_seq = 0;
        self.detector.reset();
    }

    pub fn stop_share(&mut self) {
        self.bank.stop();
        self.last_bank_seq = 0;
        self.last_publish_ms = None;
    }

    #[inline]
    pub const fn bank(&self) -> &ScreenShareBank {
        &self.bank
    }

    #[inline]
    pub fn input_log(&self) -> &[RemoteInputEvent] {
        &self.input_log
    }

    /// Publishes an RGBA8888 frame into `ScreenShareBank` respecting `INTERVAL_MS = 66`,
    /// reads back from the seqlock bank, and emits an `SXRD` delta-XOR+RLE frame.
    pub fn publish_host_frame(
        &mut self,
        now_ms: u64,
        rgba8: &[u8],
    ) -> Result<Option<Vec<u8>>, DisplayError> {
        let expected = framebuffer_byte_len(self.detector.width(), self.detector.height())?;
        if rgba8.len() != expected {
            return Err(DisplayError::BufferLengthMismatch);
        }
        if let Some(prev_ms) = self.last_publish_ms {
            if now_ms.saturating_sub(prev_ms) < INTERVAL_MS {
                return Ok(None);
            }
        }
        let w = self.detector.width() as usize;
        let h = self.detector.height() as usize;
        let Some(_bank_seq) = self.bank.publish_rgba8(w, h, rgba8) else {
            return Ok(None);
        };
        let Some(frame) = self.bank.read_rgba8(self.last_bank_seq, &mut self.scratch_rgba) else {
            return Ok(None);
        };
        self.last_bank_seq = frame.seq;
        self.last_publish_ms = Some(now_ms);
        self.frame_seq = self.frame_seq.wrapping_add(1);
        let quality = self.governor.current_quality();
        let sxrd = self
            .detector
            .encode_next_frame(&self.scratch_rgba, self.frame_seq, quality)?;
        let _ = self.governor.on_frame_ack(sxrd.len(), 2_000, 0);
        Ok(Some(sxrd))
    }

    pub fn apply_remote_sxrd(
        &self,
        sxrd_wire: &[u8],
        dst_rgba: &mut [u8],
    ) -> Result<DecodedDamageFrame, DisplayError> {
        decode_damage_frame(
            sxrd_wire,
            dst_rgba,
            self.detector.width(),
            self.detector.height(),
        )
    }

    pub fn encode_sxin(&self, event: &RemoteInputEvent) -> Result<Vec<u8>, DisplayError> {
        let mut buf = vec![0u8; INPUT_EVENT_HEADER_LEN + MAX_INPUT_TEXT_BYTES];
        let len = encode_input_event(event, &mut buf)?;
        buf.truncate(len);
        Ok(buf)
    }

    pub fn receive_sxin(&mut self, sxin_wire: &[u8]) -> Result<RemoteInputEvent, DisplayError> {
        let (ev, _) = decode_input_event(sxin_wire)?;
        self.input_log.push(ev.clone());
        Ok(ev)
    }

    pub fn encode_xa_audio(
        &mut self,
        seq: u16,
        timestamp_samples: u32,
        pcm_interleaved: &[i16],
    ) -> Result<Vec<u8>, AudioError> {
        let payload = encode_adpcm_frame(pcm_interleaved, &mut self.adpcm_enc)?;
        let pkt = RtpLitePacket::new_adpcm(seq, 48_000, timestamp_samples, payload)?;
        let mut out = vec![0u8; RTP_LITE_HEADER_LEN + pkt.payload.len()];
        let n = pkt.encode(&mut out)?;
        out.truncate(n);
        Ok(out)
    }

    pub fn receive_xa_audio(
        &mut self,
        xa_wire: &[u8],
        arrival_us: u64,
    ) -> Result<PopAudioFrame, AudioError> {
        let (pkt, _) = RtpLitePacket::decode(xa_wire)?;
        let _ = self.jitter.push_packet(pkt, arrival_us);
        self.jitter.pop_audio()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn screen_share_bank_seqlock_and_66ms_pacing_simulator() {
        let mut sim = TetherScreenShareSimulator::new(96, 64).unwrap();
        assert_eq!(WRITER_SLOT, 1015);
        assert_eq!(CLIENT_SLOT, 264);
        assert_eq!(INTERVAL_MS, 66);
        assert_eq!(sim.bank().byte_len(), 4 * 1024 * 1024);

        sim.start_share(15, 7, b"Kintsugi Screen");
        let info = sim.bank().info().unwrap();
        assert_eq!(info.target, 15);
        assert_eq!(info.session, 7);
        assert_eq!(info.title(), b"Kintsugi Screen");

        let frame0 = vec![0x22u8; 96 * 64 * 4];
        let sxrd0 = sim.publish_host_frame(100, &frame0).unwrap().unwrap();
        // Paced within < 66 ms: throttled.
        assert!(sim.publish_host_frame(150, &frame0).unwrap().is_none());

        let mut remote_fb = vec![0u8; 96 * 64 * 4];
        let dec0 = sim.apply_remote_sxrd(&sxrd0, &mut remote_fb).unwrap();
        assert!(dec0.keyframe);
        assert_eq!(remote_fb, frame0);

        // Next frame after 66 ms with 1 dirty tile.
        let mut frame1 = frame0.clone();
        for row in 0..8 {
            for col in 0..8 {
                let off = (row * 96 + col) * 4;
                frame1[off..off + 4].copy_from_slice(&[0xFF, 0x10, 0x20, 0xFF]);
            }
        }
        let sxrd1 = sim.publish_host_frame(166, &frame1).unwrap().unwrap();
        let dec1 = sim.apply_remote_sxrd(&sxrd1, &mut remote_fb).unwrap();
        assert!(!dec1.keyframe);
        assert_eq!(dec1.dirty_tiles.len(), 1);
        assert_eq!(remote_fb, frame1);

        // SXIN 24-byte input event roundtrip.
        let ev = RemoteInputEvent::KeyDown {
            timestamp_us: 9001,
            keycode: 0x1E,
            modifiers: 0x02,
            repeat: false,
        };
        let sxin = sim.encode_sxin(&ev).unwrap();
        assert_eq!(sxin.len(), 24);
        assert_eq!(sim.receive_sxin(&sxin).unwrap(), ev);
        assert_eq!(sim.input_log().len(), 1);

        // XA IMA-ADPCM 4:1 audio roundtrip.
        let pcm: Vec<i16> = (0..960).map(|i| ((i % 32) * 300) as i16).collect();
        let xa = sim.encode_xa_audio(1, 480, &pcm).unwrap();
        let popped = sim.receive_xa_audio(&xa, 10_000).unwrap();
        assert!(!popped.concealed);
        assert_eq!(popped.pcm.len(), pcm.len());
    }
}
