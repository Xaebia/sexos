// SPDX-License-Identifier: GPL-3.0-only
//! Zero-Copy PKU-Sealed Canvas Tile Arena & Incremental CoW Deltas (`batik-core`).
//!
//! Eliminates POSIX full-buffer copies and full-file `std::fs` rewrites in `batik`:
//! - **64B-aligned cache-line descriptors & tile storage** (`TILE_DIM = 64`, 16 KiB per tile)
//!   backed by Copy-on-Write `Arc<TileData>` handles so untouched tiles share memory with 0 copies.
//! - **Dirty-tile bitmask tracking** (`DirtyTileBitmask`) with word-level `trailing_zeros()`
//!   iteration so brush strokes and region edits only re-composite touched tiles.
//! - **RO-sealed PKU scanout snapshots** (`SealedScanoutSnapshot`, `SealedScanoutView`) with
//!   hardware `PKRU` (`AD=0, WD=1`) enforcement, IEEE 802.3 CRC-32 integrity tags, and
//!   cross-PD reader leases for direct `sexdisplay` / `sex-scene-gpu` consumption with 0 RGBA copies.
//! - **Incremental CoW undo/redo & save deltas** (`TileUndoDelta`, `CowSaveDelta`, `CowSaveJournal`)
//!   recording and serializing only modified tiles instead of full-canvas clones or full-file rewrites.

use alloc::collections::VecDeque;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::fmt;
use core::sync::atomic::{AtomicU32, Ordering};

use crate::error::BatikError;
use crate::geom::Rect;

/// Tile edge dimension in pixels (`64x64` = 4096 pixels = 16 KiB per tile).
pub const TILE_DIM: usize = 64;
/// Number of `u32` pixels in a single tile (`TILE_DIM * TILE_DIM`).
pub const TILE_PIXELS: usize = TILE_DIM * TILE_DIM;
/// Byte size of a single tile's RGBA/ARGB pixel payload (`16384` bytes).
pub const TILE_BYTES: usize = TILE_PIXELS * 4;

/// Minimum isolated x86-64 PKU protection key (key 0 is shared/default).
pub const MIN_PKU_KEY: u8 = 1;
/// Maximum x86-64 PKU protection key (`1..=15`).
pub const MAX_PKU_KEY: u8 = 15;

/// Magic tag `"BTKS"` for RO-sealed scanout snapshot headers.
pub const BATIK_SCANOUT_MAGIC: u32 = 0x4254_4B53;
/// Magic tag `"BTKD"` for incremental CoW save delta frames.
pub const BATIK_DELTA_MAGIC: u32 = 0x4254_4B44;
/// Wire/ABI version for `ScanoutHeader` and `CowSaveDelta`.
pub const BATIK_ARENA_VERSION: u32 = 1;

/// Pixel format tags for `ScanoutHeader`.
pub const PIXEL_FORMAT_ARGB8888: u8 = 0;
pub const PIXEL_FORMAT_RGBA8888: u8 = 1;

/// Tile descriptor flags.
pub const TILE_FLAG_DIRTY: u8 = 1 << 0;
pub const TILE_FLAG_OPAQUE: u8 = 1 << 1;
pub const TILE_FLAG_RO_SEALED: u8 = 1 << 2;
pub const TILE_FLAG_COW_SHARED: u8 = 1 << 3;

/// Scanout header flags.
pub const SCANOUT_FLAG_RO_SEALED: u16 = 1 << 0;
pub const SCANOUT_FLAG_REVOKED: u16 = 1 << 1;
pub const SCANOUT_FLAG_HAS_DAMAGE: u16 = 1 << 2;

/// Default CoW undo byte budget (16 MiB of changed tiles).
pub const DEFAULT_COW_UNDO_BYTES: usize = 16 * 1024 * 1024;

// ---------------------------------------------------------------------------
// Hashing & IEEE 802.3 CRC-32 (`crc32fast`, #![no_std] & #![forbid(unsafe_code)])
// ---------------------------------------------------------------------------

/// Computes IEEE 802.3 CRC-32 over a byte slice.
#[inline]
pub fn crc32_ieee(bytes: &[u8]) -> u32 {
    crc32fast::hash(bytes)
}

#[inline]
fn crc32_update_pixels_le(hasher: &mut crc32fast::Hasher, pixels: &[u32]) {
    if pixels.is_empty() {
        return;
    }
    if pixels.len() <= 64 {
        let mut buf = [0u8; 64 * 4];
        let bytes_len = pixels.len() * 4;
        for (dst, &p) in buf[..bytes_len].chunks_exact_mut(4).zip(pixels.iter()) {
            dst.copy_from_slice(&p.to_le_bytes());
        }
        hasher.update(&buf[..bytes_len]);
        return;
    }
    const CHUNK_U32: usize = 512; // 2 KiB >= 3*SHORT (1536 B) to engage crc32fast's 3-way arm64 crc32d loop
    let mut buf = [0u8; CHUNK_U32 * 4];
    let mut chunks = pixels.chunks_exact(CHUNK_U32);
    for chunk in &mut chunks {
        for (dst, &p) in buf.chunks_exact_mut(4).zip(chunk.iter()) {
            dst.copy_from_slice(&p.to_le_bytes());
        }
        hasher.update(&buf);
    }
    let rem = chunks.remainder();
    if !rem.is_empty() {
        let rem_bytes = rem.len() * 4;
        for (dst, &p) in buf[..rem_bytes].chunks_exact_mut(4).zip(rem.iter()) {
            dst.copy_from_slice(&p.to_le_bytes());
        }
        hasher.update(&buf[..rem_bytes]);
    }
}

/// Computes IEEE 802.3 CRC-32 over a `u32` pixel slice in little-endian byte order.
#[inline]
pub fn crc32_pixels_le(pixels: &[u32]) -> u32 {
    let mut hasher = crc32fast::Hasher::new();
    crc32_update_pixels_le(&mut hasher, pixels);
    hasher.finalize()
}

/// Computes 64-bit FNV-1a hash over a `u32` pixel slice (for fast CoW dirty/save deduplication).
#[inline]
pub fn fnv1a_64_pixels(pixels: &[u32]) -> u64 {
    fnv1a_64_update_pixels(0xcbf2_9ce4_8422_2325, pixels)
}

#[inline]
fn fnv1a_64_bytes(bytes: &[u8]) -> u64 {
    const FNV_PRIME: u64 = 0x0100_0000_01b3;
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        hash = (hash ^ (b as u64)).wrapping_mul(FNV_PRIME);
    }
    hash
}

#[inline]
fn fnv1a_64_update_pixels(mut hash: u64, pixels: &[u32]) -> u64 {
    const FNV_PRIME: u64 = 0x0100_0000_01b3;
    for &p in pixels {
        hash = (hash ^ ((p & 0xFF) as u64)).wrapping_mul(FNV_PRIME);
        hash = (hash ^ (((p >> 8) & 0xFF) as u64)).wrapping_mul(FNV_PRIME);
        hash = (hash ^ (((p >> 16) & 0xFF) as u64)).wrapping_mul(FNV_PRIME);
        hash = (hash ^ ((p >> 24) as u64)).wrapping_mul(FNV_PRIME);
    }
    hash
}

// ---------------------------------------------------------------------------
// x86-64 PKU (`PKRU`) Protection Key Helpers
// ---------------------------------------------------------------------------

/// Validates that `pku_key` lies in the isolated range `1..=15`.
#[inline]
pub fn validate_pku_key(pku_key: u8) -> Result<u8, ArenaError> {
    if (MIN_PKU_KEY..=MAX_PKU_KEY).contains(&pku_key) {
        Ok(pku_key)
    } else {
        Err(ArenaError::InvalidPkuKey(pku_key))
    }
}

/// Computes the least-privilege `PKRU` bitmask granting strictly read-only
/// (`AD=0, WD=1`) access to `pku_key` (`1..=15`) and denying all others.
#[inline]
pub fn reader_pkru_mask(pku_key: u8) -> Result<u32, ArenaError> {
    let key = validate_pku_key(pku_key)?;
    let ad_bit = 1u32 << ((key as u32) * 2);
    Ok(u32::MAX & !ad_bit)
}

/// Merges strictly read-only (`AD=0, WD=1`) access for `pku_key` into an existing
/// reader PD's `base_pkru`, forcing `WD=1` even if writes were previously allowed.
#[inline]
pub fn apply_reader_pkru(base_pkru: u32, pku_key: u8) -> Result<u32, ArenaError> {
    let key = validate_pku_key(pku_key)?;
    let shift = (key as u32) * 2;
    let ad_bit = 1u32 << shift;
    let wd_bit = 1u32 << (shift + 1);
    Ok((base_pkru & !ad_bit) | wd_bit)
}

/// Computes the owner read-write (`AD=0, WD=0`) `PKRU` mask for `pku_key`.
#[inline]
pub fn owner_rw_pkru_mask(pku_key: u8) -> Result<u32, ArenaError> {
    let key = validate_pku_key(pku_key)?;
    let pair = 0b11u32 << ((key as u32) * 2);
    Ok(u32::MAX & !pair)
}

/// Returns the fully revoked `PKRU` mask (`AD=1, WD=1` for all 16 keys).
#[inline]
pub const fn revoked_pkru_mask() -> u32 {
    u32::MAX
}

/// Returns `true` iff `pkru` allows reads for `pku_key` (`AD == 0`).
#[inline]
pub fn pkru_allows_read(pkru: u32, pku_key: u8) -> bool {
    if pku_key > MAX_PKU_KEY {
        return false;
    }
    let ad_bit = 1u32 << ((pku_key as u32) * 2);
    (pkru & ad_bit) == 0
}

/// Returns `true` iff `pkru` allows writes for `pku_key` (`AD == 0 && WD == 0`).
#[inline]
pub fn pkru_allows_write(pkru: u32, pku_key: u8) -> bool {
    if pku_key > MAX_PKU_KEY {
        return false;
    }
    let pair = 0b11u32 << ((pku_key as u32) * 2);
    (pkru & pair) == 0
}

/// Returns `true` iff `pkru` grants strictly read-only (`AD == 0 && WD == 1`) access to `pku_key`.
#[inline]
pub fn pkru_is_read_only(pkru: u32, pku_key: u8) -> bool {
    if !(MIN_PKU_KEY..=MAX_PKU_KEY).contains(&pku_key) {
        return false;
    }
    let shift = (pku_key as u32) * 2;
    ((pkru >> shift) & 0b11) == 0b10
}

// ---------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------

/// Errors produced by [`CanvasTileArena`], scanout snapshots, and CoW deltas.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ArenaError {
    InvalidDimensions,
    TooLarge,
    InvalidPkuKey(u8),
    InvalidGeneration,
    UnsafePkruMask(u32),
    Revoked,
    StaleGeneration { expected: u64, found: u64 },
    CrcMismatch { expected: u32, actual: u32 },
    ReadersStillActive(u32),
    TooManyReaders,
    InvalidLease,
    EpochMismatch { expected: u64, found: u64 },
    DimensionMismatch,
    TileOutOfBounds { tx: usize, ty: usize },
    CorruptDelta(&'static str),
}

impl fmt::Display for ArenaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidDimensions => write!(f, "invalid arena dimensions"),
            Self::TooLarge => write!(f, "arena dimensions exceed limits"),
            Self::InvalidPkuKey(k) => write!(f, "invalid PKU key {k} (expected 1..=15)"),
            Self::InvalidGeneration => write!(f, "arena generation must be non-zero"),
            Self::UnsafePkruMask(m) => write!(f, "PKRU mask 0x{m:08x} does not enforce RO (AD=0, WD=1)"),
            Self::Revoked => write!(f, "scanout snapshot has been revoked"),
            Self::StaleGeneration { expected, found } => {
                write!(f, "stale generation: expected {expected}, found {found}")
            }
            Self::CrcMismatch { expected, actual } => {
                write!(f, "CRC-32 mismatch: expected 0x{expected:08x}, got 0x{actual:08x}")
            }
            Self::ReadersStillActive(n) => write!(f, "cannot reclaim snapshot with {n} active reader(s)"),
            Self::TooManyReaders => write!(f, "reader lease counter overflow"),
            Self::InvalidLease => write!(f, "invalid or already released reader lease"),
            Self::EpochMismatch { expected, found } => {
                write!(f, "save delta epoch mismatch: expected {expected}, found {found}")
            }
            Self::DimensionMismatch => write!(f, "delta dimensions do not match canvas arena"),
            Self::TileOutOfBounds { tx, ty } => write!(f, "tile ({tx}, {ty}) out of bounds"),
            Self::CorruptDelta(msg) => write!(f, "corrupt CoW delta: {msg}"),
        }
    }
}

impl From<ArenaError> for BatikError {
    fn from(err: ArenaError) -> Self {
        match err {
            ArenaError::InvalidDimensions => BatikError::InvalidDimensions,
            ArenaError::TooLarge => BatikError::TooLarge,
            ArenaError::InvalidPkuKey(_) => BatikError::InvalidParameter("invalid PKU key"),
            ArenaError::InvalidGeneration => BatikError::InvalidParameter("invalid arena generation"),
            ArenaError::UnsafePkruMask(_) => BatikError::InvalidParameter("unsafe PKRU mask"),
            ArenaError::Revoked => BatikError::InvalidParameter("scanout snapshot revoked"),
            ArenaError::StaleGeneration { .. } => BatikError::InvalidParameter("stale arena generation"),
            ArenaError::CrcMismatch { .. } => BatikError::InvalidParameter("arena CRC-32 mismatch"),
            ArenaError::ReadersStillActive(_) => BatikError::InvalidParameter("active scanout readers"),
            ArenaError::TooManyReaders => BatikError::TooLarge,
            ArenaError::InvalidLease => BatikError::InvalidParameter("invalid reader lease"),
            ArenaError::EpochMismatch { .. } => BatikError::InvalidParameter("delta epoch mismatch"),
            ArenaError::DimensionMismatch => BatikError::InvalidDimensions,
            ArenaError::TileOutOfBounds { .. } => BatikError::InvalidParameter("tile out of bounds"),
            ArenaError::CorruptDelta(msg) => BatikError::InvalidParameter(msg),
        }
    }
}

// ---------------------------------------------------------------------------
// 64B-Aligned Tile Storage, TileDescriptor, and ScanoutHeader
// ---------------------------------------------------------------------------

/// 64-byte cache-line-aligned 64x64 pixel tile backing storage (`16 KiB`).
///
/// Wrapped in `Arc<TileData>` so clean tiles are shared across CoW undo snapshots,
/// save baselines, and RO-sealed scanout snapshots with **0 RGBA buffer copies**.
#[repr(C, align(64))]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TileData {
    pub pixels: [u32; TILE_PIXELS],
}

impl TileData {
    /// Allocates a tile filled with `color` (`0xAARRGGBB`).
    pub fn solid(color: u32) -> Self {
        Self {
            pixels: [color; TILE_PIXELS],
        }
    }

    /// Allocates a zeroed (transparent) tile.
    pub fn zeroed() -> Self {
        Self::solid(0)
    }

    #[inline]
    pub fn pixels(&self) -> &[u32] {
        &self.pixels
    }

    #[inline]
    pub fn pixels_mut(&mut self) -> &mut [u32] {
        &mut self.pixels
    }

    /// Returns the 64B-aligned virtual address of the pixel buffer in `GLOBAL_VAS`.
    #[inline]
    pub fn vaddr(&self) -> u64 {
        self.pixels.as_ptr() as usize as u64
    }
}

/// 64-byte cache-line-aligned descriptor for one 64x64 canvas tile.
///
/// Layout is strictly 64 bytes (`align(64)`), zero implicit padding, suitable for
/// direct zero-deserialization consumption by `sexdisplay` and `sex-scene-gpu`.
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TileDescriptor {
    pub tile_index: u32,
    pub tile_x: u16,
    pub tile_y: u16,
    pub pixel_x: u32,
    pub pixel_y: u32,
    pub width: u16,
    pub height: u16,
    pub stride_pixels: u32,
    pub generation: u64,
    pub content_hash: u64,
    pub pixel_vaddr: u64,
    pub crc32: u32,
    pub pku_key: u8,
    pub flags: u8,
    pub _reserved: [u8; 10],
}

impl TileDescriptor {
    /// Returns `true` if every valid pixel in this tile has alpha == 0xFF (`OPAQUE`).
    #[inline]
    pub const fn is_opaque(&self) -> bool {
        (self.flags & TILE_FLAG_OPAQUE) != 0
    }

    /// Returns `true` if this tile was marked dirty relative to the previous snapshot.
    #[inline]
    pub const fn is_dirty(&self) -> bool {
        (self.flags & TILE_FLAG_DIRTY) != 0
    }

    /// Returns `true` if this tile is sealed read-only under a PKU key.
    #[inline]
    pub const fn is_ro_sealed(&self) -> bool {
        (self.flags & TILE_FLAG_RO_SEALED) != 0
    }

    /// Returns `true` if this tile's backing buffer is CoW-shared via `Arc`.
    #[inline]
    pub const fn is_cow_shared(&self) -> bool {
        (self.flags & TILE_FLAG_COW_SHARED) != 0
    }

    /// Pixel-space rectangle covered by this tile on the canvas.
    #[inline]
    pub const fn rect(&self) -> Rect {
        Rect {
            x: self.pixel_x as i32,
            y: self.pixel_y as i32,
            width: self.width as usize,
            height: self.height as usize,
        }
    }
}

/// 64-byte cache-line-aligned header for an RO-sealed PKU scanout snapshot.
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ScanoutHeader {
    pub magic: u32,
    pub version: u32,
    pub owner_pd: u32,
    pub pku_key: u8,
    pub pixel_format: u8,
    pub flags: u16,
    pub epoch: u64,
    pub generation: u64,
    pub width: u32,
    pub height: u32,
    pub tile_dim: u16,
    pub tiles_x: u16,
    pub tiles_y: u16,
    pub dirty_tile_count: u16,
    pub reader_pkru_mask: u32,
    pub header_crc32: u32,
    pub descriptors_vaddr: u64,
}

impl ScanoutHeader {
    /// Computes the IEEE 802.3 CRC-32 over all header fields except `header_crc32` itself.
    pub fn compute_crc32(&self) -> u32 {
        let mut buf = [0u8; 60];
        buf[0..4].copy_from_slice(&self.magic.to_le_bytes());
        buf[4..8].copy_from_slice(&self.version.to_le_bytes());
        buf[8..12].copy_from_slice(&self.owner_pd.to_le_bytes());
        buf[12] = self.pku_key;
        buf[13] = self.pixel_format;
        buf[14..16].copy_from_slice(&self.flags.to_le_bytes());
        buf[16..24].copy_from_slice(&self.epoch.to_le_bytes());
        buf[24..32].copy_from_slice(&self.generation.to_le_bytes());
        buf[32..36].copy_from_slice(&self.width.to_le_bytes());
        buf[36..40].copy_from_slice(&self.height.to_le_bytes());
        buf[40..42].copy_from_slice(&self.tile_dim.to_le_bytes());
        buf[42..44].copy_from_slice(&self.tiles_x.to_le_bytes());
        buf[44..46].copy_from_slice(&self.tiles_y.to_le_bytes());
        buf[46..48].copy_from_slice(&self.dirty_tile_count.to_le_bytes());
        buf[48..52].copy_from_slice(&self.reader_pkru_mask.to_le_bytes());
        buf[52..60].copy_from_slice(&self.descriptors_vaddr.to_le_bytes());
        crc32fast::hash(&buf)
    }
}

// Compile-time ABI/cache-line guarantees.
const _: () = assert!(core::mem::size_of::<TileDescriptor>() == 64);
const _: () = assert!(core::mem::align_of::<TileDescriptor>() == 64);
const _: () = assert!(core::mem::size_of::<ScanoutHeader>() == 64);
const _: () = assert!(core::mem::align_of::<ScanoutHeader>() == 64);
const _: () = assert!(core::mem::align_of::<TileData>() == 64);
const _: () = assert!(core::mem::size_of::<TileData>() == TILE_BYTES);

// ---------------------------------------------------------------------------
// DirtyTileBitmask
// ---------------------------------------------------------------------------

/// Word-packed (`[u64]`) dirty-tile bitmask with O(1) mark/clear and bit-scan iteration.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DirtyTileBitmask {
    tiles_x: usize,
    tiles_y: usize,
    words: Vec<u64>,
}

impl DirtyTileBitmask {
    /// Creates a clean bitmask covering `tiles_x * tiles_y` tiles.
    pub fn new(tiles_x: usize, tiles_y: usize) -> Self {
        let total = tiles_x.saturating_mul(tiles_y);
        let word_count = total.div_ceil(64);
        Self {
            tiles_x,
            tiles_y,
            words: vec![0u64; word_count],
        }
    }

    /// Creates a bitmask with every tile marked dirty.
    pub fn all_dirty(tiles_x: usize, tiles_y: usize) -> Self {
        let mut mask = Self::new(tiles_x, tiles_y);
        mask.mark_all();
        mask
    }

    #[inline]
    pub fn tiles_x(&self) -> usize {
        self.tiles_x
    }

    #[inline]
    pub fn tiles_y(&self) -> usize {
        self.tiles_y
    }

    #[inline]
    pub fn total_tiles(&self) -> usize {
        self.tiles_x.saturating_mul(self.tiles_y)
    }

    /// Raw 64-bit bitmask words for zero-copy hardware/compositor inspection.
    #[inline]
    pub fn words(&self) -> &[u64] {
        &self.words
    }

    /// Marks tile `(tx, ty)` dirty. Out-of-bounds coordinates are ignored safely.
    #[inline]
    pub fn mark_tile(&mut self, tx: usize, ty: usize) {
        if tx >= self.tiles_x || ty >= self.tiles_y {
            return;
        }
        let idx = ty * self.tiles_x + tx;
        self.mark_index(idx);
    }

    /// Marks tile by flat index.
    #[inline]
    pub fn mark_index(&mut self, idx: usize) {
        if idx >= self.total_tiles() {
            return;
        }
        self.words[idx >> 6] |= 1u64 << (idx & 63);
    }

    /// Clears the dirty bit for tile `(tx, ty)`.
    #[inline]
    pub fn clear_tile(&mut self, tx: usize, ty: usize) {
        if tx >= self.tiles_x || ty >= self.tiles_y {
            return;
        }
        let idx = ty * self.tiles_x + tx;
        self.clear_index(idx);
    }

    /// Clears the dirty bit by flat index.
    #[inline]
    pub fn clear_index(&mut self, idx: usize) {
        if idx >= self.total_tiles() {
            return;
        }
        self.words[idx >> 6] &= !(1u64 << (idx & 63));
    }

    /// Returns `true` if tile `(tx, ty)` is dirty.
    #[inline]
    pub fn is_dirty(&self, tx: usize, ty: usize) -> bool {
        if tx >= self.tiles_x || ty >= self.tiles_y {
            return false;
        }
        self.is_index_dirty(ty * self.tiles_x + tx)
    }

    /// Returns `true` if flat tile index `idx` is dirty.
    #[inline]
    pub fn is_index_dirty(&self, idx: usize) -> bool {
        if idx >= self.total_tiles() {
            return false;
        }
        (self.words[idx >> 6] & (1u64 << (idx & 63))) != 0
    }

    /// Marks every tile dirty (masking unused trailing bits in the final word).
    pub fn mark_all(&mut self) {
        let total = self.total_tiles();
        if total == 0 || self.words.is_empty() {
            return;
        }
        let last = self.words.len() - 1;
        for w in &mut self.words[..last] {
            *w = u64::MAX;
        }
        let rem = total & 63;
        self.words[last] = if rem == 0 {
            u64::MAX
        } else {
            (1u64 << rem) - 1
        };
    }

    /// Clears all dirty bits.
    pub fn clear_all(&mut self) {
        self.words.fill(0);
    }

    /// Marks all tiles intersecting pixel-space `rect`, clamped to `(canvas_w, canvas_h)`.
    pub fn mark_rect(&mut self, rect: Rect, canvas_w: usize, canvas_h: usize) {
        if self.tiles_x == 0 || self.tiles_y == 0 {
            return;
        }
        let clamped = match rect.clamp_to_bounds(canvas_w, canvas_h) {
            Some(r) => r,
            None => return,
        };
        let x0 = ((clamped.x as usize) / TILE_DIM).min(self.tiles_x - 1);
        let y0 = ((clamped.y as usize) / TILE_DIM).min(self.tiles_y - 1);
        let x1 = ((clamped.x as usize + clamped.width - 1) / TILE_DIM).min(self.tiles_x - 1);
        let y1 = ((clamped.y as usize + clamped.height - 1) / TILE_DIM).min(self.tiles_y - 1);
        for ty in y0..=y1 {
            let row_base = ty * self.tiles_x;
            let mut start = row_base + x0;
            let end = row_base + x1;
            while start <= end {
                let word_idx = start >> 6;
                let bit_lo = start & 63;
                let word_end = (word_idx << 6) + 63;
                let stop = end.min(word_end);
                let count = stop - start + 1;
                let mask = if count == 64 {
                    u64::MAX
                } else {
                    ((1u64 << count) - 1) << bit_lo
                };
                self.words[word_idx] |= mask;
                start = stop + 1;
            }
        }
    }

    /// Bitwise ORs another bitmask of identical dimensions into `self`.
    pub fn union_with(&mut self, other: &Self) {
        if self.tiles_x != other.tiles_x || self.tiles_y != other.tiles_y {
            return;
        }
        for (dst, &src) in self.words.iter_mut().zip(other.words.iter()) {
            *dst |= src;
        }
    }

    /// Number of dirty tiles set in this bitmask.
    pub fn dirty_count(&self) -> usize {
        self.words.iter().map(|w| w.count_ones() as usize).sum()
    }

    /// Returns `true` if at least one tile is dirty.
    #[inline]
    pub fn any_dirty(&self) -> bool {
        self.words.iter().any(|&w| w != 0)
    }

    /// Iterates `(tile_index, tile_x, tile_y)` for all dirty tiles using `trailing_zeros()`.
    pub fn iter_dirty(&self) -> DirtyTileIter<'_> {
        DirtyTileIter {
            words: &self.words,
            tiles_x: self.tiles_x,
            total_tiles: self.total_tiles(),
            word_idx: 0,
            cur_word: self.words.first().copied().unwrap_or(0),
        }
    }

    /// Computes the minimal pixel-space bounding rectangle enclosing all dirty tiles.
    pub fn dirty_bounding_rect(&self, canvas_w: usize, canvas_h: usize) -> Option<Rect> {
        let tiles_x = self.tiles_x;
        let tiles_y = self.tiles_y;
        if tiles_x == 0 || tiles_y == 0 || canvas_w == 0 || canvas_h == 0 {
            return None;
        }
        let total = self.total_tiles();
        let first_w = self.words.iter().position(|&w| w != 0)?;
        let last_w = self.words.iter().rposition(|&w| w != 0)?;

        let first_idx = first_w * 64 + self.words[first_w].trailing_zeros() as usize;
        if first_idx >= total {
            return None;
        }
        let last_idx = (last_w * 64 + (63 - self.words[last_w].leading_zeros() as usize)).min(total - 1);
        let min_ty = first_idx / tiles_x;
        let max_ty = last_idx / tiles_x;

        let mut min_tx = tiles_x - 1;
        let mut max_tx = 0usize;

        for (offset, &raw_word) in self.words[first_w..=last_w].iter().enumerate() {
            let mut w = raw_word;
            if w == 0 {
                continue;
            }
            let base = (first_w + offset) * 64;
            let lo_idx = base + w.trailing_zeros() as usize;
            if lo_idx >= total {
                break;
            }
            let hi_idx = (base + (63 - w.leading_zeros() as usize)).min(total - 1);
            let lo_ty = lo_idx / tiles_x;
            let hi_ty = hi_idx / tiles_x;
            if lo_ty == hi_ty {
                min_tx = min_tx.min(lo_idx - lo_ty * tiles_x);
                max_tx = max_tx.max(hi_idx - hi_ty * tiles_x);
            } else {
                // Word spans a row boundary: inspect set bits in this word.
                while w != 0 {
                    let bit = w.trailing_zeros() as usize;
                    w &= w - 1;
                    let idx = base + bit;
                    if idx >= total {
                        break;
                    }
                    let tx = idx % tiles_x;
                    min_tx = min_tx.min(tx);
                    max_tx = max_tx.max(tx);
                    if min_tx == 0 && max_tx == tiles_x - 1 {
                        break;
                    }
                }
            }
            if min_tx == 0 && max_tx == tiles_x - 1 {
                break;
            }
        }

        let x = min_tx.checked_mul(TILE_DIM)?;
        let y = min_ty.checked_mul(TILE_DIM)?;
        let right = (max_tx.saturating_add(1).saturating_mul(TILE_DIM)).min(canvas_w);
        let bottom = (max_ty.saturating_add(1).saturating_mul(TILE_DIM)).min(canvas_h);
        if x >= right || y >= bottom {
            return None;
        }
        Some(Rect::new(x as i32, y as i32, right - x, bottom - y))
    }
}

/// Zero-allocation iterator over dirty `(tile_index, tile_x, tile_y)` triples.
pub struct DirtyTileIter<'a> {
    words: &'a [u64],
    tiles_x: usize,
    total_tiles: usize,
    word_idx: usize,
    cur_word: u64,
}

impl<'a> Iterator for DirtyTileIter<'a> {
    type Item = (usize, usize, usize);

    fn next(&mut self) -> Option<Self::Item> {
        while self.cur_word == 0 {
            self.word_idx += 1;
            if self.word_idx >= self.words.len() {
                return None;
            }
            self.cur_word = self.words[self.word_idx];
        }
        let bit = self.cur_word.trailing_zeros() as usize;
        self.cur_word &= self.cur_word - 1;
        let idx = self.word_idx * 64 + bit;
        if idx >= self.total_tiles || self.tiles_x == 0 {
            return None;
        }
        let tx = idx % self.tiles_x;
        let ty = idx / self.tiles_x;
        Some((idx, tx, ty))
    }
}

// ---------------------------------------------------------------------------
// RO-Sealed PKU Scanout Snapshot & Consumer View (0 RGBA copies)
// ---------------------------------------------------------------------------

/// Lifecycle state of a [`SealedScanoutSnapshot`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScanoutState {
    SealedReadOnly,
    Revoked,
}

/// Cross-PD lease token pinning a [`SealedScanoutSnapshot`] while `sexdisplay`
/// or `sex-scene-gpu` is reading its tiles.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReaderLease {
    pub reader_pd: u32,
    pub generation: u64,
    pub snapshot_epoch: u64,
}

/// Immutable, RO-sealed PKU scanout snapshot sharing tile buffers via `Arc<TileData>`.
///
/// Constructing and opening a [`SealedScanoutView`] copies **0 RGBA pixel bytes**.
pub struct SealedScanoutSnapshot {
    header: ScanoutHeader,
    dirty_since_prev: DirtyTileBitmask,
    descriptors: Vec<TileDescriptor>,
    tiles: Vec<Arc<TileData>>,
    state: ScanoutState,
    active_readers: AtomicU32,
}

impl SealedScanoutSnapshot {
    #[inline]
    pub fn header(&self) -> &ScanoutHeader {
        &self.header
    }

    #[inline]
    pub fn descriptors(&self) -> &[TileDescriptor] {
        &self.descriptors
    }

    #[inline]
    pub fn dirty_mask(&self) -> &DirtyTileBitmask {
        &self.dirty_since_prev
    }

    #[inline]
    pub fn state(&self) -> ScanoutState {
        self.state
    }

    #[inline]
    pub fn active_readers(&self) -> u32 {
        self.active_readers.load(Ordering::Acquire)
    }

    /// Acquires a reader lease for `reader_pd`, verifying `reader_pkru` enforces
    /// strictly read-only (`AD=0, WD=1`) access for `header.pku_key`.
    pub fn acquire_reader_lease(
        &self,
        reader_pd: u32,
        reader_pkru: u32,
    ) -> Result<ReaderLease, ArenaError> {
        self.validate_reader_access(reader_pkru)?;
        let prev = self.active_readers.fetch_add(1, Ordering::AcqRel);
        if prev == u32::MAX {
            self.active_readers.fetch_sub(1, Ordering::AcqRel);
            return Err(ArenaError::TooManyReaders);
        }
        Ok(ReaderLease {
            reader_pd,
            generation: self.header.generation,
            snapshot_epoch: self.header.epoch,
        })
    }

    /// Releases a previously acquired [`ReaderLease`].
    pub fn release_reader_lease(&self, lease: ReaderLease) -> Result<(), ArenaError> {
        if lease.generation != self.header.generation || lease.snapshot_epoch != self.header.epoch {
            return Err(ArenaError::StaleGeneration {
                expected: self.header.generation,
                found: lease.generation,
            });
        }
        loop {
            let cur = self.active_readers.load(Ordering::Acquire);
            if cur == 0 {
                return Err(ArenaError::InvalidLease);
            }
            if self
                .active_readers
                .compare_exchange(cur, cur - 1, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
            {
                return Ok(());
            }
        }
    }

    /// Opens a zero-copy [`SealedScanoutView`] after verifying RO PKU permissions and header CRC-32.
    pub fn open_view(&self, reader_pkru: u32) -> Result<SealedScanoutView<'_>, ArenaError> {
        self.validate_reader_access(reader_pkru)?;
        Ok(SealedScanoutView { snapshot: self })
    }

    /// Marks this snapshot revoked so no new readers can attach.
    pub fn revoke(&mut self) {
        self.state = ScanoutState::Revoked;
        self.header.flags |= SCANOUT_FLAG_REVOKED;
        self.header.header_crc32 = self.header.compute_crc32();
    }

    /// Returns `Ok(())` only if revoked and all reader leases have been released.
    pub fn check_reclaimable(&self) -> Result<(), ArenaError> {
        if self.state != ScanoutState::Revoked {
            return Err(ArenaError::ReadersStillActive(self.active_readers()));
        }
        let readers = self.active_readers();
        if readers > 0 {
            return Err(ArenaError::ReadersStillActive(readers));
        }
        Ok(())
    }

    fn validate_reader_access(&self, reader_pkru: u32) -> Result<(), ArenaError> {
        if self.state == ScanoutState::Revoked {
            return Err(ArenaError::Revoked);
        }
        if self.header.magic != BATIK_SCANOUT_MAGIC || self.header.version != BATIK_ARENA_VERSION {
            return Err(ArenaError::CorruptDelta("invalid scanout header magic/version"));
        }
        let expected_crc = self.header.compute_crc32();
        if expected_crc != self.header.header_crc32 {
            return Err(ArenaError::CrcMismatch {
                expected: self.header.header_crc32,
                actual: expected_crc,
            });
        }
        if !pkru_is_read_only(reader_pkru, self.header.pku_key) {
            return Err(ArenaError::UnsafePkruMask(reader_pkru));
        }
        if !pkru_is_read_only(self.header.reader_pkru_mask, self.header.pku_key) {
            return Err(ArenaError::UnsafePkruMask(self.header.reader_pkru_mask));
        }
        Ok(())
    }
}

/// Zero-copy consumer view of an RO-sealed scanout snapshot for `sexdisplay` / `sex-scene-gpu`.
#[derive(Clone, Copy)]
pub struct SealedScanoutView<'a> {
    snapshot: &'a SealedScanoutSnapshot,
}

impl<'a> SealedScanoutView<'a> {
    #[inline]
    pub fn header(&self) -> &'a ScanoutHeader {
        &self.snapshot.header
    }

    #[inline]
    pub fn descriptors(&self) -> &'a [TileDescriptor] {
        &self.snapshot.descriptors
    }

    #[inline]
    pub fn dirty_mask(&self) -> &'a DirtyTileBitmask {
        &self.snapshot.dirty_since_prev
    }

    /// Returns the 64B-aligned [`TileDescriptor`] for tile `(tx, ty)`.
    pub fn tile_descriptor(&self, tx: usize, ty: usize) -> Option<&'a TileDescriptor> {
        let tiles_x = self.snapshot.header.tiles_x as usize;
        let tiles_y = self.snapshot.header.tiles_y as usize;
        if tx >= tiles_x || ty >= tiles_y {
            return None;
        }
        self.snapshot.descriptors.get(ty * tiles_x + tx)
    }

    /// Returns a direct zero-copy slice over tile `(tx, ty)`'s `64x64` backing pixel buffer.
    pub fn tile_pixels(&self, tx: usize, ty: usize) -> Option<&'a [u32]> {
        let tiles_x = self.snapshot.header.tiles_x as usize;
        let tiles_y = self.snapshot.header.tiles_y as usize;
        if tx >= tiles_x || ty >= tiles_y {
            return None;
        }
        self.snapshot.tiles.get(ty * tiles_x + tx).map(|t| t.pixels())
    }

    /// Returns the exact valid row slice (`0..desc.width`) at `local_y` (`0..desc.height`) with 0 copies.
    pub fn tile_row(&self, tx: usize, ty: usize, local_y: usize) -> Option<&'a [u32]> {
        let desc = self.tile_descriptor(tx, ty)?;
        if local_y >= desc.height as usize {
            return None;
        }
        let pixels = self.tile_pixels(tx, ty)?;
        let start = local_y * TILE_DIM;
        let end = start + desc.width as usize;
        pixels.get(start..end)
    }

    /// Verifies the IEEE 802.3 CRC-32 of tile `(tx, ty)` against its descriptor.
    pub fn verify_tile_integrity(&self, tx: usize, ty: usize) -> Result<(), ArenaError> {
        let desc = self
            .tile_descriptor(tx, ty)
            .ok_or(ArenaError::TileOutOfBounds { tx, ty })?;
        let pixels = self
            .tile_pixels(tx, ty)
            .ok_or(ArenaError::TileOutOfBounds { tx, ty })?;
        let actual = compute_valid_tile_crc32(pixels, desc.width as usize, desc.height as usize);
        if actual != desc.crc32 {
            return Err(ArenaError::CrcMismatch {
                expected: desc.crc32,
                actual,
            });
        }
        Ok(())
    }

    /// Emits pixel-space damage rectangles for all dirty tiles in this snapshot.
    pub fn damage_rects(&self) -> Vec<Rect> {
        let mut rects = Vec::new();
        for (idx, _, _) in self.snapshot.dirty_since_prev.iter_dirty() {
            if let Some(desc) = self.snapshot.descriptors.get(idx) {
                rects.push(desc.rect());
            }
        }
        rects
    }
}

// ---------------------------------------------------------------------------
// Incremental CoW Undo/Redo Deltas
// ---------------------------------------------------------------------------

/// Copy-on-Write entry for a single modified tile inside an undo/redo delta.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TileCowEntry {
    pub tile_index: u32,
    pub old_tile: Arc<TileData>,
    pub new_tile: Arc<TileData>,
    pub old_generation: u64,
    pub new_generation: u64,
}

/// Incremental CoW undo/redo delta storing only modified tiles (`0` bytes for untouched tiles).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TileUndoDelta {
    pub label: String,
    pub generation: u64,
    pub dirty_rect: Option<Rect>,
    pub entries: Vec<TileCowEntry>,
}

impl TileUndoDelta {
    /// Number of tiles touched by this edit.
    #[inline]
    pub fn changed_tile_count(&self) -> usize {
        self.entries.len()
    }

    /// Approximate memory footprint in bytes (only counting modified tiles).
    pub fn byte_size(&self) -> usize {
        core::mem::size_of::<Self>()
            + self.label.len()
            + self.entries.len() * (core::mem::size_of::<TileCowEntry>() + TILE_BYTES)
    }
}

// ---------------------------------------------------------------------------
// Incremental CoW Save Deltas & Crash-Safe Journal
// ---------------------------------------------------------------------------

/// Modified-tile record inside an incremental [`CowSaveDelta`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TileSaveEntry {
    pub tile_index: u32,
    pub tile_x: u16,
    pub tile_y: u16,
    pub width: u16,
    pub height: u16,
    pub content_hash: u64,
    pub tile_crc32: u32,
    pub tile: Arc<TileData>,
}

/// Incremental Copy-on-Write save delta frame replacing full-file `std::fs` rewrites.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CowSaveDelta {
    pub base_epoch: u64,
    pub target_epoch: u64,
    pub canvas_width: u32,
    pub canvas_height: u32,
    pub tile_dim: u16,
    pub entries: Vec<TileSaveEntry>,
    pub frame_crc32: u32,
}

impl CowSaveDelta {
    /// Number of changed tiles encoded in this delta.
    #[inline]
    pub fn changed_tile_count(&self) -> usize {
        self.entries.len()
    }

    /// Encodes the incremental delta into a compact, self-verifying little-endian byte frame.
    ///
    /// Format:
    /// - `[0..4]`   magic (`BATIK_DELTA_MAGIC`)
    /// - `[4..8]`   version (`BATIK_ARENA_VERSION`)
    /// - `[8..16]`  `base_epoch`
    /// - `[16..24]` `target_epoch`
    /// - `[24..28]` `canvas_width`
    /// - `[28..32]` `canvas_height`
    /// - `[32..34]` `tile_dim`
    /// - `[34..36]` reserved (`0`)
    /// - `[36..40]` `entry_count` (`u32`)
    /// - For each entry:
    ///   - `tile_index: u32`, `tile_x: u16`, `tile_y: u16`, `width: u16`, `height: u16`,
    ///     `content_hash: u64`, `tile_crc32: u32`
    ///   - valid `width * height` `u32` pixels in little-endian order
    /// - Trailing `[len-4..len]` IEEE 802.3 CRC-32 over all preceding bytes.
    pub fn encode(&self) -> Vec<u8> {
        let pixel_payload_bytes: usize = self.entries.iter().fold(0usize, |acc, e| {
            let entry_bytes = (e.width as usize)
                .saturating_mul(e.height as usize)
                .saturating_mul(4);
            acc.saturating_add(entry_bytes)
        });
        let header_bytes = 40usize;
        let entry_hdr_bytes = self.entries.len().saturating_mul(24);
        let mut out = Vec::with_capacity(
            header_bytes
                .saturating_add(entry_hdr_bytes)
                .saturating_add(pixel_payload_bytes)
                .saturating_add(4),
        );

        out.extend_from_slice(&BATIK_DELTA_MAGIC.to_le_bytes());
        out.extend_from_slice(&BATIK_ARENA_VERSION.to_le_bytes());
        out.extend_from_slice(&self.base_epoch.to_le_bytes());
        out.extend_from_slice(&self.target_epoch.to_le_bytes());
        out.extend_from_slice(&self.canvas_width.to_le_bytes());
        out.extend_from_slice(&self.canvas_height.to_le_bytes());
        out.extend_from_slice(&self.tile_dim.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&(self.entries.len() as u32).to_le_bytes());

        const CHUNK_U32: usize = 512;
        let mut buf = [0u8; CHUNK_U32 * 4];

        for e in &self.entries {
            out.extend_from_slice(&e.tile_index.to_le_bytes());
            out.extend_from_slice(&e.tile_x.to_le_bytes());
            out.extend_from_slice(&e.tile_y.to_le_bytes());
            out.extend_from_slice(&e.width.to_le_bytes());
            out.extend_from_slice(&e.height.to_le_bytes());
            out.extend_from_slice(&e.content_hash.to_le_bytes());
            out.extend_from_slice(&e.tile_crc32.to_le_bytes());

            let w = e.width as usize;
            let h = e.height as usize;
            let pixels = &e.tile.pixels;
            if w == TILE_DIM && h * TILE_DIM <= pixels.len() {
                let mut chunks = pixels[..h * TILE_DIM].chunks_exact(CHUNK_U32);
                for chunk in &mut chunks {
                    for (dst, &p) in buf.chunks_exact_mut(4).zip(chunk.iter()) {
                        dst.copy_from_slice(&p.to_le_bytes());
                    }
                    out.extend_from_slice(&buf);
                }
                let rem = chunks.remainder();
                if !rem.is_empty() {
                    let rem_bytes = rem.len() * 4;
                    for (dst, &p) in buf[..rem_bytes].chunks_exact_mut(4).zip(rem.iter()) {
                        dst.copy_from_slice(&p.to_le_bytes());
                    }
                    out.extend_from_slice(&buf[..rem_bytes]);
                }
            } else {
                let mut filled = 0usize;
                let row_bytes = w * 4;
                for ly in 0..h {
                    let row_start = ly * TILE_DIM;
                    let row = &pixels[row_start..row_start + w];
                    if filled + row_bytes > buf.len() {
                        out.extend_from_slice(&buf[..filled]);
                        filled = 0;
                    }
                    for (dst, &p) in buf[filled..filled + row_bytes].chunks_exact_mut(4).zip(row.iter()) {
                        dst.copy_from_slice(&p.to_le_bytes());
                    }
                    filled += row_bytes;
                }
                if filled > 0 {
                    out.extend_from_slice(&buf[..filled]);
                }
            }
        }

        let crc = crc32_ieee(&out);
        out.extend_from_slice(&crc.to_le_bytes());
        out
    }

    /// Decodes and validates an incremental CoW save delta byte frame.
    pub fn decode(bytes: &[u8]) -> Result<Self, ArenaError> {
        if bytes.len() < 44 {
            return Err(ArenaError::CorruptDelta("delta frame too short"));
        }
        let body_len = bytes.len() - 4;
        let expected_crc = read_u32_le(bytes, body_len)?;
        let actual_crc = crc32_ieee(&bytes[..body_len]);
        if expected_crc != actual_crc {
            return Err(ArenaError::CrcMismatch {
                expected: expected_crc,
                actual: actual_crc,
            });
        }

        let magic = read_u32_le(bytes, 0)?;
        let version = read_u32_le(bytes, 4)?;
        if magic != BATIK_DELTA_MAGIC || version != BATIK_ARENA_VERSION {
            return Err(ArenaError::CorruptDelta("invalid delta magic or version"));
        }

        let base_epoch = read_u64_le(bytes, 8)?;
        let target_epoch = read_u64_le(bytes, 16)?;
        let canvas_width = read_u32_le(bytes, 24)?;
        let canvas_height = read_u32_le(bytes, 28)?;
        let tile_dim = read_u16_le(bytes, 32)?;
        let entry_count = read_u32_le(bytes, 36)? as usize;

        if tile_dim as usize != TILE_DIM || canvas_width == 0 || canvas_height == 0 {
            return Err(ArenaError::CorruptDelta("invalid delta geometry"));
        }
        let cw = canvas_width as usize;
        let ch = canvas_height as usize;
        let tiles_x = cw.div_ceil(TILE_DIM);
        let tiles_y = ch.div_ceil(TILE_DIM);
        let max_tiles = tiles_x.saturating_mul(tiles_y);
        // Each encoded entry requires at least 24B header + 4B (1x1 pixel).
        let max_entries_in_frame = (body_len - 40) / 28;
        if entry_count > max_tiles || entry_count > max_entries_in_frame {
            return Err(ArenaError::CorruptDelta("entry count exceeds tile grid"));
        }

        let mut cursor = 40usize;
        let mut entries = Vec::with_capacity(entry_count);

        for _ in 0..entry_count {
            if body_len.saturating_sub(cursor) < 24 {
                return Err(ArenaError::CorruptDelta("truncated tile entry header"));
            }
            let tile_index = read_u32_le(bytes, cursor)?;
            let tile_x = read_u16_le(bytes, cursor + 4)?;
            let tile_y = read_u16_le(bytes, cursor + 6)?;
            let width = read_u16_le(bytes, cursor + 8)?;
            let height = read_u16_le(bytes, cursor + 10)?;
            let content_hash = read_u64_le(bytes, cursor + 12)?;
            let tile_crc32 = read_u32_le(bytes, cursor + 20)?;
            cursor += 24;

            let tx = tile_x as usize;
            let ty = tile_y as usize;
            if tx >= tiles_x || ty >= tiles_y {
                return Err(ArenaError::CorruptDelta("invalid tile entry coordinates"));
            }
            let expected_index = ty.checked_mul(tiles_x).and_then(|v| v.checked_add(tx));
            if Some(tile_index as usize) != expected_index {
                return Err(ArenaError::CorruptDelta("invalid tile entry coordinates"));
            }
            let expected_w = (cw - tx * TILE_DIM).min(TILE_DIM);
            let expected_h = (ch - ty * TILE_DIM).min(TILE_DIM);
            if width as usize != expected_w || height as usize != expected_h {
                return Err(ArenaError::CorruptDelta("invalid tile entry coordinates"));
            }

            let pixel_count = expected_w
                .checked_mul(expected_h)
                .ok_or(ArenaError::CorruptDelta("tile payload overflow"))?;
            let payload_bytes = pixel_count
                .checked_mul(4)
                .ok_or(ArenaError::CorruptDelta("tile payload overflow"))?;
            let payload_end = cursor
                .checked_add(payload_bytes)
                .ok_or(ArenaError::CorruptDelta("truncated tile entry payload"))?;
            if payload_end > body_len {
                return Err(ArenaError::CorruptDelta("truncated tile entry payload"));
            }
            let payload = &bytes[cursor..payload_end];
            cursor = payload_end;

            let actual_tile_crc = crc32_ieee(payload);
            if actual_tile_crc != tile_crc32 {
                return Err(ArenaError::CrcMismatch {
                    expected: tile_crc32,
                    actual: actual_tile_crc,
                });
            }
            let actual_hash = fnv1a_64_bytes(payload);
            if actual_hash != content_hash {
                return Err(ArenaError::CorruptDelta("tile content hash mismatch"));
            }

            let mut tile_data = TileData::zeroed();
            if expected_w == TILE_DIM {
                let dst_slice = &mut tile_data.pixels[..expected_h * TILE_DIM];
                for (dst, chunk) in dst_slice.iter_mut().zip(payload.chunks_exact(4)) {
                    *dst = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                }
            } else {
                let row_bytes = expected_w * 4;
                for ly in 0..expected_h {
                    let row_start = ly * TILE_DIM;
                    let src_row = &payload[ly * row_bytes..(ly + 1) * row_bytes];
                    let dst_row = &mut tile_data.pixels[row_start..row_start + expected_w];
                    for (dst, chunk) in dst_row.iter_mut().zip(src_row.chunks_exact(4)) {
                        *dst = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                    }
                }
            }

            entries.push(TileSaveEntry {
                tile_index,
                tile_x,
                tile_y,
                width,
                height,
                content_hash,
                tile_crc32,
                tile: Arc::new(tile_data),
            });
        }

        if cursor != body_len {
            return Err(ArenaError::CorruptDelta("trailing garbage in delta frame"));
        }

        Ok(Self {
            base_epoch,
            target_epoch,
            canvas_width,
            canvas_height,
            tile_dim,
            entries,
            frame_crc32: expected_crc,
        })
    }
}

/// Append-only incremental CoW save journal replacing full-file `std::fs` rewrites.
#[derive(Clone, Debug, Default)]
pub struct CowSaveJournal {
    frames: Vec<Vec<u8>>,
    last_epoch: u64,
}

impl CowSaveJournal {
    pub fn new() -> Self {
        Self {
            frames: Vec::new(),
            last_epoch: 0,
        }
    }

    #[inline]
    pub fn frame_count(&self) -> usize {
        self.frames.len()
    }

    #[inline]
    pub fn last_epoch(&self) -> u64 {
        self.last_epoch
    }

    /// Total encoded bytes across all appended incremental save deltas.
    pub fn total_bytes(&self) -> usize {
        self.frames.iter().map(|f| f.len()).sum()
    }

    /// Appends a verified incremental [`CowSaveDelta`] to the journal.
    pub fn append_delta(&mut self, delta: &CowSaveDelta) -> Result<usize, ArenaError> {
        if !self.frames.is_empty() && delta.base_epoch != self.last_epoch {
            return Err(ArenaError::EpochMismatch {
                expected: self.last_epoch,
                found: delta.base_epoch,
            });
        }
        let encoded = delta.encode();
        let len = encoded.len();
        self.last_epoch = delta.target_epoch;
        self.frames.push(encoded);
        Ok(len)
    }

    /// Returns the raw encoded delta frame at `index`.
    pub fn frame_bytes(&self, index: usize) -> Option<&[u8]> {
        self.frames.get(index).map(|v| v.as_slice())
    }

    /// Rolls back the most recent delta frame (e.g. if a write aborted before commit).
    pub fn rollback_last(&mut self) -> Option<Vec<u8>> {
        let popped = self.frames.pop()?;
        if let Some(prev) = self.frames.last() {
            // `frames` is private and only populated with verified `CowSaveDelta::encode` output,
            // so reading `target_epoch` directly at offset 16..24 avoids re-decoding the entire frame.
            if prev.len() >= 44
                && read_u32_le(prev, 0).ok() == Some(BATIK_DELTA_MAGIC)
                && read_u32_le(prev, 4).ok() == Some(BATIK_ARENA_VERSION)
            {
                if let Ok(target_epoch) = read_u64_le(prev, 16) {
                    self.last_epoch = target_epoch;
                }
            }
        } else {
            self.last_epoch = 0;
        }
        Some(popped)
    }

    /// Replays all journal delta frames in order onto `arena`, verifying every CRC-32 and epoch link.
    pub fn replay_into(&self, arena: &mut CanvasTileArena) -> Result<(), ArenaError> {
        for raw in &self.frames {
            let delta = CowSaveDelta::decode(raw)?;
            arena.apply_save_delta(&delta)?;
        }
        Ok(())
    }

    /// Compacts the journal down to a single baseline checkpoint frame of `arena`'s current state.
    pub fn compact_to_checkpoint(&mut self, arena: &CanvasTileArena) -> usize {
        let full = arena.export_full_checkpoint_delta();
        let encoded = full.encode();
        let bytes = encoded.len();
        self.frames.clear();
        self.last_epoch = full.target_epoch;
        self.frames.push(encoded);
        bytes
    }
}

// ---------------------------------------------------------------------------
// CanvasTileArena
// ---------------------------------------------------------------------------

/// Zero-copy, CoW tile-backed canvas arena (`#![forbid(unsafe_code)]`).
///
/// Owns a grid of `64x64` [`TileData`] buffers behind `Arc`, 64B-aligned
/// [`TileDescriptor`]s, a [`DirtyTileBitmask`], bounded CoW undo/redo deltas,
/// incremental save delta baselines, and double-buffered RO-sealed PKU scanout snapshots.
pub struct CanvasTileArena {
    width: usize,
    height: usize,
    tiles_x: usize,
    tiles_y: usize,
    epoch: u64,
    generation: u64,
    pixel_format: u8,
    pku_key: u8,
    tiles: Vec<Arc<TileData>>,
    descriptors: Vec<TileDescriptor>,
    dirty_mask: DirtyTileBitmask,
    scanout_dirty_mask: DirtyTileBitmask,

    // Incremental CoW undo/redo state (lazy per-tile checkpoint log)
    undo_active: bool,
    undo_stamp: u32,
    undo_seen: Vec<u32>,
    undo_saved: Vec<(usize, Arc<TileData>, u64)>,
    undo_stack: VecDeque<TileUndoDelta>,
    redo_stack: VecDeque<TileUndoDelta>,
    undo_bytes: usize,
    max_undo_bytes: usize,

    // Incremental CoW save delta baseline
    saved_epoch: u64,
    saved_tiles: Vec<Arc<TileData>>,
    save_dirty_mask: DirtyTileBitmask,

    // Double-buffered RO-sealed PKU scanout snapshots
    front_scanout: Option<SealedScanoutSnapshot>,
    retired_scanouts: Vec<SealedScanoutSnapshot>,
}

impl CanvasTileArena {
    /// Creates a new `CanvasTileArena` initialized to `fill_color` with all tiles
    /// CoW-sharing a single 64B-aligned `TileData` allocation (`16 KiB` total).
    pub fn new(width: usize, height: usize, fill_color: u32) -> Result<Self, ArenaError> {
        if width == 0 || height == 0 {
            return Err(ArenaError::InvalidDimensions);
        }
        if width > u32::MAX as usize || height > u32::MAX as usize {
            return Err(ArenaError::TooLarge);
        }
        let _total_pixels = width.checked_mul(height).ok_or(ArenaError::TooLarge)?;
        let tiles_x = width.div_ceil(TILE_DIM);
        let tiles_y = height.div_ceil(TILE_DIM);
        if tiles_x > u16::MAX as usize || tiles_y > u16::MAX as usize {
            return Err(ArenaError::TooLarge);
        }
        let total_tiles = tiles_x.checked_mul(tiles_y).ok_or(ArenaError::TooLarge)?;
        if total_tiles > u32::MAX as usize {
            return Err(ArenaError::TooLarge);
        }

        let shared_tile = Arc::new(TileData::solid(fill_color));
        let mut tiles = Vec::new();
        tiles
            .try_reserve_exact(total_tiles)
            .map_err(|_| ArenaError::TooLarge)?;
        for _ in 0..total_tiles {
            tiles.push(Arc::clone(&shared_tile));
        }

        let mut descriptors = Vec::new();
        descriptors
            .try_reserve_exact(total_tiles)
            .map_err(|_| ArenaError::TooLarge)?;

        let pku_key = MIN_PKU_KEY;
        let opaque = (fill_color >> 24) == 0xFF;
        let shared_vaddr = shared_tile.vaddr();
        let mut flags = TILE_FLAG_COW_SHARED;
        if opaque {
            flags |= TILE_FLAG_OPAQUE;
        }
        // All tiles share `shared_tile`, so at most 4 (tw, th) shapes exist across the canvas.
        let mut shape_cache: [(u16, u16, u32, u64); 4] = [(0, 0, 0, 0); 4];
        let mut shape_cache_len = 0usize;

        for ty in 0..tiles_y {
            let py = ty * TILE_DIM;
            let th = (height - py).min(TILE_DIM) as u16;
            for tx in 0..tiles_x {
                let idx = ty * tiles_x + tx;
                let px = tx * TILE_DIM;
                let tw = (width - px).min(TILE_DIM) as u16;
                let (crc32, content_hash) = if let Some(&(_, _, c, h)) =
                    shape_cache[..shape_cache_len]
                        .iter()
                        .find(|&&(cw, ch, _, _)| cw == tw && ch == th)
                {
                    (c, h)
                } else {
                    let c = compute_valid_tile_crc32(shared_tile.pixels(), tw as usize, th as usize);
                    let h = compute_valid_tile_hash(shared_tile.pixels(), tw as usize, th as usize);
                    shape_cache[shape_cache_len] = (tw, th, c, h);
                    shape_cache_len += 1;
                    (c, h)
                };
                descriptors.push(TileDescriptor {
                    tile_index: idx as u32,
                    tile_x: tx as u16,
                    tile_y: ty as u16,
                    pixel_x: px as u32,
                    pixel_y: py as u32,
                    width: tw,
                    height: th,
                    stride_pixels: TILE_DIM as u32,
                    generation: 1,
                    content_hash,
                    pixel_vaddr: shared_vaddr,
                    crc32,
                    pku_key,
                    flags,
                    _reserved: [0u8; 10],
                });
            }
        }

        let saved_tiles = tiles.clone();
        let save_dirty_mask = DirtyTileBitmask::new(tiles_x, tiles_y);
        let dirty_mask = DirtyTileBitmask::new(tiles_x, tiles_y);
        let scanout_dirty_mask = DirtyTileBitmask::all_dirty(tiles_x, tiles_y);

        Ok(Self {
            width,
            height,
            tiles_x,
            tiles_y,
            epoch: 1,
            generation: 1,
            pixel_format: PIXEL_FORMAT_ARGB8888,
            pku_key,
            tiles,
            descriptors,
            dirty_mask,
            scanout_dirty_mask,
            undo_active: false,
            undo_stamp: 0,
            undo_seen: Vec::new(),
            undo_saved: Vec::new(),
            undo_stack: VecDeque::new(),
            redo_stack: VecDeque::new(),
            undo_bytes: 0,
            max_undo_bytes: DEFAULT_COW_UNDO_BYTES,
            saved_epoch: 1,
            saved_tiles,
            save_dirty_mask,
            front_scanout: None,
            retired_scanouts: Vec::new(),
        })
    }

    /// Configures the byte budget for CoW undo/redo deltas.
    pub fn set_max_undo_bytes(&mut self, max_bytes: usize) {
        self.max_undo_bytes = max_bytes;
        self.evict_undo_over_budget();
    }

    #[inline]
    pub fn width(&self) -> usize {
        self.width
    }

    #[inline]
    pub fn height(&self) -> usize {
        self.height
    }

    #[inline]
    pub fn tiles_x(&self) -> usize {
        self.tiles_x
    }

    #[inline]
    pub fn tiles_y(&self) -> usize {
        self.tiles_y
    }

    #[inline]
    pub fn tile_count(&self) -> usize {
        self.tiles.len()
    }

    #[inline]
    pub fn epoch(&self) -> u64 {
        self.epoch
    }

    #[inline]
    pub fn generation(&self) -> u64 {
        self.generation
    }

    #[inline]
    pub fn dirty_mask(&self) -> &DirtyTileBitmask {
        &self.dirty_mask
    }

    #[inline]
    pub fn dirty_mask_mut(&mut self) -> &mut DirtyTileBitmask {
        &mut self.dirty_mask
    }

    #[inline]
    pub fn descriptors(&self) -> &[TileDescriptor] {
        &self.descriptors
    }

    /// Returns the 64B-aligned [`TileDescriptor`] for tile `(tx, ty)`.
    #[inline]
    pub fn tile_descriptor(&self, tx: usize, ty: usize) -> Option<&TileDescriptor> {
        if tx >= self.tiles_x || ty >= self.tiles_y {
            return None;
        }
        self.descriptors.get(ty * self.tiles_x + tx)
    }

    /// Zero-copy read access to tile `(tx, ty)`'s backing pixel slice.
    #[inline]
    pub fn tile_pixels(&self, tx: usize, ty: usize) -> Option<&[u32]> {
        if tx >= self.tiles_x || ty >= self.tiles_y {
            return None;
        }
        self.tiles.get(ty * self.tiles_x + tx).map(|t| t.pixels())
    }

    /// Returns the number of distinct `TileData` allocations currently backing the grid
    /// (demonstrating CoW memory sharing when `< tile_count()`).
    pub fn unique_tile_allocations(&self) -> usize {
        let Some(first) = self.tiles.first() else {
            return 0;
        };
        let first_addr = first.pixels.as_ptr() as usize;
        if self
            .tiles
            .iter()
            .all(|t| (t.pixels.as_ptr() as usize) == first_addr)
        {
            return 1;
        }
        let mut addrs: Vec<usize> = self
            .tiles
            .iter()
            .map(|t| t.pixels.as_ptr() as usize)
            .collect();
        addrs.sort_unstable();
        addrs.dedup();
        addrs.len()
    }

    /// Marks pixel-space `rect` dirty in the bitmask.
    #[inline]
    pub fn mark_rect_dirty(&mut self, rect: Rect) {
        self.dirty_mask.mark_rect(rect, self.width, self.height);
    }

    /// Marks every tile dirty in the bitmask.
    #[inline]
    pub fn mark_all_dirty(&mut self) {
        self.dirty_mask.mark_all();
    }

    /// Returns mutable CoW access to tile `(tx, ty)` (`Arc::make_mut` clones ONLY this tile if shared).
    pub fn tile_pixels_mut(&mut self, tx: usize, ty: usize) -> Result<&mut [u32], ArenaError> {
        if tx >= self.tiles_x || ty >= self.tiles_y {
            return Err(ArenaError::TileOutOfBounds { tx, ty });
        }
        let idx = ty * self.tiles_x + tx;
        self.record_undo_tile(idx);
        self.dirty_mask.mark_index(idx);
        self.scanout_dirty_mask.mark_index(idx);
        self.save_dirty_mask.mark_index(idx);
        let tile = Arc::make_mut(&mut self.tiles[idx]);
        Ok(tile.pixels_mut())
    }

    /// Recomputes metadata (`content_hash`, `crc32`, `pixel_vaddr`, `generation`, `flags`) for
    /// a mutated tile `(tx, ty)` and advances `epoch`.
    pub fn finish_tile_write(&mut self, tx: usize, ty: usize) -> Result<(), ArenaError> {
        if tx >= self.tiles_x || ty >= self.tiles_y {
            return Err(ArenaError::TileOutOfBounds { tx, ty });
        }
        let idx = ty * self.tiles_x + tx;
        self.epoch = self.epoch.wrapping_add(1).max(1);
        self.refresh_descriptor(idx, false);
        self.dirty_mask.clear_index(idx);
        self.scanout_dirty_mask.mark_index(idx);
        Ok(())
    }

    /// Writes a pixel-space `rect` from `src_pixels` (with `src_stride`) using CoW tile updates.
    /// Only tiles intersecting `rect` are cloned/mutated.
    pub fn write_rect_pixels(
        &mut self,
        rect: Rect,
        src_pixels: &[u32],
        src_stride: usize,
    ) -> Result<usize, ArenaError> {
        let clamped = match rect.clamp_to_bounds(self.width, self.height) {
            Some(r) => r,
            None => return Ok(0),
        };
        if src_stride < clamped.width {
            return Err(ArenaError::InvalidDimensions);
        }
        let min_src_len = (clamped.height - 1)
            .checked_mul(src_stride)
            .and_then(|r| r.checked_add(clamped.width))
            .ok_or(ArenaError::TooLarge)?;
        if src_pixels.len() < min_src_len {
            return Err(ArenaError::InvalidDimensions);
        }

        let tx0 = (clamped.x as usize) / TILE_DIM;
        let ty0 = (clamped.y as usize) / TILE_DIM;
        let tx1 = (clamped.x as usize + clamped.width - 1) / TILE_DIM;
        let ty1 = (clamped.y as usize + clamped.height - 1) / TILE_DIM;
        let mut touched = 0usize;

        for ty in ty0..=ty1 {
            let tile_py = ty * TILE_DIM;
            let th = (self.height - tile_py).min(TILE_DIM);
            for tx in tx0..=tx1 {
                let tile_px = tx * TILE_DIM;
                let tw = (self.width - tile_px).min(TILE_DIM);

                let ix0 = (clamped.x as usize).max(tile_px);
                let iy0 = (clamped.y as usize).max(tile_py);
                let ix1 = (clamped.x as usize + clamped.width).min(tile_px + tw);
                let iy1 = (clamped.y as usize + clamped.height).min(tile_py + th);

                let idx = ty * self.tiles_x + tx;
                self.record_undo_tile(idx);
                self.save_dirty_mask.mark_index(idx);
                let tile = Arc::make_mut(&mut self.tiles[idx]);
                for y in iy0..iy1 {
                    let src_row = (y - clamped.y as usize) * src_stride + (ix0 - clamped.x as usize);
                    let dst_row = (y - tile_py) * TILE_DIM + (ix0 - tile_px);
                    let len = ix1 - ix0;
                    tile.pixels[dst_row..dst_row + len]
                        .copy_from_slice(&src_pixels[src_row..src_row + len]);
                }

                self.epoch = self.epoch.wrapping_add(1).max(1);
                self.refresh_descriptor(idx, false);
                self.dirty_mask.clear_index(idx);
                self.scanout_dirty_mask.mark_index(idx);
                touched += 1;
            }
        }
        Ok(touched)
    }

    /// Composites ONLY dirty tiles using `render_tile_fn(tile_rect, &mut tile_pixels, TILE_DIM)`,
    /// leaving all clean tiles completely untouched (`0` copies, `0` re-renders).
    /// Returns the number of dirty tiles updated.
    pub fn sync_dirty_tiles_with<F>(&mut self, mut render_tile_fn: F) -> usize
    where
        F: FnMut(Rect, &mut [u32], usize),
    {
        if !self.dirty_mask.any_dirty() {
            return 0;
        }
        let dirty_indices: Vec<(usize, usize, usize)> = self.dirty_mask.iter_dirty().collect();
        let mut updated = 0usize;

        for (idx, tx, ty) in dirty_indices {
            let px = tx * TILE_DIM;
            let py = ty * TILE_DIM;
            let tw = (self.width - px).min(TILE_DIM);
            let th = (self.height - py).min(TILE_DIM);
            let tile_rect = Rect::new(px as i32, py as i32, tw, th);

            self.record_undo_tile(idx);
            self.save_dirty_mask.mark_index(idx);
            let tile = Arc::make_mut(&mut self.tiles[idx]);
            render_tile_fn(tile_rect, tile.pixels_mut(), TILE_DIM);

            self.epoch = self.epoch.wrapping_add(1).max(1);
            self.refresh_descriptor(idx, false);
            self.dirty_mask.clear_index(idx);
            self.scanout_dirty_mask.mark_index(idx);
            updated += 1;
        }
        updated
    }

    /// Copies the valid canvas pixels into a contiguous flat buffer (for legacy export/codec paths).
    pub fn copy_to_flat_buffer(&self, out: &mut [u32]) -> Result<(), ArenaError> {
        let total = self.width.checked_mul(self.height).ok_or(ArenaError::TooLarge)?;
        if out.len() < total {
            return Err(ArenaError::InvalidDimensions);
        }
        for ty in 0..self.tiles_y {
            let py = ty * TILE_DIM;
            let th = (self.height - py).min(TILE_DIM);
            for tx in 0..self.tiles_x {
                let px = tx * TILE_DIM;
                let tw = (self.width - px).min(TILE_DIM);
                let tile = &self.tiles[ty * self.tiles_x + tx];
                for ly in 0..th {
                    let src_start = ly * TILE_DIM;
                    let dst_start = (py + ly) * self.width + px;
                    out[dst_start..dst_start + tw]
                        .copy_from_slice(&tile.pixels[src_start..src_start + tw]);
                }
            }
        }
        Ok(())
    }

    /// Copies ONLY the tiles marked in `mask` into an existing contiguous flat buffer.
    pub fn copy_masked_tiles_to_flat_buffer(
        &self,
        mask: &DirtyTileBitmask,
        out: &mut [u32],
    ) -> Result<usize, ArenaError> {
        if mask.tiles_x() != self.tiles_x || mask.tiles_y() != self.tiles_y {
            return Err(ArenaError::DimensionMismatch);
        }
        let total = self.width.checked_mul(self.height).ok_or(ArenaError::TooLarge)?;
        if out.len() < total {
            return Err(ArenaError::InvalidDimensions);
        }
        let mut copied = 0usize;
        for (idx, tx, ty) in mask.iter_dirty() {
            let px = tx * TILE_DIM;
            let py = ty * TILE_DIM;
            let tw = (self.width - px).min(TILE_DIM);
            let th = (self.height - py).min(TILE_DIM);
            let tile = &self.tiles[idx];
            for ly in 0..th {
                let src_start = ly * TILE_DIM;
                let dst_start = (py + ly) * self.width + px;
                out[dst_start..dst_start + tw]
                    .copy_from_slice(&tile.pixels[src_start..src_start + tw]);
            }
            copied += 1;
        }
        Ok(copied)
    }

    // -----------------------------------------------------------------------
    // RO-Sealed PKU Scanout Snapshots (0 RGBA copies)
    // -----------------------------------------------------------------------

    /// Seals an immutable, RO-protected PKU scanout snapshot sharing the arena's
    /// `Arc<TileData>` backing buffers (`0` RGBA buffer copies).
    pub fn seal_scanout_snapshot(
        &mut self,
        owner_pd: u32,
        pku_key: u8,
    ) -> Result<SealedScanoutSnapshot, ArenaError> {
        let key = validate_pku_key(pku_key)?;
        let reader_pkru_mask = reader_pkru_mask(key)?;
        self.generation = self.generation.wrapping_add(1).max(1);
        self.pku_key = key;

        let dirty_since_prev = self.scanout_dirty_mask.clone();
        let dirty_count = dirty_since_prev.dirty_count().min(u16::MAX as usize) as u16;
        self.scanout_dirty_mask.clear_all();

        let mut descriptors = self.descriptors.clone();
        let clear_dirty_mask = !TILE_FLAG_DIRTY;
        let set_sealed_mask = TILE_FLAG_RO_SEALED | TILE_FLAG_COW_SHARED;
        for d in &mut descriptors {
            d.pku_key = key;
            d.flags = (d.flags & clear_dirty_mask) | set_sealed_mask;
        }
        if dirty_count > 0 {
            for (idx, _, _) in dirty_since_prev.iter_dirty() {
                if let Some(d) = descriptors.get_mut(idx) {
                    d.flags |= TILE_FLAG_DIRTY;
                }
            }
        }
        let mut tiles = Vec::with_capacity(self.tiles.len());
        tiles.extend(self.tiles.iter().map(Arc::clone));

        let descriptors_vaddr = descriptors.as_ptr() as usize as u64;
        let mut flags = SCANOUT_FLAG_RO_SEALED;
        if dirty_count > 0 {
            flags |= SCANOUT_FLAG_HAS_DAMAGE;
        }

        let mut header = ScanoutHeader {
            magic: BATIK_SCANOUT_MAGIC,
            version: BATIK_ARENA_VERSION,
            owner_pd,
            pku_key: key,
            pixel_format: self.pixel_format,
            flags,
            epoch: self.epoch,
            generation: self.generation,
            width: self.width as u32,
            height: self.height as u32,
            tile_dim: TILE_DIM as u16,
            tiles_x: self.tiles_x as u16,
            tiles_y: self.tiles_y as u16,
            dirty_tile_count: dirty_count,
            reader_pkru_mask,
            header_crc32: 0,
            descriptors_vaddr,
        };
        header.header_crc32 = header.compute_crc32();

        Ok(SealedScanoutSnapshot {
            header,
            dirty_since_prev,
            descriptors,
            tiles,
            state: ScanoutState::SealedReadOnly,
            active_readers: AtomicU32::new(0),
        })
    }

    /// Double-buffered scanout publisher: retires the previous front snapshot (safely
    /// keeping it alive if `sexdisplay` / `sex-scene-gpu` still holds a `ReaderLease`)
    /// and publishes a newly sealed front snapshot, returning its snapshot epoch.
    pub fn publish_scanout(
        &mut self,
        owner_pd: u32,
        pku_key: u8,
    ) -> Result<u64, ArenaError> {
        let next = self.seal_scanout_snapshot(owner_pd, pku_key)?;
        let epoch = next.header().epoch;
        if let Some(mut prev) = self.front_scanout.take() {
            prev.revoke();
            if prev.check_reclaimable().is_err() {
                self.retired_scanouts.push(prev);
            }
        }
        self.reclaim_retired_scanouts();
        self.front_scanout = Some(next);
        Ok(epoch)
    }

    /// Returns the currently published front scanout snapshot, if any.
    #[inline]
    pub fn front_scanout(&self) -> Option<&SealedScanoutSnapshot> {
        self.front_scanout.as_ref()
    }

    /// Reclaims any retired scanout snapshots whose reader leases have all been released.
    pub fn reclaim_retired_scanouts(&mut self) -> usize {
        let before = self.retired_scanouts.len();
        self.retired_scanouts.retain(|s| s.check_reclaimable().is_err());
        before - self.retired_scanouts.len()
    }

    /// Number of retired scanout snapshots still pinned by active reader leases.
    #[inline]
    pub fn pinned_retired_scanouts(&self) -> usize {
        self.retired_scanouts.len()
    }

    // -----------------------------------------------------------------------
    // Incremental CoW Undo / Redo Deltas
    // -----------------------------------------------------------------------

    /// Captures a zero-copy CoW checkpoint before an edit in O(1) time.
    ///
    /// Original `Arc<TileData>` handles are saved lazily only for tiles actually
    /// mutated before [`Self::commit_undo_delta`], avoiding full-grid clones on 4K+ canvases.
    pub fn begin_undo_checkpoint(&mut self) {
        if self.undo_seen.len() != self.tiles.len() {
            self.undo_seen.resize(self.tiles.len(), 0);
            self.undo_stamp = 0;
        }
        self.undo_stamp = self.undo_stamp.wrapping_add(1);
        if self.undo_stamp == 0 {
            self.undo_seen.fill(0);
            self.undo_stamp = 1;
        }
        self.undo_saved.clear();
        self.undo_active = true;
    }

    #[inline]
    fn record_undo_tile(&mut self, idx: usize) {
        if !self.undo_active {
            return;
        }
        if self.undo_seen[idx] != self.undo_stamp {
            self.undo_seen[idx] = self.undo_stamp;
            self.undo_saved.push((
                idx,
                Arc::clone(&self.tiles[idx]),
                self.descriptors[idx].generation,
            ));
        }
    }

    /// Commits an incremental [`TileUndoDelta`] recording ONLY tiles whose `Arc<TileData>`
    /// pointer changed since [`Self::begin_undo_checkpoint`].
    /// Returns the number of changed tiles (or `0` if nothing changed).
    pub fn commit_undo_delta(&mut self, label: &str) -> usize {
        if !self.undo_active {
            return 0;
        }
        self.undo_active = false;
        if self.undo_saved.is_empty() {
            return 0;
        }

        let mut saved = core::mem::take(&mut self.undo_saved);
        saved.sort_unstable_by_key(|&(idx, _, _)| idx);

        let mut entries = Vec::with_capacity(saved.len());
        let mut changed_mask = DirtyTileBitmask::new(self.tiles_x, self.tiles_y);

        for (idx, old_tile, old_generation) in saved.drain(..) {
            let new_tile = &self.tiles[idx];
            if !Arc::ptr_eq(&old_tile, new_tile) {
                let new_generation = self.descriptors[idx].generation;
                entries.push(TileCowEntry {
                    tile_index: idx as u32,
                    old_tile,
                    new_tile: Arc::clone(new_tile),
                    old_generation,
                    new_generation,
                });
                changed_mask.mark_index(idx);
            }
        }
        self.undo_saved = saved;

        if entries.is_empty() {
            return 0;
        }

        let count = entries.len();
        let dirty_rect = changed_mask.dirty_bounding_rect(self.width, self.height);

        // Discard redo history on new mutation
        while let Some(r) = self.redo_stack.pop_back() {
            self.undo_bytes = self.undo_bytes.saturating_sub(r.byte_size());
        }

        self.generation = self.generation.wrapping_add(1).max(1);
        let delta = TileUndoDelta {
            label: String::from(label),
            generation: self.generation,
            dirty_rect,
            entries,
        };
        self.undo_bytes = self.undo_bytes.saturating_add(delta.byte_size());
        self.undo_stack.push_back(delta);
        self.evict_undo_over_budget();
        count
    }

    /// Undoes the most recent CoW tile delta with `0` pixel copies, returning a bitmask
    /// of the restored tiles.
    pub fn undo(&mut self) -> Option<DirtyTileBitmask> {
        let delta = self.undo_stack.pop_back()?;
        let mut restored = DirtyTileBitmask::new(self.tiles_x, self.tiles_y);

        for entry in &delta.entries {
            let idx = entry.tile_index as usize;
            if idx < self.tiles.len() {
                self.record_undo_tile(idx);
                self.tiles[idx] = Arc::clone(&entry.old_tile);
                self.epoch = self.epoch.wrapping_add(1).max(1);
                self.refresh_descriptor_with_gen(idx, entry.old_generation);
                self.scanout_dirty_mask.mark_index(idx);
                self.save_dirty_mask.mark_index(idx);
                restored.mark_index(idx);
            }
        }

        self.redo_stack.push_back(delta);
        Some(restored)
    }

    /// Redoes the most recently undone CoW tile delta with `0` pixel copies.
    pub fn redo(&mut self) -> Option<DirtyTileBitmask> {
        let delta = self.redo_stack.pop_back()?;
        let mut restored = DirtyTileBitmask::new(self.tiles_x, self.tiles_y);

        for entry in &delta.entries {
            let idx = entry.tile_index as usize;
            if idx < self.tiles.len() {
                self.record_undo_tile(idx);
                self.tiles[idx] = Arc::clone(&entry.new_tile);
                self.epoch = self.epoch.wrapping_add(1).max(1);
                self.refresh_descriptor_with_gen(idx, entry.new_generation);
                self.scanout_dirty_mask.mark_index(idx);
                self.save_dirty_mask.mark_index(idx);
                restored.mark_index(idx);
            }
        }

        self.undo_stack.push_back(delta);
        Some(restored)
    }

    #[inline]
    pub fn can_undo(&self) -> bool {
        !self.undo_stack.is_empty()
    }

    #[inline]
    pub fn can_redo(&self) -> bool {
        !self.redo_stack.is_empty()
    }

    #[inline]
    pub fn undo_len(&self) -> usize {
        self.undo_stack.len()
    }

    #[inline]
    pub fn redo_len(&self) -> usize {
        self.redo_stack.len()
    }

    #[inline]
    pub fn undo_bytes(&self) -> usize {
        self.undo_bytes
    }

    fn evict_undo_over_budget(&mut self) {
        while self.undo_bytes > self.max_undo_bytes && self.undo_stack.len() > 1 {
            if let Some(oldest) = self.undo_stack.pop_front() {
                self.undo_bytes = self.undo_bytes.saturating_sub(oldest.byte_size());
            }
        }
    }

    // -----------------------------------------------------------------------
    // Incremental CoW Save Deltas
    // -----------------------------------------------------------------------

    /// Marks the arena's current tile state as the clean saved baseline (e.g. right after loading a document).
    pub fn reset_save_baseline(&mut self) {
        self.saved_epoch = self.epoch;
        self.saved_tiles = self.tiles.clone();
        self.save_dirty_mask.clear_all();
    }

    /// Builds an incremental [`CowSaveDelta`] containing ONLY tiles whose content
    /// changed since the previous save checkpoint, and advances the saved baseline.
    pub fn commit_save_delta(&mut self) -> CowSaveDelta {
        let mut entries = Vec::new();
        if self.save_dirty_mask.any_dirty() {
            for (idx, _, _) in self.save_dirty_mask.iter_dirty() {
                let cur = &self.tiles[idx];
                let prev = &self.saved_tiles[idx];
                if Arc::ptr_eq(cur, prev) || cur.pixels() == prev.pixels() {
                    continue;
                }
                let desc = &self.descriptors[idx];
                entries.push(TileSaveEntry {
                    tile_index: desc.tile_index,
                    tile_x: desc.tile_x,
                    tile_y: desc.tile_y,
                    width: desc.width,
                    height: desc.height,
                    content_hash: desc.content_hash,
                    tile_crc32: desc.crc32,
                    tile: Arc::clone(cur),
                });
            }
            self.save_dirty_mask.clear_all();
        }

        let base_epoch = self.saved_epoch;
        let target_epoch = if entries.is_empty() {
            base_epoch
        } else {
            self.epoch = self.epoch.wrapping_add(1).max(self.saved_epoch.saturating_add(1));
            self.epoch
        };

        self.saved_epoch = target_epoch;
        for e in &entries {
            self.saved_tiles[e.tile_index as usize] = Arc::clone(&e.tile);
        }

        CowSaveDelta {
            base_epoch,
            target_epoch,
            canvas_width: self.width as u32,
            canvas_height: self.height as u32,
            tile_dim: TILE_DIM as u16,
            entries,
            frame_crc32: 0,
        }
    }

    /// Exports a full baseline checkpoint delta (e.g. for journal compaction).
    pub fn export_full_checkpoint_delta(&self) -> CowSaveDelta {
        let mut entries = Vec::with_capacity(self.descriptors.len());
        for (idx, desc) in self.descriptors.iter().enumerate() {
            entries.push(TileSaveEntry {
                tile_index: desc.tile_index,
                tile_x: desc.tile_x,
                tile_y: desc.tile_y,
                width: desc.width,
                height: desc.height,
                content_hash: desc.content_hash,
                tile_crc32: desc.crc32,
                tile: Arc::clone(&self.tiles[idx]),
            });
        }
        CowSaveDelta {
            base_epoch: 0,
            target_epoch: self.epoch,
            canvas_width: self.width as u32,
            canvas_height: self.height as u32,
            tile_dim: TILE_DIM as u16,
            entries,
            frame_crc32: 0,
        }
    }

    /// Applies a decoded [`CowSaveDelta`] to this arena, verifying geometry and epoch continuity.
    pub fn apply_save_delta(&mut self, delta: &CowSaveDelta) -> Result<DirtyTileBitmask, ArenaError> {
        if delta.canvas_width as usize != self.width
            || delta.canvas_height as usize != self.height
            || delta.tile_dim as usize != TILE_DIM
        {
            return Err(ArenaError::DimensionMismatch);
        }
        if delta.base_epoch != 0 && delta.base_epoch != self.epoch {
            return Err(ArenaError::EpochMismatch {
                expected: self.epoch,
                found: delta.base_epoch,
            });
        }

        // Validate all entries up front so errors leave the arena unchanged (atomic).
        for entry in &delta.entries {
            let tx = entry.tile_x as usize;
            let ty = entry.tile_y as usize;
            let idx = entry.tile_index as usize;
            if tx >= self.tiles_x
                || ty >= self.tiles_y
                || idx != ty * self.tiles_x + tx
                || idx >= self.tiles.len()
            {
                return Err(ArenaError::TileOutOfBounds { tx, ty });
            }
            let desc = &self.descriptors[idx];
            if entry.width != desc.width || entry.height != desc.height {
                return Err(ArenaError::CorruptDelta("tile entry dimensions mismatch arena"));
            }
        }

        let mut changed = DirtyTileBitmask::new(self.tiles_x, self.tiles_y);
        for entry in &delta.entries {
            let idx = entry.tile_index as usize;
            self.record_undo_tile(idx);
            self.tiles[idx] = Arc::clone(&entry.tile);
            self.saved_tiles[idx] = Arc::clone(&entry.tile);
            self.save_dirty_mask.clear_index(idx);
            self.refresh_descriptor(idx, false);
            self.scanout_dirty_mask.mark_index(idx);
            changed.mark_index(idx);
        }

        self.epoch = delta.target_epoch.max(self.epoch);
        self.saved_epoch = self.epoch;
        Ok(changed)
    }

    // -----------------------------------------------------------------------
    // Internal descriptor maintenance
    // -----------------------------------------------------------------------

    fn refresh_descriptor(&mut self, idx: usize, dirty_flag: bool) {
        let next_gen = self.descriptors[idx].generation.wrapping_add(1).max(1);
        self.refresh_descriptor_with_gen(idx, next_gen);
        if dirty_flag {
            self.descriptors[idx].flags |= TILE_FLAG_DIRTY;
        }
    }

    fn refresh_descriptor_with_gen(&mut self, idx: usize, gen_val: u64) {
        let desc = &mut self.descriptors[idx];
        let tile = &self.tiles[idx];
        let tw = desc.width as usize;
        let th = desc.height as usize;

        let crc32 = compute_valid_tile_crc32(tile.pixels(), tw, th);
        let content_hash = compute_valid_tile_hash(tile.pixels(), tw, th);
        let opaque = is_tile_opaque(tile.pixels(), tw, th);

        desc.generation = gen_val;
        desc.content_hash = content_hash;
        desc.pixel_vaddr = tile.vaddr();
        desc.crc32 = crc32;

        let mut flags = TILE_FLAG_COW_SHARED;
        if opaque {
            flags |= TILE_FLAG_OPAQUE;
        }
        desc.flags = flags;
    }
}

// ---------------------------------------------------------------------------
// Internal helpers
// ---------------------------------------------------------------------------

fn compute_valid_tile_crc32(pixels: &[u32], width: usize, height: usize) -> u32 {
    if width == TILE_DIM && height * TILE_DIM <= pixels.len() {
        return crc32_pixels_le(&pixels[..height * TILE_DIM]);
    }
    const CHUNK_U32: usize = 512; // 2 KiB engages crc32fast's 3-way hardware CRC loop
    let mut hasher = crc32fast::Hasher::new();
    let mut buf = [0u8; CHUNK_U32 * 4];
    let mut filled = 0usize;
    let row_bytes = width * 4;
    for ly in 0..height {
        let row_start = ly * TILE_DIM;
        let row = &pixels[row_start..row_start + width];
        if row_bytes > buf.len() {
            if filled > 0 {
                hasher.update(&buf[..filled]);
                filled = 0;
            }
            crc32_update_pixels_le(&mut hasher, row);
            continue;
        }
        if filled + row_bytes > buf.len() {
            hasher.update(&buf[..filled]);
            filled = 0;
        }
        for (dst, &p) in buf[filled..filled + row_bytes].chunks_exact_mut(4).zip(row.iter()) {
            dst.copy_from_slice(&p.to_le_bytes());
        }
        filled += row_bytes;
    }
    if filled > 0 {
        hasher.update(&buf[..filled]);
    }
    hasher.finalize()
}

fn compute_valid_tile_hash(pixels: &[u32], width: usize, height: usize) -> u64 {
    if width == TILE_DIM && height * TILE_DIM <= pixels.len() {
        return fnv1a_64_pixels(&pixels[..height * TILE_DIM]);
    }
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for ly in 0..height {
        let row_start = ly * TILE_DIM;
        hash = fnv1a_64_update_pixels(hash, &pixels[row_start..row_start + width]);
    }
    hash
}

fn is_tile_opaque(pixels: &[u32], width: usize, height: usize) -> bool {
    if width == TILE_DIM && height * TILE_DIM <= pixels.len() {
        let valid = &pixels[..height * TILE_DIM];
        let mut chunks = valid.chunks_exact(64);
        for chunk in &mut chunks {
            let mut acc = u32::MAX;
            for &p in chunk {
                acc &= p;
            }
            if (acc >> 24) != 0xFF {
                return false;
            }
        }
        let mut acc = u32::MAX;
        for &p in chunks.remainder() {
            acc &= p;
        }
        return (acc >> 24) == 0xFF;
    }
    for ly in 0..height {
        let row_start = ly * TILE_DIM;
        let mut acc = u32::MAX;
        for &p in &pixels[row_start..row_start + width] {
            acc &= p;
        }
        if (acc >> 24) != 0xFF {
            return false;
        }
    }
    true
}

#[inline]
fn read_u16_le(buf: &[u8], off: usize) -> Result<u16, ArenaError> {
    let slice = buf
        .get(off..off + 2)
        .ok_or(ArenaError::CorruptDelta("unexpected EOF reading u16"))?;
    Ok(u16::from_le_bytes([slice[0], slice[1]]))
}

#[inline]
fn read_u32_le(buf: &[u8], off: usize) -> Result<u32, ArenaError> {
    let slice = buf
        .get(off..off + 4)
        .ok_or(ArenaError::CorruptDelta("unexpected EOF reading u32"))?;
    Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

#[inline]
fn read_u64_le(buf: &[u8], off: usize) -> Result<u64, ArenaError> {
    let slice = buf
        .get(off..off + 8)
        .ok_or(ArenaError::CorruptDelta("unexpected EOF reading u64"))?;
    Ok(u64::from_le_bytes([
        slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7],
    ]))
}
