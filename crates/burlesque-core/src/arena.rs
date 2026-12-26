// SPDX-License-Identifier: GPL-3.0-only
//! Zero-copy double-buffered RO-sealed PKU slide frame-bank (`PresentationArena`).
//!
//! Replaces POSIX bitmap copies and temp-file staging between **Burlesque** and
//! **Cabaret** (`LivePresentationSource` -> broadcast compositor) with a
//! SexOS SASOS double-buffered frame bank:
//! - **64-byte cache-line-aligned descriptors** ([`SlideFrameDescriptor`],
//!   [`ArenaControlBlock`]) with safe wire serialization (`to_bytes`/`from_bytes`).
//! - **RO-sealed x86_64 PKU discipline** (`WD=1, AD=0` for readers; key 0 always
//!   write-protected) with O(1) generation-tagged revocation.
//! - **Zero-copy reader leases** ([`SlideFrameLease`]) backed by `Arc<FrameSlot>`
//!   plus atomic per-slot lease counters: Cabaret reads `&[u32]` / `&[u8]`
//!   directly from the sealed slot with **0 payload copies** and **0 allocations**.
//! - **Reader-lease reclamation safety**: the producer (`Burlesque`) can only
//!   write into the back slot (`front ^ 1`) when `active_leases == 0` and
//!   `Arc::get_mut` proves exclusive ownership—never tearing or clobbering a
//!   slot still pinned by a slow reader.

use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::fmt;
use core::sync::atomic::{AtomicU32, AtomicU64, AtomicU8, Ordering};

use crate::hash::{blake3_hash, blake3_hash_u32, fnv1a_64, fnv1a_64_u32};
use crate::live_source::{argb_premul_to_rgba8, LivePresentationSource, PresentationOverlayMode};

/// Hardware cache-line alignment (64 bytes) for arena headers & descriptors.
pub const CACHE_LINE_BYTES: usize = 64;

/// Magic identifier for [`ArenaControlBlock`] (`"BURLARNA"`).
pub const ARENA_MAGIC: u64 = 0x4255_524C_4152_4E41;

/// Magic identifier for [`SlideFrameDescriptor`] (`"BSFD"`).
pub const DESCRIPTOR_MAGIC: u32 = 0x4253_4644;

/// Current binary schema version of `PresentationArena` descriptors.
pub const ARENA_VERSION: u32 = 1;

/// Number of frame slots in the double-buffered bank (front + back).
pub const BANK_SLOTS: usize = 2;

/// Maximum valid x86_64 PKU protection key (`0..=15`).
pub const MAX_PKU_KEY: PkuDomainId = 15;

/// Default non-zero PKU protection key assigned to Burlesque presentation banks.
pub const DEFAULT_PRESENTATION_PKU_KEY: PkuDomainId = 5;

/// Maximum safe single-dimension bound for an arena slot (`8192` px, 8K UHD).
pub const MAX_ARENA_DIM: u32 = 8192;

/// Descriptor flag: backing frame slot is RO-sealed (`PKRU WD=1, AD=0`).
pub const DESC_FLAG_RO_SEALED: u32 = 1 << 0;
/// Descriptor flag: source currently has an active transition or build animation.
pub const DESC_FLAG_IS_ANIMATING: u32 = 1 << 1;
/// Descriptor flag: frame contains alpha transparency (`TransparentSlide` or `LowerThird`).
pub const DESC_FLAG_HAS_TRANSPARENCY: u32 = 1 << 2;
/// Descriptor flag: arena session has been revoked.
pub const DESC_FLAG_REVOKED: u32 = 1 << 3;

/// x86_64 PKU domain key (`1..=15` for user domains; key `0` is kernel/protected).
pub type PkuDomainId = u8;

/// Compute the x86_64 `PKRU` register word granting **read-only** (`WD=1, AD=0`)
/// access to `key`, while always enforcing `WD0 = 1` (key 0 write-protected).
#[inline]
pub const fn pkru_for_ro_seal(key: PkuDomainId) -> u32 {
    let clamped = (key & 0x0F) as u32;
    let key_wd = 1u32 << (clamped * 2 + 1);
    let key0_wd = 1u32 << 1;
    key_wd | key0_wd
}

/// Compute the x86_64 `PKRU` register word granting **read-write** (`WD=0, AD=0`)
/// owner access to `key` (for `key != 0`), while keeping key 0 write-protected.
#[inline]
pub const fn pkru_for_rw_owner(key: PkuDomainId) -> u32 {
    if key == 0 {
        // Key 0 is always write-protected in SexOS ring-3 domains.
        return 1u32 << 1;
    }
    1u32 << 1
}

/// Compute the x86_64 `PKRU` register word revoking all access (`AD=1, WD=1`) to `key`.
#[inline]
pub const fn pkru_for_revoked(key: PkuDomainId) -> u32 {
    let clamped = (key & 0x0F) as u32;
    let key_ad_wd = 0b11u32 << (clamped * 2);
    let key0_wd = 1u32 << 1;
    key_ad_wd | key0_wd
}

/// Returns `true` iff `pkru` marks `key` as RO-sealed (`WD=1, AD=0`) and protects key 0.
#[inline]
pub const fn pkru_is_ro_sealed(pkru: u32, key: PkuDomainId) -> bool {
    let clamped = (key & 0x0F) as u32;
    let bits = (pkru >> (clamped * 2)) & 0b11;
    let key0_wd = (pkru >> 1) & 1;
    bits == 0b10 && key0_wd == 1
}

/// Returns `true` iff `pkru` denies access (`AD=1`) for `key`.
#[inline]
pub const fn pkru_is_revoked(pkru: u32, key: PkuDomainId) -> bool {
    let clamped = (key & 0x0F) as u32;
    ((pkru >> (clamped * 2)) & 0b01) == 1
}

/// Protection-key lifecycle state for a frame slot.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PkuSealState {
    /// Slot is uninitialized or currently writable by the producer (`WD=0`).
    Writable = 0,
    /// Slot is sealed read-only (`WD=1, AD=0`) for zero-copy consumer access.
    RoSealed = 1,
    /// Slot has been revoked (`AD=1, WD=1`) and must not be read.
    Revoked = 2,
}

impl PkuSealState {
    #[inline]
    pub const fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::RoSealed,
            2 => Self::Revoked,
            _ => Self::Writable,
        }
    }
}

/// Pixel encoding stored in the zero-copy presentation frame bank.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PixelEncoding {
    /// SexOS native premultiplied `0xAARRGGBB` `u32` pixels (zero conversion).
    Argb8888Premul = 1,
    /// Straight 8-bit `[R, G, B, A]` bytes (direct `cabaret_core::compositor::FrameBuffer::from_srgb_rgba8` input).
    Rgba8888Straight = 2,
}

impl PixelEncoding {
    #[inline]
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            1 => Some(Self::Argb8888Premul),
            2 => Some(Self::Rgba8888Straight),
            _ => None,
        }
    }
}

impl Default for PixelEncoding {
    fn default() -> Self {
        Self::Argb8888Premul
    }
}

#[inline]
const fn overlay_mode_to_u8(mode: PresentationOverlayMode) -> u8 {
    match mode {
        PresentationOverlayMode::FullSlide => 0,
        PresentationOverlayMode::TransparentSlide => 1,
        PresentationOverlayMode::LowerThird => 2,
    }
}

#[inline]
const fn overlay_mode_from_u8(v: u8) -> Option<PresentationOverlayMode> {
    match v {
        0 => Some(PresentationOverlayMode::FullSlide),
        1 => Some(PresentationOverlayMode::TransparentSlide),
        2 => Some(PresentationOverlayMode::LowerThird),
        _ => None,
    }
}

/// Metadata accompanying a manual slide publication into [`PresentationArena`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SlidePublishMeta {
    pub slide_index: u32,
    pub total_slides: u32,
    pub step_index: u16,
    pub total_steps: u16,
    pub overlay_mode: PresentationOverlayMode,
    pub is_animating: bool,
}

impl Default for SlidePublishMeta {
    fn default() -> Self {
        Self {
            slide_index: 0,
            total_slides: 1,
            step_index: 0,
            total_steps: 0,
            overlay_mode: PresentationOverlayMode::FullSlide,
            is_animating: false,
        }
    }
}

/// 64-byte cache-line-aligned descriptor for a published presentation frame slot.
///
/// Designed for zero-deserialization handoff over SexOS shared-memory rings or
/// IPC registers between Burlesque and Cabaret.
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SlideFrameDescriptor {
    /// Descriptor magic (`DESCRIPTOR_MAGIC = 0x4253_4644`, `"BSFD"`).
    pub magic: u32,
    /// Double-buffer bank slot index (`0` or `1`).
    pub slot_index: u8,
    /// x86_64 PKU domain key (`1..=15`) protecting this frame slot.
    pub pku_key: u8,
    /// Pixel format discriminant ([`PixelEncoding`]).
    pub pixel_encoding: u8,
    /// Overlay mode discriminant (`0=FullSlide`, `1=TransparentSlide`, `2=LowerThird`).
    pub overlay_mode: u8,
    /// Monotonically increasing publication epoch (`0` = never published).
    pub epoch: u64,
    /// Active frame width in pixels.
    pub width: u32,
    /// Active frame height in pixels.
    pub height: u32,
    /// Row stride in bytes (`width * 4`).
    pub stride_bytes: u32,
    /// Active pixel payload length in bytes (`width * height * 4`).
    pub byte_len: u32,
    /// Current 0-based slide index.
    pub slide_index: u32,
    /// Total slide count in the deck.
    pub total_slides: u32,
    /// Current 0-based intra-slide build step index.
    pub step_index: u16,
    /// Total build steps on the current slide.
    pub total_steps: u16,
    /// Bitmask of `DESC_FLAG_*` flags (RO seal, animation, transparency, revoked).
    pub flags: u32,
    /// FNV-1a 64-bit content hash of the active pixel payload.
    pub content_hash_fnv64: u64,
    /// Monotonic presentation timestamp in microseconds.
    pub timestamp_us: u64,
}

const _: () = assert!(core::mem::size_of::<SlideFrameDescriptor>() == CACHE_LINE_BYTES);
const _: () = assert!(core::mem::align_of::<SlideFrameDescriptor>() == CACHE_LINE_BYTES);

impl SlideFrameDescriptor {
    /// Construct an empty unpublished descriptor for `slot_index`.
    pub const fn empty(slot_index: u8, pku_key: PkuDomainId, encoding: PixelEncoding) -> Self {
        Self {
            magic: DESCRIPTOR_MAGIC,
            slot_index,
            pku_key,
            pixel_encoding: encoding as u8,
            overlay_mode: 0,
            epoch: 0,
            width: 0,
            height: 0,
            stride_bytes: 0,
            byte_len: 0,
            slide_index: 0,
            total_slides: 0,
            step_index: 0,
            total_steps: 0,
            flags: 0,
            content_hash_fnv64: 0,
            timestamp_us: 0,
        }
    }

    /// Decode the [`PixelEncoding`] stored in this descriptor.
    #[inline]
    pub const fn encoding(&self) -> Option<PixelEncoding> {
        PixelEncoding::from_u8(self.pixel_encoding)
    }

    /// Decode the [`PresentationOverlayMode`] stored in this descriptor.
    #[inline]
    pub const fn overlay(&self) -> Option<PresentationOverlayMode> {
        overlay_mode_from_u8(self.overlay_mode)
    }

    /// Returns `true` if `DESC_FLAG_RO_SEALED` is set and `DESC_FLAG_REVOKED` is clear.
    #[inline]
    pub const fn is_ro_sealed(&self) -> bool {
        (self.flags & DESC_FLAG_RO_SEALED) != 0 && (self.flags & DESC_FLAG_REVOKED) == 0
    }

    /// Returns `true` if `DESC_FLAG_IS_ANIMATING` is set.
    #[inline]
    pub const fn is_animating(&self) -> bool {
        (self.flags & DESC_FLAG_IS_ANIMATING) != 0
    }

    /// Returns `true` if `DESC_FLAG_HAS_TRANSPARENCY` is set.
    #[inline]
    pub const fn has_transparency(&self) -> bool {
        (self.flags & DESC_FLAG_HAS_TRANSPARENCY) != 0
    }

    /// Returns the `PKRU` register word corresponding to this descriptor's RO seal.
    #[inline]
    pub const fn pkru_word(&self) -> u32 {
        if (self.flags & DESC_FLAG_REVOKED) != 0 {
            pkru_for_revoked(self.pku_key)
        } else if (self.flags & DESC_FLAG_RO_SEALED) != 0 {
            pkru_for_ro_seal(self.pku_key)
        } else {
            pkru_for_rw_owner(self.pku_key)
        }
    }

    /// Serialize this descriptor into an exact 64-byte little-endian wire buffer
    /// (safe Rust, zero `unsafe`).
    pub fn to_bytes(&self) -> [u8; CACHE_LINE_BYTES] {
        let mut out = [0u8; CACHE_LINE_BYTES];
        out[0..4].copy_from_slice(&self.magic.to_le_bytes());
        out[4] = self.slot_index;
        out[5] = self.pku_key;
        out[6] = self.pixel_encoding;
        out[7] = self.overlay_mode;
        out[8..16].copy_from_slice(&self.epoch.to_le_bytes());
        out[16..20].copy_from_slice(&self.width.to_le_bytes());
        out[20..24].copy_from_slice(&self.height.to_le_bytes());
        out[24..28].copy_from_slice(&self.stride_bytes.to_le_bytes());
        out[28..32].copy_from_slice(&self.byte_len.to_le_bytes());
        out[32..36].copy_from_slice(&self.slide_index.to_le_bytes());
        out[36..40].copy_from_slice(&self.total_slides.to_le_bytes());
        out[40..42].copy_from_slice(&self.step_index.to_le_bytes());
        out[42..44].copy_from_slice(&self.total_steps.to_le_bytes());
        out[44..48].copy_from_slice(&self.flags.to_le_bytes());
        out[48..56].copy_from_slice(&self.content_hash_fnv64.to_le_bytes());
        out[56..64].copy_from_slice(&self.timestamp_us.to_le_bytes());
        out
    }

    /// Deserialize and validate a 64-byte little-endian descriptor.
    pub fn from_bytes(bytes: &[u8; CACHE_LINE_BYTES]) -> Result<Self, ArenaError> {
        let magic = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
        if magic != DESCRIPTOR_MAGIC {
            return Err(ArenaError::InvalidDescriptor);
        }
        let slot_index = bytes[4];
        let pku_key = bytes[5];
        let pixel_encoding = bytes[6];
        let overlay_mode = bytes[7];
        if (slot_index as usize) >= BANK_SLOTS
            || pku_key == 0
            || pku_key > MAX_PKU_KEY
            || PixelEncoding::from_u8(pixel_encoding).is_none()
            || overlay_mode_from_u8(overlay_mode).is_none()
        {
            return Err(ArenaError::InvalidDescriptor);
        }
        let epoch = u64::from_le_bytes([
            bytes[8], bytes[9], bytes[10], bytes[11], bytes[12], bytes[13], bytes[14], bytes[15],
        ]);
        let width = u32::from_le_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]);
        let height = u32::from_le_bytes([bytes[20], bytes[21], bytes[22], bytes[23]]);
        let stride_bytes = u32::from_le_bytes([bytes[24], bytes[25], bytes[26], bytes[27]]);
        let byte_len = u32::from_le_bytes([bytes[28], bytes[29], bytes[30], bytes[31]]);
        let slide_index = u32::from_le_bytes([bytes[32], bytes[33], bytes[34], bytes[35]]);
        let total_slides = u32::from_le_bytes([bytes[36], bytes[37], bytes[38], bytes[39]]);
        let step_index = u16::from_le_bytes([bytes[40], bytes[41]]);
        let total_steps = u16::from_le_bytes([bytes[42], bytes[43]]);
        let flags = u32::from_le_bytes([bytes[44], bytes[45], bytes[46], bytes[47]]);
        let content_hash_fnv64 = u64::from_le_bytes([
            bytes[48], bytes[49], bytes[50], bytes[51], bytes[52], bytes[53], bytes[54], bytes[55],
        ]);
        let timestamp_us = u64::from_le_bytes([
            bytes[56], bytes[57], bytes[58], bytes[59], bytes[60], bytes[61], bytes[62], bytes[63],
        ]);

        // Verify stride/length arithmetic when dimensions are non-zero.
        if width > 0 || height > 0 {
            let expected_stride = width.checked_mul(4).ok_or(ArenaError::InvalidDescriptor)?;
            let expected_bytes = expected_stride
                .checked_mul(height)
                .ok_or(ArenaError::InvalidDescriptor)?;
            if stride_bytes != expected_stride || byte_len != expected_bytes {
                return Err(ArenaError::InvalidDescriptor);
            }
        }

        Ok(Self {
            magic,
            slot_index,
            pku_key,
            pixel_encoding,
            overlay_mode,
            epoch,
            width,
            height,
            stride_bytes,
            byte_len,
            slide_index,
            total_slides,
            step_index,
            total_steps,
            flags,
            content_hash_fnv64,
            timestamp_us,
        })
    }
}

/// 64-byte cache-line-aligned atomic control header for [`PresentationArena`].
///
/// Tracks the seqlock (`even` = stable, `odd` = flip in progress), active front
/// slot, published epoch, O(1) revocation generation, and per-slot reader lease
/// counts.
#[repr(C, align(64))]
#[derive(Debug)]
pub struct ArenaControlBlock {
    magic: AtomicU64,
    seqlock: AtomicU64,
    published_epoch: AtomicU64,
    revocation_generation: AtomicU64,
    front_slot: AtomicU32,
    revoked: AtomicU32,
    slot0_leases: AtomicU32,
    slot1_leases: AtomicU32,
    pku_key: AtomicU32,
    max_width: AtomicU32,
    max_height: AtomicU32,
    encoding: AtomicU32,
}

const _: () = assert!(core::mem::size_of::<ArenaControlBlock>() == CACHE_LINE_BYTES);
const _: () = assert!(core::mem::align_of::<ArenaControlBlock>() == CACHE_LINE_BYTES);

impl ArenaControlBlock {
    fn new(max_width: u32, max_height: u32, pku_key: PkuDomainId, encoding: PixelEncoding) -> Self {
        Self {
            magic: AtomicU64::new(ARENA_MAGIC),
            seqlock: AtomicU64::new(0),
            published_epoch: AtomicU64::new(0),
            revocation_generation: AtomicU64::new(1),
            front_slot: AtomicU32::new(0),
            revoked: AtomicU32::new(0),
            slot0_leases: AtomicU32::new(0),
            slot1_leases: AtomicU32::new(0),
            pku_key: AtomicU32::new(pku_key as u32),
            max_width: AtomicU32::new(max_width),
            max_height: AtomicU32::new(max_height),
            encoding: AtomicU32::new(encoding as u32),
        }
    }

    #[inline]
    fn slot_lease_atomic(&self, slot: usize) -> &AtomicU32 {
        if slot == 0 {
            &self.slot0_leases
        } else {
            &self.slot1_leases
        }
    }

    /// Returns the current seqlock value (even when quiescent, odd while flipping).
    #[inline]
    pub fn seqlock_seq(&self) -> u64 {
        self.seqlock.load(Ordering::Acquire)
    }

    /// Returns the currently published epoch (`0` before first publish).
    #[inline]
    pub fn published_epoch(&self) -> u64 {
        self.published_epoch.load(Ordering::Acquire)
    }

    /// Returns the current revocation generation counter.
    #[inline]
    pub fn revocation_generation(&self) -> u64 {
        self.revocation_generation.load(Ordering::Acquire)
    }

    /// Returns the active front slot index (`0` or `1`).
    #[inline]
    pub fn front_slot(&self) -> usize {
        (self.front_slot.load(Ordering::Acquire) as usize) & 1
    }

    /// Returns `true` if the arena is currently revoked.
    #[inline]
    pub fn is_revoked(&self) -> bool {
        self.revoked.load(Ordering::Acquire) != 0
    }

    /// Active reader leases currently pinned to `slot` (`0` or `1`).
    #[inline]
    pub fn slot_leases(&self, slot: usize) -> u32 {
        self.slot_lease_atomic(slot & 1).load(Ordering::Acquire)
    }

    /// Configured PKU domain key.
    #[inline]
    pub fn pku_key(&self) -> PkuDomainId {
        self.pku_key.load(Ordering::Relaxed) as PkuDomainId
    }

    /// Maximum frame dimensions supported by this arena.
    #[inline]
    pub fn max_dimensions(&self) -> (u32, u32) {
        (
            self.max_width.load(Ordering::Relaxed),
            self.max_height.load(Ordering::Relaxed),
        )
    }

    /// Magic word (`ARENA_MAGIC`).
    #[inline]
    pub fn magic(&self) -> u64 {
        self.magic.load(Ordering::Relaxed)
    }

    /// Pixel encoding discriminant.
    #[inline]
    pub fn encoding(&self) -> PixelEncoding {
        PixelEncoding::from_u8(self.encoding.load(Ordering::Relaxed) as u8)
            .unwrap_or(PixelEncoding::Argb8888Premul)
    }
}

/// Errors returned by [`PresentationArena`] operations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ArenaError {
    /// Invalid width, height, or buffer capacity (`0`, overflow, or `> MAX_ARENA_DIM`).
    InvalidDimensions,
    /// Invalid PKU key (`0` is reserved/protected; keys must be in `1..=15`).
    InvalidPkuKey,
    /// Requested render dimensions exceed the arena's pre-allocated capacity.
    DimensionsExceedCapacity {
        width: u32,
        height: u32,
        max_width: u32,
        max_height: u32,
    },
    /// No frame has been published yet.
    Unpublished,
    /// Back buffer slot is still pinned by active reader lease(s); refusing to tear or overwrite.
    BackBufferLeased { slot: usize, active_leases: u32 },
    /// Arena has been revoked via O(1) generation bump.
    Revoked,
    /// Cannot rearm arena while stale reader leases are still held.
    ActiveLeasesRemaining { total_leases: u32 },
    /// Live source rendering failed.
    RenderFailed,
    /// Serialized 64-byte descriptor failed validation.
    InvalidDescriptor,
}

impl fmt::Display for ArenaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidDimensions => write!(f, "invalid presentation arena dimensions"),
            Self::InvalidPkuKey => write!(f, "invalid PKU domain key (must be 1..=15)"),
            Self::DimensionsExceedCapacity {
                width,
                height,
                max_width,
                max_height,
            } => write!(
                f,
                "frame {}x{} exceeds arena capacity {}x{}",
                width, height, max_width, max_height
            ),
            Self::Unpublished => write!(f, "no slide frame has been published to the arena"),
            Self::BackBufferLeased {
                slot,
                active_leases,
            } => write!(
                f,
                "back buffer slot {} is still pinned by {} active reader lease(s)",
                slot, active_leases
            ),
            Self::Revoked => write!(f, "presentation arena has been revoked"),
            Self::ActiveLeasesRemaining { total_leases } => write!(
                f,
                "cannot rearm arena while {} reader lease(s) are still held",
                total_leases
            ),
            Self::RenderFailed => write!(f, "live presentation source failed to render"),
            Self::InvalidDescriptor => write!(f, "invalid 64-byte slide frame descriptor"),
        }
    }
}

/// Outcome of a content-deduplicated frame publication.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PublishOutcome {
    /// A new frame was rendered, RO-sealed, and flipped to the front slot.
    Published(SlideFrameDescriptor),
    /// Rendered frame matched the current front slot's content hash and metadata; flip skipped.
    Unchanged(SlideFrameDescriptor),
}

impl PublishOutcome {
    #[inline]
    pub const fn descriptor(&self) -> SlideFrameDescriptor {
        match *self {
            Self::Published(d) | Self::Unchanged(d) => d,
        }
    }

    #[inline]
    pub const fn was_published(&self) -> bool {
        matches!(self, Self::Published(_))
    }
}

/// Runtime telemetry snapshot for [`PresentationArena`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PresentationArenaStats {
    pub publishes: u64,
    pub zero_copy_acquires: u64,
    pub lease_conflicts: u64,
    pub unchanged_skips: u64,
    /// Always `0` for zero-copy `SlideFrameLease` reads.
    pub bytes_copied_to_readers: u64,
    pub active_front_leases: u32,
    pub active_back_leases: u32,
    pub front_slot: usize,
    pub published_epoch: u64,
    pub revocation_generation: u64,
}

/// Internal backing storage for one slot of the double-buffered bank.
#[derive(Debug)]
struct FrameSlot {
    slot_index: u8,
    descriptor: SlideFrameDescriptor,
    argb_pixels: Vec<u32>,
    rgba_bytes: Vec<u8>,
    active_pixel_count: usize,
    blake3_digest: [u8; 32],
    seal_state: AtomicU8,
    active_leases: AtomicU32,
    generation: AtomicU64,
}

impl FrameSlot {
    fn new(
        slot_index: u8,
        max_pixels: usize,
        pku_key: PkuDomainId,
        encoding: PixelEncoding,
        generation: u64,
    ) -> Self {
        let rgba_len = match encoding {
            PixelEncoding::Argb8888Premul => 0,
            PixelEncoding::Rgba8888Straight => max_pixels * 4,
        };
        Self {
            slot_index,
            descriptor: SlideFrameDescriptor::empty(slot_index, pku_key, encoding),
            argb_pixels: vec![0u32; max_pixels],
            rgba_bytes: vec![0u8; rgba_len],
            active_pixel_count: 0,
            blake3_digest: [0u8; 32],
            seal_state: AtomicU8::new(PkuSealState::Writable as u8),
            active_leases: AtomicU32::new(0),
            generation: AtomicU64::new(generation),
        }
    }

    #[inline]
    fn seal_state(&self) -> PkuSealState {
        PkuSealState::from_u8(self.seal_state.load(Ordering::Acquire))
    }
}

/// Immutable, zero-copy RAII reader lease on a RO-sealed [`PresentationArena`] slot.
///
/// While this lease is alive:
/// - The underlying slot is guaranteed immutable (`Arc<FrameSlot>` + `PkuSealState::RoSealed`).
/// - The producer cannot overwrite or reclaim this slot until all leases drop.
/// - Dropping the lease decrements both the slot's and control block's atomic
///   lease counters so the producer can reclaim the slot with zero allocations.
#[derive(Debug)]
pub struct SlideFrameLease {
    slot: Arc<FrameSlot>,
    control: Arc<ArenaControlBlock>,
    acquired_generation: u64,
}

impl SlideFrameLease {
    /// 64-byte cache-line-aligned descriptor for the leased frame.
    #[inline]
    pub fn descriptor(&self) -> &SlideFrameDescriptor {
        &self.slot.descriptor
    }

    /// Zero-copy read-only slice of premultiplied `0xAARRGGBB` `u32` pixels.
    #[inline]
    pub fn argb_pixels(&self) -> &[u32] {
        &self.slot.argb_pixels[..self.slot.active_pixel_count]
    }

    /// Zero-copy read-only slice of straight `[R, G, B, A]` bytes when the arena
    /// is configured with [`PixelEncoding::Rgba8888Straight`].
    #[inline]
    pub fn rgba_bytes(&self) -> Option<&[u8]> {
        if self.slot.descriptor.encoding() == Some(PixelEncoding::Rgba8888Straight) {
            Some(&self.slot.rgba_bytes[..self.slot.active_pixel_count * 4])
        } else {
            None
        }
    }

    /// Full 32-byte BLAKE3-256 content digest computed at RO-seal time.
    #[inline]
    pub fn blake3_digest(&self) -> &[u8; 32] {
        &self.slot.blake3_digest
    }

    /// Active frame dimensions `(width, height)`.
    #[inline]
    pub fn dimensions(&self) -> (u32, u32) {
        (self.slot.descriptor.width, self.slot.descriptor.height)
    }

    /// Publication epoch of this leased frame.
    #[inline]
    pub fn epoch(&self) -> u64 {
        self.slot.descriptor.epoch
    }

    /// Bank slot index (`0` or `1`) backing this lease.
    #[inline]
    pub fn slot_index(&self) -> usize {
        self.slot.slot_index as usize
    }

    /// x86_64 `PKRU` register word enforcing RO-sealed access (`WD=1, AD=0`).
    #[inline]
    pub fn pku_pkru_word(&self) -> u32 {
        if self.is_revoked() {
            pkru_for_revoked(self.slot.descriptor.pku_key)
        } else {
            self.slot.descriptor.pkru_word()
        }
    }

    /// Returns `true` if the backing slot is currently RO-sealed and unrevoked.
    #[inline]
    pub fn is_ro_sealed(&self) -> bool {
        self.slot.seal_state() == PkuSealState::RoSealed && self.is_valid()
    }

    /// O(1) validity check: verifies the arena has not been revoked and the
    /// revocation generation has not advanced since acquisition.
    #[inline]
    pub fn is_valid(&self) -> bool {
        !self.control.is_revoked()
            && self.control.revocation_generation() == self.acquired_generation
            && self.slot.generation.load(Ordering::Acquire) == self.acquired_generation
            && self.slot.seal_state() == PkuSealState::RoSealed
    }

    /// Returns `true` if this lease's arena or generation has been revoked.
    #[inline]
    pub fn is_revoked(&self) -> bool {
        !self.is_valid()
    }

    /// Verify both FNV-1a-64 and BLAKE3-256 payload integrity against sealed metadata.
    pub fn verify_integrity(&self) -> bool {
        if !self.is_valid() {
            return false;
        }
        match self.slot.descriptor.encoding() {
            Some(PixelEncoding::Argb8888Premul) => {
                let px = self.argb_pixels();
                fnv1a_64_u32(px) == self.slot.descriptor.content_hash_fnv64
                    && blake3_hash_u32(px) == self.slot.blake3_digest
            }
            Some(PixelEncoding::Rgba8888Straight) => {
                let Some(bytes) = self.rgba_bytes() else {
                    return false;
                };
                fnv1a_64(bytes) == self.slot.descriptor.content_hash_fnv64
                    && blake3_hash(bytes) == self.slot.blake3_digest
            }
            None => false,
        }
    }

    /// Safe numeric address of the primary pixel buffer (for proving zero-copy
    /// pointer identity across readers without any `unsafe` code).
    #[inline]
    pub fn buffer_ptr_addr(&self) -> usize {
        match self.slot.descriptor.encoding() {
            Some(PixelEncoding::Rgba8888Straight) => self.slot.rgba_bytes.as_ptr() as usize,
            _ => self.slot.argb_pixels.as_ptr() as usize,
        }
    }
}

impl Drop for SlideFrameLease {
    fn drop(&mut self) {
        self.slot.active_leases.fetch_sub(1, Ordering::Release);
        self.control
            .slot_lease_atomic(self.slot.slot_index as usize)
            .fetch_sub(1, Ordering::Release);
    }
}

/// Double-buffered, RO-sealed PKU slide frame-bank for zero-copy `LivePresentationSource`
/// handoff from Burlesque to Cabaret.
#[derive(Debug)]
pub struct PresentationArena {
    control: Arc<ArenaControlBlock>,
    slots: [Arc<FrameSlot>; BANK_SLOTS],
    max_width: u32,
    max_height: u32,
    pku_key: PkuDomainId,
    encoding: PixelEncoding,
    has_published: bool,
    last_live_source: Option<(u64, u64, u32, u32, u64)>,
    publishes: u64,
    zero_copy_acquires: AtomicU64,
    lease_conflicts: u64,
    unchanged_skips: u64,
}

impl PresentationArena {
    /// Allocate a new double-buffered `PresentationArena` using native SexOS
    /// `Argb8888Premul` pixels and PKU domain `pku_key` (`1..=15`).
    pub fn new(max_width: u32, max_height: u32, pku_key: PkuDomainId) -> Result<Self, ArenaError> {
        Self::with_encoding(max_width, max_height, pku_key, PixelEncoding::Argb8888Premul)
    }

    /// Allocate a new double-buffered `PresentationArena` with explicit [`PixelEncoding`].
    pub fn with_encoding(
        max_width: u32,
        max_height: u32,
        pku_key: PkuDomainId,
        encoding: PixelEncoding,
    ) -> Result<Self, ArenaError> {
        if max_width == 0
            || max_height == 0
            || max_width > MAX_ARENA_DIM
            || max_height > MAX_ARENA_DIM
        {
            return Err(ArenaError::InvalidDimensions);
        }
        if pku_key == 0 || pku_key > MAX_PKU_KEY {
            return Err(ArenaError::InvalidPkuKey);
        }
        let max_pixels = (max_width as usize)
            .checked_mul(max_height as usize)
            .ok_or(ArenaError::InvalidDimensions)?;
        let _max_bytes = max_pixels
            .checked_mul(4)
            .ok_or(ArenaError::InvalidDimensions)?;

        let control = Arc::new(ArenaControlBlock::new(
            max_width, max_height, pku_key, encoding,
        ));
        let gen = control.revocation_generation();
        let slot0 = Arc::new(FrameSlot::new(0, max_pixels, pku_key, encoding, gen));
        let slot1 = Arc::new(FrameSlot::new(1, max_pixels, pku_key, encoding, gen));

        Ok(Self {
            control,
            slots: [slot0, slot1],
            max_width,
            max_height,
            pku_key,
            encoding,
            has_published: false,
            last_live_source: None,
            publishes: 0,
            zero_copy_acquires: AtomicU64::new(0),
            lease_conflicts: 0,
            unchanged_skips: 0,
        })
    }

    /// Seed the starting epoch (useful when resuming a live broadcast session
    /// or testing epoch wraparound).
    pub fn with_initial_epoch(self, epoch: u64) -> Self {
        self.control.published_epoch.store(epoch, Ordering::Release);
        self
    }

    /// Access the 64-byte cache-line-aligned [`ArenaControlBlock`].
    #[inline]
    pub fn control_block(&self) -> &ArenaControlBlock {
        &self.control
    }

    /// Configured PKU domain key.
    #[inline]
    pub fn pku_key(&self) -> PkuDomainId {
        self.pku_key
    }

    /// Configured pixel encoding.
    #[inline]
    pub fn encoding(&self) -> PixelEncoding {
        self.encoding
    }

    /// Maximum supported frame dimensions `(max_width, max_height)`.
    #[inline]
    pub fn max_dimensions(&self) -> (u32, u32) {
        (self.max_width, self.max_height)
    }

    /// Active front slot index (`0` or `1`).
    #[inline]
    pub fn front_slot_index(&self) -> usize {
        self.control.front_slot()
    }

    /// Target back slot index (`0` or `1`) that the next publish will target.
    #[inline]
    pub fn next_back_slot_index(&self) -> usize {
        if !self.has_published {
            0
        } else {
            self.control.front_slot() ^ 1
        }
    }

    /// Returns `true` if the target back slot has zero active reader leases and
    /// can accept a new publication immediately without blocking or tearing.
    #[inline]
    pub fn can_publish_back(&self) -> bool {
        if self.control.is_revoked() {
            return false;
        }
        let target = self.next_back_slot_index();
        self.slots[target].active_leases.load(Ordering::Acquire) == 0
            && Arc::strong_count(&self.slots[target]) == 1
    }

    /// Return a copy of the currently active front 64-byte [`SlideFrameDescriptor`],
    /// if a frame has been published and the arena is not revoked.
    pub fn front_descriptor(&self) -> Option<SlideFrameDescriptor> {
        if !self.has_published || self.control.is_revoked() {
            return None;
        }
        let front = self.control.front_slot();
        Some(self.slots[front].descriptor)
    }

    /// Return runtime zero-copy telemetry statistics.
    pub fn stats(&self) -> PresentationArenaStats {
        let front = self.control.front_slot();
        let back = front ^ 1;
        PresentationArenaStats {
            publishes: self.publishes,
            zero_copy_acquires: self.zero_copy_acquires.load(Ordering::Acquire),
            lease_conflicts: self.lease_conflicts,
            unchanged_skips: self.unchanged_skips,
            bytes_copied_to_readers: 0,
            active_front_leases: self.control.slot_leases(front),
            active_back_leases: self.control.slot_leases(back),
            front_slot: front,
            published_epoch: self.control.published_epoch(),
            revocation_generation: self.control.revocation_generation(),
        }
    }

    /// Acquire a zero-copy, immutable RO-sealed [`SlideFrameLease`] to the
    /// active front slide frame.
    ///
    /// Performs 0 pixel copies and 0 heap allocations.
    pub fn acquire_front(&self) -> Result<SlideFrameLease, ArenaError> {
        if self.control.is_revoked() {
            return Err(ArenaError::Revoked);
        }
        if !self.has_published || self.control.published_epoch() == 0 {
            return Err(ArenaError::Unpublished);
        }
        let front = self.control.front_slot();
        let gen = self.control.revocation_generation();
        let slot = Arc::clone(&self.slots[front]);
        if slot.seal_state() != PkuSealState::RoSealed {
            return Err(ArenaError::Revoked);
        }
        slot.active_leases.fetch_add(1, Ordering::AcqRel);
        self.control
            .slot_lease_atomic(front)
            .fetch_add(1, Ordering::AcqRel);
        self.zero_copy_acquires.fetch_add(1, Ordering::Relaxed);
        Ok(SlideFrameLease {
            slot,
            control: Arc::clone(&self.control),
            acquired_generation: gen,
        })
    }

    /// Acquire a zero-copy lease to the front slide frame only if its epoch
    /// differs from `last_seen_epoch`. Returns `Ok(None)` when unchanged.
    pub fn acquire_if_newer(
        &self,
        last_seen_epoch: u64,
    ) -> Result<Option<SlideFrameLease>, ArenaError> {
        if self.control.is_revoked() {
            return Err(ArenaError::Revoked);
        }
        let current = self.control.published_epoch();
        if !self.has_published || current == 0 || current == last_seen_epoch {
            return Ok(None);
        }
        self.acquire_front().map(Some)
    }

    /// Render directly from a [`LivePresentationSource`] into the back slot,
    /// RO-seal it, and atomically flip it to front.
    pub fn publish_live_source(
        &mut self,
        source: &LivePresentationSource,
        width: u32,
        height: u32,
        timestamp_us: u64,
    ) -> Result<SlideFrameDescriptor, ArenaError> {
        let (sid, mgen) = source.mutation_stamp();
        let (slide_idx, total_slides, step_idx, total_steps) = source.state();
        let meta = SlidePublishMeta {
            slide_index: slide_idx as u32,
            total_slides: total_slides as u32,
            step_index: step_idx.min(u16::MAX as usize) as u16,
            total_steps: total_steps.min(u16::MAX as usize) as u16,
            overlay_mode: source.overlay_mode(),
            is_animating: source.is_animating(),
        };
        let desc = match self.publish_internal(meta, width, height, timestamp_us, false, |buf, w, h| {
            source.render_argb_u32(buf, w, h)
        })? {
            PublishOutcome::Published(d) | PublishOutcome::Unchanged(d) => d,
        };
        self.last_live_source = Some((sid, mgen, width, height, desc.epoch));
        Ok(desc)
    }

    /// Render from a [`LivePresentationSource`] into the back slot and flip to
    /// front **only if** the frame content hash or presentation state changed.
    pub fn publish_live_source_if_changed(
        &mut self,
        source: &LivePresentationSource,
        width: u32,
        height: u32,
        timestamp_us: u64,
    ) -> Result<PublishOutcome, ArenaError> {
        let (sid, mgen) = source.mutation_stamp();
        if self.has_published {
            if let Some((last_sid, last_gen, last_w, last_h, last_epoch)) = self.last_live_source {
                if last_sid == sid
                    && last_gen == mgen
                    && last_w == width
                    && last_h == height
                    && last_epoch == self.control.published_epoch()
                {
                    if self.control.is_revoked() {
                        return Err(ArenaError::Revoked);
                    }
                    let target_slot = self.next_back_slot_index();
                    let leases = self.slots[target_slot]
                        .active_leases
                        .load(Ordering::Acquire);
                    if leases > 0 {
                        self.lease_conflicts += 1;
                        return Err(ArenaError::BackBufferLeased {
                            slot: target_slot,
                            active_leases: leases,
                        });
                    }
                    self.unchanged_skips += 1;
                    let front = self.control.front_slot();
                    return Ok(PublishOutcome::Unchanged(self.slots[front].descriptor));
                }
            }
        }

        let (slide_idx, total_slides, step_idx, total_steps) = source.state();
        let meta = SlidePublishMeta {
            slide_index: slide_idx as u32,
            total_slides: total_slides as u32,
            step_index: step_idx.min(u16::MAX as usize) as u16,
            total_steps: total_steps.min(u16::MAX as usize) as u16,
            overlay_mode: source.overlay_mode(),
            is_animating: source.is_animating(),
        };
        let outcome = self.publish_internal(meta, width, height, timestamp_us, true, |buf, w, h| {
            source.render_argb_u32(buf, w, h)
        })?;
        self.last_live_source = Some((sid, mgen, width, height, outcome.descriptor().epoch));
        Ok(outcome)
    }

    /// Publish a custom ARGB frame into the back slot via an in-place render
    /// closure, RO-seal it, and flip it to front.
    pub fn publish_argb_with<F>(
        &mut self,
        meta: SlidePublishMeta,
        width: u32,
        height: u32,
        timestamp_us: u64,
        render_fn: F,
    ) -> Result<SlideFrameDescriptor, ArenaError>
    where
        F: FnOnce(&mut [u32], u32, u32) -> bool,
    {
        self.last_live_source = None;
        match self.publish_internal(meta, width, height, timestamp_us, false, render_fn)? {
            PublishOutcome::Published(desc) | PublishOutcome::Unchanged(desc) => Ok(desc),
        }
    }

    fn publish_internal<F>(
        &mut self,
        meta: SlidePublishMeta,
        width: u32,
        height: u32,
        timestamp_us: u64,
        skip_if_unchanged: bool,
        render_fn: F,
    ) -> Result<PublishOutcome, ArenaError>
    where
        F: FnOnce(&mut [u32], u32, u32) -> bool,
    {
        if self.control.is_revoked() {
            return Err(ArenaError::Revoked);
        }
        if width == 0 || height == 0 {
            return Err(ArenaError::InvalidDimensions);
        }
        if width > self.max_width || height > self.max_height {
            return Err(ArenaError::DimensionsExceedCapacity {
                width,
                height,
                max_width: self.max_width,
                max_height: self.max_height,
            });
        }
        let px_count = (width as usize)
            .checked_mul(height as usize)
            .ok_or(ArenaError::InvalidDimensions)?;
        let stride_bytes = width.checked_mul(4).ok_or(ArenaError::InvalidDimensions)?;
        let byte_len = stride_bytes
            .checked_mul(height)
            .ok_or(ArenaError::InvalidDimensions)?;

        let target_slot = self.next_back_slot_index();
        let leases = self.slots[target_slot]
            .active_leases
            .load(Ordering::Acquire);
        if leases > 0 {
            self.lease_conflicts += 1;
            return Err(ArenaError::BackBufferLeased {
                slot: target_slot,
                active_leases: leases,
            });
        }

        // Capture current front descriptor for optional unchanged deduplication.
        let prev_front_desc = if skip_if_unchanged && self.has_published {
            Some(self.slots[self.control.front_slot()].descriptor)
        } else {
            None
        };

        let gen = self.control.revocation_generation();
        let encoding = self.encoding;
        let pku_key = self.pku_key;
        let overlay_u8 = overlay_mode_to_u8(meta.overlay_mode);

        // Split slots so we can prove exclusive ownership of `target_slot` via `Arc::get_mut`
        // while optionally comparing against `front_slot` without extra allocations.
        let front_slot_idx = self.control.front_slot();
        let (target_arc, front_arc_opt) = if target_slot == front_slot_idx {
            (&mut self.slots[target_slot], None)
        } else {
            let (s0, s1) = self.slots.split_at_mut(1);
            if target_slot == 0 {
                (&mut s0[0], Some(&s1[0]))
            } else {
                (&mut s1[0], Some(&s0[0]))
            }
        };

        // Exclusive mutable access proof via Arc::get_mut (no unsafe needed).
        let Some(slot) = Arc::get_mut(target_arc) else {
            let active = target_arc
                .active_leases
                .load(Ordering::Acquire)
                .max(1);
            self.lease_conflicts += 1;
            return Err(ArenaError::BackBufferLeased {
                slot: target_slot,
                active_leases: active,
            });
        };

        // Mark slot writable (PKU WD=0) before rendering in-place.
        slot.seal_state
            .store(PkuSealState::Writable as u8, Ordering::Release);

        let rendered = render_fn(&mut slot.argb_pixels[..px_count], width, height);
        if !rendered {
            return Err(ArenaError::RenderFailed);
        }
        slot.active_pixel_count = px_count;

        let content_hash_fnv64 = match encoding {
            PixelEncoding::Argb8888Premul => fnv1a_64_u32(&slot.argb_pixels[..px_count]),
            PixelEncoding::Rgba8888Straight => {
                let out = &mut slot.rgba_bytes[..px_count * 4];
                argb_premul_to_rgba8(&slot.argb_pixels[..px_count], out);
                fnv1a_64(out)
            }
        };

        // Optional content-hash deduplication: avoid BLAKE3 & flip when frame is identical.
        if let Some(prev) = prev_front_desc {
            if prev.width == width
                && prev.height == height
                && prev.overlay_mode == overlay_u8
                && prev.slide_index == meta.slide_index
                && prev.step_index == meta.step_index
                && prev.content_hash_fnv64 == content_hash_fnv64
            {
                let pixels_match = match (front_arc_opt, encoding) {
                    (Some(front_slot), PixelEncoding::Argb8888Premul) => {
                        front_slot.argb_pixels[..px_count] == slot.argb_pixels[..px_count]
                    }
                    (Some(front_slot), PixelEncoding::Rgba8888Straight) => {
                        front_slot.rgba_bytes[..px_count * 4] == slot.rgba_bytes[..px_count * 4]
                    }
                    (None, _) => true,
                };
                if pixels_match {
                    self.unchanged_skips += 1;
                    return Ok(PublishOutcome::Unchanged(prev));
                }
            }
        }

        let blake3_digest = match encoding {
            PixelEncoding::Argb8888Premul => blake3_hash_u32(&slot.argb_pixels[..px_count]),
            PixelEncoding::Rgba8888Straight => blake3_hash(&slot.rgba_bytes[..px_count * 4]),
        };

        // Next non-zero monotonic epoch (wrapping u64::MAX -> 1, skipping 0).
        let prev_epoch = self.control.published_epoch();
        let next_epoch = match prev_epoch.wrapping_add(1) {
            0 => 1,
            e => e,
        };

        let mut flags = DESC_FLAG_RO_SEALED;
        if meta.is_animating {
            flags |= DESC_FLAG_IS_ANIMATING;
        }
        if meta.overlay_mode != PresentationOverlayMode::FullSlide {
            flags |= DESC_FLAG_HAS_TRANSPARENCY;
        }

        let desc = SlideFrameDescriptor {
            magic: DESCRIPTOR_MAGIC,
            slot_index: target_slot as u8,
            pku_key,
            pixel_encoding: encoding as u8,
            overlay_mode: overlay_u8,
            epoch: next_epoch,
            width,
            height,
            stride_bytes,
            byte_len,
            slide_index: meta.slide_index,
            total_slides: meta.total_slides,
            step_index: meta.step_index,
            total_steps: meta.total_steps,
            flags,
            content_hash_fnv64,
            timestamp_us,
        };

        slot.descriptor = desc;
        slot.blake3_digest = blake3_digest;
        slot.generation.store(gen, Ordering::Release);

        // Enter seqlock odd state, RO-seal the slot (WD=1, AD=0), flip front, exit even.
        let seq = self.control.seqlock.fetch_add(1, Ordering::AcqRel);
        debug_assert!(seq & 1 == 0, "seqlock must be even before publish flip");

        slot.seal_state
            .store(PkuSealState::RoSealed as u8, Ordering::Release);
        self.control
            .front_slot
            .store(target_slot as u32, Ordering::Release);
        self.control
            .published_epoch
            .store(next_epoch, Ordering::Release);
        self.control.seqlock.fetch_add(1, Ordering::Release);

        self.has_published = true;
        self.publishes += 1;

        Ok(PublishOutcome::Published(desc))
    }

    /// O(1) membrane revocation: immediately invalidates all active and future
    /// reader leases by bumping `revocation_generation` and marking both slots
    /// `Revoked` (`PKRU AD=1, WD=1`).
    pub fn revoke(&mut self) {
        self.last_live_source = None;
        self.control.revoked.store(1, Ordering::Release);
        self.control
            .revocation_generation
            .fetch_add(1, Ordering::AcqRel);
        for slot in &self.slots {
            slot.seal_state
                .store(PkuSealState::Revoked as u8, Ordering::Release);
        }
    }

    /// Re-arm a previously revoked arena once all stale reader leases have been
    /// released, starting a clean presentation session at the new generation.
    pub fn rearm(&mut self) -> Result<(), ArenaError> {
        let total_leases = self.control.slot_leases(0) + self.control.slot_leases(1);
        if total_leases > 0 {
            return Err(ArenaError::ActiveLeasesRemaining { total_leases });
        }
        let new_gen = self
            .control
            .revocation_generation
            .fetch_add(1, Ordering::AcqRel)
            .wrapping_add(1);
        for slot in &mut self.slots {
            let Some(s) = Arc::get_mut(slot) else {
                return Err(ArenaError::ActiveLeasesRemaining { total_leases: 1 });
            };
            s.descriptor = SlideFrameDescriptor::empty(s.slot_index, self.pku_key, self.encoding);
            s.active_pixel_count = 0;
            s.blake3_digest = [0u8; 32];
            s.generation.store(new_gen, Ordering::Release);
            s.seal_state
                .store(PkuSealState::Writable as u8, Ordering::Release);
        }
        self.control.front_slot.store(0, Ordering::Release);
        self.control.published_epoch.store(0, Ordering::Release);
        self.control.revoked.store(0, Ordering::Release);
        self.has_published = false;
        self.last_live_source = None;
        Ok(())
    }
}
