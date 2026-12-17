//! Zero-copy RO-sealed frame-bank transport (`cabaret-core::frame_bank`).
//!
//! Combines `sex-pdx::screen_share` multi-slot non-tearing bank semantics with
//! `sex-pku-arena` read-only sealing (`CRC32` + `PKRU` `AD=0, WD=1` mask +
//! monotonic generation + reader-lease reclamation guards) and cache-line-aligned
//! (`#[repr(C, align(64))]`) ring descriptors.
//!
//! Designed for zero-copy same-host handoff from Burlesque [`LivePresentationSource`]
//! (and Cabaret virtual camera/program outputs) into Cabaret's compositor without
//! POSIX pipes, sockets, or per-frame heap copies.

use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::fmt;
use core::sync::atomic::{AtomicU32, AtomicU64, Ordering};

use crate::compositor::{CompositorError, FrameBuffer, LinearRgba, MAX_COMPOSITOR_DIM};
use crate::math::srgb_u8_to_linear;

/// Hardware cache-line size (64 bytes on x86-64 and ARM64).
pub const CACHE_LINE_SIZE: usize = 64;

/// Magic tag identifying a Cabaret RO frame bank (`"CFBK"`).
pub const FRAME_BANK_MAGIC: u32 = 0x4346_424B;
/// Wire version of the Cabaret RO frame bank.
pub const FRAME_BANK_VERSION: u32 = 1;

/// Default double-buffered bank slot count (matches `sex_pdx::screen_share::SLOTS`).
pub const DEFAULT_BANK_SLOTS: usize = 2;
/// Maximum slot count per frame bank.
pub const MAX_BANK_SLOTS: usize = 4;
/// Default descriptor ring depth (power of two).
pub const FRAME_RING_CAPACITY: usize = 32;
/// Maximum bytes permitted in a single slot (64 MiB).
pub const MAX_FRAME_BANK_SLOT_BYTES: usize = 64 * 1024 * 1024;

/// Minimum isolated x86-64 PKU key (`1..=15`).
pub const MIN_PKU_KEY: u8 = 1;
/// Maximum x86-64 PKU key.
pub const MAX_PKU_KEY: u8 = 15;

const CRC32_POLY: u32 = 0xEDB8_8320;

const CRC32_TABLE: [u32; 256] = {
    let mut table = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut crc = i as u32;
        let mut bit = 0usize;
        while bit < 8 {
            if (crc & 1) != 0 {
                crc = (crc >> 1) ^ CRC32_POLY;
            } else {
                crc >>= 1;
            }
            bit += 1;
        }
        table[i] = crc;
        i += 1;
    }
    table
};

/// Computes IEEE 802.3 CRC-32 over `bytes` (`crc32_ieee(b"123456789") == 0xCBF4_3926`).
pub fn crc32_ieee(bytes: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    let mut i = 0usize;
    while i < bytes.len() {
        let idx = ((crc ^ (bytes[i] as u32)) & 0xFF) as usize;
        crc = (crc >> 8) ^ CRC32_TABLE[idx];
        i += 1;
    }
    !crc
}

/// Validates `pku_key` is within `1..=15`.
#[inline]
pub fn validate_pku_key(pku_key: u8) -> Result<u8, FrameBankError> {
    if (MIN_PKU_KEY..=MAX_PKU_KEY).contains(&pku_key) {
        Ok(pku_key)
    } else {
        Err(FrameBankError::InvalidPkuKey(pku_key))
    }
}

/// Computes the least-privilege x86-64 `PKRU` bitmask granting strictly
/// read-only (`AD=0, WD=1`) access to `pku_key` while denying all other keys.
pub fn reader_pkru_mask(pku_key: u8) -> Result<u32, FrameBankError> {
    let key = validate_pku_key(pku_key)?;
    let ad_bit = 1u32 << ((key as u32) * 2);
    Ok(u32::MAX & !ad_bit)
}

/// Returns `true` iff `pkru` grants strictly read-only (`AD=0, WD=1`) access to `pku_key`.
#[inline]
pub fn pkru_is_read_only(pkru: u32, pku_key: u8) -> bool {
    if !(MIN_PKU_KEY..=MAX_PKU_KEY).contains(&pku_key) {
        return false;
    }
    let shift = (pku_key as u32) * 2;
    ((pkru >> shift) & 0b11) == 0b10
}

/// Pixel encoding stored inside an RO-sealed frame-bank slot.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FramePixelFormat {
    /// Straight 8-bit sRGB `[R, G, B, A]` bytes (matches `LivePresentationSource::render_rgba_into`).
    Rgba8 = 1,
    /// Premultiplied `0xAARRGGBB` 32-bit pixels (matches SexOS Display / Weft native).
    Argb8888Premul = 2,
    /// Linear-light FP32 `[R, G, B, A]` pixels.
    LinearRgbaF32 = 3,
}

impl FramePixelFormat {
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            1 => Some(Self::Rgba8),
            2 => Some(Self::Argb8888Premul),
            3 => Some(Self::LinearRgbaF32),
            _ => None,
        }
    }

    pub const fn bytes_per_pixel(self) -> usize {
        match self {
            Self::Rgba8 | Self::Argb8888Premul => 4,
            Self::LinearRgbaF32 => 16,
        }
    }

    pub fn byte_len(self, width: u32, height: u32) -> Result<usize, FrameBankError> {
        if width == 0 || height == 0 {
            return Err(FrameBankError::InvalidDimensions { width, height });
        }
        if width > MAX_COMPOSITOR_DIM || height > MAX_COMPOSITOR_DIM {
            return Err(FrameBankError::InvalidDimensions { width, height });
        }
        let pixels = (width as usize)
            .checked_mul(height as usize)
            .ok_or(FrameBankError::InvalidDimensions { width, height })?;
        pixels
            .checked_mul(self.bytes_per_pixel())
            .ok_or(FrameBankError::FrameTooLarge)
    }
}

/// Overlay compositing hint carried from Burlesque `LivePresentationSource`.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PresentationOverlayKind {
    #[default]
    FullSlide = 0,
    TransparentSlide = 1,
    LowerThird = 2,
}

impl PresentationOverlayKind {
    pub const fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::TransparentSlide,
            2 => Self::LowerThird,
            _ => Self::FullSlide,
        }
    }
}

/// Lifecycle state of a single frame-bank slot.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FrameSlotState {
    Free = 0,
    Writing = 1,
    SealedReadOnly = 2,
    Revoked = 3,
}

/// Metadata published alongside a frame slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FrameBankMeta {
    pub pixel_format: FramePixelFormat,
    pub overlay_mode: PresentationOverlayKind,
    pub slide_index: u16,
    pub total_slides: u8,
    pub step_index: u16,
    pub total_steps: u8,
    pub flags: u8,
}

impl Default for FrameBankMeta {
    fn default() -> Self {
        Self {
            pixel_format: FramePixelFormat::Rgba8,
            overlay_mode: PresentationOverlayKind::FullSlide,
            slide_index: 0,
            total_slides: 0,
            step_index: 0,
            total_steps: 0,
            flags: 0,
        }
    }
}

/// Errors returned by [`RoFrameBank`] operations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FrameBankError {
    InvalidPkuKey(u8),
    InvalidSlotCount(usize),
    InvalidSlotIndex(usize),
    InvalidCapacity(usize),
    InvalidDimensions { width: u32, height: u32 },
    FrameTooLarge,
    NotWriting,
    AlreadySealed,
    NotSealed,
    Revoked,
    BankInactive,
    AllSlotsBusy,
    ReadersStillActive(u32),
    TooManyReaders,
    StaleGeneration { expected: u64, found: u64 },
    InvalidLease,
    HandleMismatch,
    UnsafePkruMask(u32),
    CrcMismatch { expected: u32, actual: u32 },
    ProducerAborted,
    RingFull,
    RingOrder { expected: u64, got: u64 },
    BufferTooShort,
    InvalidDescriptor,
    Compositor(CompositorError),
}

impl fmt::Display for FrameBankError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidPkuKey(k) => write!(f, "invalid PKU key {k}"),
            Self::InvalidSlotCount(n) => write!(f, "invalid slot count {n} (expected 2..=4)"),
            Self::InvalidSlotIndex(i) => write!(f, "invalid slot index {i}"),
            Self::InvalidCapacity(c) => write!(f, "invalid frame bank slot capacity {c}"),
            Self::InvalidDimensions { width, height } => {
                write!(f, "invalid frame dimensions {width}x{height}")
            }
            Self::FrameTooLarge => f.write_str("frame exceeds slot buffer capacity"),
            Self::NotWriting => f.write_str("slot is not in Writing state"),
            Self::AlreadySealed => f.write_str("slot is already sealed read-only"),
            Self::NotSealed => f.write_str("slot is not sealed read-only"),
            Self::Revoked => f.write_str("slot generation was revoked"),
            Self::BankInactive => f.write_str("frame bank is inactive"),
            Self::AllSlotsBusy => f.write_str("all non-active frame bank slots hold active leases"),
            Self::ReadersStillActive(n) => write!(f, "{n} active reader leases prevent reclamation"),
            Self::TooManyReaders => f.write_str("active reader count overflow"),
            Self::StaleGeneration { expected, found } => {
                write!(f, "stale slot generation: expected {expected}, found {found}")
            }
            Self::InvalidLease => f.write_str("invalid frame reader lease"),
            Self::HandleMismatch => f.write_str("sealed frame handle mismatch"),
            Self::UnsafePkruMask(m) => write!(f, "unsafe PKRU mask 0x{m:08x}"),
            Self::CrcMismatch { expected, actual } => {
                write!(f, "CRC32 mismatch: expected 0x{expected:08x}, got 0x{actual:08x}")
            }
            Self::ProducerAborted => f.write_str("producer aborted in-place frame render"),
            Self::RingFull => f.write_str("frame descriptor ring is full"),
            Self::RingOrder { expected, got } => {
                write!(f, "frame ring sequence order error: expected {expected}, got {got}")
            }
            Self::BufferTooShort => f.write_str("descriptor byte slice shorter than 64 bytes"),
            Self::InvalidDescriptor => f.write_str("invalid frame ring descriptor"),
            Self::Compositor(e) => write!(f, "compositor error: {e:?}"),
        }
    }
}

impl From<CompositorError> for FrameBankError {
    fn from(err: CompositorError) -> Self {
        Self::Compositor(err)
    }
}

/// Cache-line-aligned bank header (`#[repr(C, align(64))]`) matching `sex-pdx::screen_share::Bank`.
#[repr(C, align(64))]
pub struct FrameBankHeader {
    pub magic: AtomicU32,
    pub version: AtomicU32,
    pub active: AtomicU32,
    pub active_slot: AtomicU32,
    pub seq: AtomicU64,
    pub epoch: AtomicU64,
    pub owner_pd: u32,
    pub target_pd: u32,
    pub pku_key: u8,
    pub slot_count: u8,
    _pad: [u8; 2],
    pub session_id: u32,
    pub max_slot_bytes: u64,
    _reserved: [u64; 1],
}

/// Exact 64-byte cache-line-aligned frame handoff ring descriptor (`#[repr(C, align(64))]`).
#[repr(C, align(64))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FrameRingDescriptor {
    pub sequence: u64,
    pub epoch: u64,
    pub generation: u64,
    pub width: u32,
    pub height: u32,
    pub used_bytes: u32,
    pub crc32: u32,
    pub reader_pkru_mask: u32,
    pub owner_pd: u32,
    pub target_pd: u32,
    pub slide_index: u16,
    pub step_index: u16,
    pub slot_index: u8,
    pub pixel_format: u8,
    pub overlay_mode: u8,
    pub pku_key: u8,
    pub flags: u8,
    pub total_slides: u8,
    pub total_steps: u8,
    pub reserved: u8,
}

#[repr(C, align(64))]
struct FrameRingSlot {
    words: [AtomicU64; 8],
}

const _: () = assert!(core::mem::size_of::<FrameBankHeader>() == CACHE_LINE_SIZE);
const _: () = assert!(core::mem::align_of::<FrameBankHeader>() == CACHE_LINE_SIZE);
const _: () = assert!(core::mem::size_of::<FrameRingDescriptor>() == CACHE_LINE_SIZE);
const _: () = assert!(core::mem::align_of::<FrameRingDescriptor>() == CACHE_LINE_SIZE);
const _: () = assert!(core::mem::size_of::<FrameRingSlot>() == CACHE_LINE_SIZE);
const _: () = assert!(core::mem::align_of::<FrameRingSlot>() == CACHE_LINE_SIZE);

impl FrameRingSlot {
    fn zeroed() -> Self {
        Self {
            words: [
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
            ],
        }
    }

    fn store_relaxed(&self, desc: &FrameRingDescriptor) {
        let words = desc.to_words();
        for (slot_w, val) in self.words.iter().zip(words.iter()) {
            slot_w.store(*val, Ordering::Relaxed);
        }
    }

    fn load_relaxed(&self) -> FrameRingDescriptor {
        let mut words = [0u64; 8];
        for (dst, slot_w) in words.iter_mut().zip(self.words.iter()) {
            *dst = slot_w.load(Ordering::Relaxed);
        }
        FrameRingDescriptor::from_words(words)
    }
}

impl FrameRingDescriptor {
    /// Packs the descriptor into eight 64-bit words.
    #[inline]
    pub const fn to_words(&self) -> [u64; 8] {
        let w3 = (self.width as u64) | ((self.height as u64) << 32);
        let w4 = (self.used_bytes as u64) | ((self.crc32 as u64) << 32);
        let w5 = (self.reader_pkru_mask as u64) | ((self.owner_pd as u64) << 32);
        let w6 = (self.target_pd as u64)
            | ((self.slide_index as u64) << 32)
            | ((self.step_index as u64) << 48);
        let w7 = (self.slot_index as u64)
            | ((self.pixel_format as u64) << 8)
            | ((self.overlay_mode as u64) << 16)
            | ((self.pku_key as u64) << 24)
            | ((self.flags as u64) << 32)
            | ((self.total_slides as u64) << 40)
            | ((self.total_steps as u64) << 48)
            | ((self.reserved as u64) << 56);
        [
            self.sequence,
            self.epoch,
            self.generation,
            w3,
            w4,
            w5,
            w6,
            w7,
        ]
    }

    /// Reconstructs a descriptor from eight 64-bit words.
    #[inline]
    pub const fn from_words(words: [u64; 8]) -> Self {
        Self {
            sequence: words[0],
            epoch: words[1],
            generation: words[2],
            width: words[3] as u32,
            height: (words[3] >> 32) as u32,
            used_bytes: words[4] as u32,
            crc32: (words[4] >> 32) as u32,
            reader_pkru_mask: words[5] as u32,
            owner_pd: (words[5] >> 32) as u32,
            target_pd: words[6] as u32,
            slide_index: (words[6] >> 32) as u16,
            step_index: (words[6] >> 48) as u16,
            slot_index: words[7] as u8,
            pixel_format: (words[7] >> 8) as u8,
            overlay_mode: (words[7] >> 16) as u8,
            pku_key: (words[7] >> 24) as u8,
            flags: (words[7] >> 32) as u8,
            total_slides: (words[7] >> 40) as u8,
            total_steps: (words[7] >> 48) as u8,
            reserved: (words[7] >> 56) as u8,
        }
    }

    /// Serializes the descriptor into an exact 64-byte little-endian frame.
    pub fn to_bytes(&self) -> [u8; CACHE_LINE_SIZE] {
        let mut out = [0u8; CACHE_LINE_SIZE];
        for (i, w) in self.to_words().iter().enumerate() {
            out[i * 8..(i + 1) * 8].copy_from_slice(&w.to_le_bytes());
        }
        out
    }

    /// Deserializes an exact 64-byte little-endian frame.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, FrameBankError> {
        if bytes.len() < CACHE_LINE_SIZE {
            return Err(FrameBankError::BufferTooShort);
        }
        let mut words = [0u64; 8];
        for (i, w) in words.iter_mut().enumerate() {
            let off = i * 8;
            *w = u64::from_le_bytes([
                bytes[off],
                bytes[off + 1],
                bytes[off + 2],
                bytes[off + 3],
                bytes[off + 4],
                bytes[off + 5],
                bytes[off + 6],
                bytes[off + 7],
            ]);
        }
        Ok(Self::from_words(words))
    }
}

/// Cross-PD reader lease token tracking an active remote reader on a sealed frame slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FrameReaderLease {
    pub reader_pd: u32,
    pub slot_index: usize,
    pub generation: u64,
}

/// Immutable IPC capability handle produced when a frame-bank slot is sealed read-only.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SealedFrameHandle {
    pub base_vaddr: u64,
    pub capacity: usize,
    pub stride_bytes: usize,
    pub descriptor: FrameRingDescriptor,
}

struct BankSlot {
    state: FrameSlotState,
    generation: u64,
    base_vaddr: u64,
    buf: Vec<u8>,
    used_bytes: usize,
    width: u32,
    height: u32,
    stride_bytes: usize,
    meta: FrameBankMeta,
    sealed_crc32: u32,
    sequence: u64,
    epoch: u64,
    active_readers: Arc<AtomicU32>,
}

impl Clone for BankSlot {
    fn clone(&self) -> Self {
        Self {
            state: self.state,
            generation: self.generation,
            base_vaddr: self.base_vaddr,
            buf: self.buf.clone(),
            used_bytes: self.used_bytes,
            width: self.width,
            height: self.height,
            stride_bytes: self.stride_bytes,
            meta: self.meta,
            sealed_crc32: self.sealed_crc32,
            sequence: self.sequence,
            epoch: self.epoch,
            active_readers: Arc::new(AtomicU32::new(0)),
        }
    }
}

impl BankSlot {
    fn new(base_vaddr: u64, capacity: usize) -> Self {
        Self {
            state: FrameSlotState::Free,
            generation: 1,
            base_vaddr,
            buf: vec![0u8; capacity],
            used_bytes: 0,
            width: 0,
            height: 0,
            stride_bytes: 0,
            meta: FrameBankMeta::default(),
            sealed_crc32: 0,
            sequence: 0,
            epoch: 0,
            active_readers: Arc::new(AtomicU32::new(0)),
        }
    }

    fn active_readers(&self) -> u32 {
        self.active_readers.load(Ordering::Acquire)
    }

    fn can_reclaim(&self) -> bool {
        match self.state {
            FrameSlotState::Free | FrameSlotState::Revoked => true,
            FrameSlotState::SealedReadOnly => self.active_readers() == 0,
            FrameSlotState::Writing => false,
        }
    }
}

/// Multi-slot RO-sealed shared frame bank with cache-line-aligned ring descriptors.
///
/// Producer renders pixels directly into the inactive slot's pre-allocated buffer
/// (`publish_in_place` or `begin_slot_write` + `seal_slot_read_only`), seals the
/// buffer read-only with IEEE 802.3 CRC-32 and `PKRU` `AD=0, WD=1`, and emits a
/// 64-byte [`FrameRingDescriptor`]. Consumers open a [`SealedFrameView`] borrowing
/// the sealed pixels with `bytes_copied() == 0`.
pub struct RoFrameBank {
    header: FrameBankHeader,
    slots: Vec<BankSlot>,
    ring_slots: Vec<FrameRingSlot>,
    ring_committed: AtomicU64,
    ring_consumed: u64,
    ring_epoch: u64,
    last_published_slot: Option<usize>,
}

impl Clone for RoFrameBank {
    fn clone(&self) -> Self {
        let mut ring_slots = Vec::with_capacity(self.ring_slots.len());
        for s in &self.ring_slots {
            let rs = FrameRingSlot::zeroed();
            rs.store_relaxed(&s.load_relaxed());
            ring_slots.push(rs);
        }
        Self {
            header: FrameBankHeader {
                magic: AtomicU32::new(self.header.magic.load(Ordering::Relaxed)),
                version: AtomicU32::new(self.header.version.load(Ordering::Relaxed)),
                active: AtomicU32::new(self.header.active.load(Ordering::Relaxed)),
                active_slot: AtomicU32::new(self.header.active_slot.load(Ordering::Relaxed)),
                seq: AtomicU64::new(self.header.seq.load(Ordering::Relaxed)),
                epoch: AtomicU64::new(self.header.epoch.load(Ordering::Relaxed)),
                owner_pd: self.header.owner_pd,
                target_pd: self.header.target_pd,
                pku_key: self.header.pku_key,
                slot_count: self.header.slot_count,
                _pad: [0; 2],
                session_id: self.header.session_id,
                max_slot_bytes: self.header.max_slot_bytes,
                _reserved: [0],
            },
            slots: self.slots.clone(),
            ring_slots,
            ring_committed: AtomicU64::new(self.ring_committed.load(Ordering::Relaxed)),
            ring_consumed: self.ring_consumed,
            ring_epoch: self.ring_epoch,
            last_published_slot: self.last_published_slot,
        }
    }
}

impl RoFrameBank {
    /// Creates a new RO-sealed frame bank with `slot_count` (`2..=4`) pre-allocated buffers.
    pub fn new(
        owner_pd: u32,
        target_pd: u32,
        session_id: u32,
        pku_key: u8,
        slot_count: usize,
        max_slot_bytes: usize,
        base_vaddr: u64,
    ) -> Result<Self, FrameBankError> {
        let pku_key = validate_pku_key(pku_key)?;
        if !(2..=MAX_BANK_SLOTS).contains(&slot_count) {
            return Err(FrameBankError::InvalidSlotCount(slot_count));
        }
        if max_slot_bytes == 0 || max_slot_bytes > MAX_FRAME_BANK_SLOT_BYTES {
            return Err(FrameBankError::InvalidCapacity(max_slot_bytes));
        }
        let mut slots = Vec::with_capacity(slot_count);
        for i in 0..slot_count {
            let vaddr = base_vaddr.wrapping_add((i as u64) * 0x0100_0000);
            slots.push(BankSlot::new(vaddr, max_slot_bytes));
        }
        let mut ring_slots = Vec::with_capacity(FRAME_RING_CAPACITY);
        for _ in 0..FRAME_RING_CAPACITY {
            ring_slots.push(FrameRingSlot::zeroed());
        }
        Ok(Self {
            header: FrameBankHeader {
                magic: AtomicU32::new(FRAME_BANK_MAGIC),
                version: AtomicU32::new(FRAME_BANK_VERSION),
                active: AtomicU32::new(0),
                active_slot: AtomicU32::new(0),
                seq: AtomicU64::new(0),
                epoch: AtomicU64::new(1),
                owner_pd,
                target_pd,
                pku_key,
                slot_count: slot_count as u8,
                _pad: [0; 2],
                session_id,
                max_slot_bytes: max_slot_bytes as u64,
                _reserved: [0],
            },
            slots,
            ring_slots,
            ring_committed: AtomicU64::new(0),
            ring_consumed: 0,
            ring_epoch: 1,
            last_published_slot: None,
        })
    }

    /// Creates a double-buffered frame bank sized for Burlesque -> Cabaret live presentation frames.
    pub fn for_presentation(max_width: u32, max_height: u32) -> Result<Self, FrameBankError> {
        let max_bytes = FramePixelFormat::Rgba8.byte_len(max_width, max_height)?;
        Self::new(
            5, // Burlesque PD
            2, // Cabaret PD
            1,
            4, // Isolated PKU key 4
            DEFAULT_BANK_SLOTS,
            max_bytes,
            0x4000_0000,
        )
    }

    #[inline]
    pub fn is_active(&self) -> bool {
        self.header.active.load(Ordering::Acquire) == 1
    }

    #[inline]
    pub fn current_sequence(&self) -> u64 {
        self.header.seq.load(Ordering::Acquire)
    }

    #[inline]
    pub fn current_epoch(&self) -> u64 {
        self.header.epoch.load(Ordering::Acquire)
    }

    #[inline]
    pub fn pku_key(&self) -> u8 {
        self.header.pku_key
    }

    #[inline]
    pub fn slot_count(&self) -> usize {
        self.slots.len()
    }

    #[inline]
    pub fn max_slot_bytes(&self) -> usize {
        self.header.max_slot_bytes as usize
    }

    pub fn slot_state(&self, slot_idx: usize) -> Option<FrameSlotState> {
        self.slots.get(slot_idx).map(|s| s.state)
    }

    pub fn slot_active_readers(&self, slot_idx: usize) -> Option<u32> {
        self.slots.get(slot_idx).map(BankSlot::active_readers)
    }

    /// Picks the next reclaimable back-slot (preferring a slot other than `last_published_slot`).
    fn pick_back_slot(&self) -> Result<usize, FrameBankError> {
        let n = self.slots.len();
        let start = self.last_published_slot.map(|i| (i + 1) % n).unwrap_or(0);
        for offset in 0..n {
            let idx = (start + offset) % n;
            if Some(idx) == self.last_published_slot && n > 1 {
                continue;
            }
            if self.slots[idx].can_reclaim() {
                return Ok(idx);
            }
        }
        // If only the current active slot is reclaimable (all others have readers), allow if free of readers.
        if let Some(last) = self.last_published_slot {
            if self.slots[last].can_reclaim() {
                return Ok(last);
            }
        }
        Err(FrameBankError::AllSlotsBusy)
    }

    /// Begins a direct write into a reclaimable back-slot, transitioning it to [`FrameSlotState::Writing`].
    pub fn begin_slot_write(
        &mut self,
        width: u32,
        height: u32,
        meta: FrameBankMeta,
    ) -> Result<(usize, &mut [u8]), FrameBankError> {
        let byte_len = meta.pixel_format.byte_len(width, height)?;
        if byte_len > self.max_slot_bytes() {
            return Err(FrameBankError::FrameTooLarge);
        }
        let idx = self.pick_back_slot()?;
        let slot = &mut self.slots[idx];
        if slot.state == FrameSlotState::SealedReadOnly || slot.state == FrameSlotState::Revoked {
            slot.generation = slot.generation.saturating_add(1);
            slot.sealed_crc32 = 0;
        }
        slot.state = FrameSlotState::Writing;
        slot.width = width;
        slot.height = height;
        slot.stride_bytes = (width as usize) * meta.pixel_format.bytes_per_pixel();
        slot.used_bytes = byte_len;
        slot.meta = meta;
        Ok((idx, &mut self.slots[idx].buf[..byte_len]))
    }

    /// Seals a slot in [`FrameSlotState::Writing`] as permanently read-only for its current generation,
    /// computes CRC-32 + `PKRU AD=0, WD=1`, updates bank header atomics, and publishes a 64-byte
    /// [`FrameRingDescriptor`].
    pub fn seal_slot_read_only(&mut self, slot_idx: usize) -> Result<SealedFrameHandle, FrameBankError> {
        let slot = self
            .slots
            .get_mut(slot_idx)
            .ok_or(FrameBankError::InvalidSlotIndex(slot_idx))?;
        match slot.state {
            FrameSlotState::Writing => {}
            FrameSlotState::SealedReadOnly => return Err(FrameBankError::AlreadySealed),
            FrameSlotState::Revoked => return Err(FrameBankError::Revoked),
            FrameSlotState::Free => return Err(FrameBankError::NotWriting),
        }

        let used = slot.used_bytes;
        let crc32 = crc32_ieee(&slot.buf[..used]);
        let pkru = reader_pkru_mask(self.header.pku_key)?;
        let next_seq = self.header.seq.load(Ordering::Relaxed).wrapping_add(1).max(1);
        let epoch = self.header.epoch.load(Ordering::Relaxed);

        slot.sealed_crc32 = crc32;
        slot.sequence = next_seq;
        slot.epoch = epoch;
        slot.state = FrameSlotState::SealedReadOnly;

        let desc = FrameRingDescriptor {
            sequence: next_seq,
            epoch,
            generation: slot.generation,
            width: slot.width,
            height: slot.height,
            used_bytes: used as u32,
            crc32,
            reader_pkru_mask: pkru,
            owner_pd: self.header.owner_pd,
            target_pd: self.header.target_pd,
            slide_index: slot.meta.slide_index,
            step_index: slot.meta.step_index,
            slot_index: slot_idx as u8,
            pixel_format: slot.meta.pixel_format as u8,
            overlay_mode: slot.meta.overlay_mode as u8,
            pku_key: self.header.pku_key,
            flags: slot.meta.flags,
            total_slides: slot.meta.total_slides,
            total_steps: slot.meta.total_steps,
            reserved: 0,
        };

        let ring_idx = ((next_seq - 1) as usize) % self.ring_slots.len();
        self.ring_slots[ring_idx].store_relaxed(&desc);
        self.ring_committed.store(next_seq, Ordering::Release);

        self.header.active_slot.store(slot_idx as u32, Ordering::Release);
        self.header.seq.store(next_seq, Ordering::Release);
        self.header.active.store(1, Ordering::Release);
        self.last_published_slot = Some(slot_idx);

        Ok(SealedFrameHandle {
            base_vaddr: slot.base_vaddr,
            capacity: slot.buf.len(),
            stride_bytes: slot.stride_bytes,
            descriptor: desc,
        })
    }

    /// Zero-allocation in-place frame publish: renders directly into the inactive slot buffer,
    /// seals it read-only (`CRC32` + `PKRU AD=0, WD=1`), and publishes a 64-byte ring descriptor.
    pub fn publish_in_place<F>(
        &mut self,
        width: u32,
        height: u32,
        meta: FrameBankMeta,
        fill: F,
    ) -> Result<SealedFrameHandle, FrameBankError>
    where
        F: FnOnce(&mut [u8]) -> bool,
    {
        let (slot_idx, dst) = self.begin_slot_write(width, height, meta)?;
        if !fill(dst) {
            self.slots[slot_idx].state = FrameSlotState::Free;
            self.slots[slot_idx].used_bytes = 0;
            return Err(FrameBankError::ProducerAborted);
        }
        self.seal_slot_read_only(slot_idx)
    }

    /// Opens a zero-copy RO view over the slot named by `handle`, validating generation,
    /// `PKRU` read-only mask, and IEEE 802.3 CRC-32.
    pub fn open_view<'a>(
        &'a self,
        handle: &SealedFrameHandle,
    ) -> Result<SealedFrameView<'a>, FrameBankError> {
        if !self.is_active() {
            return Err(FrameBankError::BankInactive);
        }
        let d = &handle.descriptor;
        let idx = d.slot_index as usize;
        let slot = self
            .slots
            .get(idx)
            .ok_or(FrameBankError::InvalidSlotIndex(idx))?;

        match slot.state {
            FrameSlotState::SealedReadOnly => {}
            FrameSlotState::Revoked => return Err(FrameBankError::Revoked),
            FrameSlotState::Free | FrameSlotState::Writing => return Err(FrameBankError::NotSealed),
        }
        if d.generation != slot.generation {
            return Err(FrameBankError::StaleGeneration {
                expected: slot.generation,
                found: d.generation,
            });
        }
        if d.owner_pd != self.header.owner_pd
            || d.target_pd != self.header.target_pd
            || d.pku_key != self.header.pku_key
            || d.used_bytes as usize != slot.used_bytes
            || handle.base_vaddr != slot.base_vaddr
            || handle.capacity != slot.buf.len()
        {
            return Err(FrameBankError::HandleMismatch);
        }
        if !pkru_is_read_only(d.reader_pkru_mask, d.pku_key) {
            return Err(FrameBankError::UnsafePkruMask(d.reader_pkru_mask));
        }
        let actual_crc = crc32_ieee(&slot.buf[..slot.used_bytes]);
        if actual_crc != d.crc32 || actual_crc != slot.sealed_crc32 {
            return Err(FrameBankError::CrcMismatch {
                expected: d.crc32,
                actual: actual_crc,
            });
        }

        let prev = slot.active_readers.fetch_add(1, Ordering::AcqRel);
        if prev == u32::MAX {
            slot.active_readers.fetch_sub(1, Ordering::Release);
            return Err(FrameBankError::TooManyReaders);
        }
        Ok(SealedFrameView {
            buf: &slot.buf[..slot.used_bytes],
            handle: *handle,
            bytes_copied: 0,
            lease_counter: Some(&slot.active_readers),
        })
    }

    /// Acquires a non-borrowing cross-PD reader lease on a sealed frame slot.
    pub fn acquire_ipc_lease(
        &self,
        reader_pd: u32,
        handle: &SealedFrameHandle,
    ) -> Result<FrameReaderLease, FrameBankError> {
        let view = self.open_view(handle)?;
        let idx = handle.descriptor.slot_index as usize;
        let gen = handle.descriptor.generation;
        // Transfer the lease count from the RAII view to the explicit lease token.
        let prev = self.slots[idx].active_readers.fetch_add(1, Ordering::AcqRel);
        if prev == u32::MAX {
            self.slots[idx].active_readers.fetch_sub(1, Ordering::Release);
            return Err(FrameBankError::TooManyReaders);
        }
        drop(view);
        Ok(FrameReaderLease {
            reader_pd,
            slot_index: idx,
            generation: gen,
        })
    }

    /// Releases a previously acquired cross-PD [`FrameReaderLease`].
    pub fn release_ipc_lease(&self, lease: FrameReaderLease) -> Result<(), FrameBankError> {
        let slot = self
            .slots
            .get(lease.slot_index)
            .ok_or(FrameBankError::InvalidSlotIndex(lease.slot_index))?;
        if lease.generation != slot.generation {
            return Err(FrameBankError::StaleGeneration {
                expected: slot.generation,
                found: lease.generation,
            });
        }
        let mut cur = slot.active_readers.load(Ordering::Acquire);
        loop {
            if cur == 0 {
                return Err(FrameBankError::InvalidLease);
            }
            match slot.active_readers.compare_exchange_weak(
                cur,
                cur - 1,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return Ok(()),
                Err(next) => cur = next,
            }
        }
    }

    /// Opens a zero-copy RO view over the latest active sealed slot if newer than `last_seen_seq`.
    pub fn open_latest<'a>(
        &'a self,
        last_seen_seq: Option<u64>,
    ) -> Result<Option<SealedFrameView<'a>>, FrameBankError> {
        if !self.is_active() {
            return Ok(None);
        }
        let seq = self.current_sequence();
        if seq == 0 {
            return Ok(None);
        }
        if let Some(seen) = last_seen_seq {
            if seq <= seen {
                return Ok(None);
            }
        }
        let idx = (self.header.active_slot.load(Ordering::Acquire) as usize) % self.slots.len();
        let slot = &self.slots[idx];
        if slot.state != FrameSlotState::SealedReadOnly {
            return Ok(None);
        }
        let pkru = reader_pkru_mask(self.header.pku_key)?;
        let handle = SealedFrameHandle {
            base_vaddr: slot.base_vaddr,
            capacity: slot.buf.len(),
            stride_bytes: slot.stride_bytes,
            descriptor: FrameRingDescriptor {
                sequence: slot.sequence,
                epoch: slot.epoch,
                generation: slot.generation,
                width: slot.width,
                height: slot.height,
                used_bytes: slot.used_bytes as u32,
                crc32: slot.sealed_crc32,
                reader_pkru_mask: pkru,
                owner_pd: self.header.owner_pd,
                target_pd: self.header.target_pd,
                slide_index: slot.meta.slide_index,
                step_index: slot.meta.step_index,
                slot_index: idx as u8,
                pixel_format: slot.meta.pixel_format as u8,
                overlay_mode: slot.meta.overlay_mode as u8,
                pku_key: self.header.pku_key,
                flags: slot.meta.flags,
                total_slides: slot.meta.total_slides,
                total_steps: slot.meta.total_steps,
                reserved: 0,
            },
        };
        self.open_view(&handle).map(Some)
    }

    /// Polls the next 64-byte [`FrameRingDescriptor`] from the handoff ring in strict UiIR order.
    pub fn poll_ring_descriptor(&mut self) -> Result<Option<FrameRingDescriptor>, FrameBankError> {
        let committed = self.ring_committed.load(Ordering::Acquire);
        let expected = self.ring_consumed + 1;
        if expected > committed {
            return Ok(None);
        }
        let idx = ((expected - 1) as usize) % self.ring_slots.len();
        let desc = self.ring_slots[idx].load_relaxed();
        if desc.sequence != expected {
            return Err(FrameBankError::RingOrder {
                expected,
                got: desc.sequence,
            });
        }
        if desc.epoch < self.ring_epoch {
            return Err(FrameBankError::InvalidDescriptor);
        }
        self.ring_epoch = desc.epoch;
        self.ring_consumed = expected;
        Ok(Some(desc))
    }

    /// Revokes a specific slot generation so no new readers may attach.
    pub fn revoke_slot(&mut self, slot_idx: usize) -> Result<(), FrameBankError> {
        let slot = self
            .slots
            .get_mut(slot_idx)
            .ok_or(FrameBankError::InvalidSlotIndex(slot_idx))?;
        if slot.state == FrameSlotState::Revoked {
            return Err(FrameBankError::Revoked);
        }
        slot.state = FrameSlotState::Revoked;
        Ok(())
    }

    /// Reclaims a slot once all reader leases are released, scrubbing used pixels.
    pub fn reclaim_slot(&mut self, slot_idx: usize) -> Result<u64, FrameBankError> {
        let slot = self
            .slots
            .get_mut(slot_idx)
            .ok_or(FrameBankError::InvalidSlotIndex(slot_idx))?;
        if !slot.can_reclaim() {
            return Err(FrameBankError::ReadersStillActive(slot.active_readers()));
        }
        slot.buf[..slot.used_bytes].fill(0);
        slot.used_bytes = 0;
        slot.sealed_crc32 = 0;
        slot.generation = slot.generation.saturating_add(1);
        slot.state = FrameSlotState::Free;
        Ok(slot.generation)
    }

    /// Ends the active sharing session and scrubs all slots (`sex_pdx::screen_share::Bank::stop` semantics).
    pub fn stop(&mut self) {
        self.header.active.store(0, Ordering::Release);
        for slot in &mut self.slots {
            slot.buf.fill(0);
            slot.used_bytes = 0;
            slot.sealed_crc32 = 0;
            slot.state = FrameSlotState::Free;
            slot.generation = slot.generation.saturating_add(1);
        }
        self.header.epoch.fetch_add(1, Ordering::Release);
        self.last_published_slot = None;
    }
}

/// Zero-copy read-only view borrowing pixels directly out of a sealed [`RoFrameBank`] slot.
pub struct SealedFrameView<'a> {
    buf: &'a [u8],
    handle: SealedFrameHandle,
    bytes_copied: usize,
    lease_counter: Option<&'a AtomicU32>,
}

impl<'a> SealedFrameView<'a> {
    #[inline]
    pub fn handle(&self) -> &SealedFrameHandle {
        &self.handle
    }

    #[inline]
    pub fn descriptor(&self) -> &FrameRingDescriptor {
        &self.handle.descriptor
    }

    /// Always `0` — pixel access borrows the RO-sealed bank slot directly.
    #[inline]
    pub fn bytes_copied(&self) -> usize {
        self.bytes_copied
    }

    #[inline]
    pub fn width(&self) -> u32 {
        self.handle.descriptor.width
    }

    #[inline]
    pub fn height(&self) -> u32 {
        self.handle.descriptor.height
    }

    #[inline]
    pub fn pixel_format(&self) -> Option<FramePixelFormat> {
        FramePixelFormat::from_u8(self.handle.descriptor.pixel_format)
    }

    #[inline]
    pub fn overlay_mode(&self) -> PresentationOverlayKind {
        PresentationOverlayKind::from_u8(self.handle.descriptor.overlay_mode)
    }

    /// Direct zero-copy slice over the RO-sealed frame bytes.
    #[inline]
    pub fn pixels_bytes(&self) -> &'a [u8] {
        self.buf
    }

    /// Reads one `[R, G, B, A]` sRGB pixel directly from the sealed `Rgba8` buffer.
    #[inline]
    pub fn pixel_srgb_rgba8(&self, x: u32, y: u32) -> Option<[u8; 4]> {
        if self.pixel_format() != Some(FramePixelFormat::Rgba8) {
            return None;
        }
        let w = self.width();
        let h = self.height();
        if x >= w || y >= h {
            return None;
        }
        let off = ((y as usize) * (w as usize) + (x as usize)) * 4;
        Some([
            self.buf[off],
            self.buf[off + 1],
            self.buf[off + 2],
            self.buf[off + 3],
        ])
    }

    /// Samples one linear-light [`LinearRgba`] pixel directly from the sealed `Rgba8` buffer.
    #[inline]
    pub fn sample_linear_rgba(&self, x: u32, y: u32) -> Option<LinearRgba> {
        let [r, g, b, a] = self.pixel_srgb_rgba8(x, y)?;
        Some([
            srgb_u8_to_linear(r),
            srgb_u8_to_linear(g),
            srgb_u8_to_linear(b),
            a as f32 / 255.0,
        ])
    }

    /// Populates an existing [`FrameBuffer`] in-place without intermediate `Vec<u8>` allocations.
    pub fn populate_frame_buffer(&self, fb: &mut FrameBuffer) -> Result<(), FrameBankError> {
        if self.pixel_format() != Some(FramePixelFormat::Rgba8) {
            return Err(FrameBankError::InvalidDescriptor);
        }
        fb.fill_from_srgb_rgba8(self.width(), self.height(), self.buf)?;
        Ok(())
    }
}

impl Drop for SealedFrameView<'_> {
    fn drop(&mut self) {
        if let Some(counter) = self.lease_counter {
            counter.fetch_sub(1, Ordering::Release);
        }
    }
}
