// SPDX-License-Identifier: GPL-3.0-only
//! Zero-copy SASOS `GLOBAL_VAS` Audio/Video Arena Handoff (`MediaArenaBank`).
//!
//! Pure `#![no_std]` + `alloc`, `#![forbid(unsafe_code)]` transport enabling Splicy
//! (`sex-splice`) and Moan (`moan-core`) — as well as Cabaret and `sexdisplay` — to
//! exchange `SXST` audio stems and decoded/composited video frames inside SexOS's
//! single address space (`GLOBAL_VAS`) with **0 payload copies** and **0 temporary
//! `std::fs` files**.
//!
//! ## Architecture & Invariants
//!
//! - **64-byte cache-line-aligned descriptors (`#[repr(C, align(64))]`)**:
//!   [`MediaBankHeader`] and [`MediaSlotDescriptor`] occupy exactly one 64-byte x86-64
//!   cache line, preventing false sharing between producer flips and consumer reads.
//! - **RO-sealed hardware PKU (`WD=1, AD=0`)**:
//!   Every published slot is sealed read-only under an isolated x86-64 PKU key
//!   (`1..=15`) with [`reader_pkru_mask`] (`AD=0, WD=1`, write-disabled for readers,
//!   all unrelated keys denied). Consumers validate [`pkru_is_read_only`] before
//!   accepting a lease and reject any forged write-capable mask.
//! - **Seqlock + modular epoch flipping**:
//!   Both per-slot and bank-level [`AtomicU32`] seqlocks bracket every slot flip
//!   (`even -> odd -> publish -> even`). Epochs advance monotonically via wrapping
//!   64-bit arithmetic and are compared using signed modular distance
//!   ([`epoch_after`]), preserving strict ordering across `u64::MAX -> 0` wraparound
//!   and `u32::MAX -> 0` seqlock parity wraparound.
//! - **IEEE 802.3 CRC-32 integrity**:
//!   Every sealed slot carries a pure-integer IEEE 802.3 CRC-32 digest computed over
//!   its active payload bytes and verified before returning a [`MediaReaderLease`].
//! - **Reader-lease reclamation safety**:
//!   Each slot tracks active reader leases (`AtomicU32`) plus backing `Arc<Vec<u8>>`
//!   reference counts. A slot cannot be reclaimed or overwritten while any
//!   [`MediaReaderLease`] is alive; once all leases drop, the exact pre-allocated
//!   buffer is reused in place with zero heap reallocation and zero payload copies.

#![forbid(unsafe_code)]

use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::mem::{align_of, size_of};
use core::sync::atomic::{AtomicU32, AtomicU64, Ordering};

use crate::export::{export_pictures, ExportError, Frames, Pictures};
use crate::{Micros, Range, Timeline};

/// Minimum assignable x86-64 PKU protection key for an isolated media arena.
/// Key `0` is the default/shared key and is rejected for isolated banks.
pub const MIN_PKU_KEY: u8 = 1;
/// Maximum x86-64 PKU protection key (`0..=15` in hardware).
pub const MAX_PKU_KEY: u8 = 15;
/// SexOS capability slot upper bound (`< 1024` for `program_tenancy`).
pub const MAX_CAP_SLOT: u16 = 1023;
/// Hardware page size used to align `GLOBAL_VAS` slot base addresses for PKU PTE tagging.
pub const PAGE_SIZE: usize = 4096;
/// Cache-line size for descriptor alignment.
pub const CACHE_LINE_BYTES: usize = 64;
/// Minimum multi-buffered slot count (double-buffered).
pub const MIN_SLOTS: usize = 2;
/// Maximum slots per bank (matches SexOS `DMA_MAX_LOANS = 64`).
pub const MAX_SLOTS: usize = 64;
/// Maximum payload bytes per slot (64 MiB, supports 4K RGBA16F HDR10 frames & multi-minute stems).
pub const MAX_SLOT_BYTES: usize = 64 * 1024 * 1024;
/// Sentinel indicating no slot has been published yet.
pub const NO_ACTIVE_SLOT: u32 = u32::MAX;

/// Magic tag for [`MediaBankHeader`] (`"SXMB"` little-endian).
pub const MEDIA_BANK_MAGIC: u32 = u32::from_le_bytes(*b"SXMB");
/// Magic tag for video / generic media [`MediaSlotDescriptor`] (`"SXMA"` little-endian).
pub const MEDIA_SLOT_MAGIC: u32 = u32::from_le_bytes(*b"SXMA");
/// Magic tag for `SXST` audio stem [`MediaSlotDescriptor`] (`"SXST"` little-endian).
pub const SXST_SLOT_MAGIC: u32 = u32::from_le_bytes(*b"SXST");
/// Protocol version for [`MediaBankHeader`].
pub const MEDIA_ARENA_VERSION: u16 = 1;

/// `SXST` descriptor flag: stem has been mastered by Moan.
pub const SXST_FLAG_MASTERED: u8 = 1 << 0;
/// `SXST` descriptor flag: integrated loudness normalization was applied.
pub const SXST_FLAG_LOUDNESS_NORMALIZED: u8 = 1 << 1;
/// `SXST` descriptor flag: slot is RO-sealed under PKU `WD=1, AD=0`.
pub const SXST_FLAG_RO_SEALED: u8 = 1 << 2;

/// IEEE 802.3 CRC-32 reflected polynomial (`0xEDB8_8320`).
const CRC32_POLY: u32 = 0xEDB8_8320;

/// Compile-time Slice-by-8 IEEE 802.3 CRC-32 lookup tables (`8 x 256`, 8 KiB, pure integer,
/// `#![forbid(unsafe_code)]`, `+soft-float` safe).
const CRC32_SLICE8: [[u32; 256]; 8] = {
    let mut tables = [[0u32; 256]; 8];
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
        tables[0][i] = crc;
        i += 1;
    }
    let mut t = 1usize;
    while t < 8 {
        let mut j = 0usize;
        while j < 256 {
            let prev = tables[t - 1][j];
            tables[t][j] = (prev >> 8) ^ tables[0][(prev & 0xFF) as usize];
            j += 1;
        }
        t += 1;
    }
    tables
};

/// Computes the standard IEEE 802.3 CRC-32 checksum over `bytes` using Slice-by-8 table lookups.
///
/// Check value: `crc32_ieee(b"123456789") == 0xCBF4_3926`.
pub fn crc32_ieee(bytes: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    let mut chunks = bytes.chunks_exact(8);
    for c in chunks.by_ref() {
        let lo = u32::from_le_bytes([c[0], c[1], c[2], c[3]]) ^ crc;
        let hi = u32::from_le_bytes([c[4], c[5], c[6], c[7]]);
        crc = CRC32_SLICE8[7][(lo & 0xFF) as usize]
            ^ CRC32_SLICE8[6][((lo >> 8) & 0xFF) as usize]
            ^ CRC32_SLICE8[5][((lo >> 16) & 0xFF) as usize]
            ^ CRC32_SLICE8[4][(lo >> 24) as usize]
            ^ CRC32_SLICE8[3][(hi & 0xFF) as usize]
            ^ CRC32_SLICE8[2][((hi >> 8) & 0xFF) as usize]
            ^ CRC32_SLICE8[1][((hi >> 16) & 0xFF) as usize]
            ^ CRC32_SLICE8[0][(hi >> 24) as usize];
    }
    for &b in chunks.remainder() {
        crc = (crc >> 8) ^ CRC32_SLICE8[0][((crc ^ b as u32) & 0xFF) as usize];
    }
    !crc
}

/// Modular epoch ordering predicate handling 64-bit wraparound (`u64::MAX -> 0`).
///
/// Returns `true` iff `candidate` is strictly ahead of `reference` in modular `u64`
/// space (within the forward half-window `1 ..= i64::MAX`).
#[inline]
pub const fn epoch_after(candidate: u64, reference: u64) -> bool {
    (candidate.wrapping_sub(reference) as i64) > 0
}

/// Validates that `pku_key` is in the isolated hardware range `1..=15`.
#[inline]
pub const fn validate_pku_key(pku_key: u8) -> Result<u8, ArenaError> {
    if pku_key >= MIN_PKU_KEY && pku_key <= MAX_PKU_KEY {
        Ok(pku_key)
    } else {
        Err(ArenaError::InvalidPkuKey(pku_key))
    }
}

/// Computes the least-privilege x86-64 `PKRU` bitmask granting strictly read-only
/// (`AD=0, WD=1`) access to `pku_key` (`1..=15`) while denying all other keys (`AD=1, WD=1`).
///
/// Intel SDM Vol. 3A §4.6.2: key `k` uses bit `2*k` (`AD`) and bit `2*k + 1` (`WD`).
#[inline]
pub const fn reader_pkru_mask(pku_key: u8) -> Result<u32, ArenaError> {
    match validate_pku_key(pku_key) {
        Ok(key) => {
            let ad_bit = 1u32 << ((key as u32) * 2);
            Ok(u32::MAX & !ad_bit)
        }
        Err(e) => Err(e),
    }
}

/// Merges strictly read-only (`AD=0, WD=1`) access for `pku_key` into `base_pkru`
/// without altering any other key's permissions.
#[inline]
pub const fn apply_reader_pkru(base_pkru: u32, pku_key: u8) -> Result<u32, ArenaError> {
    match validate_pku_key(pku_key) {
        Ok(key) => {
            let shift = (key as u32) * 2;
            let ad_bit = 1u32 << shift;
            let wd_bit = 1u32 << (shift + 1);
            Ok((base_pkru & !ad_bit) | wd_bit)
        }
        Err(e) => Err(e),
    }
}

/// Computes the owner read-write (`AD=0, WD=0`) `PKRU` mask for `pku_key`, denying all other keys.
#[inline]
pub const fn owner_rw_pkru_mask(pku_key: u8) -> Result<u32, ArenaError> {
    match validate_pku_key(pku_key) {
        Ok(key) => {
            let pair_mask = 0b11u32 << ((key as u32) * 2);
            Ok(u32::MAX & !pair_mask)
        }
        Err(e) => Err(e),
    }
}

/// Fully revoked `PKRU` mask (`AD=1, WD=1` for all 16 hardware keys).
#[inline]
pub const fn revoked_pkru_mask() -> u32 {
    u32::MAX
}

/// Returns `true` iff `pkru` allows reads for `pku_key` (`AD == 0`).
#[inline]
pub const fn pkru_allows_read(pkru: u32, pku_key: u8) -> bool {
    if pku_key > MAX_PKU_KEY {
        return false;
    }
    let ad_bit = 1u32 << ((pku_key as u32) * 2);
    (pkru & ad_bit) == 0
}

/// Returns `true` iff `pkru` allows writes for `pku_key` (`AD == 0 && WD == 0`).
#[inline]
pub const fn pkru_allows_write(pkru: u32, pku_key: u8) -> bool {
    if pku_key > MAX_PKU_KEY {
        return false;
    }
    let pair_mask = 0b11u32 << ((pku_key as u32) * 2);
    (pkru & pair_mask) == 0
}

/// Returns `true` iff `pkru` enforces strictly read-only (`AD == 0 && WD == 1`) access
/// for `pku_key` in `1..=15`.
#[inline]
pub const fn pkru_is_read_only(pkru: u32, pku_key: u8) -> bool {
    if pku_key < MIN_PKU_KEY || pku_key > MAX_PKU_KEY {
        return false;
    }
    let shift = (pku_key as u32) * 2;
    ((pkru >> shift) & 0b11) == 0b10
}

#[inline]
const fn align_up_page(bytes: usize) -> Option<usize> {
    let mask = PAGE_SIZE - 1;
    match bytes.checked_add(mask) {
        Some(v) => Some(v & !mask),
        None => None,
    }
}

/// Errors produced by [`MediaArenaBank`] configuration, sealing, leasing, and reclamation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ArenaError {
    /// PKU key outside `1..=15`.
    InvalidPkuKey(u8),
    /// Capability slot exceeded [`MAX_CAP_SLOT`].
    InvalidCapSlot(u16),
    /// `GLOBAL_VAS` base virtual address was zero, not 4 KiB page-aligned, or overflowed `u64`.
    InvalidBaseAddress(u64),
    /// Slot count outside `2..=64`.
    InvalidSlotCount(usize),
    /// Slot capacity was zero or exceeded [`MAX_SLOT_BYTES`].
    InvalidSlotCapacity(usize),
    /// Payload length exceeded the slot's capacity or failed alignment/format bounds.
    PayloadTooLarge { needed: usize, capacity: usize },
    /// Slot index out of bounds for this bank.
    InvalidSlotIndex(usize),
    /// Bank has not published any sealed frame/stem yet.
    NoPublishedSlot,
    /// Target slot is not currently sealed read-only.
    SlotNotSealed,
    /// Every slot in the bank currently has active reader leases and cannot be reclaimed.
    AllSlotsLeased,
    /// Requested slot still has active reader leases (`count > 0`) and cannot be reclaimed.
    ReadersStillActive(u32),
    /// Reader lease count would overflow `u32::MAX`.
    TooManyReaders,
    /// Seqlock indicated an in-flight writer update (`odd` counter or changed across read).
    SeqlockContended,
    /// Descriptor PKRU mask failed the strictly read-only (`AD=0, WD=1`) check.
    UnsafePkruMask(u32),
    /// IEEE 802.3 CRC-32 mismatch (payload corruption or tampering).
    CrcMismatch { expected: u32, actual: u32 },
    /// Descriptor wire bytes had bad magic, invalid kind, or invalid metadata.
    CorruptDescriptor,
    /// Bank has been revoked; no further writes or reader leases are permitted.
    Revoked,
    /// Consumer observed an epoch that is not strictly newer than its last consumed epoch.
    StaleEpoch { last_seen: u64, found: u64 },
}

/// Payload format stored inside a [`MediaArenaBank`] slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum MediaSlotKind {
    /// Packed 32-bit `RGBA8` video frame (`4 bytes/pixel`).
    VideoRgba8 = 1,
    /// Planar 8-bit `YUV420p8` video frame (`1.5 bytes/pixel`).
    VideoYuv420p8 = 2,
    /// Wide-gamut HDR10 `RGBA16F` video frame (`8 bytes/pixel`).
    VideoRgba16F = 3,
    /// `SXST` interleaved stereo signed 16-bit PCM stem (`[i16; 2]` = 4 bytes/frame, 48 kHz default).
    AudioStemS16Stereo = 4,
    /// `SXST` interleaved stereo 32-bit float PCM stem (`[f32; 2]` = 8 bytes/frame).
    AudioStemF32Stereo = 5,
    /// `SXST` binary manifest / metadata record.
    SxstManifest = 6,
}

impl MediaSlotKind {
    /// Decodes a wire discriminant into a [`MediaSlotKind`].
    pub const fn from_u8(v: u8) -> Result<Self, ArenaError> {
        match v {
            1 => Ok(Self::VideoRgba8),
            2 => Ok(Self::VideoYuv420p8),
            3 => Ok(Self::VideoRgba16F),
            4 => Ok(Self::AudioStemS16Stereo),
            5 => Ok(Self::AudioStemF32Stereo),
            6 => Ok(Self::SxstManifest),
            _ => Err(ArenaError::CorruptDescriptor),
        }
    }

    /// Returns `true` if this kind represents an `SXST` audio stem payload.
    #[inline]
    pub const fn is_audio_stem(self) -> bool {
        matches!(
            self,
            Self::AudioStemS16Stereo | Self::AudioStemF32Stereo | Self::SxstManifest
        )
    }

    /// Returns `true` if this kind represents a video frame payload.
    #[inline]
    pub const fn is_video(self) -> bool {
        matches!(self, Self::VideoRgba8 | Self::VideoYuv420p8 | Self::VideoRgba16F)
    }
}

/// Semantic `SXST` audio stem role exchanged between Splicy and Moan.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum StemRole {
    Dialogue = 0,
    Music = 1,
    Sfx = 2,
    Ambience = 3,
    Voiceover = 4,
    Master = 5,
}

impl StemRole {
    pub const fn from_u8(v: u8) -> Result<Self, ArenaError> {
        match v {
            0 => Ok(Self::Dialogue),
            1 => Ok(Self::Music),
            2 => Ok(Self::Sfx),
            3 => Ok(Self::Ambience),
            4 => Ok(Self::Voiceover),
            5 => Ok(Self::Master),
            _ => Err(ArenaError::CorruptDescriptor),
        }
    }
}

/// Metadata describing a video frame published into a [`MediaArenaBank`] slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VideoFrameMeta {
    pub kind: MediaSlotKind,
    pub width: u32,
    pub height: u32,
    pub pts_us: Micros,
}

/// Metadata describing an `SXST` audio stem published into a [`MediaArenaBank`] slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SxstStemMeta {
    pub kind: MediaSlotKind,
    pub sample_rate_hz: u32,
    pub channels: u8,
    pub role: StemRole,
    pub flags: u8,
    pub pts_us: Micros,
}

impl SxstStemMeta {
    /// Packs `channels`, `role`, and `flags` into `MediaSlotDescriptor::param1`.
    #[inline]
    pub const fn pack_param1(self) -> u32 {
        ((self.channels as u32) << 16) | ((self.flags as u32) << 8) | (self.role as u32)
    }

    /// Unpacks `(channels, role, flags)` from `MediaSlotDescriptor::param1`.
    pub const fn unpack_param1(param1: u32) -> Result<(u8, StemRole, u8), ArenaError> {
        let channels = ((param1 >> 16) & 0xFF) as u8;
        let flags = ((param1 >> 8) & 0xFF) as u8;
        match StemRole::from_u8((param1 & 0xFF) as u8) {
            Ok(role) => Ok((channels, role, flags)),
            Err(e) => Err(e),
        }
    }
}

/// Lifecycle state of an individual arena slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum SlotState {
    /// Slot is free and ready to be acquired by the producer.
    Free = 0,
    /// Producer currently holds exclusive write access (slot seqlock is odd).
    Writing = 1,
    /// Slot is RO-sealed (`WD=1, AD=0`), CRC-32 signed, and readable by consumers.
    SealedReadOnly = 2,
    /// Slot has been revoked and can no longer be leased.
    Revoked = 3,
}

/// 64-byte cache-line-aligned bank control header carrying the atomic seqlock and epoch.
///
/// Suitable for sharing across protection domains in `GLOBAL_VAS` (producer writes via
/// owner RW key; consumers read via RO PKU key with seqlock verification).
#[repr(C, align(64))]
pub struct MediaBankHeader {
    pub magic: u32,
    pub version: u16,
    pub slot_count: u16,
    /// Even = quiescent snapshot, odd = active slot/epoch flip in progress.
    pub seqlock: AtomicU32,
    /// Index of the most recently published RO-sealed slot, or [`NO_ACTIVE_SLOT`].
    pub active_slot: AtomicU32,
    /// Monotonic publication epoch (wraps cleanly via modular [`epoch_after`]).
    pub epoch: AtomicU64,
    /// Total publications committed on this bank.
    pub published_count: AtomicU64,
    /// 4 KiB-aligned `GLOBAL_VAS` base virtual address of slot 0.
    pub base_va: u64,
    /// Producer protection domain ID.
    pub owner_pd: u32,
    /// Authorized consumer protection domain ID (`0` = any domain with RO cap).
    pub consumer_pd: u32,
    /// Strictly read-only (`AD=0, WD=1`) PKRU mask for `pku_key`.
    pub reader_pkru_mask: u32,
    /// Hardware PKU key (`1..=15`) protecting this bank's backing pages.
    pub pku_key: u8,
    /// Bank feature flags.
    pub flags: u8,
    /// SexOS capability slot index (`< 1024`).
    pub cap_slot: u16,
    /// Non-zero once the bank has been revoked.
    pub revoked: AtomicU32,
    /// 4 KiB-aligned stride between consecutive slots in `GLOBAL_VAS`.
    pub slot_stride_bytes: u32,
}

const _: () = assert!(size_of::<MediaBankHeader>() == CACHE_LINE_BYTES);
const _: () = assert!(align_of::<MediaBankHeader>() == CACHE_LINE_BYTES);

/// Atomic snapshot captured from [`MediaBankHeader`] via the seqlock read protocol.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BankSnapshot {
    pub active_slot: u32,
    pub epoch: u64,
    pub published_count: u64,
    pub seqlock: u32,
    pub revoked: bool,
}

impl MediaBankHeader {
    /// Creates a new initialized bank header positioned at `initial_epoch`.
    pub fn new(
        base_va: u64,
        slot_count: u16,
        slot_stride_bytes: u32,
        owner_pd: u32,
        consumer_pd: u32,
        pku_key: u8,
        cap_slot: u16,
        initial_epoch: u64,
    ) -> Result<Self, ArenaError> {
        let reader_mask = reader_pkru_mask(pku_key)?;
        if cap_slot > MAX_CAP_SLOT {
            return Err(ArenaError::InvalidCapSlot(cap_slot));
        }
        Ok(Self {
            magic: MEDIA_BANK_MAGIC,
            version: MEDIA_ARENA_VERSION,
            slot_count,
            seqlock: AtomicU32::new(0),
            active_slot: AtomicU32::new(NO_ACTIVE_SLOT),
            epoch: AtomicU64::new(initial_epoch),
            published_count: AtomicU64::new(0),
            base_va,
            owner_pd,
            consumer_pd,
            reader_pkru_mask: reader_mask,
            pku_key,
            flags: SXST_FLAG_RO_SEALED,
            cap_slot,
            revoked: AtomicU32::new(0),
            slot_stride_bytes,
        })
    }

    /// Atomically publishes a new active slot and advances the epoch under the seqlock.
    ///
    /// Returns `(new_epoch, stable_even_seqlock)`.
    pub fn flip_active_slot(&self, slot_index: u32) -> Result<(u64, u32), ArenaError> {
        if self.revoked.load(Ordering::Acquire) != 0 {
            return Err(ArenaError::Revoked);
        }
        // Enter write critical section: even -> odd (wrapping preserves parity).
        let _odd = self.seqlock.fetch_add(1, Ordering::AcqRel);
        let next_epoch = self.epoch.load(Ordering::Relaxed).wrapping_add(1);
        self.active_slot.store(slot_index, Ordering::Relaxed);
        self.epoch.store(next_epoch, Ordering::Relaxed);
        self.published_count.fetch_add(1, Ordering::Relaxed);
        // Exit write critical section: odd -> even.
        let prev_odd = self.seqlock.fetch_add(1, Ordering::Release);
        let stable_even = prev_odd.wrapping_add(1);
        Ok((next_epoch, stable_even))
    }

    /// Performs a single non-blocking seqlock read attempt.
    pub fn try_snapshot(&self) -> Result<BankSnapshot, ArenaError> {
        let seq1 = self.seqlock.load(Ordering::Acquire);
        if (seq1 & 1) != 0 {
            return Err(ArenaError::SeqlockContended);
        }
        let active_slot = self.active_slot.load(Ordering::Relaxed);
        let epoch = self.epoch.load(Ordering::Relaxed);
        let published_count = self.published_count.load(Ordering::Relaxed);
        let revoked = self.revoked.load(Ordering::Relaxed) != 0;
        core::sync::atomic::fence(Ordering::Acquire);
        let seq2 = self.seqlock.load(Ordering::Relaxed);
        if seq1 != seq2 {
            return Err(ArenaError::SeqlockContended);
        }
        Ok(BankSnapshot {
            active_slot,
            epoch,
            published_count,
            seqlock: seq1,
            revoked,
        })
    }

    /// Reads a consistent snapshot, retrying up to `max_retries` times on seqlock contention.
    /// Returns `(snapshot, retries_used)`.
    pub fn snapshot_with_retry(&self, max_retries: usize) -> Result<(BankSnapshot, usize), ArenaError> {
        for attempt in 0..=max_retries {
            match self.try_snapshot() {
                Ok(snap) => return Ok((snap, attempt)),
                Err(ArenaError::SeqlockContended) => core::hint::spin_loop(),
                Err(e) => return Err(e),
            }
        }
        Err(ArenaError::SeqlockContended)
    }

    /// Marks the bank header revoked under the seqlock.
    pub fn mark_revoked(&self) {
        let _ = self.seqlock.fetch_add(1, Ordering::AcqRel);
        self.revoked.store(1, Ordering::Relaxed);
        let _ = self.seqlock.fetch_add(1, Ordering::Release);
    }

    /// Sets the seqlock counter to an explicit even value (for wraparound verification).
    pub fn set_seqlock_even(&self, even_val: u32) -> Result<(), ArenaError> {
        if (even_val & 1) != 0 {
            return Err(ArenaError::SeqlockContended);
        }
        self.seqlock.store(even_val, Ordering::Release);
        Ok(())
    }
}

/// 64-byte cache-line-aligned descriptor for one zero-copy video frame or `SXST` audio stem slot.
///
/// Wire layout matches `moan_core::stem_arena` so Splicy and Moan can pass raw 64-byte
/// descriptors over `PDX_CALL` or `SexMediaRing` without serialization overhead.
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MediaSlotDescriptor {
    /// [`MEDIA_SLOT_MAGIC`] (`"SXMA"`) for video frames or [`SXST_SLOT_MAGIC`] (`"SXST"`) for stems.
    pub magic: u32,
    /// Slot index within the owning [`MediaArenaBank`].
    pub slot_index: u16,
    /// Wire discriminant of [`MediaSlotKind`].
    pub media_kind: u8,
    /// Hardware PKU protection key (`1..=15`).
    pub pku_key: u8,
    /// Non-zero 4 KiB-aligned `GLOBAL_VAS` virtual address of the slot payload.
    pub buffer_va: u64,
    /// Publication epoch of this slot.
    pub epoch: u64,
    /// Presentation timestamp in timeline [`Micros`].
    pub pts_us: Micros,
    /// Active payload byte length (`<= capacity_bytes`).
    pub payload_bytes: u32,
    /// Total allocated slot capacity in bytes.
    pub capacity_bytes: u32,
    /// IEEE 802.3 CRC-32 checksum over `&payload[..payload_bytes]`.
    pub crc32: u32,
    /// Strictly read-only (`AD=0, WD=1`) PKRU mask for `pku_key`.
    pub reader_pkru_mask: u32,
    /// Even seqlock value at the moment this slot was sealed.
    pub seqlock: u32,
    /// Producer protection domain ID.
    pub owner_pd: u32,
    /// Video width (pixels) or audio stem sample rate (Hz, e.g. `48_000`).
    pub param0: u32,
    /// Video height (pixels) or packed stem `(channels << 16 | flags << 8 | role)`.
    pub param1: u32,
}

const _: () = assert!(size_of::<MediaSlotDescriptor>() == CACHE_LINE_BYTES);
const _: () = assert!(align_of::<MediaSlotDescriptor>() == CACHE_LINE_BYTES);

impl MediaSlotDescriptor {
    /// Encodes the descriptor into a canonical 64-byte little-endian wire image.
    pub fn to_wire_bytes(&self) -> [u8; CACHE_LINE_BYTES] {
        let mut out = [0u8; CACHE_LINE_BYTES];
        out[0..4].copy_from_slice(&self.magic.to_le_bytes());
        out[4..6].copy_from_slice(&self.slot_index.to_le_bytes());
        out[6] = self.media_kind;
        out[7] = self.pku_key;
        out[8..16].copy_from_slice(&self.buffer_va.to_le_bytes());
        out[16..24].copy_from_slice(&self.epoch.to_le_bytes());
        out[24..32].copy_from_slice(&self.pts_us.to_le_bytes());
        out[32..36].copy_from_slice(&self.payload_bytes.to_le_bytes());
        out[36..40].copy_from_slice(&self.capacity_bytes.to_le_bytes());
        out[40..44].copy_from_slice(&self.crc32.to_le_bytes());
        out[44..48].copy_from_slice(&self.reader_pkru_mask.to_le_bytes());
        out[48..52].copy_from_slice(&self.seqlock.to_le_bytes());
        out[52..56].copy_from_slice(&self.owner_pd.to_le_bytes());
        out[56..60].copy_from_slice(&self.param0.to_le_bytes());
        out[60..64].copy_from_slice(&self.param1.to_le_bytes());
        out
    }

    /// Decodes and validates a 64-byte wire descriptor (checking magic, kind, PKU key,
    /// strictly read-only PKRU mask, even seqlock, and address/length invariants).
    pub fn from_wire_bytes(raw: &[u8; CACHE_LINE_BYTES]) -> Result<Self, ArenaError> {
        let magic = u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]);
        if magic != MEDIA_SLOT_MAGIC && magic != SXST_SLOT_MAGIC {
            return Err(ArenaError::CorruptDescriptor);
        }
        let slot_index = u16::from_le_bytes([raw[4], raw[5]]);
        let media_kind = raw[6];
        let kind = MediaSlotKind::from_u8(media_kind)?;
        if kind.is_audio_stem() && magic != SXST_SLOT_MAGIC {
            return Err(ArenaError::CorruptDescriptor);
        }
        if kind.is_video() && magic != MEDIA_SLOT_MAGIC {
            return Err(ArenaError::CorruptDescriptor);
        }
        let pku_key = validate_pku_key(raw[7])?;
        let buffer_va = u64::from_le_bytes([
            raw[8], raw[9], raw[10], raw[11], raw[12], raw[13], raw[14], raw[15],
        ]);
        if buffer_va == 0 || (buffer_va as usize) % PAGE_SIZE != 0 {
            return Err(ArenaError::InvalidBaseAddress(buffer_va));
        }
        let epoch = u64::from_le_bytes([
            raw[16], raw[17], raw[18], raw[19], raw[20], raw[21], raw[22], raw[23],
        ]);
        let pts_us = i64::from_le_bytes([
            raw[24], raw[25], raw[26], raw[27], raw[28], raw[29], raw[30], raw[31],
        ]);
        let payload_bytes = u32::from_le_bytes([raw[32], raw[33], raw[34], raw[35]]);
        let capacity_bytes = u32::from_le_bytes([raw[36], raw[37], raw[38], raw[39]]);
        if capacity_bytes == 0 || (capacity_bytes as usize) > MAX_SLOT_BYTES {
            return Err(ArenaError::InvalidSlotCapacity(capacity_bytes as usize));
        }
        if payload_bytes > capacity_bytes {
            return Err(ArenaError::PayloadTooLarge {
                needed: payload_bytes as usize,
                capacity: capacity_bytes as usize,
            });
        }
        let crc32 = u32::from_le_bytes([raw[40], raw[41], raw[42], raw[43]]);
        let mask = u32::from_le_bytes([raw[44], raw[45], raw[46], raw[47]]);
        if !pkru_is_read_only(mask, pku_key) || pkru_allows_write(mask, pku_key) {
            return Err(ArenaError::UnsafePkruMask(mask));
        }
        let seqlock = u32::from_le_bytes([raw[48], raw[49], raw[50], raw[51]]);
        if (seqlock & 1) != 0 {
            return Err(ArenaError::SeqlockContended);
        }
        let owner_pd = u32::from_le_bytes([raw[52], raw[53], raw[54], raw[55]]);
        let param0 = u32::from_le_bytes([raw[56], raw[57], raw[58], raw[59]]);
        let param1 = u32::from_le_bytes([raw[60], raw[61], raw[62], raw[63]]);

        Ok(Self {
            magic,
            slot_index,
            media_kind,
            pku_key,
            buffer_va,
            epoch,
            pts_us,
            payload_bytes,
            capacity_bytes,
            crc32,
            reader_pkru_mask: mask,
            seqlock,
            owner_pd,
            param0,
            param1,
        })
    }

    /// Returns the typed [`MediaSlotKind`].
    pub fn kind(&self) -> Result<MediaSlotKind, ArenaError> {
        MediaSlotKind::from_u8(self.media_kind)
    }

    /// Verifies `payload` length and IEEE 802.3 CRC-32 against this descriptor.
    pub fn verify_payload(&self, payload: &[u8]) -> Result<(), ArenaError> {
        let len = self.payload_bytes as usize;
        if payload.len() < len {
            return Err(ArenaError::PayloadTooLarge {
                needed: len,
                capacity: payload.len(),
            });
        }
        let actual = crc32_ieee(&payload[..len]);
        if actual != self.crc32 {
            return Err(ArenaError::CrcMismatch {
                expected: self.crc32,
                actual,
            });
        }
        Ok(())
    }
}

/// Configuration for creating a [`MediaArenaBank`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MediaArenaConfig {
    /// 4 KiB-aligned non-zero base virtual address in `GLOBAL_VAS`.
    pub base_va: u64,
    /// Number of rotating slots (`2..=64`).
    pub slot_count: usize,
    /// Capacity of each slot in bytes (`1..=64 MiB`).
    pub slot_capacity: usize,
    /// Producer protection domain ID (e.g., Splicy or Moan).
    pub owner_pd: u32,
    /// Authorized consumer protection domain ID (`0` = any authorized RO domain).
    pub consumer_pd: u32,
    /// Isolated hardware PKU key (`1..=15`).
    pub pku_key: u8,
    /// SexOS capability slot (`0..=1023`).
    pub cap_slot: u16,
    /// Initial epoch (normally `0`; configurable for wraparound testing).
    pub initial_epoch: u64,
}

impl MediaArenaConfig {
    /// Validates configuration invariants and returns the 4 KiB-aligned slot stride.
    pub fn validate(&self) -> Result<u32, ArenaError> {
        let _ = validate_pku_key(self.pku_key)?;
        if self.cap_slot > MAX_CAP_SLOT {
            return Err(ArenaError::InvalidCapSlot(self.cap_slot));
        }
        if self.slot_count < MIN_SLOTS || self.slot_count > MAX_SLOTS {
            return Err(ArenaError::InvalidSlotCount(self.slot_count));
        }
        if self.slot_capacity == 0 || self.slot_capacity > MAX_SLOT_BYTES {
            return Err(ArenaError::InvalidSlotCapacity(self.slot_capacity));
        }
        if self.base_va == 0 || (self.base_va as usize) % PAGE_SIZE != 0 {
            return Err(ArenaError::InvalidBaseAddress(self.base_va));
        }
        let stride = align_up_page(self.slot_capacity)
            .ok_or(ArenaError::InvalidSlotCapacity(self.slot_capacity))?;
        let total = (stride as u64)
            .checked_mul(self.slot_count as u64)
            .ok_or(ArenaError::InvalidBaseAddress(self.base_va))?;
        self.base_va
            .checked_add(total)
            .ok_or(ArenaError::InvalidBaseAddress(self.base_va))?;
        Ok(stride as u32)
    }
}

struct MediaSlot {
    descriptor: MediaSlotDescriptor,
    state: SlotState,
    seqlock: AtomicU32,
    active_readers: Arc<AtomicU32>,
    payload: Arc<Vec<u8>>,
}

impl MediaSlot {
    fn new(
        slot_index: u16,
        buffer_va: u64,
        slot_capacity: usize,
        pku_key: u8,
        owner_pd: u32,
        reader_mask: u32,
    ) -> Self {
        Self {
            descriptor: MediaSlotDescriptor {
                magic: MEDIA_SLOT_MAGIC,
                slot_index,
                media_kind: MediaSlotKind::VideoRgba8 as u8,
                pku_key,
                buffer_va,
                epoch: 0,
                pts_us: 0,
                payload_bytes: 0,
                capacity_bytes: slot_capacity as u32,
                crc32: 0,
                reader_pkru_mask: reader_mask,
                seqlock: 0,
                owner_pd,
                param0: 0,
                param1: 0,
            },
            state: SlotState::Free,
            seqlock: AtomicU32::new(0),
            active_readers: Arc::new(AtomicU32::new(0)),
            payload: Arc::new(vec![0u8; slot_capacity]),
        }
    }

    #[inline]
    fn active_holder_count(&self) -> u32 {
        let leases = self.active_readers.load(Ordering::Acquire);
        let arc_extra = Arc::strong_count(&self.payload).saturating_sub(1) as u32;
        leases.max(arc_extra)
    }
}

/// RAII read-only lease pointing directly into a sealed [`MediaArenaBank`] slot with **0 bytes copied**.
///
/// While this lease is alive, the backing slot cannot be reclaimed or overwritten by the producer.
/// Dropping the lease releases the reader reference atomically.
#[derive(Debug)]
pub struct MediaReaderLease {
    descriptor: MediaSlotDescriptor,
    payload: Arc<Vec<u8>>,
    active_readers: Arc<AtomicU32>,
}

impl MediaReaderLease {
    /// Zero-copy slice over the active sealed payload bytes.
    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        &self.payload[..self.descriptor.payload_bytes as usize]
    }

    /// Number of payload bytes copied when acquiring this lease (always `0`).
    #[inline]
    pub const fn bytes_copied(&self) -> usize {
        0
    }

    /// 64-byte cache-line-aligned descriptor for this sealed slot.
    #[inline]
    pub const fn descriptor(&self) -> &MediaSlotDescriptor {
        &self.descriptor
    }

    /// `GLOBAL_VAS` virtual address of this slot's payload.
    #[inline]
    pub const fn buffer_va(&self) -> u64 {
        self.descriptor.buffer_va
    }

    /// Publication epoch of this leased slot.
    #[inline]
    pub const fn epoch(&self) -> u64 {
        self.descriptor.epoch
    }

    /// Slot index within the bank.
    #[inline]
    pub const fn slot_index(&self) -> usize {
        self.descriptor.slot_index as usize
    }

    /// Re-verifies the IEEE 802.3 CRC-32 checksum over the leased payload bytes.
    pub fn verify_integrity(&self) -> Result<(), ArenaError> {
        self.descriptor.verify_payload(self.as_bytes())
    }

    /// Returns a cloned `Arc<Vec<u8>>` sharing the same zero-copy backing buffer.
    #[inline]
    pub fn backing_arc(&self) -> Arc<Vec<u8>> {
        Arc::clone(&self.payload)
    }

    /// Decodes the `i`-th little-endian `u32` pixel directly from a `VideoRgba8` slot (0 allocation).
    #[inline]
    pub fn pixel_u32(&self, pixel_index: usize) -> Option<u32> {
        let byte_offset = pixel_index.checked_mul(4)?;
        let bytes = self.as_bytes();
        let slice = bytes.get(byte_offset..byte_offset + 4)?;
        Some(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
    }

    /// Decodes the `i`-th stereo `[i16; 2]` PCM frame directly from an `AudioStemS16Stereo` slot.
    #[inline]
    pub fn audio_frame_s16(&self, frame_index: usize) -> Option<[i16; 2]> {
        let byte_offset = frame_index.checked_mul(4)?;
        let bytes = self.as_bytes();
        let slice = bytes.get(byte_offset..byte_offset + 4)?;
        let l = i16::from_le_bytes([slice[0], slice[1]]);
        let r = i16::from_le_bytes([slice[2], slice[3]]);
        Some([l, r])
    }
}

impl Drop for MediaReaderLease {
    fn drop(&mut self) {
        self.active_readers.fetch_sub(1, Ordering::Release);
    }
}

/// Reservation token for an in-place zero-copy write into a single arena slot.
///
/// Created by [`MediaArenaBank::begin_write_slot`]. While active, the slot's seqlock is odd
/// (`SlotState::Writing`), preventing concurrent readers from leasing it until
/// [`MediaArenaBank::commit_write_slot`] seals it read-only (`WD=1, AD=0`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WriteReservation {
    pub slot_index: usize,
    pub buffer_va: u64,
    pub capacity_bytes: usize,
}

/// Multi-buffered, zero-copy `GLOBAL_VAS` media arena bank for Splicy <-> Moan handoff.
pub struct MediaArenaBank {
    header: MediaBankHeader,
    slots: Vec<MediaSlot>,
    slot_capacity: usize,
    next_write_hint: usize,
}

impl MediaArenaBank {
    /// Allocates and initializes a new multi-buffered [`MediaArenaBank`].
    pub fn new(config: MediaArenaConfig) -> Result<Self, ArenaError> {
        let stride = config.validate()?;
        let reader_mask = reader_pkru_mask(config.pku_key)?;
        let header = MediaBankHeader::new(
            config.base_va,
            config.slot_count as u16,
            stride,
            config.owner_pd,
            config.consumer_pd,
            config.pku_key,
            config.cap_slot,
            config.initial_epoch,
        )?;
        let mut slots = Vec::with_capacity(config.slot_count);
        for idx in 0..config.slot_count {
            let va = config.base_va + (idx as u64) * (stride as u64);
            slots.push(MediaSlot::new(
                idx as u16,
                va,
                config.slot_capacity,
                config.pku_key,
                config.owner_pd,
                reader_mask,
            ));
        }
        Ok(Self {
            header,
            slots,
            slot_capacity: config.slot_capacity,
            next_write_hint: 0,
        })
    }

    /// Returns the 64-byte cache-line-aligned bank header.
    #[inline]
    pub fn header(&self) -> &MediaBankHeader {
        &self.header
    }

    /// Number of slots in this bank.
    #[inline]
    pub fn slot_count(&self) -> usize {
        self.slots.len()
    }

    /// Byte capacity of each slot.
    #[inline]
    pub fn slot_capacity(&self) -> usize {
        self.slot_capacity
    }

    /// Returns the `GLOBAL_VAS` virtual address assigned to `slot_index`.
    pub fn slot_va(&self, slot_index: usize) -> Result<u64, ArenaError> {
        self.slots
            .get(slot_index)
            .map(|s| s.descriptor.buffer_va)
            .ok_or(ArenaError::InvalidSlotIndex(slot_index))
    }

    /// Returns the current host backing pointer for `slot_index` (useful in tests to assert
    /// pointer identity / zero-copy handoff).
    pub fn slot_backing_ptr(&self, slot_index: usize) -> Result<*const u8, ArenaError> {
        self.slots
            .get(slot_index)
            .map(|s| s.payload.as_ptr())
            .ok_or(ArenaError::InvalidSlotIndex(slot_index))
    }

    /// Current lifecycle state of `slot_index`.
    pub fn slot_state(&self, slot_index: usize) -> Result<SlotState, ArenaError> {
        self.slots
            .get(slot_index)
            .map(|s| s.state)
            .ok_or(ArenaError::InvalidSlotIndex(slot_index))
    }

    /// Active reader lease count for `slot_index`.
    pub fn active_readers(&self, slot_index: usize) -> Result<u32, ArenaError> {
        self.slots
            .get(slot_index)
            .map(|s| s.active_holder_count())
            .ok_or(ArenaError::InvalidSlotIndex(slot_index))
    }

    /// Returns the most recently published epoch, or `None` if nothing has been published.
    pub fn current_epoch(&self) -> Option<u64> {
        if self.header.published_count.load(Ordering::Acquire) == 0 {
            None
        } else {
            Some(self.header.epoch.load(Ordering::Acquire))
        }
    }

    /// Attempts to explicitly reclaim `slot_index` back to [`SlotState::Free`].
    ///
    /// Fails closed with [`ArenaError::ReadersStillActive`] if any [`MediaReaderLease`]
    /// still references this slot.
    pub fn reclaim_slot(&mut self, slot_index: usize) -> Result<(), ArenaError> {
        if self.header.revoked.load(Ordering::Acquire) != 0 {
            return Err(ArenaError::Revoked);
        }
        let slot = self
            .slots
            .get_mut(slot_index)
            .ok_or(ArenaError::InvalidSlotIndex(slot_index))?;
        let holders = slot.active_holder_count();
        if holders > 0 {
            return Err(ArenaError::ReadersStillActive(holders));
        }
        if slot.state == SlotState::Writing {
            return Err(ArenaError::SeqlockContended);
        }
        // Clear active_slot pointer if reclaiming the currently published front slot.
        if self.header.active_slot.load(Ordering::Acquire) == slot_index as u32 {
            let _ = self.header.seqlock.fetch_add(1, Ordering::AcqRel);
            self.header
                .active_slot
                .store(NO_ACTIVE_SLOT, Ordering::Relaxed);
            let _ = self.header.seqlock.fetch_add(1, Ordering::Release);
        }
        slot.state = SlotState::Free;
        Ok(())
    }

    /// Selects a reclaimable slot with `0` active reader leases and transitions it to
    /// [`SlotState::Writing`] (setting its per-slot seqlock to an odd value).
    ///
    /// Preference order:
    /// 1. Any [`SlotState::Free`] slot.
    /// 2. Any non-active [`SlotState::SealedReadOnly`] slot with `active_readers == 0`.
    /// 3. The active slot only if it has `active_readers == 0` and no other slot is free.
    pub fn begin_write_slot(&mut self) -> Result<WriteReservation, ArenaError> {
        if self.header.revoked.load(Ordering::Acquire) != 0 {
            return Err(ArenaError::Revoked);
        }
        let active = self.header.active_slot.load(Ordering::Acquire);
        let n = self.slots.len();

        let pick = self.find_candidate_slot(n, active)?;
        let slot = &mut self.slots[pick];

        // Double-check exclusive backing ownership before transitioning.
        let holders = slot.active_holder_count();
        if holders > 0 {
            return Err(ArenaError::ReadersStillActive(holders));
        }
        if Arc::get_mut(&mut slot.payload).is_none() {
            return Err(ArenaError::ReadersStillActive(1));
        }

        // Bump slot seqlock even -> odd to signal write in progress.
        let _odd = slot.seqlock.fetch_add(1, Ordering::AcqRel);
        slot.state = SlotState::Writing;
        self.next_write_hint = (pick + 1) % n;

        Ok(WriteReservation {
            slot_index: pick,
            buffer_va: slot.descriptor.buffer_va,
            capacity_bytes: self.slot_capacity,
        })
    }

    fn find_candidate_slot(&self, n: usize, active: u32) -> Result<usize, ArenaError> {
        // Pass 1: Free slots (never actively leased).
        for offset in 0..n {
            let idx = (self.next_write_hint + offset) % n;
            let s = &self.slots[idx];
            if s.state == SlotState::Free && s.active_holder_count() == 0 {
                return Ok(idx);
            }
        }
        // Pass 2: Non-active sealed slots with zero readers.
        for offset in 0..n {
            let idx = (self.next_write_hint + offset) % n;
            if idx as u32 == active {
                continue;
            }
            let s = &self.slots[idx];
            if s.state == SlotState::SealedReadOnly && s.active_holder_count() == 0 {
                return Ok(idx);
            }
        }
        // Pass 3: Active slot if unleased (e.g., all other slots are held by older readers).
        if (active as usize) < n {
            let idx = active as usize;
            let s = &self.slots[idx];
            if s.state == SlotState::SealedReadOnly && s.active_holder_count() == 0 {
                return Ok(idx);
            }
        }
        Err(ArenaError::AllSlotsLeased)
    }

    /// Provides mutable in-place access to a reserved slot's backing buffer (`0` copies).
    pub fn write_buffer_mut(&mut self, res: WriteReservation) -> Result<&mut [u8], ArenaError> {
        let slot = self
            .slots
            .get_mut(res.slot_index)
            .ok_or(ArenaError::InvalidSlotIndex(res.slot_index))?;
        if slot.state != SlotState::Writing {
            return Err(ArenaError::SeqlockContended);
        }
        Arc::get_mut(&mut slot.payload)
            .map(|v| v.as_mut_slice())
            .ok_or(ArenaError::ReadersStillActive(1))
    }

    /// Aborts an in-progress write reservation and returns the slot to [`SlotState::Free`],
    /// restoring its seqlock to even parity.
    pub fn abort_write_slot(&mut self, res: WriteReservation) -> Result<(), ArenaError> {
        let slot = self
            .slots
            .get_mut(res.slot_index)
            .ok_or(ArenaError::InvalidSlotIndex(res.slot_index))?;
        if slot.state != SlotState::Writing {
            return Err(ArenaError::SeqlockContended);
        }
        slot.state = SlotState::Free;
        let _ = slot.seqlock.fetch_add(1, Ordering::Release);
        Ok(())
    }

    /// Seals a reserved slot read-only (`WD=1, AD=0`), signs it with IEEE 802.3 CRC-32,
    /// advances the epoch, and flips [`MediaBankHeader::active_slot`] atomically under seqlock.
    pub fn commit_write_slot(
        &mut self,
        res: WriteReservation,
        payload_bytes: usize,
        kind: MediaSlotKind,
        pts_us: Micros,
        param0: u32,
        param1: u32,
    ) -> Result<MediaSlotDescriptor, ArenaError> {
        if self.header.revoked.load(Ordering::Acquire) != 0 {
            return Err(ArenaError::Revoked);
        }
        if payload_bytes > self.slot_capacity {
            return Err(ArenaError::PayloadTooLarge {
                needed: payload_bytes,
                capacity: self.slot_capacity,
            });
        }
        let reader_mask = self.header.reader_pkru_mask;
        let pku_key = self.header.pku_key;
        if !pkru_is_read_only(reader_mask, pku_key) {
            return Err(ArenaError::UnsafePkruMask(reader_mask));
        }

        let slot = self
            .slots
            .get_mut(res.slot_index)
            .ok_or(ArenaError::InvalidSlotIndex(res.slot_index))?;
        if slot.state != SlotState::Writing {
            return Err(ArenaError::SeqlockContended);
        }

        let crc32 = crc32_ieee(&slot.payload[..payload_bytes]);
        let magic = if kind.is_audio_stem() {
            SXST_SLOT_MAGIC
        } else {
            MEDIA_SLOT_MAGIC
        };

        // Flip bank header seqlock + epoch + active_slot.
        let (new_epoch, _bank_seq) = self.header.flip_active_slot(res.slot_index as u32)?;

        // Complete per-slot descriptor & release slot seqlock (odd -> even).
        let prev_odd = slot.seqlock.load(Ordering::Relaxed);
        let next_even = prev_odd.wrapping_add(1);
        slot.descriptor = MediaSlotDescriptor {
            magic,
            slot_index: res.slot_index as u16,
            media_kind: kind as u8,
            pku_key,
            buffer_va: res.buffer_va,
            epoch: new_epoch,
            pts_us,
            payload_bytes: payload_bytes as u32,
            capacity_bytes: self.slot_capacity as u32,
            crc32,
            reader_pkru_mask: reader_mask,
            seqlock: next_even,
            owner_pd: self.header.owner_pd,
            param0,
            param1,
        };
        slot.state = SlotState::SealedReadOnly;
        slot.seqlock.store(next_even, Ordering::Release);

        Ok(slot.descriptor)
    }

    /// Publishes a video frame in place by invoking `writer(&mut [u8]) -> Result<usize, E>`
    /// directly on the pre-allocated arena slot buffer (`0` intermediate copies).
    pub fn publish_video_frame_in_place<F, E>(
        &mut self,
        meta: VideoFrameMeta,
        writer: F,
    ) -> Result<MediaSlotDescriptor, PublishError<E>>
    where
        F: FnOnce(&mut [u8]) -> Result<usize, E>,
    {
        if !meta.kind.is_video() {
            return Err(PublishError::Arena(ArenaError::CorruptDescriptor));
        }
        let res = self.begin_write_slot().map_err(PublishError::Arena)?;
        let write_result = {
            let buf = self.write_buffer_mut(res).map_err(PublishError::Arena)?;
            writer(buf)
        };
        match write_result {
            Ok(written) => self
                .commit_write_slot(res, written, meta.kind, meta.pts_us, meta.width, meta.height)
                .map_err(PublishError::Arena),
            Err(e) => {
                let _ = self.abort_write_slot(res);
                Err(PublishError::Writer(e))
            }
        }
    }

    /// Publishes an `SXST` audio stem in place by invoking `writer(&mut [u8]) -> Result<usize, E>`
    /// directly on the pre-allocated arena slot buffer (`0` temp files, `0` intermediate copies).
    pub fn publish_audio_stem_in_place<F, E>(
        &mut self,
        meta: SxstStemMeta,
        writer: F,
    ) -> Result<MediaSlotDescriptor, PublishError<E>>
    where
        F: FnOnce(&mut [u8]) -> Result<usize, E>,
    {
        if !meta.kind.is_audio_stem() {
            return Err(PublishError::Arena(ArenaError::CorruptDescriptor));
        }
        let res = self.begin_write_slot().map_err(PublishError::Arena)?;
        let write_result = {
            let buf = self.write_buffer_mut(res).map_err(PublishError::Arena)?;
            writer(buf)
        };
        match write_result {
            Ok(written) => self
                .commit_write_slot(
                    res,
                    written,
                    meta.kind,
                    meta.pts_us,
                    meta.sample_rate_hz,
                    meta.pack_param1(),
                )
                .map_err(PublishError::Arena),
            Err(e) => {
                let _ = self.abort_write_slot(res);
                Err(PublishError::Writer(e))
            }
        }
    }

    /// Acquires a zero-copy RO-sealed [`MediaReaderLease`] for the latest published slot.
    ///
    /// Performs seqlock snapshot validation, strictly RO PKRU validation (`WD=1, AD=0`),
    /// active reader registration, and IEEE 802.3 CRC-32 verification.
    pub fn acquire_latest(&self) -> Result<MediaReaderLease, ArenaError> {
        let (snap, _retries) = self.header.snapshot_with_retry(16)?;
        if snap.revoked {
            return Err(ArenaError::Revoked);
        }
        if snap.active_slot == NO_ACTIVE_SLOT || snap.published_count == 0 {
            return Err(ArenaError::NoPublishedSlot);
        }
        self.acquire_slot(snap.active_slot as usize)
    }

    /// Acquires a zero-copy RO-sealed [`MediaReaderLease`] for a specific `slot_index`.
    pub fn acquire_slot(&self, slot_index: usize) -> Result<MediaReaderLease, ArenaError> {
        if self.header.revoked.load(Ordering::Acquire) != 0 {
            return Err(ArenaError::Revoked);
        }
        let slot = self
            .slots
            .get(slot_index)
            .ok_or(ArenaError::InvalidSlotIndex(slot_index))?;

        let seq1 = slot.seqlock.load(Ordering::Acquire);
        if (seq1 & 1) != 0 {
            return Err(ArenaError::SeqlockContended);
        }
        if slot.state != SlotState::SealedReadOnly {
            return Err(ArenaError::SlotNotSealed);
        }

        let desc = slot.descriptor;
        if !pkru_is_read_only(desc.reader_pkru_mask, desc.pku_key)
            || pkru_allows_write(desc.reader_pkru_mask, desc.pku_key)
        {
            return Err(ArenaError::UnsafePkruMask(desc.reader_pkru_mask));
        }

        // Increment active reader count before validating seqlock stability so a concurrent
        // reclaim cannot sneak in.
        let mut cur = slot.active_readers.load(Ordering::Acquire);
        loop {
            let next = cur.checked_add(1).ok_or(ArenaError::TooManyReaders)?;
            match slot.active_readers.compare_exchange_weak(
                cur,
                next,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => break,
                Err(observed) => cur = observed,
            }
        }

        let seq2 = slot.seqlock.load(Ordering::Acquire);
        if seq1 != seq2 {
            slot.active_readers.fetch_sub(1, Ordering::Release);
            return Err(ArenaError::SeqlockContended);
        }

        // Clone Arc handle only (pointer bump, 0 payload bytes copied).
        let payload = Arc::clone(&slot.payload);
        if let Err(e) = desc.verify_payload(&payload[..desc.payload_bytes as usize]) {
            slot.active_readers.fetch_sub(1, Ordering::Release);
            return Err(e);
        }

        Ok(MediaReaderLease {
            descriptor: desc,
            payload,
            active_readers: Arc::clone(&slot.active_readers),
        })
    }

    /// Permanently revokes the bank, refusing all future writes and reader leases.
    ///
    /// Existing [`MediaReaderLease`] handles remain memory-safe until dropped, and
    /// [`Self::can_free_backing_memory`] reports when all leases have drained to `0`.
    pub fn revoke(&mut self) {
        self.header.mark_revoked();
        for slot in &mut self.slots {
            slot.state = SlotState::Revoked;
        }
    }

    /// Returns `true` iff the bank is revoked and every slot has `0` active reader leases.
    pub fn can_free_backing_memory(&self) -> bool {
        self.header.revoked.load(Ordering::Acquire) != 0
            && self.slots.iter().all(|s| s.active_holder_count() == 0)
    }

    /// Test-only helper to simulate single-bit memory corruption inside a sealed slot.
    #[cfg(test)]
    pub(crate) fn corrupt_slot_byte_for_test(&mut self, slot_index: usize, byte_index: usize) {
        let slot = &mut self.slots[slot_index];
        if let Some(buf) = Arc::get_mut(&mut slot.payload) {
            buf[byte_index] ^= 0x80;
        }
    }

    /// Test-only helper to forge an unsafe RW PKRU mask on a sealed slot descriptor.
    #[cfg(test)]
    pub(crate) fn forge_slot_pkru_for_test(&mut self, slot_index: usize, pkru_mask: u32) {
        self.slots[slot_index].descriptor.reader_pkru_mask = pkru_mask;
    }
}

/// Error returned by in-place publication helpers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PublishError<E> {
    Arena(ArenaError),
    Writer(E),
}

/// Monotonic consumer tracker that enforces wraparound-safe epoch progression across
/// `u64::MAX -> 0` and records zero-copy handoff telemetry.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MediaArenaConsumer {
    last_seen_epoch: Option<u64>,
    pub frames_consumed: u64,
    pub stems_consumed: u64,
    pub bytes_copied: u64,
}

impl MediaArenaConsumer {
    pub const fn new() -> Self {
        Self {
            last_seen_epoch: None,
            frames_consumed: 0,
            stems_consumed: 0,
            bytes_copied: 0,
        }
    }

    /// Last epoch accepted by this consumer.
    #[inline]
    pub const fn last_seen_epoch(&self) -> Option<u64> {
        self.last_seen_epoch
    }

    /// Acquires the latest sealed slot from `bank`, enforcing strict modular epoch
    /// monotonicity ([`epoch_after`]) even across `u64::MAX -> 0` wraparound.
    pub fn poll_next(&mut self, bank: &MediaArenaBank) -> Result<MediaReaderLease, ArenaError> {
        let lease = bank.acquire_latest()?;
        let epoch = lease.epoch();
        if let Some(prev) = self.last_seen_epoch {
            if !epoch_after(epoch, prev) {
                return Err(ArenaError::StaleEpoch {
                    last_seen: prev,
                    found: epoch,
                });
            }
        }
        self.last_seen_epoch = Some(epoch);
        match lease.descriptor().kind()? {
            k if k.is_video() => self.frames_consumed = self.frames_consumed.wrapping_add(1),
            _ => self.stems_consumed = self.stems_consumed.wrapping_add(1),
        }
        // `lease.bytes_copied()` is always 0.
        self.bytes_copied += lease.bytes_copied() as u64;
        Ok(lease)
    }
}

/// [`crate::export::Frames`] sink that publishes Splicy timeline frames directly into
/// a [`MediaArenaBank`] as RO-sealed `VideoRgba8` slots instead of writing temp files.
pub struct ArenaFrameSink<'a> {
    bank: &'a mut MediaArenaBank,
    width: u32,
    height: u32,
    last_descriptor: Option<MediaSlotDescriptor>,
}

impl<'a> ArenaFrameSink<'a> {
    pub fn new(bank: &'a mut MediaArenaBank, width: u32, height: u32) -> Self {
        Self {
            bank,
            width,
            height,
            last_descriptor: None,
        }
    }

    /// Returns the descriptor of the most recently published frame, if any.
    #[inline]
    pub const fn last_descriptor(&self) -> Option<MediaSlotDescriptor> {
        self.last_descriptor
    }
}

impl Frames for ArenaFrameSink<'_> {
    type Error = ArenaError;

    fn frame(&mut self, pixels: &[u32], at: Micros) -> Result<(), Self::Error> {
        let expected_pixels = (self.width as usize).saturating_mul(self.height as usize);
        let byte_len = pixels.len().saturating_mul(4);
        if pixels.len() != expected_pixels || byte_len > self.bank.slot_capacity() {
            return Err(ArenaError::PayloadTooLarge {
                needed: byte_len,
                capacity: self.bank.slot_capacity(),
            });
        }
        let meta = VideoFrameMeta {
            kind: MediaSlotKind::VideoRgba8,
            width: self.width,
            height: self.height,
            pts_us: at,
        };
        let desc = self
            .bank
            .publish_video_frame_in_place(meta, |buf| -> Result<usize, ()> {
                for (i, px) in pixels.iter().enumerate() {
                    let le = px.to_le_bytes();
                    let off = i * 4;
                    buf[off..off + 4].copy_from_slice(&le);
                }
                Ok(byte_len)
            })
            .map_err(|e| match e {
                PublishError::Arena(ae) => ae,
                PublishError::Writer(()) => ArenaError::CorruptDescriptor,
            })?;
        self.last_descriptor = Some(desc);
        Ok(())
    }
}

/// Exports timeline pictures directly into a zero-copy [`MediaArenaBank`] (`0` disk I/O).
pub fn export_pictures_to_arena<P: Pictures>(
    tl: &Timeline,
    range: Option<Range>,
    width: u32,
    height: u32,
    src: &mut P,
    bank: &mut MediaArenaBank,
) -> Result<u64, ExportError<P::Error, ArenaError>> {
    let pixels = (width as usize).saturating_mul(height as usize);
    let mut sink = ArenaFrameSink::new(bank, width, height);
    export_pictures(tl, range, pixels, src, &mut sink)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{MediaKind, Op, TrackKind};
    use std::sync::atomic::AtomicBool;
    use std::thread;

    fn test_config(slots: usize, capacity: usize) -> MediaArenaConfig {
        MediaArenaConfig {
            base_va: 0x0000_4000_0000_0000,
            slot_count: slots,
            slot_capacity: capacity,
            owner_pd: 12,   // Splicy PD
            consumer_pd: 13, // Moan PD
            pku_key: 5,
            cap_slot: 312,
            initial_epoch: 0,
        }
    }

    #[test]
    fn descriptor_and_header_are_exact_64b_cache_line_aligned() {
        assert_eq!(size_of::<MediaBankHeader>(), 64);
        assert_eq!(align_of::<MediaBankHeader>(), 64);
        assert_eq!(size_of::<MediaSlotDescriptor>(), 64);
        assert_eq!(align_of::<MediaSlotDescriptor>(), 64);
    }

    #[test]
    fn crc32_ieee_matches_standard_check_value() {
        assert_eq!(crc32_ieee(b"123456789"), 0xCBF4_3926);
        assert_eq!(crc32_ieee(&[]), 0x0000_0000);
    }

    #[test]
    fn pku_masks_enforce_strict_wd1_ad0_read_only() {
        assert_eq!(validate_pku_key(0), Err(ArenaError::InvalidPkuKey(0)));
        assert_eq!(validate_pku_key(16), Err(ArenaError::InvalidPkuKey(16)));

        for key in MIN_PKU_KEY..=MAX_PKU_KEY {
            let ro = reader_pkru_mask(key).unwrap();
            assert!(pkru_is_read_only(ro, key));
            assert!(pkru_allows_read(ro, key));
            assert!(!pkru_allows_write(ro, key));

            // Every other key must be completely denied (AD=1, WD=1).
            for other in 0..=MAX_PKU_KEY {
                if other != key {
                    assert!(!pkru_allows_read(ro, other));
                    assert!(!pkru_allows_write(ro, other));
                }
            }

            // Owner RW allows both read and write, and is NOT strictly read-only.
            let rw = owner_rw_pkru_mask(key).unwrap();
            assert!(pkru_allows_read(rw, key));
            assert!(pkru_allows_write(rw, key));
            assert!(!pkru_is_read_only(rw, key));

            // apply_reader_pkru strips write permission even if base had RW.
            let downgraded = apply_reader_pkru(rw, key).unwrap();
            assert!(pkru_is_read_only(downgraded, key));
            assert!(!pkru_allows_write(downgraded, key));

            // Revoked mask denies everything.
            assert!(!pkru_allows_read(revoked_pkru_mask(), key));
            assert!(!pkru_allows_write(revoked_pkru_mask(), key));
        }
    }

    #[test]
    fn config_validation_rejects_invalid_geometry() {
        let mut cfg = test_config(2, 4096);
        cfg.base_va = 0;
        assert!(matches!(MediaArenaBank::new(cfg), Err(ArenaError::InvalidBaseAddress(0))));

        let mut cfg = test_config(2, 4096);
        cfg.base_va = 0x1000_0040; // not 4 KiB page-aligned
        assert!(matches!(MediaArenaBank::new(cfg), Err(ArenaError::InvalidBaseAddress(_))));

        let cfg = test_config(1, 4096);
        assert_eq!(MediaArenaBank::new(cfg).err(), Some(ArenaError::InvalidSlotCount(1)));

        let cfg = test_config(65, 4096);
        assert_eq!(MediaArenaBank::new(cfg).err(), Some(ArenaError::InvalidSlotCount(65)));

        let cfg = test_config(2, 0);
        assert_eq!(MediaArenaBank::new(cfg).err(), Some(ArenaError::InvalidSlotCapacity(0)));

        let mut cfg = test_config(2, 4096);
        cfg.pku_key = 0;
        assert_eq!(MediaArenaBank::new(cfg).err(), Some(ArenaError::InvalidPkuKey(0)));

        let mut cfg = test_config(2, 4096);
        cfg.cap_slot = 1024;
        assert_eq!(MediaArenaBank::new(cfg).err(), Some(ArenaError::InvalidCapSlot(1024)));
    }

    #[test]
    fn zero_copy_video_frame_and_sxst_stem_handoff_pointer_identity() {
        let mut bank = MediaArenaBank::new(test_config(3, 8192)).unwrap();
        let mut consumer = MediaArenaConsumer::new();

        // 1. Publish a 16x8 RGBA8 video frame in place (512 bytes).
        let video_meta = VideoFrameMeta {
            kind: MediaSlotKind::VideoRgba8,
            width: 16,
            height: 8,
            pts_us: 33_333,
        };
        let vdesc = bank
            .publish_video_frame_in_place(video_meta, |buf| -> Result<usize, ()> {
                for px in 0..(16 * 8) {
                    let val: u32 = 0xFF00_0000 | (px as u32);
                    buf[px * 4..px * 4 + 4].copy_from_slice(&val.to_le_bytes());
                }
                Ok(16 * 8 * 4)
            })
            .unwrap();

        assert_eq!(vdesc.magic, MEDIA_SLOT_MAGIC);
        assert_eq!(vdesc.epoch, 1);
        assert!(pkru_is_read_only(vdesc.reader_pkru_mask, 5));

        let slot0_ptr = bank.slot_backing_ptr(vdesc.slot_index as usize).unwrap();
        let vlease = consumer.poll_next(&bank).unwrap();
        assert_eq!(vlease.bytes_copied(), 0);
        assert_eq!(vlease.as_bytes().as_ptr(), slot0_ptr); // True zero-copy pointer identity!
        assert_eq!(vlease.pixel_u32(42), Some(0xFF00_002A));
        assert_eq!(consumer.frames_consumed, 1);
        assert_eq!(consumer.bytes_copied, 0);

        // Round-trip 64-byte wire descriptor verbatim.
        let wire = vdesc.to_wire_bytes();
        let decoded = MediaSlotDescriptor::from_wire_bytes(&wire).unwrap();
        assert_eq!(decoded, vdesc);

        // 2. While video lease is still held on slot 0, publish an SXST stereo audio stem
        //    into slot 1 (128 frames @ 48 kHz = 512 bytes).
        let stem_meta = SxstStemMeta {
            kind: MediaSlotKind::AudioStemS16Stereo,
            sample_rate_hz: 48_000,
            channels: 2,
            role: StemRole::Dialogue,
            flags: SXST_FLAG_MASTERED | SXST_FLAG_LOUDNESS_NORMALIZED | SXST_FLAG_RO_SEALED,
            pts_us: 33_333,
        };
        let sdesc = bank
            .publish_audio_stem_in_place(stem_meta, |buf| -> Result<usize, ()> {
                for f in 0..128usize {
                    let l = (f as i16).wrapping_mul(100);
                    let r = -(l);
                    buf[f * 4..f * 4 + 2].copy_from_slice(&l.to_le_bytes());
                    buf[f * 4 + 2..f * 4 + 4].copy_from_slice(&r.to_le_bytes());
                }
                Ok(128 * 4)
            })
            .unwrap();

        assert_eq!(sdesc.magic, SXST_SLOT_MAGIC);
        assert_ne!(sdesc.slot_index, vdesc.slot_index);
        assert_eq!(sdesc.epoch, 2);

        let slot1_ptr = bank.slot_backing_ptr(sdesc.slot_index as usize).unwrap();
        let slease = consumer.poll_next(&bank).unwrap();
        assert_eq!(slease.bytes_copied(), 0);
        assert_eq!(slease.as_bytes().as_ptr(), slot1_ptr);
        assert_eq!(slease.audio_frame_s16(10), Some([1000, -1000]));
        assert_eq!(consumer.stems_consumed, 1);
        assert_eq!(consumer.bytes_copied, 0);

        // Descriptor unpacks SXST stem parameters accurately.
        let (ch, role, flags) = SxstStemMeta::unpack_param1(sdesc.param1).unwrap();
        assert_eq!(ch, 2);
        assert_eq!(role, StemRole::Dialogue);
        assert_eq!(
            flags,
            SXST_FLAG_MASTERED | SXST_FLAG_LOUDNESS_NORMALIZED | SXST_FLAG_RO_SEALED
        );
    }

    #[test]
    fn reader_lease_reclamation_safety_and_in_place_reuse() {
        let mut bank = MediaArenaBank::new(test_config(2, 4096)).unwrap();
        let slot0_orig_ptr = bank.slot_backing_ptr(0).unwrap();
        let slot1_orig_ptr = bank.slot_backing_ptr(1).unwrap();

        // Publish into slot 0 and acquire two concurrent reader leases.
        let stem_meta = SxstStemMeta {
            kind: MediaSlotKind::AudioStemS16Stereo,
            sample_rate_hz: 48_000,
            channels: 2,
            role: StemRole::Music,
            flags: SXST_FLAG_RO_SEALED,
            pts_us: 0,
        };
        let d0 = bank
            .publish_audio_stem_in_place(stem_meta, |b| -> Result<usize, ()> {
                b[..16].fill(0x11);
                Ok(16)
            })
            .unwrap();
        assert_eq!(d0.slot_index, 0);

        let lease0_a = bank.acquire_latest().unwrap();
        let lease0_b = bank.acquire_latest().unwrap();
        assert_eq!(bank.active_readers(0).unwrap(), 2);

        // Explicit reclaim of slot 0 must fail while readers are active.
        assert_eq!(bank.reclaim_slot(0), Err(ArenaError::ReadersStillActive(2)));

        // Producer can still publish into slot 1 because slot 1 is free.
        let d1 = bank
            .publish_audio_stem_in_place(stem_meta, |b| -> Result<usize, ()> {
                b[..16].fill(0x22);
                Ok(16)
            })
            .unwrap();
        assert_eq!(d1.slot_index, 1);
        let lease1 = bank.acquire_latest().unwrap();
        assert_eq!(bank.active_readers(1).unwrap(), 1);

        // Now BOTH slots have active leases -> producer must fail closed with AllSlotsLeased!
        assert_eq!(bank.begin_write_slot(), Err(ArenaError::AllSlotsLeased));

        // Drop one lease on slot 0 -> still 1 reader active -> still refused!
        drop(lease0_a);
        assert_eq!(bank.active_readers(0).unwrap(), 1);
        assert_eq!(bank.reclaim_slot(0), Err(ArenaError::ReadersStillActive(1)));
        assert_eq!(bank.begin_write_slot(), Err(ArenaError::AllSlotsLeased));

        // Drop second lease on slot 0 -> slot 0 becomes reclaimable in place (same backing pointer!).
        drop(lease0_b);
        assert_eq!(bank.active_readers(0).unwrap(), 0);
        let d2 = bank
            .publish_audio_stem_in_place(stem_meta, |b| -> Result<usize, ()> {
                b[..16].fill(0x33);
                Ok(16)
            })
            .unwrap();
        assert_eq!(d2.slot_index, 0);
        assert_eq!(bank.slot_backing_ptr(0).unwrap(), slot0_orig_ptr);

        // Meanwhile lease1 still sees its untouched 0x22 payload with zero corruption!
        assert_eq!(lease1.as_bytes(), &[0x22u8; 16]);
        assert!(lease1.verify_integrity().is_ok());

        drop(lease1);
        assert_eq!(bank.slot_backing_ptr(1).unwrap(), slot1_orig_ptr);
    }

    #[test]
    fn epoch_wraparound_across_u64_max_to_zero_and_seqlock_wraparound() {
        let mut cfg = test_config(2, 4096);
        cfg.initial_epoch = u64::MAX - 2;
        let mut bank = MediaArenaBank::new(cfg).unwrap();
        // Position bank header seqlock right before u32::MAX wraparound (even value u32::MAX - 1).
        bank.header().set_seqlock_even(u32::MAX - 1).unwrap();

        let mut consumer = MediaArenaConsumer::new();
        let meta = SxstStemMeta {
            kind: MediaSlotKind::AudioStemS16Stereo,
            sample_rate_hz: 48_000,
            channels: 2,
            role: StemRole::Master,
            flags: SXST_FLAG_MASTERED | SXST_FLAG_RO_SEALED,
            pts_us: 0,
        };

        let expected_epochs = [u64::MAX - 1, u64::MAX, 0, 1, 2, 3];
        for (step, &expected_epoch) in expected_epochs.iter().enumerate() {
            let desc = bank
                .publish_audio_stem_in_place(meta, |b| -> Result<usize, ()> {
                    b[..8].copy_from_slice(&(step as u64).to_le_bytes());
                    Ok(8)
                })
                .unwrap();
            assert_eq!(desc.epoch, expected_epoch);

            // Consumer accepts every publication strictly monotonically across wraparound!
            let lease = consumer.poll_next(&bank).unwrap();
            assert_eq!(lease.epoch(), expected_epoch);
            assert_eq!(lease.as_bytes(), &(step as u64).to_le_bytes());

            // Re-polling without a new publication must reject as StaleEpoch!
            assert_eq!(
                consumer.poll_next(&bank).err(),
                Some(ArenaError::StaleEpoch {
                    last_seen: expected_epoch,
                    found: expected_epoch,
                })
            );
        }

        // Bank seqlock cleanly wrapped u32::MAX - 1 -> u32::MAX -> 0 -> ... and stayed even!
        let final_seq = bank.header().seqlock.load(Ordering::Acquire);
        assert_eq!(final_seq & 1, 0);
        assert_eq!(final_seq, 10);

        // Verify epoch_after helper boundary cases directly.
        assert!(epoch_after(u64::MAX, u64::MAX - 1));
        assert!(epoch_after(0, u64::MAX));
        assert!(epoch_after(1, u64::MAX));
        assert!(!epoch_after(u64::MAX, 0));
        assert!(!epoch_after(0, 0));
    }

    #[test]
    fn crc32_tampering_unsafe_pkru_seqlock_contention_and_revocation_are_rejected() {
        let mut bank = MediaArenaBank::new(test_config(2, 4096)).unwrap();
        let meta = VideoFrameMeta {
            kind: MediaSlotKind::VideoRgba8,
            width: 4,
            height: 4,
            pts_us: 16_667,
        };

        // Empty bank refuses lease.
        assert_eq!(bank.acquire_latest().err(), Some(ArenaError::NoPublishedSlot));

        let d0 = bank
            .publish_video_frame_in_place(meta, |b| -> Result<usize, ()> {
                b[..64].fill(0x5A);
                Ok(64)
            })
            .unwrap();
        assert_eq!(d0.slot_index, 0);

        // Begin writing slot 1 -> slot 1 seqlock is odd -> direct acquire_slot(1) sees contention,
        // while slot 0 remains readable!
        let res1 = bank.begin_write_slot().unwrap();
        assert_eq!(res1.slot_index, 1);
        assert_eq!(bank.acquire_slot(1).err(), Some(ArenaError::SeqlockContended));
        assert!(bank.acquire_latest().is_ok());
        bank.abort_write_slot(res1).unwrap();
        assert_eq!(bank.slot_state(1).unwrap(), SlotState::Free);

        // Simulate forged RW PKRU mask (WD=0) on slot 0 -> rejected with UnsafePkruMask!
        let forged_rw = owner_rw_pkru_mask(5).unwrap();
        bank.forge_slot_pkru_for_test(0, forged_rw);
        assert_eq!(
            bank.acquire_slot(0).err(),
            Some(ArenaError::UnsafePkruMask(forged_rw))
        );
        // Restore valid RO mask, then flip one bit in slot 0 payload -> caught by CRC-32!
        bank.forge_slot_pkru_for_test(0, reader_pkru_mask(5).unwrap());
        bank.corrupt_slot_byte_for_test(0, 17);
        assert!(matches!(
            bank.acquire_slot(0),
            Err(ArenaError::CrcMismatch { .. })
        ));

        // Publish clean slot 1, acquire lease, then revoke bank -> new leases refused,
        // backing memory cannot be freed until existing lease drops.
        let _d1 = bank
            .publish_video_frame_in_place(meta, |b| -> Result<usize, ()> {
                b[..64].fill(0xA5);
                Ok(64)
            })
            .unwrap();
        let live_lease = bank.acquire_latest().unwrap();
        bank.revoke();
        assert_eq!(bank.acquire_latest().err(), Some(ArenaError::Revoked));
        assert_eq!(bank.begin_write_slot().err(), Some(ArenaError::Revoked));
        assert!(!bank.can_free_backing_memory());
        drop(live_lease);
        assert!(bank.can_free_backing_memory());
    }

    #[test]
    fn concurrent_seqlock_header_flips_never_produce_torn_snapshots() {
        let header = Arc::new(
            MediaBankHeader::new(
                0x0000_5000_0000_0000,
                4,
                4096,
                12,
                13,
                7,
                400,
                u64::MAX - 500,
            )
            .unwrap(),
        );
        let done = Arc::new(AtomicBool::new(false));

        let writer_hdr = Arc::clone(&header);
        let writer_done = Arc::clone(&done);
        let writer = thread::spawn(move || {
            for i in 0..2000u32 {
                writer_hdr.flip_active_slot(i % 4).unwrap();
            }
            writer_done.store(true, Ordering::Release);
        });

        let reader_hdr = Arc::clone(&header);
        let reader_done = Arc::clone(&done);
        let reader = thread::spawn(move || {
            let mut last_count = 0u64;
            let mut last_epoch: Option<u64> = None;
            while !reader_done.load(Ordering::Acquire) {
                if let Ok(snap) = reader_hdr.try_snapshot() {
                    assert_eq!(snap.seqlock & 1, 0);
                    assert!(snap.published_count >= last_count);
                    if snap.published_count > 0 {
                        // Invariant: active_slot == ((published_count - 1) % 4)
                        assert_eq!(snap.active_slot as u64, (snap.published_count - 1) % 4);
                        if let Some(prev_e) = last_epoch {
                            if snap.published_count > last_count {
                                assert!(epoch_after(snap.epoch, prev_e));
                            }
                        }
                        last_epoch = Some(snap.epoch);
                    }
                    last_count = snap.published_count;
                }
            }
        });

        writer.join().unwrap();
        reader.join().unwrap();
        assert_eq!(header.published_count.load(Ordering::Acquire), 2000);
        assert_eq!(header.epoch.load(Ordering::Acquire), 1499);
    }

    #[test]
    fn export_pictures_to_arena_streams_timeline_with_zero_disk_io() {
        struct SyntheticPictures;
        impl Pictures for SyntheticPictures {
            type Error = ();
            fn picture(&mut self, media: u32, source: Micros, out: &mut [u32]) -> Result<(), ()> {
                let tag = (media << 24) | ((source as u32) & 0x00FF_FFFF);
                out.fill(tag);
                Ok(())
            }
        }

        let mut tl = Timeline::new(10, 1); // 10 fps -> 100ms per frame
        let media = tl.add_media(MediaKind::Video, "clip.mp4", 500_000);
        let track = tl.add_track(TrackKind::Video, "V1");
        tl.apply(&Op::AddClip {
            track,
            media,
            at: 0,
            source: Range::new(0, 500_000),
        })
        .unwrap();

        let mut bank = MediaArenaBank::new(test_config(2, 4096)).unwrap();
        let mut src = SyntheticPictures;
        let frames = export_pictures_to_arena(&tl, None, 8, 4, &mut src, &mut bank).unwrap();
        assert_eq!(frames, 5);

        let lease = bank.acquire_latest().unwrap();
        assert_eq!(lease.bytes_copied(), 0);
        assert_eq!(lease.epoch(), 5);
        assert_eq!(lease.descriptor().param0, 8);
        assert_eq!(lease.descriptor().param1, 4);
        assert_eq!(lease.descriptor().pts_us, 400_000);
        assert_eq!(lease.pixel_u32(0), Some((media << 24) | 400_000));
    }
}
