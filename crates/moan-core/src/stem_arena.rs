// SPDX-License-Identifier: GPL-3.0-only
//! Zero-copy SASOS `GLOBAL_VAS` Audio Stem Arena (`AudioStemArena`).
//!
//! Pure `#![no_std]` + `alloc`, `#![forbid(unsafe_code)]` audio stem arena enabling
//! Moan (`moan-core`) and Splicy (`sex-splice`) to exchange `SXST` stereo PCM audio
//! stems directly in `GLOBAL_VAS` with **0 payload copies** and **0 `std::fs` temp
//! WAV/manifest files**.
//!
//! ## Architecture & Invariants
//!
//! - **64-byte cache-line-aligned descriptors (`#[repr(C, align(64))]`)**:
//!   [`AudioStemBankHeader`] and [`AudioStemDescriptor`] are pinned to exactly one
//!   64-byte cache line with compile-time layout assertions and exact little-endian
//!   wire codecs compatible with `sex-splice::media_arena::MediaSlotDescriptor`.
//! - **RO-sealed hardware PKU (`WD=1, AD=0`)**:
//!   Every published stem slot is sealed strictly read-only under an isolated x86-64
//!   PKU protection key (`1..=15`) via [`reader_pkru_mask`] (`AD=0, WD=1`). Any forged
//!   write-capable mask (`WD=0`) is rejected with [`StemArenaError::UnsafePkruMask`].
//! - **Seqlock + wraparound-safe epoch flipping**:
//!   Per-slot and bank-level [`AtomicU32`] seqlocks bracket every slot write and flip
//!   (`even -> odd -> commit -> even`). Epochs wrap cleanly across `u64::MAX -> 0`
//!   using signed modular ordering ([`epoch_after`]).
//! - **IEEE 802.3 CRC-32 integrity**:
//!   Every published stereo `[i16; 2]` PCM buffer is hashed in canonical little-endian
//!   byte order with IEEE 802.3 CRC-32 (`0xEDB8_8320`) and verified before handing out
//!   a [`StemReaderLease`].
//! - **Zero-copy `moan-core` timeline integration**:
//!   Slots store pre-allocated `Arc<Vec<Frame>>` buffers. Producers render directly into
//!   a slot via [`AudioStemArena::render_tracks_into_slot`] or
//!   [`AudioStemArena::render_processed_into_slot`] (`0` intermediate allocations).
//!   Consumers lease the slot via [`StemReaderLease`] (`0` bytes copied) and can mount
//!   it directly on a Moan [`Track`] via [`StemReaderLease::to_clip`] (`Clip::buffer`),
//!   while both reader leases AND mounted `Clip`s keep the slot pinned against reclamation!

#![forbid(unsafe_code)]

use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::mem::{align_of, size_of};
use core::sync::atomic::{AtomicU32, AtomicU64, Ordering};

use crate::{render, render_processed_observed_master, Clip, Frame, Track, RATE};

/// Minimum assignable x86-64 PKU key for an isolated stem arena (key 0 is shared/default).
pub const MIN_PKU_KEY: u8 = 1;
/// Maximum x86-64 PKU hardware protection key (`0..=15`).
pub const MAX_PKU_KEY: u8 = 15;
/// SexOS capability slot upper bound (`< 1024`).
pub const MAX_CAP_SLOT: u16 = 1023;
/// Hardware page size used for 4 KiB-aligned `GLOBAL_VAS` slot addresses.
pub const PAGE_SIZE: usize = 4096;
/// Cache-line size for descriptor alignment.
pub const CACHE_LINE_BYTES: usize = 64;
/// Bytes per stereo `[i16; 2]` PCM frame.
pub const BYTES_PER_FRAME: usize = 4;
/// Minimum multi-buffered slot count (double-buffered).
pub const MIN_SLOTS: usize = 2;
/// Maximum slots per bank (matches SexOS `DMA_MAX_LOANS = 64`).
pub const MAX_SLOTS: usize = 64;
/// Maximum stereo frames per slot (`16_777_216` frames = 64 MiB = ~5.8 minutes @ 48 kHz).
pub const MAX_SLOT_FRAMES: usize = (64 * 1024 * 1024) / BYTES_PER_FRAME;
/// Sentinel indicating no slot has been published yet.
pub const NO_ACTIVE_SLOT: u32 = u32::MAX;

/// Magic tag for [`AudioStemBankHeader`] (`"SXAB"` little-endian).
pub const STEM_BANK_MAGIC: u32 = u32::from_le_bytes(*b"SXAB");
/// Magic tag for `SXST` [`AudioStemDescriptor`] (`"SXST"` little-endian).
pub const SXST_ARENA_MAGIC: u32 = u32::from_le_bytes(*b"SXST");
/// Wire discriminant matching `sex-splice::media_arena::MediaSlotKind::AudioStemS16Stereo`.
pub const SPLICY_MEDIA_KIND_AUDIO_STEM_S16_STEREO: u8 = 4;
/// Protocol version for [`AudioStemDescriptor`] and [`AudioStemBankHeader`].
pub const SXST_ARENA_VERSION: u16 = 1;

/// Flag bit: stem contains a Moan mastered output.
pub const SXST_FLAG_MASTERED: u8 = 1 << 0;
/// Flag bit: integrated loudness normalization was applied.
pub const SXST_FLAG_LOUDNESS_NORMALIZED: u8 = 1 << 1;
/// Flag bit: slot is RO-sealed under hardware PKU (`WD=1, AD=0`).
pub const SXST_FLAG_RO_SEALED: u8 = 1 << 2;

/// Standard YouTube streaming target (`-14.00 LUFS` in centi-LUFS).
pub const TARGET_LUFS_YOUTUBE_CENTI: i16 = -1400;
/// Standard EBU R128 broadcast target (`-23.00 LUFS` in centi-LUFS).
pub const TARGET_LUFS_BROADCAST_CENTI: i16 = -2300;
/// Standard true-peak ceiling (`-1.00 dBTP` in centi-dBTP).
pub const DEFAULT_TRUE_PEAK_CENTI: i16 = -100;

/// IEEE 802.3 CRC-32 reflected polynomial (`0xEDB8_8320`).
const CRC32_POLY: u32 = 0xEDB8_8320;

/// Compile-time 8x256-entry IEEE 802.3 CRC-32 slicing-by-8 lookup table
/// (pure integer, `#![no_std]`, `+soft-float` safe, zero `unsafe`).
const fn build_crc32_slicing8_tables() -> [[u32; 256]; 8] {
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
        let mut i = 0usize;
        while i < 256 {
            let prev = tables[t - 1][i];
            tables[t][i] = (prev >> 8) ^ tables[0][(prev & 0xFF) as usize];
            i += 1;
        }
        t += 1;
    }
    tables
}

const CRC32_TABLES: [[u32; 256]; 8] = build_crc32_slicing8_tables();

#[inline(always)]
fn crc32_step_8(crc: u32, lo: u32, hi: u32) -> u32 {
    let t = &CRC32_TABLES;
    // Compute the independent upper 32-bit word lookups first to break dependency on `crc`.
    let hi_crc = (t[3][(hi & 0xFF) as usize] ^ t[2][((hi >> 8) & 0xFF) as usize])
        ^ (t[1][((hi >> 16) & 0xFF) as usize] ^ t[0][((hi >> 24) & 0xFF) as usize]);
    let one = crc ^ lo;
    let lo_crc = (t[7][(one & 0xFF) as usize] ^ t[6][((one >> 8) & 0xFF) as usize])
        ^ (t[5][((one >> 16) & 0xFF) as usize] ^ t[4][((one >> 24) & 0xFF) as usize]);
    lo_crc ^ hi_crc
}

/// Computes IEEE 802.3 CRC-32 over raw bytes (`crc32_ieee(b"123456789") == 0xCBF4_3926`).
pub fn crc32_ieee(bytes: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    let mut chunks = bytes.chunks_exact(8);
    for chunk in &mut chunks {
        let word = u64::from_le_bytes([
            chunk[0], chunk[1], chunk[2], chunk[3],
            chunk[4], chunk[5], chunk[6], chunk[7],
        ]);
        crc = crc32_step_8(crc, word as u32, (word >> 32) as u32);
    }
    for &b in chunks.remainder() {
        crc = (crc >> 8) ^ CRC32_TABLES[0][((crc ^ (b as u32)) & 0xFF) as usize];
    }
    !crc
}

/// Computes IEEE 802.3 CRC-32 directly over stereo `[i16; 2]` PCM frames in canonical
/// little-endian wire order (`[L_lo, L_hi, R_lo, R_hi]`) with zero temporary allocation.
pub fn crc32_pcm_frames(frames: &[Frame]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    let mut chunks = frames.chunks_exact(2);
    for pair in &mut chunks {
        let [l0, r0] = pair[0];
        let [l1, r1] = pair[1];
        let lo = (l0 as u16 as u32) | ((r0 as u16 as u32) << 16);
        let hi = (l1 as u16 as u32) | ((r1 as u16 as u32) << 16);
        crc = crc32_step_8(crc, lo, hi);
    }
    for &[l, r] in chunks.remainder() {
        let one = crc ^ ((l as u16 as u32) | ((r as u16 as u32) << 16));
        let t = &CRC32_TABLES;
        crc = t[3][(one & 0xFF) as usize]
            ^ t[2][((one >> 8) & 0xFF) as usize]
            ^ t[1][((one >> 16) & 0xFF) as usize]
            ^ t[0][((one >> 24) & 0xFF) as usize];
    }
    !crc
}

/// Modular epoch ordering predicate handling 64-bit wraparound (`u64::MAX -> 0`).
#[inline]
pub const fn epoch_after(candidate: u64, reference: u64) -> bool {
    (candidate.wrapping_sub(reference) as i64) > 0
}

/// Validates that `pku_key` lies in the isolated range `1..=15`.
#[inline]
pub const fn validate_pku_key(pku_key: u8) -> Result<u8, StemArenaError> {
    if pku_key >= MIN_PKU_KEY && pku_key <= MAX_PKU_KEY {
        Ok(pku_key)
    } else {
        Err(StemArenaError::InvalidPkuKey(pku_key))
    }
}

/// Computes the strictly read-only (`AD=0, WD=1`) x86-64 `PKRU` bitmask for `pku_key` (`1..=15`),
/// denying access (`AD=1, WD=1`) to every other protection key.
#[inline]
pub const fn reader_pkru_mask(pku_key: u8) -> Result<u32, StemArenaError> {
    match validate_pku_key(pku_key) {
        Ok(key) => {
            let ad_bit = 1u32 << ((key as u32) * 2);
            Ok(u32::MAX & !ad_bit)
        }
        Err(e) => Err(e),
    }
}

/// Merges strictly read-only (`AD=0, WD=1`) permissions for `pku_key` into `base_pkru`.
#[inline]
pub const fn apply_reader_pkru(base_pkru: u32, pku_key: u8) -> Result<u32, StemArenaError> {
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

/// Computes the owner read-write (`AD=0, WD=0`) `PKRU` mask for `pku_key`.
#[inline]
pub const fn owner_rw_pkru_mask(pku_key: u8) -> Result<u32, StemArenaError> {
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

/// Errors returned by [`AudioStemArena`] operations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StemArenaError {
    InvalidPkuKey(u8),
    InvalidCapSlot(u16),
    InvalidBaseAddress(u64),
    InvalidSlotCount(usize),
    InvalidSlotFrames(usize),
    InvalidSampleRate(u32),
    FrameCountTooLarge { needed: usize, capacity: usize },
    InvalidSlotIndex(usize),
    NoPublishedSlot,
    SlotNotSealed,
    AllSlotsLeased,
    ReadersStillActive(u32),
    TooManyReaders,
    SeqlockContended,
    UnsafePkruMask(u32),
    CrcMismatch { expected: u32, actual: u32 },
    CorruptDescriptor,
    Revoked,
    StaleEpoch { last_seen: u64, found: u64 },
}

/// Semantic stem bus role shared between Splicy and Moan (`SXST` v1).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum StemBusRole {
    Dialogue = 0,
    Music = 1,
    Sfx = 2,
    Ambience = 3,
    Voiceover = 4,
    Master = 5,
}

impl StemBusRole {
    pub const fn from_u8(v: u8) -> Result<Self, StemArenaError> {
        match v {
            0 => Ok(Self::Dialogue),
            1 => Ok(Self::Music),
            2 => Ok(Self::Sfx),
            3 => Ok(Self::Ambience),
            4 => Ok(Self::Voiceover),
            5 => Ok(Self::Master),
            _ => Err(StemArenaError::CorruptDescriptor),
        }
    }
}

/// Metadata attached to a published `SXST` audio stem slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StemPublishMeta {
    pub start_frame: u64,
    pub sample_rate: u32,
    pub role: StemBusRole,
    pub flags: u8,
    pub target_lufs_centi: i16,
    pub true_peak_centi: i16,
}

impl StemPublishMeta {
    /// Creates standard 48 kHz stereo stem metadata for YouTube (`-14.00 LUFS`, `-1.00 dBTP`).
    pub const fn new(role: StemBusRole, start_frame: u64) -> Self {
        Self {
            start_frame,
            sample_rate: RATE,
            role,
            flags: SXST_FLAG_RO_SEALED,
            target_lufs_centi: TARGET_LUFS_YOUTUBE_CENTI,
            true_peak_centi: DEFAULT_TRUE_PEAK_CENTI,
        }
    }

    /// Marks this stem as mastered and loudness-normalized by Moan.
    pub const fn mastered(mut self, target_lufs_centi: i16, true_peak_centi: i16) -> Self {
        self.flags |= SXST_FLAG_MASTERED | SXST_FLAG_LOUDNESS_NORMALIZED | SXST_FLAG_RO_SEALED;
        self.target_lufs_centi = target_lufs_centi;
        self.true_peak_centi = true_peak_centi;
        self
    }
}

/// Lifecycle state of an individual stem slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum StemSlotState {
    Free = 0,
    Writing = 1,
    SealedReadOnly = 2,
    Revoked = 3,
}

/// 64-byte cache-line-aligned bank control header carrying the seqlock and epoch counter.
#[repr(C, align(64))]
pub struct AudioStemBankHeader {
    pub magic: u32,
    pub version: u16,
    pub slot_count: u16,
    /// Even = stable snapshot, odd = slot/epoch flip in progress.
    pub seqlock: AtomicU32,
    /// Active published slot index, or [`NO_ACTIVE_SLOT`].
    pub active_slot: AtomicU32,
    /// Monotonic publication epoch (wraps safely across `u64::MAX -> 0`).
    pub epoch: AtomicU64,
    /// Total publications committed on this bank.
    pub published_count: AtomicU64,
    /// 4 KiB-aligned `GLOBAL_VAS` base virtual address of slot 0.
    pub base_va: u64,
    /// Producer protection domain ID.
    pub owner_pd: u32,
    /// Authorized consumer protection domain ID (`0` = any authorized RO domain).
    pub consumer_pd: u32,
    /// Strictly read-only (`AD=0, WD=1`) PKRU mask for `pku_key`.
    pub reader_pkru_mask: u32,
    /// Hardware PKU protection key (`1..=15`).
    pub pku_key: u8,
    /// Bank flags.
    pub flags: u8,
    /// SexOS capability slot (`0..=1023`).
    pub cap_slot: u16,
    /// Non-zero once revoked.
    pub revoked: AtomicU32,
    /// 4 KiB-aligned byte stride between consecutive slots in `GLOBAL_VAS`.
    pub slot_stride_bytes: u32,
}

const _: () = assert!(size_of::<AudioStemBankHeader>() == CACHE_LINE_BYTES);
const _: () = assert!(align_of::<AudioStemBankHeader>() == CACHE_LINE_BYTES);

/// Atomic snapshot read from [`AudioStemBankHeader`] via the seqlock protocol.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StemBankSnapshot {
    pub active_slot: u32,
    pub epoch: u64,
    pub published_count: u64,
    pub seqlock: u32,
    pub revoked: bool,
}

impl AudioStemBankHeader {
    pub fn new(
        base_va: u64,
        slot_count: u16,
        slot_stride_bytes: u32,
        owner_pd: u32,
        consumer_pd: u32,
        pku_key: u8,
        cap_slot: u16,
        initial_epoch: u64,
    ) -> Result<Self, StemArenaError> {
        let reader_mask = reader_pkru_mask(pku_key)?;
        if cap_slot > MAX_CAP_SLOT {
            return Err(StemArenaError::InvalidCapSlot(cap_slot));
        }
        Ok(Self {
            magic: STEM_BANK_MAGIC,
            version: SXST_ARENA_VERSION,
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

    /// Atomically flips `active_slot` and advances `epoch` under the seqlock (`even -> odd -> even`).
    pub fn flip_active_slot(&self, slot_index: u32) -> Result<(u64, u32), StemArenaError> {
        if self.revoked.load(Ordering::Acquire) != 0 {
            return Err(StemArenaError::Revoked);
        }
        let _odd = self.seqlock.fetch_add(1, Ordering::AcqRel);
        let next_epoch = self.epoch.load(Ordering::Relaxed).wrapping_add(1);
        self.active_slot.store(slot_index, Ordering::Relaxed);
        self.epoch.store(next_epoch, Ordering::Relaxed);
        self.published_count.fetch_add(1, Ordering::Relaxed);
        let prev_odd = self.seqlock.fetch_add(1, Ordering::Release);
        Ok((next_epoch, prev_odd.wrapping_add(1)))
    }

    /// Single non-blocking seqlock read attempt.
    pub fn try_snapshot(&self) -> Result<StemBankSnapshot, StemArenaError> {
        let seq1 = self.seqlock.load(Ordering::Acquire);
        if (seq1 & 1) != 0 {
            return Err(StemArenaError::SeqlockContended);
        }
        let active_slot = self.active_slot.load(Ordering::Relaxed);
        let epoch = self.epoch.load(Ordering::Relaxed);
        let published_count = self.published_count.load(Ordering::Relaxed);
        let revoked = self.revoked.load(Ordering::Relaxed) != 0;
        core::sync::atomic::fence(Ordering::Acquire);
        let seq2 = self.seqlock.load(Ordering::Relaxed);
        if seq1 != seq2 {
            return Err(StemArenaError::SeqlockContended);
        }
        Ok(StemBankSnapshot {
            active_slot,
            epoch,
            published_count,
            seqlock: seq1,
            revoked,
        })
    }

    /// Retries seqlock snapshot capture up to `max_retries` times.
    pub fn snapshot_with_retry(
        &self,
        max_retries: usize,
    ) -> Result<(StemBankSnapshot, usize), StemArenaError> {
        for attempt in 0..=max_retries {
            match self.try_snapshot() {
                Ok(snap) => return Ok((snap, attempt)),
                Err(StemArenaError::SeqlockContended) => core::hint::spin_loop(),
                Err(e) => return Err(e),
            }
        }
        Err(StemArenaError::SeqlockContended)
    }

    pub fn mark_revoked(&self) {
        let _ = self.seqlock.fetch_add(1, Ordering::AcqRel);
        self.revoked.store(1, Ordering::Relaxed);
        let _ = self.seqlock.fetch_add(1, Ordering::Release);
    }

    /// Sets the seqlock counter to an explicit even value (for wraparound verification).
    pub fn set_seqlock_even(&self, even_val: u32) -> Result<(), StemArenaError> {
        if (even_val & 1) != 0 {
            return Err(StemArenaError::SeqlockContended);
        }
        self.seqlock.store(even_val, Ordering::Release);
        Ok(())
    }
}

/// 64-byte cache-line-aligned descriptor for one zero-copy `SXST` audio stem slot.
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AudioStemDescriptor {
    /// [`SXST_ARENA_MAGIC`] (`"SXST"` little-endian).
    pub magic: u32,
    /// Protocol version (`1`).
    pub version: u16,
    /// Slot index within [`AudioStemArena`].
    pub slot_index: u16,
    /// Non-zero 4 KiB-aligned `GLOBAL_VAS` virtual address of the stereo `[i16; 2]` buffer.
    pub buffer_va: u64,
    /// Publication epoch of this stem slot.
    pub epoch: u64,
    /// Timeline start frame offset at `sample_rate`.
    pub start_frame: u64,
    /// Active stereo frame count (`payload_bytes = frame_count * 4`).
    pub frame_count: u32,
    /// Sample rate in Hz (default `48_000` [`crate::RATE`]).
    pub sample_rate: u32,
    /// IEEE 802.3 CRC-32 over the little-endian PCM bytes of `&frames[..frame_count]`.
    pub crc32: u32,
    /// Strictly read-only (`AD=0, WD=1`) PKRU mask for `pku_key`.
    pub reader_pkru_mask: u32,
    /// Even seqlock value captured when this slot was sealed.
    pub seqlock: u32,
    /// Producer protection domain ID.
    pub owner_pd: u32,
    /// Hardware PKU protection key (`1..=15`).
    pub pku_key: u8,
    /// Wire discriminant of [`StemBusRole`].
    pub stem_role: u8,
    /// Channel count (`2` for stereo `[i16; 2]`).
    pub channels: u8,
    /// Bitmask of `SXST_FLAG_*`.
    pub flags: u8,
    /// Loudness target in centi-LUFS (e.g. `-1400` = `-14.00 LUFS`).
    pub target_lufs_centi: i16,
    /// True-peak ceiling in centi-dBTP (e.g. `-100` = `-1.00 dBTP`).
    pub true_peak_centi: i16,
}

const _: () = assert!(size_of::<AudioStemDescriptor>() == CACHE_LINE_BYTES);
const _: () = assert!(align_of::<AudioStemDescriptor>() == CACHE_LINE_BYTES);

impl AudioStemDescriptor {
    /// Serializes this 64-byte descriptor into canonical little-endian wire bytes.
    pub fn to_wire_bytes(&self) -> [u8; CACHE_LINE_BYTES] {
        let mut out = [0u8; CACHE_LINE_BYTES];
        out[0..4].copy_from_slice(&self.magic.to_le_bytes());
        out[4..6].copy_from_slice(&self.version.to_le_bytes());
        out[6..8].copy_from_slice(&self.slot_index.to_le_bytes());
        out[8..16].copy_from_slice(&self.buffer_va.to_le_bytes());
        out[16..24].copy_from_slice(&self.epoch.to_le_bytes());
        out[24..32].copy_from_slice(&self.start_frame.to_le_bytes());
        out[32..36].copy_from_slice(&self.frame_count.to_le_bytes());
        out[36..40].copy_from_slice(&self.sample_rate.to_le_bytes());
        out[40..44].copy_from_slice(&self.crc32.to_le_bytes());
        out[44..48].copy_from_slice(&self.reader_pkru_mask.to_le_bytes());
        out[48..52].copy_from_slice(&self.seqlock.to_le_bytes());
        out[52..56].copy_from_slice(&self.owner_pd.to_le_bytes());
        out[56] = self.pku_key;
        out[57] = self.stem_role;
        out[58] = self.channels;
        out[59] = self.flags;
        out[60..62].copy_from_slice(&self.target_lufs_centi.to_le_bytes());
        out[62..64].copy_from_slice(&self.true_peak_centi.to_le_bytes());
        out
    }

    /// Decodes and validates a 64-byte [`AudioStemDescriptor`] wire image.
    pub fn from_wire_bytes(raw: &[u8; CACHE_LINE_BYTES]) -> Result<Self, StemArenaError> {
        let magic = u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]);
        let version = u16::from_le_bytes([raw[4], raw[5]]);
        if magic != SXST_ARENA_MAGIC || version != SXST_ARENA_VERSION {
            return Err(StemArenaError::CorruptDescriptor);
        }
        let slot_index = u16::from_le_bytes([raw[6], raw[7]]);
        let buffer_va = u64::from_le_bytes([
            raw[8], raw[9], raw[10], raw[11], raw[12], raw[13], raw[14], raw[15],
        ]);
        if buffer_va == 0 || (buffer_va as usize) % PAGE_SIZE != 0 {
            return Err(StemArenaError::InvalidBaseAddress(buffer_va));
        }
        let epoch = u64::from_le_bytes([
            raw[16], raw[17], raw[18], raw[19], raw[20], raw[21], raw[22], raw[23],
        ]);
        let start_frame = u64::from_le_bytes([
            raw[24], raw[25], raw[26], raw[27], raw[28], raw[29], raw[30], raw[31],
        ]);
        let frame_count = u32::from_le_bytes([raw[32], raw[33], raw[34], raw[35]]);
        if (frame_count as usize) > MAX_SLOT_FRAMES {
            return Err(StemArenaError::FrameCountTooLarge {
                needed: frame_count as usize,
                capacity: MAX_SLOT_FRAMES,
            });
        }
        let sample_rate = u32::from_le_bytes([raw[36], raw[37], raw[38], raw[39]]);
        if sample_rate == 0 {
            return Err(StemArenaError::InvalidSampleRate(sample_rate));
        }
        let crc32 = u32::from_le_bytes([raw[40], raw[41], raw[42], raw[43]]);
        let mask = u32::from_le_bytes([raw[44], raw[45], raw[46], raw[47]]);
        let seqlock = u32::from_le_bytes([raw[48], raw[49], raw[50], raw[51]]);
        if (seqlock & 1) != 0 {
            return Err(StemArenaError::SeqlockContended);
        }
        let owner_pd = u32::from_le_bytes([raw[52], raw[53], raw[54], raw[55]]);
        let pku_key = validate_pku_key(raw[56])?;
        if !pkru_is_read_only(mask, pku_key) || pkru_allows_write(mask, pku_key) {
            return Err(StemArenaError::UnsafePkruMask(mask));
        }
        let stem_role = raw[57];
        let _ = StemBusRole::from_u8(stem_role)?;
        let channels = raw[58];
        if channels == 0 || channels > 2 {
            return Err(StemArenaError::CorruptDescriptor);
        }
        let flags = raw[59];
        let target_lufs_centi = i16::from_le_bytes([raw[60], raw[61]]);
        let true_peak_centi = i16::from_le_bytes([raw[62], raw[63]]);

        Ok(Self {
            magic,
            version,
            slot_index,
            buffer_va,
            epoch,
            start_frame,
            frame_count,
            sample_rate,
            crc32,
            reader_pkru_mask: mask,
            seqlock,
            owner_pd,
            pku_key,
            stem_role,
            channels,
            flags,
            target_lufs_centi,
            true_peak_centi,
        })
    }

    /// Encodes this stem descriptor into the exact 64-byte `sex-splice::media_arena::MediaSlotDescriptor`
    /// wire layout for zero-copy Splicy ingestion.
    pub fn to_splicy_media_slot_wire_bytes(&self, slot_capacity_bytes: u32) -> [u8; CACHE_LINE_BYTES] {
        let pts_us: i64 = ((self.start_frame as i128 * 1_000_000i128)
            / (self.sample_rate.max(1) as i128)) as i64;
        let payload_bytes = self.frame_count.saturating_mul(BYTES_PER_FRAME as u32);
        let param1 = ((self.channels as u32) << 16)
            | ((self.flags as u32) << 8)
            | (self.stem_role as u32);

        let mut out = [0u8; CACHE_LINE_BYTES];
        out[0..4].copy_from_slice(&SXST_ARENA_MAGIC.to_le_bytes());
        out[4..6].copy_from_slice(&self.slot_index.to_le_bytes());
        out[6] = SPLICY_MEDIA_KIND_AUDIO_STEM_S16_STEREO;
        out[7] = self.pku_key;
        out[8..16].copy_from_slice(&self.buffer_va.to_le_bytes());
        out[16..24].copy_from_slice(&self.epoch.to_le_bytes());
        out[24..32].copy_from_slice(&pts_us.to_le_bytes());
        out[32..36].copy_from_slice(&payload_bytes.to_le_bytes());
        out[36..40].copy_from_slice(&slot_capacity_bytes.to_le_bytes());
        out[40..44].copy_from_slice(&self.crc32.to_le_bytes());
        out[44..48].copy_from_slice(&self.reader_pkru_mask.to_le_bytes());
        out[48..52].copy_from_slice(&self.seqlock.to_le_bytes());
        out[52..56].copy_from_slice(&self.owner_pd.to_le_bytes());
        out[56..60].copy_from_slice(&self.sample_rate.to_le_bytes());
        out[60..64].copy_from_slice(&param1.to_le_bytes());
        out
    }

    /// Decodes a 64-byte `sex-splice::media_arena::MediaSlotDescriptor` (`SXST` stereo PCM)
    /// wire image into a validated [`AudioStemDescriptor`].
    pub fn from_splicy_media_slot_wire_bytes(
        raw: &[u8; CACHE_LINE_BYTES],
    ) -> Result<Self, StemArenaError> {
        let magic = u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]);
        if magic != SXST_ARENA_MAGIC || raw[6] != SPLICY_MEDIA_KIND_AUDIO_STEM_S16_STEREO {
            return Err(StemArenaError::CorruptDescriptor);
        }
        let slot_index = u16::from_le_bytes([raw[4], raw[5]]);
        let pku_key = validate_pku_key(raw[7])?;
        let buffer_va = u64::from_le_bytes([
            raw[8], raw[9], raw[10], raw[11], raw[12], raw[13], raw[14], raw[15],
        ]);
        if buffer_va == 0 || (buffer_va as usize) % PAGE_SIZE != 0 {
            return Err(StemArenaError::InvalidBaseAddress(buffer_va));
        }
        let epoch = u64::from_le_bytes([
            raw[16], raw[17], raw[18], raw[19], raw[20], raw[21], raw[22], raw[23],
        ]);
        let pts_us = i64::from_le_bytes([
            raw[24], raw[25], raw[26], raw[27], raw[28], raw[29], raw[30], raw[31],
        ]);
        let payload_bytes = u32::from_le_bytes([raw[32], raw[33], raw[34], raw[35]]);
        let capacity_bytes = u32::from_le_bytes([raw[36], raw[37], raw[38], raw[39]]);
        if payload_bytes > capacity_bytes || (payload_bytes as usize) % BYTES_PER_FRAME != 0 {
            return Err(StemArenaError::CorruptDescriptor);
        }
        let frame_count = payload_bytes / (BYTES_PER_FRAME as u32);
        let crc32 = u32::from_le_bytes([raw[40], raw[41], raw[42], raw[43]]);
        let mask = u32::from_le_bytes([raw[44], raw[45], raw[46], raw[47]]);
        if !pkru_is_read_only(mask, pku_key) || pkru_allows_write(mask, pku_key) {
            return Err(StemArenaError::UnsafePkruMask(mask));
        }
        let seqlock = u32::from_le_bytes([raw[48], raw[49], raw[50], raw[51]]);
        if (seqlock & 1) != 0 {
            return Err(StemArenaError::SeqlockContended);
        }
        let owner_pd = u32::from_le_bytes([raw[52], raw[53], raw[54], raw[55]]);
        let sample_rate = u32::from_le_bytes([raw[56], raw[57], raw[58], raw[59]]);
        if sample_rate == 0 {
            return Err(StemArenaError::InvalidSampleRate(sample_rate));
        }
        let param1 = u32::from_le_bytes([raw[60], raw[61], raw[62], raw[63]]);
        let channels = ((param1 >> 16) & 0xFF) as u8;
        let flags = ((param1 >> 8) & 0xFF) as u8;
        let stem_role = (param1 & 0xFF) as u8;
        let _ = StemBusRole::from_u8(stem_role)?;
        if channels == 0 || channels > 2 {
            return Err(StemArenaError::CorruptDescriptor);
        }
        let start_frame = if pts_us <= 0 {
            0
        } else {
            ((pts_us as i128 * sample_rate as i128) / 1_000_000i128) as u64
        };

        Ok(Self {
            magic: SXST_ARENA_MAGIC,
            version: SXST_ARENA_VERSION,
            slot_index,
            buffer_va,
            epoch,
            start_frame,
            frame_count,
            sample_rate,
            crc32,
            reader_pkru_mask: mask,
            seqlock,
            owner_pd,
            pku_key,
            stem_role,
            channels,
            flags,
            target_lufs_centi: TARGET_LUFS_YOUTUBE_CENTI,
            true_peak_centi: DEFAULT_TRUE_PEAK_CENTI,
        })
    }

    /// Returns the typed [`StemBusRole`].
    pub fn role(&self) -> Result<StemBusRole, StemArenaError> {
        StemBusRole::from_u8(self.stem_role)
    }

    /// Verifies `frames` length and IEEE 802.3 CRC-32 checksum.
    pub fn verify_frames(&self, frames: &[Frame]) -> Result<(), StemArenaError> {
        let len = self.frame_count as usize;
        if frames.len() < len {
            return Err(StemArenaError::FrameCountTooLarge {
                needed: len,
                capacity: frames.len(),
            });
        }
        let actual = crc32_pcm_frames(&frames[..len]);
        if actual != self.crc32 {
            return Err(StemArenaError::CrcMismatch {
                expected: self.crc32,
                actual,
            });
        }
        Ok(())
    }
}

/// Configuration for creating an [`AudioStemArena`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AudioStemArenaConfig {
    /// 4 KiB-aligned non-zero base virtual address in `GLOBAL_VAS`.
    pub base_va: u64,
    /// Number of rotating stem slots (`2..=64`).
    pub slot_count: usize,
    /// Capacity of each slot in stereo `[i16; 2]` PCM frames (`1..=MAX_SLOT_FRAMES`).
    pub slot_frames: usize,
    /// Producer protection domain ID (e.g., Moan or Splicy).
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

impl AudioStemArenaConfig {
    /// Validates configuration invariants and returns the 4 KiB-aligned byte stride per slot.
    pub fn validate(&self) -> Result<u32, StemArenaError> {
        let _ = validate_pku_key(self.pku_key)?;
        if self.cap_slot > MAX_CAP_SLOT {
            return Err(StemArenaError::InvalidCapSlot(self.cap_slot));
        }
        if self.slot_count < MIN_SLOTS || self.slot_count > MAX_SLOTS {
            return Err(StemArenaError::InvalidSlotCount(self.slot_count));
        }
        if self.slot_frames == 0 || self.slot_frames > MAX_SLOT_FRAMES {
            return Err(StemArenaError::InvalidSlotFrames(self.slot_frames));
        }
        if self.base_va == 0 || (self.base_va as usize) % PAGE_SIZE != 0 {
            return Err(StemArenaError::InvalidBaseAddress(self.base_va));
        }
        let byte_cap = self
            .slot_frames
            .checked_mul(BYTES_PER_FRAME)
            .ok_or(StemArenaError::InvalidSlotFrames(self.slot_frames))?;
        let stride = align_up_page(byte_cap)
            .ok_or(StemArenaError::InvalidSlotFrames(self.slot_frames))?;
        let total = (stride as u64)
            .checked_mul(self.slot_count as u64)
            .ok_or(StemArenaError::InvalidBaseAddress(self.base_va))?;
        self.base_va
            .checked_add(total)
            .ok_or(StemArenaError::InvalidBaseAddress(self.base_va))?;
        Ok(stride as u32)
    }
}

struct StemSlot {
    descriptor: AudioStemDescriptor,
    state: StemSlotState,
    seqlock: AtomicU32,
    active_readers: Arc<AtomicU32>,
    pcm: Arc<Vec<Frame>>,
}

impl StemSlot {
    fn new(
        slot_index: u16,
        buffer_va: u64,
        slot_frames: usize,
        pku_key: u8,
        owner_pd: u32,
        reader_mask: u32,
    ) -> Self {
        Self {
            descriptor: AudioStemDescriptor {
                magic: SXST_ARENA_MAGIC,
                version: SXST_ARENA_VERSION,
                slot_index,
                buffer_va,
                epoch: 0,
                start_frame: 0,
                frame_count: 0,
                sample_rate: RATE,
                crc32: 0,
                reader_pkru_mask: reader_mask,
                seqlock: 0,
                owner_pd,
                pku_key,
                stem_role: StemBusRole::Master as u8,
                channels: 2,
                flags: SXST_FLAG_RO_SEALED,
                target_lufs_centi: TARGET_LUFS_YOUTUBE_CENTI,
                true_peak_centi: DEFAULT_TRUE_PEAK_CENTI,
            },
            state: StemSlotState::Free,
            seqlock: AtomicU32::new(0),
            active_readers: Arc::new(AtomicU32::new(0)),
            pcm: Arc::new(vec![[0i16; 2]; slot_frames]),
        }
    }

    /// Counts both explicit [`StemReaderLease`] handles AND any zero-copy [`Clip`]s
    /// sharing this slot's `Arc<Vec<Frame>>`.
    #[inline]
    fn active_holder_count(&self) -> u32 {
        let leases = self.active_readers.load(Ordering::Acquire);
        let arc_extra = Arc::strong_count(&self.pcm).saturating_sub(1) as u32;
        leases.max(arc_extra)
    }
}

/// RAII read-only lease referencing a sealed [`AudioStemArena`] slot with **0 PCM bytes copied**.
#[derive(Debug)]
pub struct StemReaderLease {
    descriptor: AudioStemDescriptor,
    pcm: Arc<Vec<Frame>>,
    active_readers: Arc<AtomicU32>,
}

impl StemReaderLease {
    /// Zero-copy slice over the active stereo `[i16; 2]` PCM frames.
    #[inline]
    pub fn frames(&self) -> &[Frame] {
        &self.pcm[..self.descriptor.frame_count as usize]
    }

    /// Number of payload bytes copied when acquiring this lease (always `0`).
    #[inline]
    pub const fn bytes_copied(&self) -> usize {
        0
    }

    /// 64-byte cache-line-aligned descriptor for this sealed stem slot.
    #[inline]
    pub const fn descriptor(&self) -> &AudioStemDescriptor {
        &self.descriptor
    }

    /// `GLOBAL_VAS` virtual address of this stem slot's PCM buffer.
    #[inline]
    pub const fn buffer_va(&self) -> u64 {
        self.descriptor.buffer_va
    }

    /// Publication epoch of this stem slot.
    #[inline]
    pub const fn epoch(&self) -> u64 {
        self.descriptor.epoch
    }

    /// Slot index within the arena.
    #[inline]
    pub const fn slot_index(&self) -> usize {
        self.descriptor.slot_index as usize
    }

    /// Re-verifies the IEEE 802.3 CRC-32 checksum over the leased PCM frames.
    pub fn verify_integrity(&self) -> Result<(), StemArenaError> {
        self.descriptor.verify_frames(self.frames())
    }

    /// Returns a cloned `Arc<Vec<Frame>>` referencing the exact same PCM allocation (`0` copies).
    #[inline]
    pub fn pcm_arc(&self) -> Arc<Vec<Frame>> {
        Arc::clone(&self.pcm)
    }

    /// Mounts this RO-sealed stem slot directly as a zero-copy Moan [`Clip<'static>`]
    /// placed at `start` frames on a timeline (`0` PCM bytes copied).
    ///
    /// While the returned [`Clip`] remains alive, the underlying arena slot stays pinned
    /// via `Arc` strong count and cannot be overwritten or reclaimed!
    pub fn to_clip(&self, start: usize) -> Result<Clip<'static>, crate::Error> {
        let mut clip = Clip::buffer(Arc::clone(&self.pcm), start)?;
        clip.trim(0, self.descriptor.frame_count as usize)?;
        Ok(clip)
    }
}

impl Drop for StemReaderLease {
    fn drop(&mut self) {
        self.active_readers.fetch_sub(1, Ordering::Release);
    }
}

/// Reservation token for an exclusive in-place PCM write into a free stem slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StemWriteReservation {
    pub slot_index: usize,
    pub buffer_va: u64,
    pub capacity_frames: usize,
}

/// Multi-buffered, zero-copy `GLOBAL_VAS` `SXST` audio stem arena for Moan <-> Splicy handoff.
pub struct AudioStemArena {
    header: AudioStemBankHeader,
    slots: Vec<StemSlot>,
    slot_frames: usize,
    next_write_hint: usize,
}

impl AudioStemArena {
    /// Creates a new multi-buffered [`AudioStemArena`].
    pub fn new(config: AudioStemArenaConfig) -> Result<Self, StemArenaError> {
        let stride = config.validate()?;
        let reader_mask = reader_pkru_mask(config.pku_key)?;
        let header = AudioStemBankHeader::new(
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
            slots.push(StemSlot::new(
                idx as u16,
                va,
                config.slot_frames,
                config.pku_key,
                config.owner_pd,
                reader_mask,
            ));
        }
        Ok(Self {
            header,
            slots,
            slot_frames: config.slot_frames,
            next_write_hint: 0,
        })
    }

    #[inline]
    pub fn header(&self) -> &AudioStemBankHeader {
        &self.header
    }

    #[inline]
    pub fn slot_count(&self) -> usize {
        self.slots.len()
    }

    #[inline]
    pub fn slot_frames(&self) -> usize {
        self.slot_frames
    }

    /// Returns the `GLOBAL_VAS` virtual address assigned to `slot_index`.
    pub fn slot_va(&self, slot_index: usize) -> Result<u64, StemArenaError> {
        self.slots
            .get(slot_index)
            .map(|s| s.descriptor.buffer_va)
            .ok_or(StemArenaError::InvalidSlotIndex(slot_index))
    }

    /// Returns the host backing pointer for `slot_index` (for zero-copy pointer identity checks).
    pub fn slot_backing_ptr(&self, slot_index: usize) -> Result<*const Frame, StemArenaError> {
        self.slots
            .get(slot_index)
            .map(|s| s.pcm.as_ptr())
            .ok_or(StemArenaError::InvalidSlotIndex(slot_index))
    }

    /// Current lifecycle state of `slot_index`.
    pub fn slot_state(&self, slot_index: usize) -> Result<StemSlotState, StemArenaError> {
        self.slots
            .get(slot_index)
            .map(|s| s.state)
            .ok_or(StemArenaError::InvalidSlotIndex(slot_index))
    }

    /// Active reader lease / zero-copy clip reference count on `slot_index`.
    pub fn active_readers(&self, slot_index: usize) -> Result<u32, StemArenaError> {
        self.slots
            .get(slot_index)
            .map(|s| s.active_holder_count())
            .ok_or(StemArenaError::InvalidSlotIndex(slot_index))
    }

    /// Explicitly reclaims `slot_index` back to [`StemSlotState::Free`].
    ///
    /// Fails closed with [`StemArenaError::ReadersStillActive`] if any [`StemReaderLease`]
    /// or zero-copy [`Clip`] still references the slot.
    pub fn reclaim_slot(&mut self, slot_index: usize) -> Result<(), StemArenaError> {
        if self.header.revoked.load(Ordering::Acquire) != 0 {
            return Err(StemArenaError::Revoked);
        }
        let slot = self
            .slots
            .get_mut(slot_index)
            .ok_or(StemArenaError::InvalidSlotIndex(slot_index))?;
        let holders = slot.active_holder_count();
        if holders > 0 {
            return Err(StemArenaError::ReadersStillActive(holders));
        }
        if slot.state == StemSlotState::Writing {
            return Err(StemArenaError::SeqlockContended);
        }
        if self.header.active_slot.load(Ordering::Acquire) == slot_index as u32 {
            let _ = self.header.seqlock.fetch_add(1, Ordering::AcqRel);
            self.header
                .active_slot
                .store(NO_ACTIVE_SLOT, Ordering::Relaxed);
            let _ = self.header.seqlock.fetch_add(1, Ordering::Release);
        }
        slot.state = StemSlotState::Free;
        Ok(())
    }

    /// Reserves an unleased slot for exclusive in-place PCM writing (bumps slot seqlock to odd).
    pub fn begin_write_slot(&mut self) -> Result<StemWriteReservation, StemArenaError> {
        if self.header.revoked.load(Ordering::Acquire) != 0 {
            return Err(StemArenaError::Revoked);
        }
        let active = self.header.active_slot.load(Ordering::Acquire);
        let n = self.slots.len();
        let pick = self.find_candidate_slot(n, active)?;
        let slot = &mut self.slots[pick];

        let holders = slot.active_holder_count();
        if holders > 0 {
            return Err(StemArenaError::ReadersStillActive(holders));
        }
        if Arc::get_mut(&mut slot.pcm).is_none() {
            return Err(StemArenaError::ReadersStillActive(1));
        }

        let _odd = slot.seqlock.fetch_add(1, Ordering::AcqRel);
        slot.state = StemSlotState::Writing;
        self.next_write_hint = (pick + 1) % n;

        Ok(StemWriteReservation {
            slot_index: pick,
            buffer_va: slot.descriptor.buffer_va,
            capacity_frames: self.slot_frames,
        })
    }

    fn find_candidate_slot(&self, n: usize, active: u32) -> Result<usize, StemArenaError> {
        for offset in 0..n {
            let idx = (self.next_write_hint + offset) % n;
            let s = &self.slots[idx];
            if s.state == StemSlotState::Free && s.active_holder_count() == 0 {
                return Ok(idx);
            }
        }
        for offset in 0..n {
            let idx = (self.next_write_hint + offset) % n;
            if idx as u32 == active {
                continue;
            }
            let s = &self.slots[idx];
            if s.state == StemSlotState::SealedReadOnly && s.active_holder_count() == 0 {
                return Ok(idx);
            }
        }
        if (active as usize) < n {
            let idx = active as usize;
            let s = &self.slots[idx];
            if s.state == StemSlotState::SealedReadOnly && s.active_holder_count() == 0 {
                return Ok(idx);
            }
        }
        Err(StemArenaError::AllSlotsLeased)
    }

    /// Returns mutable in-place access to a reserved slot's PCM buffer (`0` copies).
    pub fn write_frames_mut(
        &mut self,
        res: StemWriteReservation,
    ) -> Result<&mut [Frame], StemArenaError> {
        let slot = self
            .slots
            .get_mut(res.slot_index)
            .ok_or(StemArenaError::InvalidSlotIndex(res.slot_index))?;
        if slot.state != StemSlotState::Writing {
            return Err(StemArenaError::SeqlockContended);
        }
        Arc::get_mut(&mut slot.pcm)
            .map(|v| v.as_mut_slice())
            .ok_or(StemArenaError::ReadersStillActive(1))
    }

    /// Aborts a write reservation, returning the slot to [`StemSlotState::Free`] with even seqlock.
    pub fn abort_write_slot(&mut self, res: StemWriteReservation) -> Result<(), StemArenaError> {
        let slot = self
            .slots
            .get_mut(res.slot_index)
            .ok_or(StemArenaError::InvalidSlotIndex(res.slot_index))?;
        if slot.state != StemSlotState::Writing {
            return Err(StemArenaError::SeqlockContended);
        }
        slot.state = StemSlotState::Free;
        let _ = slot.seqlock.fetch_add(1, Ordering::Release);
        Ok(())
    }

    /// Seals the written slot read-only (`WD=1, AD=0`), computes IEEE 802.3 CRC-32,
    /// advances the epoch, and flips [`AudioStemBankHeader::active_slot`] atomically.
    pub fn commit_write_slot(
        &mut self,
        res: StemWriteReservation,
        frame_count: usize,
        meta: StemPublishMeta,
    ) -> Result<AudioStemDescriptor, StemArenaError> {
        if self.header.revoked.load(Ordering::Acquire) != 0 {
            return Err(StemArenaError::Revoked);
        }
        if meta.sample_rate == 0 {
            return Err(StemArenaError::InvalidSampleRate(meta.sample_rate));
        }
        if frame_count > self.slot_frames {
            return Err(StemArenaError::FrameCountTooLarge {
                needed: frame_count,
                capacity: self.slot_frames,
            });
        }
        let reader_mask = self.header.reader_pkru_mask;
        let pku_key = self.header.pku_key;
        if !pkru_is_read_only(reader_mask, pku_key) {
            return Err(StemArenaError::UnsafePkruMask(reader_mask));
        }

        let slot = self
            .slots
            .get_mut(res.slot_index)
            .ok_or(StemArenaError::InvalidSlotIndex(res.slot_index))?;
        if slot.state != StemSlotState::Writing {
            return Err(StemArenaError::SeqlockContended);
        }

        let crc32 = crc32_pcm_frames(&slot.pcm[..frame_count]);
        let (new_epoch, _bank_seq) = self.header.flip_active_slot(res.slot_index as u32)?;

        let prev_odd = slot.seqlock.load(Ordering::Relaxed);
        let next_even = prev_odd.wrapping_add(1);
        slot.descriptor = AudioStemDescriptor {
            magic: SXST_ARENA_MAGIC,
            version: SXST_ARENA_VERSION,
            slot_index: res.slot_index as u16,
            buffer_va: res.buffer_va,
            epoch: new_epoch,
            start_frame: meta.start_frame,
            frame_count: frame_count as u32,
            sample_rate: meta.sample_rate,
            crc32,
            reader_pkru_mask: reader_mask,
            seqlock: next_even,
            owner_pd: self.header.owner_pd,
            pku_key,
            stem_role: meta.role as u8,
            channels: 2,
            flags: meta.flags | SXST_FLAG_RO_SEALED,
            target_lufs_centi: meta.target_lufs_centi,
            true_peak_centi: meta.true_peak_centi,
        };
        slot.state = StemSlotState::SealedReadOnly;
        slot.seqlock.store(next_even, Ordering::Release);

        Ok(slot.descriptor)
    }

    /// Publishes an audio stem in place by invoking `writer(&mut [Frame]) -> Result<usize, E>`
    /// directly on the pre-allocated slot buffer (`0` copies).
    pub fn publish_stem_in_place<F, E>(
        &mut self,
        meta: StemPublishMeta,
        writer: F,
    ) -> Result<AudioStemDescriptor, StemPublishError<E>>
    where
        F: FnOnce(&mut [Frame]) -> Result<usize, E>,
    {
        let res = self.begin_write_slot().map_err(StemPublishError::Arena)?;
        let write_result = {
            let buf = self.write_frames_mut(res).map_err(StemPublishError::Arena)?;
            writer(buf)
        };
        match write_result {
            Ok(frames_written) => self
                .commit_write_slot(res, frames_written, meta)
                .map_err(StemPublishError::Arena),
            Err(e) => {
                let _ = self.abort_write_slot(res);
                Err(StemPublishError::Writer(e))
            }
        }
    }

    /// Renders dry Moan [`Track`]s directly into a reserved arena slot (`0` copies, `0` temp files)
    /// and RO-seals the published stem for Splicy consumption.
    pub fn render_tracks_into_slot(
        &mut self,
        tracks: &[Track<'_>],
        start: usize,
        frame_count: usize,
        mut meta: StemPublishMeta,
    ) -> Result<AudioStemDescriptor, StemArenaError> {
        if frame_count > self.slot_frames {
            return Err(StemArenaError::FrameCountTooLarge {
                needed: frame_count,
                capacity: self.slot_frames,
            });
        }
        meta.start_frame = start as u64;
        let res = self.begin_write_slot()?;
        {
            let buf = self.write_frames_mut(res)?;
            render(tracks, start, &mut buf[..frame_count]);
        }
        self.commit_write_slot(res, frame_count, meta)
    }

    /// Renders processed Moan [`Track`]s (with per-track effects/distortion/master gain) directly
    /// into a reserved arena slot (`0` copies, `0` WAV bounce) and RO-seals it.
    pub fn render_processed_into_slot(
        &mut self,
        tracks: &mut [Track<'_>],
        start: usize,
        frame_count: usize,
        master_percent: u16,
        mut meta: StemPublishMeta,
    ) -> Result<AudioStemDescriptor, StemArenaError> {
        if frame_count > self.slot_frames {
            return Err(StemArenaError::FrameCountTooLarge {
                needed: frame_count,
                capacity: self.slot_frames,
            });
        }
        meta.start_frame = start as u64;
        let res = self.begin_write_slot()?;
        {
            let buf = self.write_frames_mut(res)?;
            render_processed_observed_master(
                tracks,
                start,
                &mut buf[..frame_count],
                master_percent,
                |_, _| {},
            );
        }
        self.commit_write_slot(res, frame_count, meta)
    }

    /// Acquires a zero-copy RO-sealed [`StemReaderLease`] for the latest published stem slot.
    pub fn acquire_latest(&self) -> Result<StemReaderLease, StemArenaError> {
        let (snap, _retries) = self.header.snapshot_with_retry(16)?;
        if snap.revoked {
            return Err(StemArenaError::Revoked);
        }
        if snap.active_slot == NO_ACTIVE_SLOT || snap.published_count == 0 {
            return Err(StemArenaError::NoPublishedSlot);
        }
        self.acquire_slot(snap.active_slot as usize)
    }

    /// Acquires a zero-copy RO-sealed [`StemReaderLease`] for `slot_index`.
    pub fn acquire_slot(&self, slot_index: usize) -> Result<StemReaderLease, StemArenaError> {
        if self.header.revoked.load(Ordering::Acquire) != 0 {
            return Err(StemArenaError::Revoked);
        }
        let slot = self
            .slots
            .get(slot_index)
            .ok_or(StemArenaError::InvalidSlotIndex(slot_index))?;

        let seq1 = slot.seqlock.load(Ordering::Acquire);
        if (seq1 & 1) != 0 {
            return Err(StemArenaError::SeqlockContended);
        }
        if slot.state != StemSlotState::SealedReadOnly {
            return Err(StemArenaError::SlotNotSealed);
        }

        let desc = slot.descriptor;
        if !pkru_is_read_only(desc.reader_pkru_mask, desc.pku_key)
            || pkru_allows_write(desc.reader_pkru_mask, desc.pku_key)
        {
            return Err(StemArenaError::UnsafePkruMask(desc.reader_pkru_mask));
        }

        let mut cur = slot.active_readers.load(Ordering::Acquire);
        loop {
            let next = cur.checked_add(1).ok_or(StemArenaError::TooManyReaders)?;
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
            return Err(StemArenaError::SeqlockContended);
        }

        let pcm = Arc::clone(&slot.pcm);
        if let Err(e) = desc.verify_frames(&pcm[..desc.frame_count as usize]) {
            slot.active_readers.fetch_sub(1, Ordering::Release);
            return Err(e);
        }

        Ok(StemReaderLease {
            descriptor: desc,
            pcm,
            active_readers: Arc::clone(&slot.active_readers),
        })
    }

    /// Permanently revokes the stem arena, refusing new writes and new reader leases.
    pub fn revoke(&mut self) {
        self.header.mark_revoked();
        for slot in &mut self.slots {
            slot.state = StemSlotState::Revoked;
        }
    }

    /// Returns `true` iff the arena is revoked and every slot has `0` active leases/clips.
    pub fn can_free_backing_memory(&self) -> bool {
        self.header.revoked.load(Ordering::Acquire) != 0
            && self.slots.iter().all(|s| s.active_holder_count() == 0)
    }

    #[cfg(test)]
    pub(crate) fn corrupt_sample_for_test(&mut self, slot_index: usize, frame_index: usize) {
        let slot = &mut self.slots[slot_index];
        if let Some(buf) = Arc::get_mut(&mut slot.pcm) {
            buf[frame_index][0] = buf[frame_index][0].wrapping_add(1);
        }
    }

    #[cfg(test)]
    pub(crate) fn forge_slot_pkru_for_test(&mut self, slot_index: usize, pkru_mask: u32) {
        self.slots[slot_index].descriptor.reader_pkru_mask = pkru_mask;
    }
}

/// Error returned by [`AudioStemArena::publish_stem_in_place`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StemPublishError<E> {
    Arena(StemArenaError),
    Writer(E),
}

/// Monotonic consumer tracking wraparound-safe epoch progression across `u64::MAX -> 0`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StemArenaConsumer {
    last_seen_epoch: Option<u64>,
    pub stems_consumed: u64,
    pub frames_consumed: u64,
    pub bytes_copied: u64,
}

impl StemArenaConsumer {
    pub const fn new() -> Self {
        Self {
            last_seen_epoch: None,
            stems_consumed: 0,
            frames_consumed: 0,
            bytes_copied: 0,
        }
    }

    #[inline]
    pub const fn last_seen_epoch(&self) -> Option<u64> {
        self.last_seen_epoch
    }

    /// Polls the next newer sealed stem from `arena`, rejecting stale or duplicate epochs
    /// while handling `u64::MAX -> 0` wraparound cleanly via [`epoch_after`].
    pub fn poll_next(&mut self, arena: &AudioStemArena) -> Result<StemReaderLease, StemArenaError> {
        let lease = arena.acquire_latest()?;
        let epoch = lease.epoch();
        if let Some(prev) = self.last_seen_epoch {
            if !epoch_after(epoch, prev) {
                return Err(StemArenaError::StaleEpoch {
                    last_seen: prev,
                    found: epoch,
                });
            }
        }
        self.last_seen_epoch = Some(epoch);
        self.stems_consumed = self.stems_consumed.wrapping_add(1);
        self.frames_consumed = self
            .frames_consumed
            .wrapping_add(lease.descriptor().frame_count as u64);
        self.bytes_copied += lease.bytes_copied() as u64;
        Ok(lease)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicBool;
    use std::thread;

    fn test_config(slots: usize, slot_frames: usize) -> AudioStemArenaConfig {
        AudioStemArenaConfig {
            base_va: 0x0000_6000_0000_0000,
            slot_count: slots,
            slot_frames,
            owner_pd: 13,   // Moan PD
            consumer_pd: 12, // Splicy PD
            pku_key: 6,
            cap_slot: 318,
            initial_epoch: 0,
        }
    }

    #[test]
    fn descriptors_and_header_are_exact_64b_cache_line_aligned() {
        assert_eq!(size_of::<AudioStemBankHeader>(), 64);
        assert_eq!(align_of::<AudioStemBankHeader>(), 64);
        assert_eq!(size_of::<AudioStemDescriptor>(), 64);
        assert_eq!(align_of::<AudioStemDescriptor>(), 64);
    }

    #[test]
    fn crc32_matches_ieee_vector_and_pcm_byte_equivalence() {
        assert_eq!(crc32_ieee(b"123456789"), 0xCBF4_3926);
        let frames: [Frame; 3] = [[0x1234, -0x5678], [1000, -1000], [i16::MAX, i16::MIN]];
        let mut raw = Vec::new();
        for [l, r] in frames {
            raw.extend_from_slice(&l.to_le_bytes());
            raw.extend_from_slice(&r.to_le_bytes());
        }
        assert_eq!(crc32_pcm_frames(&frames), crc32_ieee(&raw));
    }

    #[test]
    fn pku_masks_enforce_strict_wd1_ad0_read_only() {
        assert_eq!(validate_pku_key(0), Err(StemArenaError::InvalidPkuKey(0)));
        assert_eq!(validate_pku_key(16), Err(StemArenaError::InvalidPkuKey(16)));
        for key in MIN_PKU_KEY..=MAX_PKU_KEY {
            let ro = reader_pkru_mask(key).unwrap();
            assert!(pkru_is_read_only(ro, key));
            assert!(pkru_allows_read(ro, key));
            assert!(!pkru_allows_write(ro, key));
            let rw = owner_rw_pkru_mask(key).unwrap();
            assert!(!pkru_is_read_only(rw, key));
            assert!(pkru_allows_write(rw, key));
            let downgraded = apply_reader_pkru(rw, key).unwrap();
            assert!(pkru_is_read_only(downgraded, key));
            assert!(!pkru_allows_read(revoked_pkru_mask(), key));
        }
    }

    #[test]
    fn zero_copy_stem_handoff_and_direct_moan_clip_reclamation_pinning() {
        // Splicy -> Moan incoming stem arena (2 slots, 256 frames each).
        let mut incoming = AudioStemArena::new(test_config(2, 256)).unwrap();
        let slot0_ptr = incoming.slot_backing_ptr(0).unwrap();

        let desc = incoming
            .publish_stem_in_place(StemPublishMeta::new(StemBusRole::Dialogue, 4800), |buf| -> Result<usize, ()> {
                for (i, f) in buf[..128].iter_mut().enumerate() {
                    let s = (i as i16).wrapping_mul(120);
                    *f = [s, -s];
                }
                Ok(128)
            })
            .unwrap();
        assert_eq!(desc.epoch, 1);
        assert_eq!(desc.frame_count, 128);
        assert!(pkru_is_read_only(desc.reader_pkru_mask, 6));

        // Consumer acquires zero-copy lease and mounts it directly onto a Moan Track as a Clip!
        let lease = incoming.acquire_latest().unwrap();
        assert_eq!(lease.bytes_copied(), 0);
        assert_eq!(lease.frames().as_ptr(), slot0_ptr); // 0 payload copies!

        let clip = lease.to_clip(0).unwrap();
        assert_eq!(clip.len(), 128);
        assert_eq!(clip.source_frames().as_ptr(), slot0_ptr); // Clip shares exact slot memory!

        // Drop the lease while `clip` is STILL mounted on the track -> slot 0 MUST stay pinned!
        drop(lease);
        assert_eq!(incoming.active_readers(0).unwrap(), 1);
        assert_eq!(
            incoming.reclaim_slot(0),
            Err(StemArenaError::ReadersStillActive(1))
        );

        // Build a Moan track with the zero-copy stem clip and render mastered output directly
        // into an outgoing Moan -> Splicy AudioStemArena (0 WAV files, 0 copies)!
        let mut track = Track::new();
        track.clips.push(clip);
        track.set_volume(50).unwrap(); // -6 dB trim during mastering

        let mut outgoing = AudioStemArena::new(AudioStemArenaConfig {
            base_va: 0x0000_7000_0000_0000,
            slot_count: 2,
            slot_frames: 256,
            owner_pd: 13,
            consumer_pd: 12,
            pku_key: 7,
            cap_slot: 319,
            initial_epoch: 0,
        })
        .unwrap();

        let out_meta = StemPublishMeta::new(StemBusRole::Master, 0)
            .mastered(TARGET_LUFS_BROADCAST_CENTI, DEFAULT_TRUE_PEAK_CENTI);
        let out_desc = outgoing
            .render_processed_into_slot(&mut [track], 0, 128, 100, out_meta)
            .unwrap();
        assert_eq!(
            out_desc.flags & (SXST_FLAG_MASTERED | SXST_FLAG_LOUDNESS_NORMALIZED | SXST_FLAG_RO_SEALED),
            SXST_FLAG_MASTERED | SXST_FLAG_LOUDNESS_NORMALIZED | SXST_FLAG_RO_SEALED
        );

        // Splicy reads mastered stem directly out of outgoing arena (0 copies).
        let out_ptr = outgoing.slot_backing_ptr(out_desc.slot_index as usize).unwrap();
        let mastered_lease = outgoing.acquire_latest().unwrap();
        assert_eq!(mastered_lease.bytes_copied(), 0);
        assert_eq!(mastered_lease.frames().as_ptr(), out_ptr);
        assert_eq!(mastered_lease.frames()[10], [600, -600]); // 50% of [1200, -1200]

        // Track was moved & dropped above -> clip dropped -> incoming slot 0 is now reclaimable!
        assert_eq!(incoming.active_readers(0).unwrap(), 0);
        assert!(incoming.reclaim_slot(0).is_ok());
        assert_eq!(incoming.slot_state(0).unwrap(), StemSlotState::Free);
    }

    #[test]
    fn wire_codec_interoperates_with_splicy_media_slot_descriptor() {
        let mut arena = AudioStemArena::new(test_config(2, 1024)).unwrap();
        let meta = StemPublishMeta::new(StemBusRole::Voiceover, 48_000)
            .mastered(TARGET_LUFS_YOUTUBE_CENTI, DEFAULT_TRUE_PEAK_CENTI);
        let desc = arena
            .publish_stem_in_place(meta, |buf| -> Result<usize, ()> {
                buf[..64].fill([42, -42]);
                Ok(64)
            })
            .unwrap();

        // Native 64-byte round-trip.
        let native_wire = desc.to_wire_bytes();
        let native_dec = AudioStemDescriptor::from_wire_bytes(&native_wire).unwrap();
        assert_eq!(native_dec, desc);

        // Cross-crate Splicy MediaSlotDescriptor 64-byte wire compatibility!
        let splicy_wire = desc.to_splicy_media_slot_wire_bytes(1024 * 4);
        assert_eq!(&splicy_wire[0..4], b"SXST");
        assert_eq!(splicy_wire[6], SPLICY_MEDIA_KIND_AUDIO_STEM_S16_STEREO);
        assert_eq!(splicy_wire[7], 6); // pku_key

        let roundtripped = AudioStemDescriptor::from_splicy_media_slot_wire_bytes(&splicy_wire).unwrap();
        assert_eq!(roundtripped.buffer_va, desc.buffer_va);
        assert_eq!(roundtripped.epoch, desc.epoch);
        assert_eq!(roundtripped.start_frame, 48_000); // 1_000_000 us @ 48 kHz -> 48_000 frames
        assert_eq!(roundtripped.frame_count, 64);
        assert_eq!(roundtripped.crc32, desc.crc32);
        assert_eq!(roundtripped.reader_pkru_mask, desc.reader_pkru_mask);
        assert_eq!(roundtripped.role().unwrap(), StemBusRole::Voiceover);
    }

    #[test]
    fn reader_lease_reclamation_safety_and_all_slots_leased_backpressure() {
        let mut arena = AudioStemArena::new(test_config(2, 128)).unwrap();
        let slot0_ptr = arena.slot_backing_ptr(0).unwrap();

        let meta = StemPublishMeta::new(StemBusRole::Music, 0);
        let _d0 = arena
            .publish_stem_in_place(meta, |b| -> Result<usize, ()> {
                b[..32].fill([11, -11]);
                Ok(32)
            })
            .unwrap();
        let lease0_a = arena.acquire_latest().unwrap();
        let lease0_b = arena.acquire_latest().unwrap();
        assert_eq!(arena.active_readers(0).unwrap(), 2);

        // Slot 1 is free -> publish succeeds there.
        let d1 = arena
            .publish_stem_in_place(meta, |b| -> Result<usize, ()> {
                b[..32].fill([22, -22]);
                Ok(32)
            })
            .unwrap();
        assert_eq!(d1.slot_index, 1);
        let lease1 = arena.acquire_latest().unwrap();

        // All slots leased -> producer fails closed.
        assert_eq!(arena.begin_write_slot(), Err(StemArenaError::AllSlotsLeased));

        // Releasing both leases on slot 0 frees slot 0 for in-place reuse with same pointer.
        drop(lease0_a);
        assert_eq!(arena.begin_write_slot(), Err(StemArenaError::AllSlotsLeased));
        drop(lease0_b);

        let d2 = arena
            .publish_stem_in_place(meta, |b| -> Result<usize, ()> {
                b[..32].fill([33, -33]);
                Ok(32)
            })
            .unwrap();
        assert_eq!(d2.slot_index, 0);
        assert_eq!(arena.slot_backing_ptr(0).unwrap(), slot0_ptr);

        // Slot 1 lease remains completely intact.
        assert_eq!(lease1.frames(), &[[22, -22]; 32]);
        assert!(lease1.verify_integrity().is_ok());
    }

    #[test]
    fn epoch_wraparound_across_u64_max_to_zero_and_seqlock_wraparound() {
        let mut cfg = test_config(2, 64);
        cfg.initial_epoch = u64::MAX - 2;
        let mut arena = AudioStemArena::new(cfg).unwrap();
        arena.header().set_seqlock_even(u32::MAX - 1).unwrap();

        let mut consumer = StemArenaConsumer::new();
        let meta = StemPublishMeta::new(StemBusRole::Sfx, 0);

        let expected = [u64::MAX - 1, u64::MAX, 0, 1, 2];
        for (idx, &exp_epoch) in expected.iter().enumerate() {
            let val = (idx as i16 + 1) * 500;
            let desc = arena
                .publish_stem_in_place(meta, |b| -> Result<usize, ()> {
                    b[..16].fill([val, -val]);
                    Ok(16)
                })
                .unwrap();
            assert_eq!(desc.epoch, exp_epoch);

            let lease = consumer.poll_next(&arena).unwrap();
            assert_eq!(lease.epoch(), exp_epoch);
            assert_eq!(lease.frames()[0], [val, -val]);
            assert_eq!(lease.bytes_copied(), 0);

            assert_eq!(
                consumer.poll_next(&arena).err(),
                Some(StemArenaError::StaleEpoch {
                    last_seen: exp_epoch,
                    found: exp_epoch,
                })
            );
        }

        assert_eq!(consumer.stems_consumed, 5);
        assert_eq!(consumer.frames_consumed, 80);
        assert_eq!(consumer.bytes_copied, 0);

        let final_seq = arena.header().seqlock.load(Ordering::Acquire);
        assert_eq!(final_seq & 1, 0);
        assert_eq!(final_seq, 8);
    }

    #[test]
    fn crc32_tampering_unsafe_pkru_seqlock_contention_and_revocation_fail_closed() {
        let mut arena = AudioStemArena::new(test_config(2, 64)).unwrap();
        assert_eq!(arena.acquire_latest().err(), Some(StemArenaError::NoPublishedSlot));

        let meta = StemPublishMeta::new(StemBusRole::Ambience, 0);
        let _d0 = arena
            .publish_stem_in_place(meta, |b| -> Result<usize, ()> {
                b[..32].fill([777, -777]);
                Ok(32)
            })
            .unwrap();

        // Active write reservation on slot 1 sets odd seqlock -> contended!
        let res1 = arena.begin_write_slot().unwrap();
        assert_eq!(arena.acquire_slot(1).err(), Some(StemArenaError::SeqlockContended));
        arena.abort_write_slot(res1).unwrap();

        // Forged RW PKRU mask rejected.
        let rw = owner_rw_pkru_mask(6).unwrap();
        arena.forge_slot_pkru_for_test(0, rw);
        assert_eq!(
            arena.acquire_slot(0).err(),
            Some(StemArenaError::UnsafePkruMask(rw))
        );

        // Restore RO PKRU mask and flip 1 LSB in sample 5 -> CRC-32 catches it!
        arena.forge_slot_pkru_for_test(0, reader_pkru_mask(6).unwrap());
        arena.corrupt_sample_for_test(0, 5);
        assert!(matches!(
            arena.acquire_slot(0),
            Err(StemArenaError::CrcMismatch { .. })
        ));

        // Publish clean slot 1, lease it, revoke arena -> new leases refused; memory held until drop.
        let _d1 = arena
            .publish_stem_in_place(meta, |b| -> Result<usize, ()> {
                b[..32].fill([888, -888]);
                Ok(32)
            })
            .unwrap();
        let live = arena.acquire_latest().unwrap();
        arena.revoke();
        assert_eq!(arena.acquire_latest().err(), Some(StemArenaError::Revoked));
        assert_eq!(arena.begin_write_slot().err(), Some(StemArenaError::Revoked));
        assert!(!arena.can_free_backing_memory());
        drop(live);
        assert!(arena.can_free_backing_memory());
    }

    #[test]
    fn concurrent_seqlock_flips_preserve_atomic_snapshots_across_epoch_wrap() {
        let header = Arc::new(
            AudioStemBankHeader::new(
                0x0000_8000_0000_0000,
                4,
                4096,
                13,
                12,
                8,
                512,
                u64::MAX - 250,
            )
            .unwrap(),
        );
        let done = Arc::new(AtomicBool::new(false));

        let wh = Arc::clone(&header);
        let wd = Arc::clone(&done);
        let writer = thread::spawn(move || {
            for i in 0..1500u32 {
                wh.flip_active_slot(i % 4).unwrap();
            }
            wd.store(true, Ordering::Release);
        });

        let rh = Arc::clone(&header);
        let rd = Arc::clone(&done);
        let reader = thread::spawn(move || {
            let mut last_count = 0u64;
            let mut last_epoch: Option<u64> = None;
            while !rd.load(Ordering::Acquire) {
                if let Ok(snap) = rh.try_snapshot() {
                    assert_eq!(snap.seqlock & 1, 0);
                    assert!(snap.published_count >= last_count);
                    if snap.published_count > 0 {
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
        assert_eq!(header.published_count.load(Ordering::Acquire), 1500);
        assert_eq!(header.epoch.load(Ordering::Acquire), 1249);
    }

    #[test]
    fn render_tracks_into_slot_dry_mix_matches_direct_render() {
        let src: [Frame; 64] = [[1000, -2000]; 64];
        let mut track = Track::new();
        track.clips.push(Clip::new(&src, 0).unwrap());
        track.set_volume(150).unwrap();

        let mut expected = vec![[0i16; 2]; 64];
        render(&[track.clone()], 0, &mut expected);

        let mut arena = AudioStemArena::new(test_config(2, 128)).unwrap();
        let desc = arena
            .render_tracks_into_slot(&[track], 0, 64, StemPublishMeta::new(StemBusRole::Dialogue, 0))
            .unwrap();
        assert_eq!(desc.frame_count, 64);

        let lease = arena.acquire_latest().unwrap();
        assert_eq!(lease.frames(), expected.as_slice());
        assert_eq!(lease.bytes_copied(), 0);
    }
}
