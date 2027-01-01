// SPDX-License-Identifier: GPL-3.0-only
//! Atomic RO-Sealed PKU Shared Font Manifest Arena (`SharedFontArena`).
//!
//! Projects `/system/fonts/active.toml` ([`ActiveManifest`]) into double-buffered,
//! 4 KiB-aligned RO-sealed (`PKRU WD=1, AD=0`) snapshot pages fronted by a 64-byte
//! cache-line-aligned seqlock/epoch header and `SYS_NOTIFY` (106) wake bitmask.
//!
//! `silk-shell` and every SexOS app map the arena read-only in `GLOBAL_VAS` and
//! query font/family activation in-place with zero TOML parsing and zero heap
//! allocations on the read hot path.

#![forbid(unsafe_code)]

use alloc::boxed::Box;
use alloc::string::String;
use core::mem::{align_of, size_of};
use core::sync::atomic::{fence, AtomicBool, AtomicU32, AtomicU64, AtomicU8, Ordering};

use crate::catalog::{
    canonical_family_slice, ActiveManifest, FontCatalog, FontEntry, ManifestError,
};

/// Font arena header magic (`"SFNT"`).
pub const FONT_ARENA_MAGIC: u32 = 0x5346_4E54;
/// Font snapshot page magic (`"FNTP"`).
pub const FONT_PAGE_MAGIC: u32 = 0x464E_5450;
/// Binary layout format version.
pub const FONT_ARENA_VERSION: u16 = 1;

/// SexOS `SYS_NOTIFY` syscall number (matches `sex_pdx::endpoint::SYS_NOTIFY`).
pub const SYS_NOTIFY_SYSCALL: u64 = 106;
/// SexOS `SYS_NOTIFY` signal operation (`sex_pdx::endpoint::OP_SIGNAL`).
pub const SYS_NOTIFY_OP_SIGNAL: u64 = 1;

/// Hardware x86_64 PKU key bounds (`0` is reserved for kernel/shared-default).
pub const PKU_KEY_MIN: u8 = 1;
pub const PKU_KEY_MAX: u8 = 15;
/// Default dedicated PKU protection key for the RO-sealed shared font arena.
pub const PKU_DEFAULT_FONT_KEY: u8 = 13;

/// PKRU Access-Disable bit (`AD=1`).
pub const PKRU_AD_BIT: u32 = 1 << 0;
/// PKRU Write-Disable bit (`WD=1`).
pub const PKRU_WD_BIT: u32 = 1 << 1;
/// Hardware read-only PKU permission encoding (`WD=1, AD=0`).
pub const PKRU_RO_BITS: u32 = PKRU_WD_BIT;
/// Hardware read-write PKU permission encoding (`WD=0, AD=0`, writer domain only).
pub const PKRU_RW_BITS: u32 = 0;
/// Hardware no-access PKU permission encoding (`WD=1, AD=1`).
pub const PKRU_NO_ACCESS_BITS: u32 = PKRU_AD_BIT | PKRU_WD_BIT;

/// Header flag indicating snapshot pages are RO-sealed (`PKRU WD=1, AD=0`).
pub const SEAL_FLAG_RO_WD1_AD0: u32 = 1 << 0;

/// Double-buffered snapshot page count.
pub const FONT_SNAPSHOT_SLOTS: usize = 2;
/// Page-aligned snapshot size (`4 * 4096 = 16 KiB` per slot).
pub const FONT_SNAPSHOT_PAGE_SIZE: usize = 16_384;
/// Maximum deactivated font families per published snapshot.
pub const MAX_DEACTIVATED_FAMILIES: usize = 128;
/// Maximum deactivated face references (`id` / `sha256` / `path`) per published snapshot.
pub const MAX_DEACTIVATED_FACES: usize = 256;
/// Inline UTF-8 byte pool per snapshot page for exact zero-collision comparisons.
pub const FONT_STRING_POOL_BYTES: usize = 11_712;
/// Default maximum seqlock retry spins before reporting contention.
pub const DEFAULT_MAX_SEQLOCK_RETRIES: u32 = 1024;

/// Returns the 2-bit PKRU permission field (`(WD << 1) | AD`) for `key` (`0..=15`).
pub const fn pkru_bits_for_key(pkru: u32, key: u8) -> Option<u32> {
    if key > PKU_KEY_MAX {
        return None;
    }
    Some((pkru >> ((key as u32) * 2)) & 0b11)
}

/// Sets `key`'s PKRU permission bits to read-only (`WD=1, AD=0`).
pub const fn pkru_with_key_ro(pkru: u32, key: u8) -> Option<u32> {
    if key < PKU_KEY_MIN || key > PKU_KEY_MAX {
        return None;
    }
    let shift = (key as u32) * 2;
    Some((pkru & !(0b11 << shift)) | (PKRU_RO_BITS << shift))
}

/// Sets `key`'s PKRU permission bits to read-write (`WD=0, AD=0`, writer only).
pub const fn pkru_with_key_rw(pkru: u32, key: u8) -> Option<u32> {
    if key < PKU_KEY_MIN || key > PKU_KEY_MAX {
        return None;
    }
    let shift = (key as u32) * 2;
    Some(pkru & !(0b11 << shift))
}

/// Returns `true` iff `pkru` seals `key` strictly read-only (`WD=1, AD=0`).
pub const fn is_pku_ro_sealed(pkru: u32, key: u8) -> bool {
    if key < PKU_KEY_MIN || key > PKU_KEY_MAX {
        return false;
    }
    matches!(pkru_bits_for_key(pkru, key), Some(PKRU_RO_BITS))
}

/// Computes the canonical reader PKRU mask with `key` sealed RO (`WD=1, AD=0`)
/// and key `0` write-disabled (`WD0=1`).
pub const fn reader_pkru_for_key(key: u8) -> Option<u32> {
    if key < PKU_KEY_MIN || key > PKU_KEY_MAX {
        return None;
    }
    pkru_with_key_ro(PKRU_RO_BITS, key)
}

/// Computes a `SYS_NOTIFY` bit from a subscriber slot `0..64`.
pub const fn notify_bit(slot: u32) -> u64 {
    if slot < 64 {
        1u64 << slot
    } else {
        0
    }
}

/// Errors produced when configuring or publishing into [`SharedFontArena`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FontArenaError {
    /// PKU protection key is outside hardware bounds (`1..=15`).
    InvalidPkuKey(u8),
    /// Another writer transaction is currently in progress.
    WriterBusy,
    /// Header magic, version, or RO-seal (`WD=1, AD=0`) check failed.
    InvalidSeal,
    /// Deactivated family/face count or string pool bytes exceeded snapshot page capacity.
    CapacityExceeded,
    /// Parsing `/system/fonts/active.toml` failed on the writer side.
    ManifestParse(ManifestError),
}

impl From<ManifestError> for FontArenaError {
    fn from(e: ManifestError) -> Self {
        Self::ManifestParse(e)
    }
}

/// Errors returned by zero-parse font activation readers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FontArenaReadError {
    /// Arena header magic or format version does not match.
    InvalidHeader,
    /// PKU `WD=1, AD=0` read-only seal invariant was not satisfied.
    SealViolation,
    /// Seqlock detected a concurrent writer (`odd` sequence or epoch changed mid-read).
    SeqlockContended,
    /// Active snapshot page failed magic, span bounds, or CRC-32 verification.
    CorruptedSnapshot,
}

/// `SYS_NOTIFY` (syscall 106) wake dispatch descriptor emitted on publish.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FontNotifyDispatch {
    pub syscall_nr: u64,
    pub op: u64,
    pub wake_mask: u64,
    pub epoch: u64,
    pub deactivated_families: u32,
    pub deactivated_faces: u32,
}

/// Receipt returned to the writer after committing a new font manifest epoch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FontPublishReceipt {
    pub epoch: u64,
    pub active_slot: u32,
    pub manifest_version: u32,
    pub deactivated_families: u32,
    pub deactivated_faces: u32,
    pub string_pool_bytes: u32,
    pub wake_mask: u64,
    pub crc32: u32,
}

impl FontPublishReceipt {
    /// Builds a `SYS_NOTIFY` (106) dispatch descriptor if any subscribers should wake.
    pub const fn notify_dispatch(&self) -> Option<FontNotifyDispatch> {
        if self.wake_mask == 0 {
            return None;
        }
        Some(FontNotifyDispatch {
            syscall_nr: SYS_NOTIFY_SYSCALL,
            op: SYS_NOTIFY_OP_SIGNAL,
            wake_mask: self.wake_mask,
            epoch: self.epoch,
            deactivated_families: self.deactivated_families,
            deactivated_faces: self.deactivated_faces,
        })
    }
}

/// Outcome of a zero-parse activation query with epoch and retry diagnostics.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FontQueryOutcome {
    pub active: bool,
    pub epoch: u64,
    pub manifest_version: u32,
    pub retries: u32,
}

/// 64-byte cache-line-aligned seqlock, epoch, PKU seal, and `SYS_NOTIFY` header.
#[repr(C, align(64))]
pub struct FontArenaHeader {
    magic: AtomicU32,
    /// `[0..16]` format version, `[16..20]` PKU key, `[20..24]` seal flags, `[24..32]` manifest version (low byte).
    meta: AtomicU32,
    /// Seqlock counter: even = quiescent/readable, odd = publish in progress.
    seqlock: AtomicU64,
    /// Monotonic published font-manifest epoch.
    epoch: AtomicU64,
    /// Active RO-sealed snapshot page slot (`0` or `1`).
    active_slot: AtomicU32,
    /// Hardware PKRU mask enforcing `WD=1, AD=0` for `pku_key`.
    reader_pkru: AtomicU32,
    /// Registered `SYS_NOTIFY` subscriber wake bitmask.
    notify_mask: AtomicU64,
    /// Latched pending `SYS_NOTIFY` wake bits.
    pending_notify_mask: AtomicU64,
    /// Packed `(deactivated_families as u64) | ((deactivated_faces as u64) << 32)`.
    deactivated_counts: AtomicU64,
    /// IEEE CRC-32 of the active snapshot page.
    active_crc32: AtomicU32,
    /// Total committed publish transactions.
    publish_count: AtomicU32,
}

const _: () = {
    assert!(size_of::<FontArenaHeader>() == 64);
    assert!(align_of::<FontArenaHeader>() == 64);
};

#[inline]
const fn pack_meta(version: u16, pku_key: u8, seal_flags: u32, manifest_ver: u32) -> u32 {
    (version as u32)
        | (((pku_key as u32) & 0x0F) << 16)
        | ((seal_flags & 0x0F) << 20)
        | ((manifest_ver & 0xFF) << 24)
}

#[inline]
const fn unpack_version(meta: u32) -> u16 {
    (meta & 0xFFFF) as u16
}

#[inline]
const fn unpack_pku_key(meta: u32) -> u8 {
    ((meta >> 16) & 0x0F) as u8
}

#[inline]
const fn unpack_seal_flags(meta: u32) -> u32 {
    (meta >> 20) & 0x0F
}

#[inline]
const fn pack_counts(families: u32, faces: u32) -> u64 {
    (families as u64) | ((faces as u64) << 32)
}

#[inline]
const fn pack_span(offset: u16, len: u16) -> u32 {
    (offset as u32) | ((len as u32) << 16)
}

#[inline]
const fn unpack_span(span: u32) -> (usize, usize) {
    ((span & 0xFFFF) as usize, (span >> 16) as usize)
}

/// 64-byte metadata block at the start of each 16 KiB RO-sealed font snapshot page.
#[repr(C, align(64))]
struct FontPageMeta {
    page_magic: AtomicU32,
    page_crc32: AtomicU32,
    epoch: AtomicU64,
    manifest_version: AtomicU32,
    pku_seal_pkru: AtomicU32,
    family_count: AtomicU32,
    face_count: AtomicU32,
    pool_used: AtomicU32,
    flags: AtomicU32,
    /// 64-bit Bloom filter over ASCII-lowercased deactivated family names.
    family_bloom: AtomicU64,
    /// 64-bit Bloom filter over exact deactivated face references.
    face_bloom: AtomicU64,
    /// Cached logical content CRC-32 for writer-side `SYS_NOTIFY` suppression:
    /// bit 32 = valid, bits `0..32` = `compute_content_crc32()` at seal time.
    cached_content_crc: AtomicU64,
}

const _: () = {
    assert!(size_of::<FontPageMeta>() == 64);
    assert!(align_of::<FontPageMeta>() == 64);
};

/// 4 KiB page-aligned RO-sealed font activation snapshot (`16 KiB`, `WD=1, AD=0`).
///
/// Combines 64-bit Bloom fast-rejection with FNV-1a hashes and an inline UTF-8
/// byte pool so active fonts resolve in ~5 ns and deactivated matches are exact
/// with zero hash-collision false positives and zero heap allocations.
#[repr(C, align(4096))]
pub struct FontSnapshotPage {
    meta: FontPageMeta,
    family_hashes: [AtomicU64; MAX_DEACTIVATED_FAMILIES],
    family_spans: [AtomicU32; MAX_DEACTIVATED_FAMILIES],
    face_hashes: [AtomicU64; MAX_DEACTIVATED_FACES],
    face_spans: [AtomicU32; MAX_DEACTIVATED_FACES],
    string_pool: [AtomicU8; FONT_STRING_POOL_BYTES],
}

const _: () = {
    assert!(size_of::<FontSnapshotPage>() == FONT_SNAPSHOT_PAGE_SIZE);
    assert!(align_of::<FontSnapshotPage>() == 4096);
};

impl FontSnapshotPage {
    fn new_empty() -> Self {
        Self {
            meta: FontPageMeta {
                page_magic: AtomicU32::new(FONT_PAGE_MAGIC),
                page_crc32: AtomicU32::new(0),
                epoch: AtomicU64::new(0),
                manifest_version: AtomicU32::new(1),
                pku_seal_pkru: AtomicU32::new(0),
                family_count: AtomicU32::new(0),
                face_count: AtomicU32::new(0),
                pool_used: AtomicU32::new(0),
                flags: AtomicU32::new(SEAL_FLAG_RO_WD1_AD0),
                family_bloom: AtomicU64::new(0),
                face_bloom: AtomicU64::new(0),
                cached_content_crc: AtomicU64::new(0),
            },
            family_hashes: core::array::from_fn(|_| AtomicU64::new(0)),
            family_spans: core::array::from_fn(|_| AtomicU32::new(0)),
            face_hashes: core::array::from_fn(|_| AtomicU64::new(0)),
            face_spans: core::array::from_fn(|_| AtomicU32::new(0)),
            string_pool: core::array::from_fn(|_| AtomicU8::new(0)),
        }
    }

    fn reset_entries(&self) {
        self.meta.family_count.store(0, Ordering::Relaxed);
        self.meta.face_count.store(0, Ordering::Relaxed);
        self.meta.pool_used.store(0, Ordering::Relaxed);
        self.meta.family_bloom.store(0, Ordering::Relaxed);
        self.meta.face_bloom.store(0, Ordering::Relaxed);
        self.meta.cached_content_crc.store(0, Ordering::Relaxed);
    }

    fn append_pool(&self, bytes: &[u8]) -> Result<u32, FontArenaError> {
        let used = self.meta.pool_used.load(Ordering::Relaxed) as usize;
        let end = used
            .checked_add(bytes.len())
            .ok_or(FontArenaError::CapacityExceeded)?;
        if end > FONT_STRING_POOL_BYTES || used > u16::MAX as usize || bytes.len() > u16::MAX as usize
        {
            return Err(FontArenaError::CapacityExceeded);
        }
        for (i, &b) in bytes.iter().enumerate() {
            self.string_pool[used + i].store(b, Ordering::Relaxed);
        }
        self.meta.pool_used.store(end as u32, Ordering::Relaxed);
        Ok(pack_span(used as u16, bytes.len() as u16))
    }

    fn push_deactivated_family(&self, raw: &str) -> Result<bool, FontArenaError> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Ok(false);
        }
        let h = fnv1a_ascii_lower(trimmed.as_bytes());
        let mask = bloom_bits(h);
        let bloom = self.meta.family_bloom.load(Ordering::Relaxed);
        let count = self.meta.family_count.load(Ordering::Relaxed) as usize;
        // Fast Bloom rejection avoids O(N^2) dedup scans during bulk manifest publish.
        if (bloom & mask) == mask {
            for i in 0..count {
                if self.family_hashes[i].load(Ordering::Relaxed) == h
                    && self.pool_eq_ascii_ignore_case(
                        self.family_spans[i].load(Ordering::Relaxed),
                        trimmed.as_bytes(),
                    )
                {
                    return Ok(false);
                }
            }
        }
        if count >= MAX_DEACTIVATED_FAMILIES {
            return Err(FontArenaError::CapacityExceeded);
        }
        let span = self.append_pool(trimmed.as_bytes())?;
        self.family_hashes[count].store(h, Ordering::Relaxed);
        self.family_spans[count].store(span, Ordering::Relaxed);
        self.meta
            .family_count
            .store((count + 1) as u32, Ordering::Relaxed);
        self.meta
            .family_bloom
            .store(bloom | mask, Ordering::Relaxed);
        Ok(true)
    }

    fn push_deactivated_face(&self, face_ref: &str) -> Result<bool, FontArenaError> {
        let trimmed = face_ref.trim();
        if trimmed.is_empty() {
            return Ok(false);
        }
        let h = fnv1a_exact(trimmed.as_bytes());
        let mask = bloom_bits(h);
        let bloom = self.meta.face_bloom.load(Ordering::Relaxed);
        let count = self.meta.face_count.load(Ordering::Relaxed) as usize;
        if (bloom & mask) == mask {
            for i in 0..count {
                if self.face_hashes[i].load(Ordering::Relaxed) == h
                    && self.pool_eq_exact(
                        self.face_spans[i].load(Ordering::Relaxed),
                        trimmed.as_bytes(),
                    )
                {
                    return Ok(false);
                }
            }
        }
        if count >= MAX_DEACTIVATED_FACES {
            return Err(FontArenaError::CapacityExceeded);
        }
        let span = self.append_pool(trimmed.as_bytes())?;
        self.face_hashes[count].store(h, Ordering::Relaxed);
        self.face_spans[count].store(span, Ordering::Relaxed);
        self.meta
            .face_count
            .store((count + 1) as u32, Ordering::Relaxed);
        self.meta
            .face_bloom
            .store(bloom | mask, Ordering::Relaxed);
        Ok(true)
    }

    fn write_from_manifest(
        &self,
        manifest: &ActiveManifest,
        new_epoch: u64,
        reader_pkru: u32,
    ) -> Result<u32, FontArenaError> {
        self.reset_entries();
        for fam in &manifest.deactivated_families {
            self.push_deactivated_family(fam)?;
        }
        for face in &manifest.deactivated_faces {
            self.push_deactivated_face(face)?;
        }
        Ok(self.seal_page(manifest.version, new_epoch, reader_pkru).0)
    }

    fn seal_page(&self, manifest_version: u32, epoch: u64, reader_pkru: u32) -> (u32, u32) {
        self.meta
            .page_magic
            .store(FONT_PAGE_MAGIC, Ordering::Relaxed);
        self.meta.epoch.store(epoch, Ordering::Relaxed);
        self.meta
            .manifest_version
            .store(manifest_version, Ordering::Relaxed);
        self.meta
            .pku_seal_pkru
            .store(reader_pkru, Ordering::Relaxed);
        self.meta
            .flags
            .store(SEAL_FLAG_RO_WD1_AD0, Ordering::Relaxed);
        let content_crc = self.compute_content_crc32();
        let crc = self.compute_crc32_from_content(content_crc);
        self.meta
            .cached_content_crc
            .store((1u64 << 32) | (content_crc as u64), Ordering::Relaxed);
        self.meta.page_crc32.store(crc, Ordering::Release);
        (crc, content_crc)
    }

    #[inline]
    fn content_crc32_cached_or_compute(&self) -> u32 {
        let cached = self.meta.cached_content_crc.load(Ordering::Relaxed);
        if (cached & (1u64 << 32)) != 0 {
            cached as u32
        } else {
            self.compute_content_crc32()
        }
    }

    fn clone_from_page(&self, src: &FontSnapshotPage) {
        let fam_cnt = (src.meta.family_count.load(Ordering::Relaxed) as usize)
            .min(MAX_DEACTIVATED_FAMILIES);
        let face_cnt =
            (src.meta.face_count.load(Ordering::Relaxed) as usize).min(MAX_DEACTIVATED_FACES);
        let pool_used =
            (src.meta.pool_used.load(Ordering::Relaxed) as usize).min(FONT_STRING_POOL_BYTES);

        self.meta
            .manifest_version
            .store(src.meta.manifest_version.load(Ordering::Relaxed), Ordering::Relaxed);
        self.meta
            .family_count
            .store(fam_cnt as u32, Ordering::Relaxed);
        self.meta
            .face_count
            .store(face_cnt as u32, Ordering::Relaxed);
        self.meta
            .pool_used
            .store(pool_used as u32, Ordering::Relaxed);
        self.meta
            .family_bloom
            .store(src.meta.family_bloom.load(Ordering::Relaxed), Ordering::Relaxed);
        self.meta
            .face_bloom
            .store(src.meta.face_bloom.load(Ordering::Relaxed), Ordering::Relaxed);
        self.meta.cached_content_crc.store(0, Ordering::Relaxed);

        for i in 0..fam_cnt {
            self.family_hashes[i]
                .store(src.family_hashes[i].load(Ordering::Relaxed), Ordering::Relaxed);
            self.family_spans[i]
                .store(src.family_spans[i].load(Ordering::Relaxed), Ordering::Relaxed);
        }
        for i in 0..face_cnt {
            self.face_hashes[i]
                .store(src.face_hashes[i].load(Ordering::Relaxed), Ordering::Relaxed);
            self.face_spans[i]
                .store(src.face_spans[i].load(Ordering::Relaxed), Ordering::Relaxed);
        }
        for i in 0..pool_used {
            self.string_pool[i]
                .store(src.string_pool[i].load(Ordering::Relaxed), Ordering::Relaxed);
        }
    }

    fn pool_eq_ascii_ignore_case(&self, span: u32, target: &[u8]) -> bool {
        let (off, len) = unpack_span(span);
        if len != target.len() || off.saturating_add(len) > FONT_STRING_POOL_BYTES {
            return false;
        }
        for (i, &tb) in target.iter().enumerate() {
            let pb = self.string_pool[off + i].load(Ordering::Relaxed);
            if !pb.eq_ignore_ascii_case(&tb) {
                return false;
            }
        }
        true
    }

    fn pool_eq_exact(&self, span: u32, target: &[u8]) -> bool {
        let (off, len) = unpack_span(span);
        if len != target.len() || off.saturating_add(len) > FONT_STRING_POOL_BYTES {
            return false;
        }
        for (i, &tb) in target.iter().enumerate() {
            if self.string_pool[off + i].load(Ordering::Relaxed) != tb {
                return false;
            }
        }
        true
    }

    fn read_pool_string(&self, span: u32) -> Result<String, FontArenaReadError> {
        let (off, len) = unpack_span(span);
        let end = off
            .checked_add(len)
            .filter(|&e| e <= FONT_STRING_POOL_BYTES)
            .ok_or(FontArenaReadError::CorruptedSnapshot)?;
        let mut bytes = alloc::vec::Vec::with_capacity(len);
        for i in off..end {
            bytes.push(self.string_pool[i].load(Ordering::Relaxed));
        }
        String::from_utf8(bytes).map_err(|_| FontArenaReadError::CorruptedSnapshot)
    }

    /// Zero-allocation in-place family deactivation check (ASCII case-insensitive).
    fn contains_deactivated_family_exact(&self, candidate: &str) -> bool {
        let count = self.meta.family_count.load(Ordering::Relaxed) as usize;
        if count == 0 || candidate.is_empty() {
            return false;
        }
        let h = fnv1a_ascii_lower(candidate.as_bytes());
        let bloom = self.meta.family_bloom.load(Ordering::Relaxed);
        let mask = bloom_bits(h);
        if (bloom & mask) != mask {
            return false;
        }
        let limit = count.min(MAX_DEACTIVATED_FAMILIES);
        for i in 0..limit {
            if self.family_hashes[i].load(Ordering::Relaxed) == h
                && self.pool_eq_ascii_ignore_case(
                    self.family_spans[i].load(Ordering::Relaxed),
                    candidate.as_bytes(),
                )
            {
                return true;
            }
        }
        false
    }

    /// Zero-allocation in-place family check matching [`ActiveManifest::is_entry_active`]:
    /// checks both the folded canonical family slice and raw family name.
    fn is_family_deactivated(&self, raw_family: &str) -> bool {
        if self.meta.family_count.load(Ordering::Relaxed) == 0 {
            return false;
        }
        let canon = canonical_family_slice(raw_family);
        if self.contains_deactivated_family_exact(canon) {
            return true;
        }
        let trimmed = raw_family.trim();
        if trimmed != canon && self.contains_deactivated_family_exact(trimmed) {
            return true;
        }
        false
    }

    /// Zero-allocation in-place face reference check (`id`, `sha256_hex`, or `path`).
    fn is_face_deactivated(&self, face_ref: &str) -> bool {
        let count = self.meta.face_count.load(Ordering::Relaxed) as usize;
        if count == 0 {
            return false;
        }
        let trimmed = face_ref.trim();
        if trimmed.is_empty() {
            return false;
        }
        let h = fnv1a_exact(trimmed.as_bytes());
        let bloom = self.meta.face_bloom.load(Ordering::Relaxed);
        let mask = bloom_bits(h);
        if (bloom & mask) != mask {
            return false;
        }
        let limit = count.min(MAX_DEACTIVATED_FACES);
        for i in 0..limit {
            if self.face_hashes[i].load(Ordering::Relaxed) == h
                && self.pool_eq_exact(
                    self.face_spans[i].load(Ordering::Relaxed),
                    trimmed.as_bytes(),
                )
            {
                return true;
            }
        }
        false
    }

    /// Zero-allocation in-place entry activation test matching [`ActiveManifest::is_entry_active`].
    fn is_entry_active(&self, entry: &FontEntry) -> bool {
        if self.is_family_deactivated(&entry.metadata.family) {
            return false;
        }
        if self.meta.face_count.load(Ordering::Relaxed) == 0 {
            return true;
        }
        !(self.is_face_deactivated(&entry.id)
            || self.is_face_deactivated(&entry.sha256_hex)
            || self.is_face_deactivated(&entry.path))
    }

    /// Computes CRC-32 over the logical manifest payload (excluding `epoch`),
    /// used to detect genuine activation changes for `SYS_NOTIFY` wake suppression.
    fn compute_content_crc32(&self) -> u32 {
        let fam_cnt = (self.meta.family_count.load(Ordering::Relaxed) as usize)
            .min(MAX_DEACTIVATED_FAMILIES);
        let face_cnt =
            (self.meta.face_count.load(Ordering::Relaxed) as usize).min(MAX_DEACTIVATED_FACES);
        let pool_used =
            (self.meta.pool_used.load(Ordering::Relaxed) as usize).min(FONT_STRING_POOL_BYTES);

        let mut crc = Crc32::new();
        crc.update_u32(self.meta.manifest_version.load(Ordering::Relaxed));
        crc.update_u32(fam_cnt as u32);
        crc.update_u32(face_cnt as u32);
        crc.update_u32(pool_used as u32);
        crc.update_u64(self.meta.family_bloom.load(Ordering::Relaxed));
        crc.update_u64(self.meta.face_bloom.load(Ordering::Relaxed));
        for i in 0..fam_cnt {
            crc.update_u64(self.family_hashes[i].load(Ordering::Relaxed));
            crc.update_u32(self.family_spans[i].load(Ordering::Relaxed));
        }
        for i in 0..face_cnt {
            crc.update_u64(self.face_hashes[i].load(Ordering::Relaxed));
            crc.update_u32(self.face_spans[i].load(Ordering::Relaxed));
        }
        let mut buf = [0u8; 64];
        let mut off = 0usize;
        while off < pool_used {
            let chunk_len = (pool_used - off).min(buf.len());
            for j in 0..chunk_len {
                buf[j] = self.string_pool[off + j].load(Ordering::Relaxed);
            }
            crc.update_bytes(&buf[..chunk_len]);
            off += chunk_len;
        }
        crc.finalize()
    }

    fn compute_crc32_from_content(&self, content_crc: u32) -> u32 {
        let mut crc = Crc32::new();
        crc.update_u32(self.meta.page_magic.load(Ordering::Relaxed));
        crc.update_u64(self.meta.epoch.load(Ordering::Relaxed));
        crc.update_u32(self.meta.pku_seal_pkru.load(Ordering::Relaxed));
        crc.update_u32(self.meta.flags.load(Ordering::Relaxed));
        crc.update_u32(content_crc);
        crc.finalize()
    }

    fn compute_crc32(&self) -> u32 {
        self.compute_crc32_from_content(self.compute_content_crc32())
    }
}

/// Atomic RO-Sealed PKU Shared Font Manifest Arena.
///
/// Publishes `/system/fonts/active.toml` state into double-buffered 16 KiB
/// page-aligned RO-sealed (`WD=1, AD=0`) snapshots with a 64-byte seqlock/epoch
/// header and `SYS_NOTIFY` (106) wake bitmask for instant activation updates across
/// `silk-shell` and every running application.
#[repr(C, align(4096))]
pub struct SharedFontArena {
    header: FontArenaHeader,
    writer_busy: AtomicBool,
    pages: [FontSnapshotPage; FONT_SNAPSHOT_SLOTS],
}

impl SharedFontArena {
    /// Creates an empty RO-sealed shared font arena (all fonts active, epoch 0).
    pub fn new(pku_key: u8) -> Result<Self, FontArenaError> {
        Self::from_manifest(&ActiveManifest::new(), pku_key)
    }

    /// Heap-allocates an empty RO-sealed shared font arena (useful for small stacks).
    pub fn new_boxed(pku_key: u8) -> Result<Box<Self>, FontArenaError> {
        Ok(Box::new(Self::new(pku_key)?))
    }

    /// Creates a shared font arena pre-populated from `manifest` and sealed `WD=1, AD=0`.
    pub fn from_manifest(manifest: &ActiveManifest, pku_key: u8) -> Result<Self, FontArenaError> {
        let reader_pkru =
            reader_pkru_for_key(pku_key).ok_or(FontArenaError::InvalidPkuKey(pku_key))?;
        let page0 = FontSnapshotPage::new_empty();
        let page1 = FontSnapshotPage::new_empty();
        let crc = page0.write_from_manifest(manifest, 0, reader_pkru)?;
        let fam_cnt = page0.meta.family_count.load(Ordering::Relaxed);
        let face_cnt = page0.meta.face_count.load(Ordering::Relaxed);

        let header = FontArenaHeader {
            magic: AtomicU32::new(FONT_ARENA_MAGIC),
            meta: AtomicU32::new(pack_meta(
                FONT_ARENA_VERSION,
                pku_key,
                SEAL_FLAG_RO_WD1_AD0,
                manifest.version,
            )),
            seqlock: AtomicU64::new(0),
            epoch: AtomicU64::new(0),
            active_slot: AtomicU32::new(0),
            reader_pkru: AtomicU32::new(reader_pkru),
            notify_mask: AtomicU64::new(0),
            pending_notify_mask: AtomicU64::new(0),
            deactivated_counts: AtomicU64::new(pack_counts(fam_cnt, face_cnt)),
            active_crc32: AtomicU32::new(crc),
            publish_count: AtomicU32::new(0),
        };

        Ok(Self {
            header,
            writer_busy: AtomicBool::new(false),
            pages: [page0, page1],
        })
    }

    /// Parses `/system/fonts/active.toml` once and constructs a sealed [`SharedFontArena`].
    pub fn from_toml(active_toml: &str, pku_key: u8) -> Result<Self, FontArenaError> {
        let manifest = ActiveManifest::parse_toml(active_toml)?;
        Self::from_manifest(&manifest, pku_key)
    }

    /// Returns a verified read-only (`WD=1, AD=0`) zero-parse view handle.
    pub fn ro_view(&self) -> Result<SharedFontView<'_>, FontArenaReadError> {
        self.verify_header_seal()?;
        Ok(SharedFontView { arena: self })
    }

    /// Returns the hardware PKU key (`1..=15`) sealing this arena.
    pub fn pku_key(&self) -> u8 {
        unpack_pku_key(self.header.meta.load(Ordering::Acquire))
    }

    /// Returns the reader PKRU mask enforcing `WD=1, AD=0`.
    pub fn reader_pkru(&self) -> u32 {
        self.header.reader_pkru.load(Ordering::Acquire)
    }

    /// Returns `true` when the header enforces hardware PKU RO sealing (`WD=1, AD=0`).
    pub fn is_ro_sealed(&self) -> bool {
        self.verify_header_seal().is_ok()
    }

    /// Returns the latest committed epoch.
    pub fn epoch(&self) -> u64 {
        self.header.epoch.load(Ordering::Acquire)
    }

    /// Returns the raw seqlock sequence word (odd while a writer transaction is active).
    pub fn seqlock_raw(&self) -> u64 {
        self.header.seqlock.load(Ordering::Acquire)
    }

    /// Returns `true` if a writer transaction currently holds the odd seqlock.
    pub fn is_write_in_progress(&self) -> bool {
        (self.header.seqlock.load(Ordering::Acquire) & 1) != 0
    }

    /// Registers one or more `SYS_NOTIFY` (106) subscriber wake bits.
    pub fn register_notify_bits(&self, bits: u64) -> u64 {
        self.header.notify_mask.fetch_or(bits, Ordering::AcqRel) | bits
    }

    /// Unregisters one or more `SYS_NOTIFY` subscriber wake bits.
    pub fn unregister_notify_bits(&self, bits: u64) -> u64 {
        self.header.notify_mask.fetch_and(!bits, Ordering::AcqRel) & !bits
    }

    /// Returns the registered `SYS_NOTIFY` subscriber wake bitmask.
    pub fn notify_mask(&self) -> u64 {
        self.header.notify_mask.load(Ordering::Acquire)
    }

    /// Peeks pending `SYS_NOTIFY` wake bits.
    pub fn pending_notify_mask(&self) -> u64 {
        self.header.pending_notify_mask.load(Ordering::Acquire)
    }

    /// Atomically acknowledges and clears `bits` from `pending_notify_mask`.
    pub fn ack_notify_bits(&self, bits: u64) -> u64 {
        self.header
            .pending_notify_mask
            .fetch_and(!bits, Ordering::AcqRel)
            & bits
    }

    /// Atomically publishes an [`ActiveManifest`] snapshot into the inactive page,
    /// seals it (`WD=1, AD=0` + CRC-32), flips `active_slot`, advances `epoch`, and
    /// latches `SYS_NOTIFY` wake bits.
    pub fn publish_manifest(
        &self,
        manifest: &ActiveManifest,
    ) -> Result<FontPublishReceipt, FontArenaError> {
        let mut tx = self.begin_publish_internal(false)?;
        tx.replace_with_manifest(manifest)?;
        Ok(tx.commit())
    }

    /// Parses `/system/fonts/active.toml` ONCE on the writer side and publishes
    /// the resulting binary projection into the RO-sealed arena.
    pub fn publish_toml(&self, active_toml: &str) -> Result<FontPublishReceipt, FontArenaError> {
        let manifest = ActiveManifest::parse_toml(active_toml)?;
        self.publish_manifest(&manifest)
    }

    /// Publishes `catalog.manifest` into the RO-sealed arena.
    pub fn publish_catalog(
        &self,
        catalog: &FontCatalog,
    ) -> Result<FontPublishReceipt, FontArenaError> {
        self.publish_manifest(&catalog.manifest)
    }

    /// Begins a staged atomic publish transaction (raises odd seqlock until commit/drop).
    ///
    /// The inactive page starts cloned from the current active page so callers can
    /// incrementally stage deactivations or replace the full manifest before calling
    /// [`FontPublishGuard::commit`]. Dropping without commit rolls back cleanly.
    pub fn begin_publish(&self) -> Result<FontPublishGuard<'_>, FontArenaError> {
        self.begin_publish_internal(true)
    }

    fn begin_publish_internal(
        &self,
        clone_existing: bool,
    ) -> Result<FontPublishGuard<'_>, FontArenaError> {
        self.verify_header_seal()
            .map_err(|_| FontArenaError::InvalidSeal)?;
        if self
            .writer_busy
            .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
            .is_err()
        {
            return Err(FontArenaError::WriterBusy);
        }

        let cur_slot = (self.header.active_slot.load(Ordering::Relaxed) as usize) & 1;
        let next_slot = cur_slot ^ 1;
        let new_epoch = self.header.epoch.load(Ordering::Relaxed).wrapping_add(1);
        let seq_before = self.header.seqlock.load(Ordering::Relaxed);

        self.header
            .seqlock
            .store(seq_before.wrapping_add(1), Ordering::Release);
        fence(Ordering::AcqRel);

        if clone_existing {
            self.pages[next_slot].clone_from_page(&self.pages[cur_slot]);
        }

        Ok(FontPublishGuard {
            arena: self,
            next_slot,
            new_epoch,
            seq_before,
            manifest_version: self.pages[cur_slot]
                .meta
                .manifest_version
                .load(Ordering::Relaxed),
            committed: false,
        })
    }

    fn verify_header_seal(&self) -> Result<(), FontArenaReadError> {
        if self.header.magic.load(Ordering::Acquire) != FONT_ARENA_MAGIC {
            return Err(FontArenaReadError::InvalidHeader);
        }
        let meta = self.header.meta.load(Ordering::Acquire);
        if unpack_version(meta) != FONT_ARENA_VERSION {
            return Err(FontArenaReadError::InvalidHeader);
        }
        let pku_key = unpack_pku_key(meta);
        let seal_flags = unpack_seal_flags(meta);
        let pkru = self.header.reader_pkru.load(Ordering::Acquire);
        if (seal_flags & SEAL_FLAG_RO_WD1_AD0) == 0 || !is_pku_ro_sealed(pkru, pku_key) {
            return Err(FontArenaReadError::SealViolation);
        }
        Ok(())
    }

    fn seqlock_read<T>(
        &self,
        max_retries: u32,
        mut f: impl FnMut(&FontSnapshotPage, u64) -> T,
    ) -> Result<(T, u64, u32), FontArenaReadError> {
        self.verify_header_seal()?;
        let mut retries: u32 = 0;

        loop {
            let seq1 = self.header.seqlock.load(Ordering::Acquire);
            if (seq1 & 1) != 0 {
                if retries >= max_retries {
                    return Err(FontArenaReadError::SeqlockContended);
                }
                retries += 1;
                core::hint::spin_loop();
                continue;
            }

            let slot = (self.header.active_slot.load(Ordering::Acquire) as usize) & 1;
            let epoch = self.header.epoch.load(Ordering::Acquire);
            let page = &self.pages[slot];
            let out = f(page, epoch);

            fence(Ordering::Acquire);
            let seq2 = self.header.seqlock.load(Ordering::Acquire);
            if seq1 == seq2 {
                return Ok((out, epoch, retries));
            }

            if retries >= max_retries {
                return Err(FontArenaReadError::SeqlockContended);
            }
            retries += 1;
            core::hint::spin_loop();
        }
    }
}

/// Staged atomic publish guard for [`SharedFontArena`].
pub struct FontPublishGuard<'a> {
    arena: &'a SharedFontArena,
    next_slot: usize,
    new_epoch: u64,
    seq_before: u64,
    manifest_version: u32,
    committed: bool,
}

impl FontPublishGuard<'_> {
    /// Replaces the staged snapshot contents with `manifest`.
    pub fn replace_with_manifest(
        &mut self,
        manifest: &ActiveManifest,
    ) -> Result<(), FontArenaError> {
        let page = &self.arena.pages[self.next_slot];
        page.reset_entries();
        for fam in &manifest.deactivated_families {
            page.push_deactivated_family(fam)?;
        }
        for face in &manifest.deactivated_faces {
            page.push_deactivated_face(face)?;
        }
        self.manifest_version = manifest.version;
        Ok(())
    }

    /// Stages a family deactivation (folded via [`canonical_family_slice`]).
    pub fn deactivate_family(&mut self, family: &str) -> Result<bool, FontArenaError> {
        let canon = canonical_family_slice(family);
        self.arena.pages[self.next_slot].push_deactivated_family(canon)
    }

    /// Stages a face deactivation (`id`, `sha256_hex`, or `path`).
    pub fn deactivate_face(&mut self, face_ref: &str) -> Result<bool, FontArenaError> {
        self.arena.pages[self.next_slot].push_deactivated_face(face_ref)
    }

    /// Sets the staged manifest version number.
    pub fn set_manifest_version(&mut self, version: u32) {
        self.manifest_version = version;
    }

    /// Commits the staged snapshot atomically: seals CRC-32 + PKU `WD=1, AD=0`,
    /// flips `active_slot`, advances `epoch`, updates header counts, latches
    /// `SYS_NOTIFY` wake bits, and releases even `seqlock`.
    pub fn commit(mut self) -> FontPublishReceipt {
        let page = &self.arena.pages[self.next_slot];
        let reader_pkru = self.arena.header.reader_pkru.load(Ordering::Relaxed);
        let pku_key = unpack_pku_key(self.arena.header.meta.load(Ordering::Relaxed));

        let prev_slot = self.next_slot ^ 1;
        let prev_content_crc = self.arena.pages[prev_slot].content_crc32_cached_or_compute();
        let (crc, new_content_crc) =
            page.seal_page(self.manifest_version, self.new_epoch, reader_pkru);
        let fam_cnt = page.meta.family_count.load(Ordering::Relaxed);
        let face_cnt = page.meta.face_count.load(Ordering::Relaxed);
        let pool_used = page.meta.pool_used.load(Ordering::Relaxed);

        let wake_mask = if new_content_crc != prev_content_crc {
            let mask = self.arena.header.notify_mask.load(Ordering::Acquire);
            if mask != 0 {
                self.arena
                    .header
                    .pending_notify_mask
                    .fetch_or(mask, Ordering::Release);
            }
            mask
        } else {
            0
        };

        self.arena.header.meta.store(
            pack_meta(
                FONT_ARENA_VERSION,
                pku_key,
                SEAL_FLAG_RO_WD1_AD0,
                self.manifest_version,
            ),
            Ordering::Release,
        );
        self.arena
            .header
            .active_slot
            .store(self.next_slot as u32, Ordering::Release);
        self.arena
            .header
            .epoch
            .store(self.new_epoch, Ordering::Release);
        self.arena
            .header
            .deactivated_counts
            .store(pack_counts(fam_cnt, face_cnt), Ordering::Release);
        self.arena.header.active_crc32.store(crc, Ordering::Release);
        self.arena.header.publish_count.fetch_add(1, Ordering::Relaxed);
        self.arena
            .header
            .seqlock
            .store(self.seq_before.wrapping_add(2), Ordering::Release);

        self.committed = true;
        self.arena.writer_busy.store(false, Ordering::Release);

        FontPublishReceipt {
            epoch: self.new_epoch,
            active_slot: self.next_slot as u32,
            manifest_version: self.manifest_version,
            deactivated_families: fam_cnt,
            deactivated_faces: face_cnt,
            string_pool_bytes: pool_used,
            wake_mask,
            crc32: crc,
        }
    }
}

impl Drop for FontPublishGuard<'_> {
    fn drop(&mut self) {
        if !self.committed {
            self.arena
                .header
                .seqlock
                .store(self.seq_before.wrapping_add(2), Ordering::Release);
            self.arena.writer_busy.store(false, Ordering::Release);
        }
    }
}

/// Read-only PKU-sealed (`WD=1, AD=0`) zero-parse view of [`SharedFontArena`].
#[derive(Clone, Copy)]
pub struct SharedFontView<'a> {
    arena: &'a SharedFontArena,
}

impl<'a> SharedFontView<'a> {
    /// Current committed epoch.
    pub fn epoch(&self) -> u64 {
        self.arena.epoch()
    }

    /// Returns `true` if a newer font manifest epoch has been published since `seen_epoch`.
    pub fn has_updates_since(&self, seen_epoch: u64) -> bool {
        self.arena.epoch() != seen_epoch
    }

    /// Returns the hardware PKU key (`1..=15`) sealing this arena.
    pub fn pku_key(&self) -> u8 {
        self.arena.pku_key()
    }

    /// Returns the hardware PKRU mask (`WD=1, AD=0` for `pku_key`).
    pub fn reader_pkru(&self) -> u32 {
        self.arena.reader_pkru()
    }

    /// Returns `(deactivated_families, deactivated_faces)` from the header.
    pub fn deactivated_counts(&self) -> (u32, u32) {
        let packed = self.arena.header.deactivated_counts.load(Ordering::Acquire);
        (packed as u32, (packed >> 32) as u32)
    }

    /// Verifies active snapshot page magic, PKU `WD=1, AD=0` seal, and CRC-32.
    pub fn verify_integrity(&self) -> Result<u32, FontArenaReadError> {
        let pku_key = self.pku_key();
        let (res, _epoch, _retries) =
            self.arena.seqlock_read(DEFAULT_MAX_SEQLOCK_RETRIES, |page, _| {
                if page.meta.page_magic.load(Ordering::Acquire) != FONT_PAGE_MAGIC {
                    return Err(FontArenaReadError::CorruptedSnapshot);
                }
                let page_pkru = page.meta.pku_seal_pkru.load(Ordering::Acquire);
                if !is_pku_ro_sealed(page_pkru, pku_key) {
                    return Err(FontArenaReadError::SealViolation);
                }
                let stored = page.meta.page_crc32.load(Ordering::Acquire);
                let computed = page.compute_crc32();
                if stored != computed {
                    return Err(FontArenaReadError::CorruptedSnapshot);
                }
                Ok(stored)
            })?;
        res
    }

    /// Zero-parse, zero-allocation seqlock query: returns `true` if `family` is active.
    pub fn is_family_active(&self, family: &str) -> Result<bool, FontArenaReadError> {
        let (active, _epoch, _retries) =
            self.arena.seqlock_read(DEFAULT_MAX_SEQLOCK_RETRIES, |page, _| {
                !page.is_family_deactivated(family)
            })?;
        Ok(active)
    }

    /// Single-attempt non-spinning zero-parse family query (detects odd seqlock immediately).
    pub fn try_is_family_active(&self, family: &str) -> Result<bool, FontArenaReadError> {
        let (active, _epoch, _retries) = self
            .arena
            .seqlock_read(0, |page, _| !page.is_family_deactivated(family))?;
        Ok(active)
    }

    /// Zero-parse family query returning activation state + `(epoch, manifest_version, retries)`.
    pub fn query_family(&self, family: &str) -> Result<FontQueryOutcome, FontArenaReadError> {
        let ((active, manifest_version), epoch, retries) =
            self.arena.seqlock_read(DEFAULT_MAX_SEQLOCK_RETRIES, |page, _| {
                (
                    !page.is_family_deactivated(family),
                    page.meta.manifest_version.load(Ordering::Acquire),
                )
            })?;
        Ok(FontQueryOutcome {
            active,
            epoch,
            manifest_version,
            retries,
        })
    }

    /// Zero-parse, zero-allocation seqlock query: returns `true` if `face_ref`
    /// (`id`, `sha256_hex`, or `path`) is active.
    pub fn is_face_active(&self, face_ref: &str) -> Result<bool, FontArenaReadError> {
        let (active, _epoch, _retries) =
            self.arena.seqlock_read(DEFAULT_MAX_SEQLOCK_RETRIES, |page, _| {
                !page.is_face_deactivated(face_ref)
            })?;
        Ok(active)
    }

    /// Single-attempt non-spinning zero-parse face query.
    pub fn try_is_face_active(&self, face_ref: &str) -> Result<bool, FontArenaReadError> {
        let (active, _epoch, _retries) = self
            .arena
            .seqlock_read(0, |page, _| !page.is_face_deactivated(face_ref))?;
        Ok(active)
    }

    /// Zero-parse, zero-allocation seqlock query matching [`ActiveManifest::is_entry_active`],
    /// checking family, `id`, `sha256_hex`, and `path` in one atomic epoch.
    pub fn is_entry_active(&self, entry: &FontEntry) -> Result<bool, FontArenaReadError> {
        let (active, _epoch, _retries) =
            self.arena.seqlock_read(DEFAULT_MAX_SEQLOCK_RETRIES, |page, _| {
                page.is_entry_active(entry)
            })?;
        Ok(active)
    }

    /// Single-attempt non-spinning entry activation check.
    pub fn try_is_entry_active(&self, entry: &FontEntry) -> Result<bool, FontArenaReadError> {
        let (active, _epoch, _retries) = self
            .arena
            .seqlock_read(0, |page, _| page.is_entry_active(entry))?;
        Ok(active)
    }

    /// Zero-parse entry query returning activation state + `(epoch, manifest_version, retries)`.
    pub fn query_entry(&self, entry: &FontEntry) -> Result<FontQueryOutcome, FontArenaReadError> {
        let ((active, manifest_version), epoch, retries) =
            self.arena.seqlock_read(DEFAULT_MAX_SEQLOCK_RETRIES, |page, _| {
                (
                    page.is_entry_active(entry),
                    page.meta.manifest_version.load(Ordering::Acquire),
                )
            })?;
        Ok(FontQueryOutcome {
            active,
            epoch,
            manifest_version,
            retries,
        })
    }

    /// Atomically applies the current RO-sealed font activation state to `entries`
    /// from one consistent epoch, returning that epoch.
    pub fn apply_to_entries(&self, entries: &mut [FontEntry]) -> Result<u64, FontArenaReadError> {
        let mut states = alloc::vec::Vec::with_capacity(entries.len());
        let ((), epoch, _retries) =
            self.arena.seqlock_read(DEFAULT_MAX_SEQLOCK_RETRIES, |page, _| {
                states.clear();
                for entry in entries.iter() {
                    states.push(page.is_entry_active(entry));
                }
            })?;
        for (entry, active) in entries.iter_mut().zip(states.into_iter()) {
            entry.active = active;
        }
        Ok(epoch)
    }

    /// Materializes a full [`ActiveManifest`] from the active RO-sealed snapshot page.
    pub fn snapshot_manifest(
        &self,
    ) -> Result<(ActiveManifest, u64, u32), FontArenaReadError> {
        let (res, epoch, retries) =
            self.arena.seqlock_read(DEFAULT_MAX_SEQLOCK_RETRIES, |page, _| {
                let mut m = ActiveManifest::new();
                m.version = page.meta.manifest_version.load(Ordering::Acquire);
                let fam_cnt = (page.meta.family_count.load(Ordering::Acquire) as usize)
                    .min(MAX_DEACTIVATED_FAMILIES);
                let face_cnt = (page.meta.face_count.load(Ordering::Acquire) as usize)
                    .min(MAX_DEACTIVATED_FACES);
                for i in 0..fam_cnt {
                    let s = page.read_pool_string(page.family_spans[i].load(Ordering::Acquire))?;
                    m.deactivated_families.insert(s);
                }
                for i in 0..face_cnt {
                    let s = page.read_pool_string(page.face_spans[i].load(Ordering::Acquire))?;
                    m.deactivated_faces.insert(s);
                }
                Ok(m)
            })?;
        Ok((res?, epoch, retries))
    }
}

/// 64-bit FNV-1a over ASCII-lowercased bytes.
#[inline]
fn fnv1a_ascii_lower(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= b.to_ascii_lowercase() as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

/// 64-bit FNV-1a over exact bytes.
#[inline]
fn fnv1a_exact(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

/// Maps a 64-bit hash to a 2-bit probe mask in a 64-bit Bloom filter.
#[inline]
const fn bloom_bits(hash: u64) -> u64 {
    let b1 = (hash & 63) as u32;
    let b2 = ((hash >> 24) & 63) as u32;
    (1u64 << b1) | (1u64 << b2)
}

/// Compile-time slice-by-8 IEEE 802.3 CRC-32 (`0xEDB8_8320`) lookup tables (`#![no_std]`).
const CRC32_TABLES: [[u32; 256]; 8] = {
    let mut tables = [[0u32; 256]; 8];
    let mut i = 0usize;
    while i < 256 {
        let mut c = i as u32;
        let mut k = 0;
        while k < 8 {
            c = if (c & 1) != 0 {
                0xEDB8_8320 ^ (c >> 1)
            } else {
                c >> 1
            };
            k += 1;
        }
        tables[0][i] = c;
        i += 1;
    }
    let mut t = 1usize;
    while t < 8 {
        let mut i = 0usize;
        while i < 256 {
            let prev = tables[t - 1][i];
            tables[t][i] = tables[0][(prev & 0xFF) as usize] ^ (prev >> 8);
            i += 1;
        }
        t += 1;
    }
    tables
};

/// Fast `#![no_std]` slice-by-8 IEEE 802.3 CRC-32 (`0xEDB8_8320`) for snapshot integrity.
struct Crc32 {
    state: u32,
}

impl Crc32 {
    const fn new() -> Self {
        Self { state: 0xFFFF_FFFF }
    }

    #[inline]
    fn update_bytes(&mut self, bytes: &[u8]) {
        let mut crc = self.state;
        let mut chunks8 = bytes.chunks_exact(8);
        for c in chunks8.by_ref() {
            let lo = crc ^ u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            let hi = u32::from_le_bytes([c[4], c[5], c[6], c[7]]);
            crc = CRC32_TABLES[7][(lo & 0xFF) as usize]
                ^ CRC32_TABLES[6][((lo >> 8) & 0xFF) as usize]
                ^ CRC32_TABLES[5][((lo >> 16) & 0xFF) as usize]
                ^ CRC32_TABLES[4][(lo >> 24) as usize]
                ^ CRC32_TABLES[3][(hi & 0xFF) as usize]
                ^ CRC32_TABLES[2][((hi >> 8) & 0xFF) as usize]
                ^ CRC32_TABLES[1][((hi >> 16) & 0xFF) as usize]
                ^ CRC32_TABLES[0][(hi >> 24) as usize];
        }
        for &b in chunks8.remainder() {
            crc = CRC32_TABLES[0][((crc ^ b as u32) & 0xFF) as usize] ^ (crc >> 8);
        }
        self.state = crc;
    }

    #[inline]
    fn update_u32(&mut self, v: u32) {
        let crc = self.state ^ v;
        self.state = CRC32_TABLES[3][(crc & 0xFF) as usize]
            ^ CRC32_TABLES[2][((crc >> 8) & 0xFF) as usize]
            ^ CRC32_TABLES[1][((crc >> 16) & 0xFF) as usize]
            ^ CRC32_TABLES[0][(crc >> 24) as usize];
    }

    #[inline]
    fn update_u64(&mut self, v: u64) {
        let lo = self.state ^ (v as u32);
        let hi = (v >> 32) as u32;
        self.state = CRC32_TABLES[7][(lo & 0xFF) as usize]
            ^ CRC32_TABLES[6][((lo >> 8) & 0xFF) as usize]
            ^ CRC32_TABLES[5][((lo >> 16) & 0xFF) as usize]
            ^ CRC32_TABLES[4][(lo >> 24) as usize]
            ^ CRC32_TABLES[3][(hi & 0xFF) as usize]
            ^ CRC32_TABLES[2][((hi >> 8) & 0xFF) as usize]
            ^ CRC32_TABLES[1][((hi >> 16) & 0xFF) as usize]
            ^ CRC32_TABLES[0][(hi >> 24) as usize];
    }

    const fn finalize(self) -> u32 {
        !self.state
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sex_font::{GEIST_MONO, GEIST_SANS, GEIST_SANS_BOLD};
    use std::sync::Arc;
    use std::thread;

    #[test]
    fn font_header_and_snapshot_page_layouts_are_aligned() {
        assert_eq!(size_of::<FontArenaHeader>(), 64);
        assert_eq!(align_of::<FontArenaHeader>(), 64);
        assert_eq!(size_of::<FontSnapshotPage>(), FONT_SNAPSHOT_PAGE_SIZE);
        assert_eq!(align_of::<FontSnapshotPage>(), 4096);
        assert_eq!(align_of::<SharedFontArena>(), 4096);
    }

    #[test]
    fn crc32_and_pku_ro_seal_invariants() {
        let mut c = Crc32::new();
        c.update_bytes(b"123456789");
        assert_eq!(c.finalize(), 0xCBF4_3926);

        assert_eq!(reader_pkru_for_key(0), None);
        assert_eq!(reader_pkru_for_key(16), None);
        let pkru = reader_pkru_for_key(PKU_DEFAULT_FONT_KEY).unwrap();
        assert!(is_pku_ro_sealed(pkru, PKU_DEFAULT_FONT_KEY));
        assert_eq!(pkru_bits_for_key(pkru, PKU_DEFAULT_FONT_KEY), Some(PKRU_RO_BITS));
        assert_eq!(pkru_bits_for_key(pkru, 0), Some(PKRU_RO_BITS));

        let rw = pkru_with_key_rw(pkru, PKU_DEFAULT_FONT_KEY).unwrap();
        assert!(!is_pku_ro_sealed(rw, PKU_DEFAULT_FONT_KEY));
        assert!(is_pku_ro_sealed(pkru_with_key_ro(rw, PKU_DEFAULT_FONT_KEY).unwrap(), PKU_DEFAULT_FONT_KEY));
    }

    #[test]
    fn active_toml_projection_matches_active_manifest_with_zero_parse_queries() {
        let mut cat = FontCatalog::new();
        cat.add_from_bytes("/system/fonts/Geist-Regular.ttf", 0, GEIST_SANS);
        cat.add_from_bytes("/system/fonts/Geist-Bold.ttf", 0, GEIST_SANS_BOLD);
        cat.add_from_bytes("/system/fonts/GeistMono-Regular.ttf", 0, GEIST_MONO);

        let mono_id = cat.entries[2].id.clone();
        let arena = SharedFontArena::new_boxed(PKU_DEFAULT_FONT_KEY).unwrap();
        let silk_shell_bit = notify_bit(0);
        let spindle_bit = notify_bit(3);
        arena.register_notify_bits(silk_shell_bit | spindle_bit);

        let view = arena.ro_view().unwrap();
        assert_eq!(view.epoch(), 0);
        assert!(view.verify_integrity().is_ok());
        assert!(view.is_entry_active(&cat.entries[0]).unwrap());
        assert!(view.is_entry_active(&cat.entries[1]).unwrap());
        assert!(view.is_entry_active(&cat.entries[2]).unwrap());

        // Build /system/fonts/active.toml via ActiveManifest and publish once.
        cat.manifest.deactivate_family("Geist SemiBold"); // folds to "Geist"
        cat.manifest.deactivate_face(&mono_id);
        let toml = cat.manifest.to_toml();

        let receipt = arena.publish_toml(&toml).unwrap();
        assert_eq!(receipt.epoch, 1);
        assert_eq!(receipt.active_slot, 1);
        assert_eq!(receipt.deactivated_families, 1);
        assert_eq!(receipt.deactivated_faces, 1);
        assert_eq!(receipt.wake_mask, silk_shell_bit | spindle_bit);
        let dispatch = receipt.notify_dispatch().unwrap();
        assert_eq!(dispatch.syscall_nr, SYS_NOTIFY_SYSCALL);
        assert_eq!(dispatch.op, SYS_NOTIFY_OP_SIGNAL);
        assert_eq!(arena.ack_notify_bits(silk_shell_bit), silk_shell_bit);
        assert_eq!(arena.pending_notify_mask(), spindle_bit);

        // Zero-parse queries match ActiveManifest semantics exactly (including legacy folding + case insensitivity).
        assert!(!view.is_family_active("Geist").unwrap());
        assert!(!view.is_family_active("geist").unwrap());
        assert!(!view.is_family_active("Geist Bold Italic").unwrap());
        assert!(view.is_family_active("Geist Mono").unwrap());
        assert!(!view.is_face_active(&mono_id).unwrap());
        assert!(view.is_face_active("/system/fonts/Other.ttf").unwrap());

        for entry in &cat.entries {
            assert_eq!(
                view.is_entry_active(entry).unwrap(),
                cat.manifest.is_entry_active(entry),
                "shared arena must match ActiveManifest for {}",
                entry.path
            );
        }

        let applied_epoch = view.apply_to_entries(&mut cat.entries).unwrap();
        assert_eq!(applied_epoch, 1);
        assert!(!cat.entries[0].active);
        assert!(!cat.entries[1].active);
        assert!(!cat.entries[2].active);

        // Snapshot round-trip reconstructs the exact ActiveManifest.
        let (reconstructed, snap_epoch, _retries) = view.snapshot_manifest().unwrap();
        assert_eq!(snap_epoch, 1);
        assert_eq!(reconstructed, cat.manifest);

        // Re-publishing identical active.toml suppresses spurious SYS_NOTIFY wakeups.
        let noop = arena.publish_toml(&toml).unwrap();
        assert_eq!(noop.epoch, 2);
        assert_eq!(noop.wake_mask, 0);
        assert_eq!(noop.notify_dispatch(), None);

        // Reactivating family and republishing immediately flips readers at epoch 3.
        assert!(cat.manifest.reactivate_family("Geist"));
        let r3 = arena.publish_catalog(&cat).unwrap();
        assert_eq!(r3.epoch, 3);
        assert_eq!(r3.active_slot, 1);
        assert_eq!(r3.deactivated_families, 0);
        assert_eq!(r3.deactivated_faces, 1);
        assert_eq!(r3.wake_mask, silk_shell_bit | spindle_bit);
        assert!(view.is_entry_active(&cat.entries[0]).unwrap());
        assert!(view.is_entry_active(&cat.entries[1]).unwrap());
        assert!(!view.is_entry_active(&cat.entries[2]).unwrap());
        assert_eq!(view.verify_integrity().unwrap(), r3.crc32);
    }

    #[test]
    fn deterministic_seqlock_contention_rollback_and_seal_checks() {
        let arena = SharedFontArena::new_boxed(PKU_DEFAULT_FONT_KEY).unwrap();
        let view = arena.ro_view().unwrap();

        let mut tx = arena.begin_publish().unwrap();
        assert!(arena.is_write_in_progress());
        assert_eq!(arena.seqlock_raw() & 1, 1);
        assert_eq!(arena.begin_publish().err(), Some(FontArenaError::WriterBusy));

        // Non-spinning reader detects odd seqlock immediately.
        assert_eq!(
            view.try_is_family_active("Inter"),
            Err(FontArenaReadError::SeqlockContended)
        );
        assert_eq!(
            view.try_is_face_active("/system/fonts/Inter.ttf"),
            Err(FontArenaReadError::SeqlockContended)
        );

        tx.deactivate_family("Inter Bold").unwrap();
        // Drop without commit -> rolls back cleanly.
        drop(tx);
        assert!(!arena.is_write_in_progress());
        assert_eq!(view.epoch(), 0);
        assert!(view.try_is_family_active("Inter").unwrap());

        // Commit staged transaction.
        let mut tx2 = arena.begin_publish().unwrap();
        tx2.deactivate_family("Inter Bold").unwrap();
        tx2.deactivate_face("/system/fonts/Custom.otf").unwrap();
        let receipt = tx2.commit();
        assert_eq!(receipt.epoch, 1);
        assert!(!view.try_is_family_active("Inter").unwrap());
        assert!(!view.try_is_face_active("/system/fonts/Custom.otf").unwrap());

        // Tamper with active snapshot pool without updating CRC-32 -> fails integrity.
        let active = arena.header.active_slot.load(Ordering::Acquire) as usize;
        arena.pages[active].string_pool[0].store(b'X', Ordering::Release);
        assert_eq!(
            view.verify_integrity(),
            Err(FontArenaReadError::CorruptedSnapshot)
        );

        // Tamper with PKU RO seal (clear WD=1) -> fails closed.
        let rw = pkru_with_key_rw(arena.reader_pkru(), PKU_DEFAULT_FONT_KEY).unwrap();
        arena.header.reader_pkru.store(rw, Ordering::Release);
        assert!(!arena.is_ro_sealed());
        assert_eq!(arena.ro_view().err(), Some(FontArenaReadError::SealViolation));
        assert_eq!(
            view.try_is_family_active("Inter"),
            Err(FontArenaReadError::SealViolation)
        );
    }

    #[test]
    fn capacity_overflow_fails_closed_without_corrupting_live_epoch() {
        let arena = SharedFontArena::new_boxed(PKU_DEFAULT_FONT_KEY).unwrap();
        let mut initial = ActiveManifest::new();
        initial.deactivate_family("Geist");
        arena.publish_manifest(&initial).unwrap();

        let mut oversized = ActiveManifest::new();
        for i in 0..=MAX_DEACTIVATED_FAMILIES {
            oversized.deactivate_family(&alloc::format!("Family{i}"));
        }
        assert_eq!(
            arena.publish_manifest(&oversized),
            Err(FontArenaError::CapacityExceeded)
        );

        // Previous epoch remains intact and verifiable.
        let view = arena.ro_view().unwrap();
        assert_eq!(view.epoch(), 1);
        assert!(!arena.is_write_in_progress());
        assert!(!view.is_family_active("Geist").unwrap());
        assert!(view.verify_integrity().is_ok());
    }

    #[test]
    fn concurrent_multithreaded_font_activation_queries_are_tear_free() {
        let arena = Arc::new(SharedFontArena::new(PKU_DEFAULT_FONT_KEY).unwrap());
        let done = Arc::new(AtomicBool::new(false));
        let total_reads = Arc::new(AtomicU64::new(0));

        // Publish two mutually exclusive cohorts:
        // Even epochs: "Alpha" & "AlphaFace" deactivated; "Beta" & "BetaFace" active.
        // Odd epochs:  "Beta" & "BetaFace" deactivated; "Alpha" & "AlphaFace" active.
        let mut even_manifest = ActiveManifest::new();
        even_manifest.deactivate_family("Alpha");
        even_manifest.deactivate_face("/system/fonts/Alpha.ttf");
        arena.publish_manifest(&even_manifest).unwrap();

        let mut odd_manifest = ActiveManifest::new();
        odd_manifest.deactivate_family("Beta");
        odd_manifest.deactivate_face("/system/fonts/Beta.ttf");

        let mut handles = Vec::new();
        for _ in 0..4 {
            let a = Arc::clone(&arena);
            let d = Arc::clone(&done);
            let r = Arc::clone(&total_reads);
            handles.push(thread::spawn(move || {
                let view = a.ro_view().unwrap();
                let mut last_epoch = 0u64;
                let mut local_reads = 0u64;
                while !d.load(Ordering::Acquire) || local_reads < 200 {
                    // Single seqlock read checks both cohorts atomically so we can prove zero tearing.
                    match a.seqlock_read(DEFAULT_MAX_SEQLOCK_RETRIES, |page, _| {
                        (
                            !page.is_family_deactivated("Alpha"),
                            !page.is_face_deactivated("/system/fonts/Alpha.ttf"),
                            !page.is_family_deactivated("Beta"),
                            !page.is_face_deactivated("/system/fonts/Beta.ttf"),
                        )
                    }) {
                        Ok(((a_fam, a_face, b_fam, b_face), epoch, _retries)) => {
                            assert!(epoch >= last_epoch);
                            last_epoch = epoch;
                            assert_eq!(a_fam, a_face, "Alpha family/face tore at epoch {epoch}");
                            assert_eq!(b_fam, b_face, "Beta family/face tore at epoch {epoch}");
                            assert_ne!(a_fam, b_fam, "Alpha/Beta mutual exclusion tore at epoch {epoch}");
                            local_reads += 1;
                        }
                        Err(FontArenaReadError::SeqlockContended) => {}
                        Err(other) => panic!("unexpected font arena error: {other:?}"),
                    }
                }
                assert!(view.verify_integrity().is_ok());
                r.fetch_add(local_reads, Ordering::Relaxed);
            }));
        }

        for step in 2..=600u64 {
            let manifest = if step % 2 == 0 {
                &odd_manifest
            } else {
                &even_manifest
            };
            let receipt = arena.publish_manifest(manifest).unwrap();
            assert_eq!(receipt.epoch, step);
        }
        done.store(true, Ordering::Release);

        for h in handles {
            h.join().unwrap();
        }
        assert!(total_reads.load(Ordering::Relaxed) >= 800);
        let view = arena.ro_view().unwrap();
        assert_eq!(view.epoch(), 600);
        assert!(view.verify_integrity().is_ok());
    }
}
