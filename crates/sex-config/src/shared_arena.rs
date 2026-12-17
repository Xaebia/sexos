// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Atomic RO-Sealed PKU Shared Configuration Arena (`SharedConfigArena`).
//!
//! Eliminates POSIX disk polling and repeated `/system/settings.toml` parsing:
//! `sexfiles` (the sole writer domain) parses `/system/settings.toml` once and
//! publishes typed values into double-buffered 4 KiB snapshot pages sealed with
//! x86_64 hardware PKU read-only permissions (`WD=1, AD=0`). Every consumer
//! (`silk-shell`, apps, services) maps the arena read-only in `GLOBAL_VAS` and
//! performs O(1), zero-parse, zero-allocation seqlock reads verified against a
//! 64-byte cache-line-aligned epoch header, waking on `SYS_NOTIFY` (106) bits.

#![forbid(unsafe_code)]

use core::mem::{align_of, size_of};
use core::sync::atomic::{fence, AtomicBool, AtomicI32, AtomicU32, AtomicU64, Ordering};

use crate::{
    effective_startup_mask, key, kind_of, resolve_display_scale, slot, Config, Kind, Report,
    SetError, COUNT, KEYS,
};

/// Arena header magic (`"SCFG"`).
pub const CONFIG_ARENA_MAGIC: u32 = 0x5343_4647;
/// Snapshot page magic (`"CFGP"`).
pub const CONFIG_PAGE_MAGIC: u32 = 0x4346_4750;
/// Binary schema/layout format version.
pub const CONFIG_ARENA_VERSION: u16 = 1;

/// SexOS `SYS_NOTIFY` syscall number (matches `sex_pdx::endpoint::SYS_NOTIFY`).
pub const SYS_NOTIFY_SYSCALL: u64 = 106;
/// SexOS `SYS_NOTIFY` signal operation (`sex_pdx::endpoint::OP_SIGNAL`).
pub const SYS_NOTIFY_OP_SIGNAL: u64 = 1;

/// Hardware x86_64 PKU key bounds (`0` is reserved for kernel/shared-default).
pub const PKU_KEY_MIN: u8 = 1;
pub const PKU_KEY_MAX: u8 = 15;
/// Default dedicated PKU protection key for the RO-sealed shared config arena.
pub const PKU_DEFAULT_CONFIG_KEY: u8 = 14;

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

/// Header flag indicating the snapshot pages are RO-sealed (`PKRU WD=1, AD=0`).
pub const SEAL_FLAG_RO_WD1_AD0: u32 = 1 << 0;

/// Double-buffered snapshot page count (inactive page is written, then flipped atomically).
pub const SNAPSHOT_SLOTS: usize = 2;
/// Fixed 4 KiB page size for each RO-sealed snapshot page.
pub const SNAPSHOT_PAGE_SIZE: usize = 4096;
/// Direct-indexed key capacity (`id` in `1..MAX_ARENA_KEYS`).
pub const MAX_ARENA_KEYS: usize = 256;
/// Default maximum seqlock retry spins before reporting contention.
pub const DEFAULT_MAX_SEQLOCK_RETRIES: u32 = 1024;

/// Section bitmask constants for fine-grained `changed_section_mask` filtering.
pub mod section_bit {
    pub const APPEARANCE: u64 = 1 << 0;
    pub const DESKTOP: u64 = 1 << 1;
    pub const DISPLAY: u64 = 1 << 2;
    pub const KEYBOARD: u64 = 1 << 3;
    pub const POINTER: u64 = 1 << 4;
    pub const SOUND: u64 = 1 << 5;
    pub const TIME: u64 = 1 << 6;
    pub const SESSION: u64 = 1 << 7;
    pub const ACCESSIBILITY: u64 = 1 << 8;
    pub const SETUP: u64 = 1 << 9;
    pub const OPEN: u64 = 1 << 10;
    pub const STARTUP: u64 = 1 << 11;
    pub const SHORTCUTS: u64 = 1 << 12;
    pub const NOTIFICATIONS: u64 = 1 << 13;
    pub const PRIVACY: u64 = 1 << 14;
    pub const BLUETOOTH: u64 = 1 << 15;
    pub const LOCALE: u64 = 1 << 16;
    pub const OTHER: u64 = 1 << 63;

    /// Maps a `sex-config` section name to its bit in `changed_section_mask`.
    pub fn from_name(section: &str) -> u64 {
        match section {
            "appearance" => APPEARANCE,
            "desktop" => DESKTOP,
            "display" => DISPLAY,
            "keyboard" => KEYBOARD,
            "pointer" => POINTER,
            "sound" => SOUND,
            "time" => TIME,
            "session" => SESSION,
            "accessibility" => ACCESSIBILITY,
            "setup" => SETUP,
            "open" => OPEN,
            "startup" => STARTUP,
            "shortcuts" => SHORTCUTS,
            "notifications" => NOTIFICATIONS,
            "privacy" => PRIVACY,
            "bluetooth" => BLUETOOTH,
            "locale" => LOCALE,
            _ => OTHER,
        }
    }
}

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
    let base = PKRU_RO_BITS; // key 0 write-disabled (WD0 = 1)
    pkru_with_key_ro(base, key)
}

/// Computes a `SYS_NOTIFY` bit from a subscriber slot `0..64`.
pub const fn notify_bit(slot: u32) -> u64 {
    if slot < 64 {
        1u64 << slot
    } else {
        0
    }
}

/// Errors produced when configuring or publishing to [`SharedConfigArena`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ArenaError {
    /// PKU protection key is outside hardware bounds (`1..=15`).
    InvalidPkuKey(u8),
    /// Another writer transaction is currently in progress.
    WriterBusy,
    /// Schema key validation failed.
    Set(SetError),
    /// Header magic, version, or RO-seal (`WD=1, AD=0`) check failed.
    InvalidSeal,
}

impl From<SetError> for ArenaError {
    fn from(e: SetError) -> Self {
        Self::Set(e)
    }
}

/// Errors returned by zero-parse seqlock readers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ArenaReadError {
    /// Arena header magic or schema version does not match.
    InvalidHeader,
    /// PKU `WD=1, AD=0` read-only seal invariant was not satisfied.
    SealViolation,
    /// Seqlock detected a concurrent writer (`odd` sequence or epoch changed mid-read).
    SeqlockContended,
    /// Active snapshot page failed magic or CRC-32 integrity verification.
    CorruptedSnapshot,
}

/// Result of a `SYS_NOTIFY` (syscall 106) wake dispatch descriptor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NotifyDispatch {
    pub syscall_nr: u64,
    pub op: u64,
    pub wake_mask: u64,
    pub epoch: u64,
    pub changed_section_mask: u64,
}

/// Receipt returned to the writer after atomically committing a new epoch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PublishReceipt {
    pub epoch: u64,
    pub active_slot: u32,
    pub changed_keys: u16,
    pub changed_section_mask: u64,
    pub wake_mask: u64,
    pub crc32: u32,
}

impl PublishReceipt {
    /// Builds a `SYS_NOTIFY` (106) dispatch descriptor if any subscribers should wake.
    pub const fn notify_dispatch(&self) -> Option<NotifyDispatch> {
        if self.wake_mask == 0 {
            return None;
        }
        Some(NotifyDispatch {
            syscall_nr: SYS_NOTIFY_SYSCALL,
            op: SYS_NOTIFY_OP_SIGNAL,
            wake_mask: self.wake_mask,
            epoch: self.epoch,
            changed_section_mask: self.changed_section_mask,
        })
    }
}

/// Result of an atomic multi-key read from a single consistent epoch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BatchRead<const N: usize> {
    pub epoch: u64,
    pub retries: u32,
    pub values: [Option<i32>; N],
}

/// 64-byte cache-line-aligned seqlock, epoch, PKU seal, and `SYS_NOTIFY` header.
///
/// Layout is strictly 64 bytes (`align(64)`) so readers polling `seqlock`/`epoch`
/// never false-share a cache line with snapshot page payload writes.
#[repr(C, align(64))]
pub struct ConfigArenaHeader {
    magic: AtomicU32,
    /// `[0..16]` format version, `[16..20]` PKU key, `[20..24]` seal flags, `[24..32]` key count.
    meta: AtomicU32,
    /// Seqlock counter: even = stable/readable, odd = writer publishing.
    seqlock: AtomicU64,
    /// Monotonic published configuration epoch (increments on every commit).
    epoch: AtomicU64,
    /// Active RO-sealed snapshot page index (`0` or `1`).
    active_slot: AtomicU32,
    /// Hardware PKRU mask enforcing `WD=1, AD=0` for `pku_key`.
    reader_pkru: AtomicU32,
    /// Registered `SYS_NOTIFY` subscriber wake bitmask (`u64` bitset).
    notify_mask: AtomicU64,
    /// Latched pending `SYS_NOTIFY` wake bits awaiting consumption/acknowledgement.
    pending_notify_mask: AtomicU64,
    /// Bitmask of sections modified in the latest committed epoch.
    changed_section_mask: AtomicU64,
    /// IEEE CRC-32 over the active snapshot page's values and key epochs.
    active_crc32: AtomicU32,
    /// Total committed publish transactions (diagnostic counter).
    publish_count: AtomicU32,
}

const _: () = {
    assert!(size_of::<ConfigArenaHeader>() == 64);
    assert!(align_of::<ConfigArenaHeader>() == 64);
};

#[inline]
const fn pack_meta(version: u16, pku_key: u8, seal_flags: u32, key_count: usize) -> u32 {
    (version as u32)
        | (((pku_key as u32) & 0x0F) << 16)
        | ((seal_flags & 0x0F) << 20)
        | (((key_count as u32) & 0xFF) << 24)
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

/// 64-byte metadata block at the start of each 4 KiB RO-sealed snapshot page.
#[repr(C, align(64))]
struct ConfigPageMeta {
    page_magic: AtomicU32,
    page_crc32: AtomicU32,
    epoch: AtomicU64,
    config_generation: AtomicU64,
    key_count: AtomicU32,
    pku_seal_pkru: AtomicU32,
    changed_section_mask: AtomicU64,
    _reserved: [AtomicU64; 3],
}

const _: () = {
    assert!(size_of::<ConfigPageMeta>() == 64);
    assert!(align_of::<ConfigPageMeta>() == 64);
};

/// Single 4 KiB page-aligned RO-sealed snapshot page (`WD=1, AD=0` for readers).
///
/// Keys are stored directly at `values[id]` and `key_epochs[id]` for O(1)
/// zero-parse, zero-allocation in-place lookup.
#[repr(C, align(4096))]
pub struct ConfigSnapshotPage {
    meta: ConfigPageMeta,
    values: [AtomicI32; MAX_ARENA_KEYS],
    key_epochs: [AtomicU64; MAX_ARENA_KEYS],
    present_bitmap: [AtomicU64; 4],
    dirty_bitmap: [AtomicU64; 4],
    _pad: [u8; 896],
}

const _: () = {
    assert!(size_of::<ConfigSnapshotPage>() == SNAPSHOT_PAGE_SIZE);
    assert!(align_of::<ConfigSnapshotPage>() == SNAPSHOT_PAGE_SIZE);
};

impl ConfigSnapshotPage {
    fn new_empty() -> Self {
        Self {
            meta: ConfigPageMeta {
                page_magic: AtomicU32::new(CONFIG_PAGE_MAGIC),
                page_crc32: AtomicU32::new(0),
                epoch: AtomicU64::new(0),
                config_generation: AtomicU64::new(0),
                key_count: AtomicU32::new(0),
                pku_seal_pkru: AtomicU32::new(0),
                changed_section_mask: AtomicU64::new(0),
                _reserved: [
                    AtomicU64::new(0),
                    AtomicU64::new(0),
                    AtomicU64::new(0),
                ],
            },
            values: core::array::from_fn(|_| AtomicI32::new(0)),
            key_epochs: core::array::from_fn(|_| AtomicU64::new(0)),
            present_bitmap: core::array::from_fn(|_| AtomicU64::new(0)),
            dirty_bitmap: core::array::from_fn(|_| AtomicU64::new(0)),
            _pad: [0u8; 896],
        }
    }

    #[inline]
    fn is_present(&self, id: u16) -> bool {
        let idx = id as usize;
        if idx == 0 || idx >= MAX_ARENA_KEYS {
            return false;
        }
        let word = self.present_bitmap[idx >> 6].load(Ordering::Acquire);
        (word >> (idx & 63)) & 1 == 1
    }

    #[inline]
    fn set_present(&self, id: u16) {
        let idx = id as usize;
        if idx > 0 && idx < MAX_ARENA_KEYS {
            let bit = 1u64 << (idx & 63);
            let cur = self.present_bitmap[idx >> 6].load(Ordering::Relaxed);
            self.present_bitmap[idx >> 6].store(cur | bit, Ordering::Relaxed);
        }
    }

    #[inline]
    fn set_dirty(&self, id: u16) {
        let idx = id as usize;
        if idx > 0 && idx < MAX_ARENA_KEYS {
            let bit = 1u64 << (idx & 63);
            let cur = self.dirty_bitmap[idx >> 6].load(Ordering::Relaxed);
            self.dirty_bitmap[idx >> 6].store(cur | bit, Ordering::Relaxed);
        }
    }

    fn clear_bitmaps(&self) {
        for w in &self.present_bitmap {
            w.store(0, Ordering::Relaxed);
        }
        for w in &self.dirty_bitmap {
            w.store(0, Ordering::Relaxed);
        }
    }

    fn compute_crc32(&self) -> u32 {
        let mut crc = Crc32::new();
        crc.update_u32(self.meta.page_magic.load(Ordering::Acquire));
        crc.update_u64(self.meta.epoch.load(Ordering::Acquire));
        crc.update_u64(self.meta.config_generation.load(Ordering::Acquire));
        crc.update_u32(self.meta.key_count.load(Ordering::Acquire));
        crc.update_u32(self.meta.pku_seal_pkru.load(Ordering::Acquire));
        crc.update_u64(self.meta.changed_section_mask.load(Ordering::Acquire));
        for w in &self.present_bitmap {
            crc.update_u64(w.load(Ordering::Acquire));
        }
        for k in KEYS {
            let idx = k.id as usize;
            crc.update_u16(k.id);
            crc.update_i32(self.values[idx].load(Ordering::Acquire));
            crc.update_u64(self.key_epochs[idx].load(Ordering::Acquire));
        }
        crc.finalize()
    }

    fn write_from_config(
        &self,
        config: &Config,
        prev_page: Option<&ConfigSnapshotPage>,
        new_epoch: u64,
        reader_pkru: u32,
    ) -> (u16, u64, u32) {
        self.clear_bitmaps();
        let mut changed_keys: u16 = 0;
        let mut section_mask: u64 = 0;

        for (schema_idx, k) in KEYS.iter().enumerate() {
            let id = k.id as usize;
            let val = config.values[schema_idx];
            self.values[id].store(val, Ordering::Relaxed);
            self.set_present(k.id);

            let prev_val = prev_page
                .filter(|p| p.is_present(k.id))
                .map(|p| p.values[id].load(Ordering::Relaxed));
            let prev_key_epoch = prev_page
                .map(|p| p.key_epochs[id].load(Ordering::Relaxed))
                .unwrap_or(0);

            if prev_val != Some(val) {
                changed_keys = changed_keys.saturating_add(1);
                self.set_dirty(k.id);
                self.key_epochs[id].store(new_epoch, Ordering::Relaxed);
                section_mask |= section_bit::from_name(k.section());
            } else {
                self.key_epochs[id].store(prev_key_epoch, Ordering::Relaxed);
            }
        }

        self.meta.page_magic.store(CONFIG_PAGE_MAGIC, Ordering::Relaxed);
        self.meta.epoch.store(new_epoch, Ordering::Relaxed);
        self.meta
            .config_generation
            .store(config.generation(), Ordering::Relaxed);
        self.meta.key_count.store(COUNT as u32, Ordering::Relaxed);
        self.meta.pku_seal_pkru.store(reader_pkru, Ordering::Relaxed);
        self.meta
            .changed_section_mask
            .store(section_mask, Ordering::Relaxed);

        let crc = self.compute_crc32();
        self.meta.page_crc32.store(crc, Ordering::Release);
        (changed_keys, section_mask, crc)
    }

    fn clone_from_page(&self, src: &ConfigSnapshotPage) {
        self.clear_bitmaps();
        for (i, w) in src.present_bitmap.iter().enumerate() {
            self.present_bitmap[i].store(w.load(Ordering::Acquire), Ordering::Relaxed);
        }
        for k in KEYS {
            let id = k.id as usize;
            self.values[id].store(src.values[id].load(Ordering::Acquire), Ordering::Relaxed);
            self.key_epochs[id]
                .store(src.key_epochs[id].load(Ordering::Acquire), Ordering::Relaxed);
        }
        self.meta
            .config_generation
            .store(src.meta.config_generation.load(Ordering::Acquire), Ordering::Relaxed);
        self.meta.key_count.store(COUNT as u32, Ordering::Relaxed);
    }
}

/// Atomic RO-Sealed PKU Shared Configuration Arena.
///
/// Combines a 64-byte cache-line-aligned seqlock/epoch header with two 4 KiB
/// page-aligned RO-sealed (`WD=1, AD=0`) snapshot pages and a `SYS_NOTIFY`
/// wake bitmask.
#[repr(C, align(4096))]
pub struct SharedConfigArena {
    header: ConfigArenaHeader,
    /// Writer-side mutual exclusion lock (in its own cache line via page alignment).
    writer_busy: AtomicBool,
    pages: [ConfigSnapshotPage; SNAPSHOT_SLOTS],
}

impl SharedConfigArena {
    /// Creates a new shared arena initialized with `Config::new()` defaults,
    /// sealed under hardware PKU key `pku_key` (`1..=15`) with `WD=1, AD=0`.
    pub fn new(pku_key: u8) -> Result<Self, ArenaError> {
        Self::from_config(&Config::new(), pku_key)
    }

    /// Creates a new shared arena populated from `config` and sealed with `WD=1, AD=0`.
    pub fn from_config(config: &Config, pku_key: u8) -> Result<Self, ArenaError> {
        let reader_pkru = reader_pkru_for_key(pku_key).ok_or(ArenaError::InvalidPkuKey(pku_key))?;
        let page0 = ConfigSnapshotPage::new_empty();
        let page1 = ConfigSnapshotPage::new_empty();
        let (_changed, section_mask, crc) = page0.write_from_config(config, None, 0, reader_pkru);

        let header = ConfigArenaHeader {
            magic: AtomicU32::new(CONFIG_ARENA_MAGIC),
            meta: AtomicU32::new(pack_meta(
                CONFIG_ARENA_VERSION,
                pku_key,
                SEAL_FLAG_RO_WD1_AD0,
                COUNT,
            )),
            seqlock: AtomicU64::new(0),
            epoch: AtomicU64::new(0),
            active_slot: AtomicU32::new(0),
            reader_pkru: AtomicU32::new(reader_pkru),
            notify_mask: AtomicU64::new(0),
            pending_notify_mask: AtomicU64::new(0),
            changed_section_mask: AtomicU64::new(section_mask),
            active_crc32: AtomicU32::new(crc),
            publish_count: AtomicU32::new(0),
        };

        Ok(Self {
            header,
            writer_busy: AtomicBool::new(false),
            pages: [page0, page1],
        })
    }

    /// Returns a verified read-only view handle (`WD=1, AD=0`) for zero-parse queries.
    pub fn ro_view(&self) -> Result<SharedConfigView<'_>, ArenaReadError> {
        self.verify_header_seal()?;
        Ok(SharedConfigView { arena: self })
    }

    /// Returns the hardware PKU key (`1..=15`) assigned to this arena.
    pub fn pku_key(&self) -> u8 {
        unpack_pku_key(self.header.meta.load(Ordering::Acquire))
    }

    /// Returns the reader PKRU register mask (`WD=1, AD=0` for `pku_key`).
    pub fn reader_pkru(&self) -> u32 {
        self.header.reader_pkru.load(Ordering::Acquire)
    }

    /// Returns `true` when the header enforces hardware PKU RO sealing (`WD=1, AD=0`).
    pub fn is_ro_sealed(&self) -> bool {
        self.verify_header_seal().is_ok()
    }

    /// Returns the current committed epoch.
    pub fn epoch(&self) -> u64 {
        self.header.epoch.load(Ordering::Acquire)
    }

    /// Returns the current seqlock sequence number (odd means publish in progress).
    pub fn seqlock_raw(&self) -> u64 {
        self.header.seqlock.load(Ordering::Acquire)
    }

    /// Returns `true` if a writer transaction currently holds the odd seqlock.
    pub fn is_write_in_progress(&self) -> bool {
        (self.header.seqlock.load(Ordering::Acquire) & 1) != 0
    }

    /// Registers one or more `SYS_NOTIFY` (106) subscriber wake bits.
    /// Returns the updated subscriber mask.
    pub fn register_notify_bits(&self, bits: u64) -> u64 {
        self.header.notify_mask.fetch_or(bits, Ordering::AcqRel) | bits
    }

    /// Unregisters one or more `SYS_NOTIFY` subscriber wake bits.
    /// Returns the updated subscriber mask.
    pub fn unregister_notify_bits(&self, bits: u64) -> u64 {
        self.header.notify_mask.fetch_and(!bits, Ordering::AcqRel) & !bits
    }

    /// Returns the currently registered `SYS_NOTIFY` subscriber wake bitmask.
    pub fn notify_mask(&self) -> u64 {
        self.header.notify_mask.load(Ordering::Acquire)
    }

    /// Peeks pending `SYS_NOTIFY` wake bits without clearing them.
    pub fn pending_notify_mask(&self) -> u64 {
        self.header.pending_notify_mask.load(Ordering::Acquire)
    }

    /// Atomically acknowledges and clears `bits` from `pending_notify_mask`,
    /// returning the subset of `bits` that were set.
    pub fn ack_notify_bits(&self, bits: u64) -> u64 {
        self.header
            .pending_notify_mask
            .fetch_and(!bits, Ordering::AcqRel)
            & bits
    }

    /// Atomically publishes a full [`Config`] snapshot into the inactive 4 KiB page,
    /// seals it with CRC-32 + PKU `WD=1, AD=0`, flips `active_slot`, advances `epoch`,
    /// and latches the `SYS_NOTIFY` wake bitmask.
    pub fn publish_config(&self, config: &Config) -> Result<PublishReceipt, ArenaError> {
        self.verify_header_seal().map_err(|_| ArenaError::InvalidSeal)?;
        if self
            .writer_busy
            .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
            .is_err()
        {
            return Err(ArenaError::WriterBusy);
        }

        let cur_slot = (self.header.active_slot.load(Ordering::Relaxed) as usize) & 1;
        let next_slot = cur_slot ^ 1;
        let reader_pkru = self.header.reader_pkru.load(Ordering::Relaxed);
        let new_epoch = self.header.epoch.load(Ordering::Relaxed).wrapping_add(1);

        // Stage into inactive page BEFORE raising odd seqlock so readers can still
        // read the active slot while staging; raise odd seqlock around the atomic flip
        // and final header publication.
        let seq = self.header.seqlock.load(Ordering::Relaxed);
        self.header.seqlock.store(seq.wrapping_add(1), Ordering::Release);
        fence(Ordering::AcqRel);

        let (changed_keys, section_mask, crc) = self.pages[next_slot].write_from_config(
            config,
            Some(&self.pages[cur_slot]),
            new_epoch,
            reader_pkru,
        );

        let wake_mask = if changed_keys > 0 {
            let mask = self.header.notify_mask.load(Ordering::Acquire);
            if mask != 0 {
                self.header
                    .pending_notify_mask
                    .fetch_or(mask, Ordering::Release);
            }
            mask
        } else {
            0
        };

        self.header
            .active_slot
            .store(next_slot as u32, Ordering::Release);
        self.header.epoch.store(new_epoch, Ordering::Release);
        self.header
            .changed_section_mask
            .store(section_mask, Ordering::Release);
        self.header.active_crc32.store(crc, Ordering::Release);
        self.header.publish_count.fetch_add(1, Ordering::Relaxed);
        self.header
            .seqlock
            .store(seq.wrapping_add(2), Ordering::Release);
        self.writer_busy.store(false, Ordering::Release);

        Ok(PublishReceipt {
            epoch: new_epoch,
            active_slot: next_slot as u32,
            changed_keys,
            changed_section_mask: section_mask,
            wake_mask,
            crc32: crc,
        })
    }

    /// Parses `/system/settings.toml` bytes ONCE on the writer side and publishes
    /// the resulting typed snapshot into the RO-sealed arena.
    pub fn publish_toml(&self, toml_bytes: &[u8]) -> Result<(Report, PublishReceipt), ArenaError> {
        let mut cfg = Config::new();
        let report = cfg.read(toml_bytes);
        let receipt = self.publish_config(&cfg)?;
        Ok((report, receipt))
    }

    /// Atomically updates a single validated setting key in a new epoch.
    pub fn set_key(&self, id: u16, value: i32) -> Result<PublishReceipt, ArenaError> {
        let mut tx = self.begin_publish()?;
        tx.set(id, value)?;
        Ok(tx.commit())
    }

    /// Begins a staged multi-key atomic publish transaction.
    ///
    /// While the returned [`ConfigPublishGuard`] is alive, the header's `seqlock`
    /// is odd (signalling a write in progress to readers). Calling
    /// [`ConfigPublishGuard::commit`] seals the inactive 4 KiB page and flips it
    /// live atomically; dropping without `commit()` rolls back safely without
    /// altering `active_slot` or `epoch`.
    pub fn begin_publish(&self) -> Result<ConfigPublishGuard<'_>, ArenaError> {
        self.verify_header_seal().map_err(|_| ArenaError::InvalidSeal)?;
        if self
            .writer_busy
            .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
            .is_err()
        {
            return Err(ArenaError::WriterBusy);
        }

        let cur_slot = (self.header.active_slot.load(Ordering::Relaxed) as usize) & 1;
        let next_slot = cur_slot ^ 1;
        let new_epoch = self.header.epoch.load(Ordering::Relaxed).wrapping_add(1);
        let seq_before = self.header.seqlock.load(Ordering::Relaxed);

        // Transition seqlock to odd so concurrent readers detect the active publish.
        self.header
            .seqlock
            .store(seq_before.wrapping_add(1), Ordering::Release);
        fence(Ordering::AcqRel);

        self.pages[next_slot].clone_from_page(&self.pages[cur_slot]);

        Ok(ConfigPublishGuard {
            arena: self,
            next_slot,
            new_epoch,
            seq_before,
            changed_keys: 0,
            changed_section_mask: 0,
            committed: false,
        })
    }

    /// Validates the header magic, version, and hardware PKU `WD=1, AD=0` seal bits.
    fn verify_header_seal(&self) -> Result<(), ArenaReadError> {
        if self.header.magic.load(Ordering::Acquire) != CONFIG_ARENA_MAGIC {
            return Err(ArenaReadError::InvalidHeader);
        }
        let meta = self.header.meta.load(Ordering::Acquire);
        if unpack_version(meta) != CONFIG_ARENA_VERSION {
            return Err(ArenaReadError::InvalidHeader);
        }
        let pku_key = unpack_pku_key(meta);
        let seal_flags = unpack_seal_flags(meta);
        let pkru = self.header.reader_pkru.load(Ordering::Acquire);
        if (seal_flags & SEAL_FLAG_RO_WD1_AD0) == 0 || !is_pku_ro_sealed(pkru, pku_key) {
            return Err(ArenaReadError::SealViolation);
        }
        Ok(())
    }

    /// Executes a seqlock-protected read closure against the active snapshot page,
    /// retrying up to `max_retries` times on concurrent writer updates.
    fn seqlock_read<T>(
        &self,
        max_retries: u32,
        mut f: impl FnMut(&ConfigSnapshotPage, u64) -> T,
    ) -> Result<(T, u64, u32), ArenaReadError> {
        self.verify_header_seal()?;
        let mut retries: u32 = 0;

        loop {
            let seq1 = self.header.seqlock.load(Ordering::Acquire);
            if (seq1 & 1) != 0 {
                if retries >= max_retries {
                    return Err(ArenaReadError::SeqlockContended);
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
                return Err(ArenaReadError::SeqlockContended);
            }
            retries += 1;
            core::hint::spin_loop();
        }
    }
}

/// Staged atomic multi-key write transaction against [`SharedConfigArena`].
pub struct ConfigPublishGuard<'a> {
    arena: &'a SharedConfigArena,
    next_slot: usize,
    new_epoch: u64,
    seq_before: u64,
    changed_keys: u16,
    changed_section_mask: u64,
    committed: bool,
}

impl ConfigPublishGuard<'_> {
    /// Stages a validated key update into the inactive RO-seal candidate page.
    /// Returns `Ok(true)` if the value changed relative to the staged state.
    pub fn set(&mut self, id: u16, value: i32) -> Result<bool, SetError> {
        let Some(k) = key(id) else {
            return Err(SetError::UnknownKey);
        };
        if !k.accepts(value) {
            return Err(SetError::OutOfRange);
        }
        let idx = id as usize;
        let page = &self.arena.pages[self.next_slot];
        let old = page.values[idx].load(Ordering::Relaxed);
        if page.is_present(id) && old == value {
            return Ok(false);
        }
        page.values[idx].store(value, Ordering::Relaxed);
        page.set_present(id);
        page.set_dirty(id);
        page.key_epochs[idx].store(self.new_epoch, Ordering::Relaxed);
        self.changed_keys = self.changed_keys.saturating_add(1);
        self.changed_section_mask |= section_bit::from_name(k.section());
        Ok(true)
    }

    /// Commits all staged updates atomically: seals the page with CRC-32 and PKU
    /// `WD=1, AD=0`, flips `active_slot`, publishes `epoch` + even `seqlock`, and
    /// latches `SYS_NOTIFY` wake bits.
    pub fn commit(mut self) -> PublishReceipt {
        let page = &self.arena.pages[self.next_slot];
        let reader_pkru = self.arena.header.reader_pkru.load(Ordering::Relaxed);
        let prev_gen = page.meta.config_generation.load(Ordering::Relaxed);
        let new_gen = prev_gen.wrapping_add(self.changed_keys as u64);

        page.meta.page_magic.store(CONFIG_PAGE_MAGIC, Ordering::Relaxed);
        page.meta.epoch.store(self.new_epoch, Ordering::Relaxed);
        page.meta.config_generation.store(new_gen, Ordering::Relaxed);
        page.meta.key_count.store(COUNT as u32, Ordering::Relaxed);
        page.meta.pku_seal_pkru.store(reader_pkru, Ordering::Relaxed);
        page.meta
            .changed_section_mask
            .store(self.changed_section_mask, Ordering::Relaxed);
        let crc = page.compute_crc32();
        page.meta.page_crc32.store(crc, Ordering::Release);

        let wake_mask = if self.changed_keys > 0 {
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
            .changed_section_mask
            .store(self.changed_section_mask, Ordering::Release);
        self.arena.header.active_crc32.store(crc, Ordering::Release);
        self.arena.header.publish_count.fetch_add(1, Ordering::Relaxed);
        self.arena
            .header
            .seqlock
            .store(self.seq_before.wrapping_add(2), Ordering::Release);

        self.committed = true;
        self.arena.writer_busy.store(false, Ordering::Release);

        PublishReceipt {
            epoch: self.new_epoch,
            active_slot: self.next_slot as u32,
            changed_keys: self.changed_keys,
            changed_section_mask: self.changed_section_mask,
            wake_mask,
            crc32: crc,
        }
    }
}

impl Drop for ConfigPublishGuard<'_> {
    fn drop(&mut self) {
        if !self.committed {
            // Roll back cleanly: keep active_slot and epoch untouched, advance
            // seqlock to the next even number so any racing reader re-validates.
            self.arena
                .header
                .seqlock
                .store(self.seq_before.wrapping_add(2), Ordering::Release);
            self.arena.writer_busy.store(false, Ordering::Release);
        }
    }
}

/// Read-only PKU-sealed (`WD=1, AD=0`) zero-parse consumer view of [`SharedConfigArena`].
#[derive(Clone, Copy)]
pub struct SharedConfigView<'a> {
    arena: &'a SharedConfigArena,
}

impl<'a> SharedConfigView<'a> {
    /// Current committed epoch (single atomic load, ~1 ns).
    pub fn epoch(&self) -> u64 {
        self.arena.epoch()
    }

    /// Returns `true` if a newer epoch has been published since `seen_epoch`.
    pub fn has_updates_since(&self, seen_epoch: u64) -> bool {
        self.arena.epoch() != seen_epoch
    }

    /// Returns the section change bitmask for the latest committed epoch.
    pub fn changed_section_mask(&self) -> u64 {
        self.arena
            .header
            .changed_section_mask
            .load(Ordering::Acquire)
    }

    /// Returns the hardware PKU protection key (`1..=15`) sealing this view.
    pub fn pku_key(&self) -> u8 {
        self.arena.pku_key()
    }

    /// Returns the hardware PKRU mask (`WD=1, AD=0` for `pku_key`).
    pub fn reader_pkru(&self) -> u32 {
        self.arena.reader_pkru()
    }

    /// Verifies that the active snapshot page matches its magic, PKU `WD=1, AD=0`
    /// seal, and CRC-32 checksum.
    pub fn verify_integrity(&self) -> Result<u32, ArenaReadError> {
        let pku_key = self.pku_key();
        let (res, _epoch, _retries) =
            self.arena.seqlock_read(DEFAULT_MAX_SEQLOCK_RETRIES, |page, _| {
                if page.meta.page_magic.load(Ordering::Acquire) != CONFIG_PAGE_MAGIC {
                    return Err(ArenaReadError::CorruptedSnapshot);
                }
                let page_pkru = page.meta.pku_seal_pkru.load(Ordering::Acquire);
                if !is_pku_ro_sealed(page_pkru, pku_key) {
                    return Err(ArenaReadError::SealViolation);
                }
                let stored = page.meta.page_crc32.load(Ordering::Acquire);
                let computed = page.compute_crc32();
                if stored != computed {
                    return Err(ArenaReadError::CorruptedSnapshot);
                }
                Ok(stored)
            })?;
        res
    }

    /// Single-attempt non-spinning O(1) lookup. Returns `Err(SeqlockContended)`
    /// immediately if a writer holds the odd seqlock or flips the epoch mid-read.
    pub fn try_get(&self, id: u16) -> Result<Option<i32>, ArenaReadError> {
        let (val, _epoch, _retries) = self.arena.seqlock_read(0, |page, _| {
            if page.is_present(id) {
                Some(page.values[id as usize].load(Ordering::Acquire))
            } else {
                None
            }
        })?;
        Ok(val)
    }

    /// Zero-parse O(1) seqlock-protected lookup for key `id`.
    pub fn get(&self, id: u16) -> Result<Option<i32>, ArenaReadError> {
        let (val, _epoch, _retries) =
            self.arena.seqlock_read(DEFAULT_MAX_SEQLOCK_RETRIES, |page, _| {
                if page.is_present(id) {
                    Some(page.values[id as usize].load(Ordering::Acquire))
                } else {
                    None
                }
            })?;
        Ok(val)
    }

    /// Zero-parse O(1) lookup falling back to the schema default on unknown key or contention.
    pub fn value(&self, id: u16) -> i32 {
        self.get(id)
            .ok()
            .flatten()
            .or_else(|| key(id).map(|k| k.default))
            .unwrap_or(0)
    }

    /// Zero-parse boolean lookup for key `id`.
    pub fn flag(&self, id: u16) -> bool {
        self.value(id) != 0
    }

    /// Zero-parse choice name lookup (e.g. `id::WALLPAPER` -> `Some("ocean")`).
    pub fn choice(&self, id: u16) -> Option<&'static str> {
        match key(id)?.kind {
            Kind::Choice(names) => names.get(self.value(id) as usize).copied(),
            _ => None,
        }
    }

    /// Zero-parse active UI language tag (`locale.language`).
    pub fn language(&self) -> &'static str {
        self.choice(crate::id::LANGUAGE).unwrap_or("en")
    }

    /// Zero-parse locale formatting tag (`locale.formats`, falling back to `language()`).
    pub fn formats_language(&self) -> &'static str {
        match self.choice(crate::id::FORMATS) {
            Some("same") | None => self.language(),
            Some(tag) => tag,
        }
    }

    /// Zero-parse effective `startup.programs` bitmask, honouring `startup.customized`.
    pub fn effective_startup_mask(&self) -> i32 {
        match self.read_batch([crate::id::STARTUP, crate::id::STARTUP_CUSTOMIZED]) {
            Ok(batch) => {
                let raw = batch.values[0].unwrap_or(crate::DEFAULT_STARTUP_MASK);
                let customized = batch.values[1].unwrap_or(0) != 0;
                effective_startup_mask(raw, customized)
            }
            Err(_) => effective_startup_mask(
                self.value(crate::id::STARTUP),
                self.value(crate::id::STARTUP_CUSTOMIZED) != 0,
            ),
        }
    }

    /// Zero-parse set membership test matching [`Config::holds`].
    pub fn holds(&self, id: u16, index: usize) -> bool {
        if id == crate::id::STARTUP {
            return index < 31 && (self.effective_startup_mask() >> index) & 1 == 1;
        }
        matches!(key(id).map(|k| k.kind), Some(Kind::Set(_)))
            && index < 31
            && (self.value(id) >> index) & 1 == 1
    }

    /// Zero-parse default program resolution for a file name or URL.
    pub fn program_for(&self, name: &[u8]) -> Option<&'static str> {
        let k = key(kind_of(name)?)?;
        match k.kind {
            Kind::Choice(names) => names.get(self.value(k.id) as usize).copied(),
            _ => None,
        }
    }

    /// Zero-parse effective display scale factor for `screen_width`.
    pub fn display_scale(&self, screen_width: u32) -> u32 {
        resolve_display_scale(self.value(crate::id::SCALE), screen_width)
    }

    /// Atomically reads `N` keys from a single consistent epoch (tear-free).
    pub fn read_batch<const N: usize>(&self, ids: [u16; N]) -> Result<BatchRead<N>, ArenaReadError> {
        let (values, epoch, retries) =
            self.arena.seqlock_read(DEFAULT_MAX_SEQLOCK_RETRIES, |page, _| {
                let mut out = [None; N];
                for (dst, &id) in out.iter_mut().zip(ids.iter()) {
                    if page.is_present(id) {
                        *dst = Some(page.values[id as usize].load(Ordering::Acquire));
                    }
                }
                out
            })?;
        Ok(BatchRead {
            epoch,
            retries,
            values,
        })
    }

    /// Single-attempt non-spinning atomic multi-key batch read.
    pub fn try_read_batch<const N: usize>(
        &self,
        ids: [u16; N],
    ) -> Result<BatchRead<N>, ArenaReadError> {
        let (values, epoch, retries) = self.arena.seqlock_read(0, |page, _| {
            let mut out = [None; N];
            for (dst, &id) in out.iter_mut().zip(ids.iter()) {
                if page.is_present(id) {
                    *dst = Some(page.values[id as usize].load(Ordering::Acquire));
                }
            }
            out
        })?;
        Ok(BatchRead {
            epoch,
            retries,
            values,
        })
    }

    /// Walks keys in schema order after `after_id` (`0` to start) that changed
    /// after `since_epoch`.
    pub fn changed_since(
        &self,
        since_epoch: u64,
        after_id: u16,
    ) -> Result<Option<(u16, i32)>, ArenaReadError> {
        let start = if after_id == 0 {
            0
        } else {
            let Some(pos) = slot(after_id) else {
                return Ok(None);
            };
            pos + 1
        };
        let (found, _epoch, _retries) =
            self.arena.seqlock_read(DEFAULT_MAX_SEQLOCK_RETRIES, |page, _| {
                for k in &KEYS[start..] {
                    let idx = k.id as usize;
                    if page.is_present(k.id)
                        && page.key_epochs[idx].load(Ordering::Acquire) > since_epoch
                    {
                        return Some((k.id, page.values[idx].load(Ordering::Acquire)));
                    }
                }
                None
            })?;
        Ok(found)
    }

    /// Materializes a full tear-free [`Config`] snapshot plus `(epoch, seqlock_retries)`.
    pub fn snapshot_config(&self) -> Result<(Config, u64, u32), ArenaReadError> {
        self.arena.seqlock_read(DEFAULT_MAX_SEQLOCK_RETRIES, |page, _| {
            let mut cfg = Config::new();
            for (schema_idx, k) in KEYS.iter().enumerate() {
                let idx = k.id as usize;
                if page.is_present(k.id) {
                    cfg.values[schema_idx] = page.values[idx].load(Ordering::Acquire);
                    cfg.changed[schema_idx] = page.key_epochs[idx].load(Ordering::Acquire);
                }
            }
            cfg.generation = page.meta.config_generation.load(Ordering::Acquire);
            cfg
        })
    }
}

/// Minimal `#![no_std]` IEEE 802.3 CRC-32 (`0xEDB8_8320`) for snapshot integrity.
struct Crc32 {
    state: u32,
}

impl Crc32 {
    const fn new() -> Self {
        Self { state: 0xFFFF_FFFF }
    }

    fn update_bytes(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.state ^= b as u32;
            for _ in 0..8 {
                let mask = (self.state & 1).wrapping_neg();
                self.state = (self.state >> 1) ^ (0xEDB8_8320 & mask);
            }
        }
    }

    fn update_u16(&mut self, v: u16) {
        self.update_bytes(&v.to_le_bytes());
    }

    fn update_u32(&mut self, v: u32) {
        self.update_bytes(&v.to_le_bytes());
    }

    fn update_i32(&mut self, v: i32) {
        self.update_bytes(&v.to_le_bytes());
    }

    fn update_u64(&mut self, v: u64) {
        self.update_bytes(&v.to_le_bytes());
    }

    const fn finalize(self) -> u32 {
        !self.state
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::id;
    use std::sync::Arc;
    use std::thread;

    #[test]
    fn header_and_page_layouts_are_cache_and_page_aligned() {
        assert_eq!(size_of::<ConfigArenaHeader>(), 64);
        assert_eq!(align_of::<ConfigArenaHeader>(), 64);
        assert_eq!(size_of::<ConfigSnapshotPage>(), SNAPSHOT_PAGE_SIZE);
        assert_eq!(align_of::<ConfigSnapshotPage>(), SNAPSHOT_PAGE_SIZE);
        assert_eq!(align_of::<SharedConfigArena>(), SNAPSHOT_PAGE_SIZE);
    }

    #[test]
    fn crc32_matches_ieee_standard_vector() {
        let mut c = Crc32::new();
        c.update_bytes(b"123456789");
        assert_eq!(c.finalize(), 0xCBF4_3926);
    }

    #[test]
    fn pku_ro_seal_bits_enforce_wd1_ad0() {
        assert_eq!(reader_pkru_for_key(0), None);
        assert_eq!(reader_pkru_for_key(16), None);

        for key in PKU_KEY_MIN..=PKU_KEY_MAX {
            let pkru = reader_pkru_for_key(key).unwrap();
            assert!(is_pku_ro_sealed(pkru, key));
            assert_eq!(pkru_bits_for_key(pkru, key), Some(PKRU_RO_BITS));
            assert_eq!(pkru_bits_for_key(pkru, 0), Some(PKRU_RO_BITS));

            let rw = pkru_with_key_rw(pkru, key).unwrap();
            assert!(!is_pku_ro_sealed(rw, key));
            assert_eq!(pkru_bits_for_key(rw, key), Some(PKRU_RW_BITS));

            let re_ro = pkru_with_key_ro(rw, key).unwrap();
            assert!(is_pku_ro_sealed(re_ro, key));
        }

        assert_eq!(SharedConfigArena::new(0).err(), Some(ArenaError::InvalidPkuKey(0)));
        assert_eq!(SharedConfigArena::new(16).err(), Some(ArenaError::InvalidPkuKey(16)));
    }

    #[test]
    fn zero_parse_queries_and_atomic_epoch_updates() {
        let arena = SharedConfigArena::new(PKU_DEFAULT_CONFIG_KEY).unwrap();
        let view = arena.ro_view().unwrap();

        assert_eq!(view.epoch(), 0);
        assert_eq!(view.pku_key(), PKU_DEFAULT_CONFIG_KEY);
        assert!(is_pku_ro_sealed(view.reader_pkru(), PKU_DEFAULT_CONFIG_KEY));
        assert!(view.verify_integrity().is_ok());

        // Default values are immediately readable without parsing TOML.
        assert_eq!(view.value(id::ACCENT), 0xD6336C);
        assert_eq!(view.choice(id::WALLPAPER), Some("sexos"));
        assert_eq!(view.language(), "en");
        assert_eq!(view.display_scale(3840), 2);
        assert_eq!(view.program_for(b"doc.pdf"), Some("vellum"));

        // Publish from /system/settings.toml once on the writer side.
        let toml = b"[appearance]\naccent = \"#112233\"\ntheme = \"Dark\"\n[desktop]\nwallpaper = \"ocean\"\n[locale]\nlanguage = \"ja\"\nformats = \"de\"\n[sound]\nvolume = 42\nmute = true\n";
        let (report, receipt) = arena.publish_toml(toml).unwrap();
        assert_eq!(report, Report { taken: 7, unknown: 0, invalid: 0 });
        assert_eq!(receipt.epoch, 1);
        assert_eq!(receipt.active_slot, 1);
        assert!(receipt.changed_section_mask & section_bit::APPEARANCE != 0);
        assert!(receipt.changed_section_mask & section_bit::DESKTOP != 0);
        assert!(receipt.changed_section_mask & section_bit::LOCALE != 0);
        assert!(receipt.changed_section_mask & section_bit::SOUND != 0);
        assert_eq!(receipt.changed_section_mask & section_bit::KEYBOARD, 0);

        assert!(view.has_updates_since(0));
        assert!(!view.has_updates_since(1));
        assert_eq!(view.value(id::ACCENT), 0x112233);
        assert_eq!(view.choice(id::THEME), Some("Dark"));
        assert_eq!(view.choice(id::WALLPAPER), Some("ocean"));
        assert_eq!(view.language(), "ja");
        assert_eq!(view.formats_language(), "de");
        assert_eq!(view.value(id::VOLUME), 42);
        assert!(view.flag(id::MUTE));
        assert_eq!(view.verify_integrity().unwrap(), receipt.crc32);

        // Single-key atomic update flips back to slot 0 at epoch 2.
        let r2 = arena.set_key(id::VOLUME, 77).unwrap();
        assert_eq!(r2.epoch, 2);
        assert_eq!(r2.active_slot, 0);
        assert_eq!(r2.changed_keys, 1);
        assert_eq!(r2.changed_section_mask, section_bit::SOUND);
        assert_eq!(view.value(id::VOLUME), 77);
        assert_eq!(view.changed_since(1, 0).unwrap(), Some((id::VOLUME, 77)));
        assert_eq!(view.changed_since(1, id::VOLUME).unwrap(), None);

        // Full snapshot matches schema values.
        let (snap, snap_epoch, _retries) = view.snapshot_config().unwrap();
        assert_eq!(snap_epoch, 2);
        assert_eq!(snap.value(id::ACCENT), 0x112233);
        assert_eq!(snap.value(id::VOLUME), 77);
        assert_eq!(snap.language(), "ja");
    }

    #[test]
    fn sys_notify_wake_bitmask_latches_and_acknowledges() {
        let arena = SharedConfigArena::new(PKU_DEFAULT_CONFIG_KEY).unwrap();
        let silk_shell_bit = notify_bit(0);
        let audio_daemon_bit = notify_bit(5);
        let font_server_bit = notify_bit(12);

        assert_eq!(arena.register_notify_bits(silk_shell_bit | audio_daemon_bit), silk_shell_bit | audio_daemon_bit);
        assert_eq!(arena.register_notify_bits(font_server_bit), silk_shell_bit | audio_daemon_bit | font_server_bit);

        let r1 = arena.set_key(id::VOLUME, 55).unwrap();
        let dispatch = r1.notify_dispatch().expect("subscribers registered");
        assert_eq!(dispatch.syscall_nr, SYS_NOTIFY_SYSCALL);
        assert_eq!(dispatch.op, SYS_NOTIFY_OP_SIGNAL);
        assert_eq!(dispatch.wake_mask, silk_shell_bit | audio_daemon_bit | font_server_bit);
        assert_eq!(dispatch.epoch, 1);
        assert_eq!(arena.pending_notify_mask(), silk_shell_bit | audio_daemon_bit | font_server_bit);

        // Consumers acknowledge their own wake bits independently.
        assert_eq!(arena.ack_notify_bits(silk_shell_bit), silk_shell_bit);
        assert_eq!(arena.ack_notify_bits(silk_shell_bit), 0);
        assert_eq!(arena.pending_notify_mask(), audio_daemon_bit | font_server_bit);

        // No-op update does not trigger spurious SYS_NOTIFY wakeups.
        let r2 = arena.set_key(id::VOLUME, 55).unwrap();
        assert_eq!(r2.changed_keys, 0);
        assert_eq!(r2.wake_mask, 0);
        assert_eq!(r2.notify_dispatch(), None);

        // Unregistering removes a domain from subsequent wake dispatches.
        arena.unregister_notify_bits(font_server_bit);
        let r3 = arena.set_key(id::MUTE, 1).unwrap();
        assert_eq!(r3.wake_mask, silk_shell_bit | audio_daemon_bit);
    }

    #[test]
    fn deterministic_seqlock_retry_detection_and_rollback() {
        let arena = SharedConfigArena::new(PKU_DEFAULT_CONFIG_KEY).unwrap();
        let view = arena.ro_view().unwrap();

        // Start a staged transaction: seqlock becomes odd.
        let mut tx = arena.begin_publish().unwrap();
        assert!(arena.is_write_in_progress());
        assert_eq!(arena.seqlock_raw() & 1, 1);
        // Concurrent second writer is rejected.
        assert_eq!(arena.begin_publish().err(), Some(ArenaError::WriterBusy));

        // Non-spinning reader immediately detects odd seqlock contention.
        assert_eq!(view.try_get(id::ACCENT), Err(ArenaReadError::SeqlockContended));
        assert_eq!(
            view.try_read_batch([id::ACCENT, id::THEME]),
            Err(ArenaReadError::SeqlockContended)
        );

        // Stage invalid value -> rejected without corrupting transaction.
        assert_eq!(tx.set(id::NIGHT_LIGHT, 99), Err(SetError::OutOfRange));
        tx.set(id::ACCENT, 0x00FF00).unwrap();
        tx.set(id::THEME, 2).unwrap();

        // Drop without commit -> rollback preserves epoch 0 and original values.
        drop(tx);
        assert!(!arena.is_write_in_progress());
        assert_eq!(arena.seqlock_raw() & 1, 0);
        assert_eq!(view.epoch(), 0);
        assert_eq!(view.try_get(id::ACCENT).unwrap(), Some(0xD6336C));
        assert_eq!(view.try_get(id::THEME).unwrap(), Some(0));

        // Now commit a multi-key staged transaction atomically.
        let mut tx2 = arena.begin_publish().unwrap();
        tx2.set(id::ACCENT, 0x445566).unwrap();
        tx2.set(id::THEME, 1).unwrap();
        let receipt = tx2.commit();
        assert_eq!(receipt.epoch, 1);
        assert_eq!(receipt.changed_keys, 2);
        assert!(!arena.is_write_in_progress());
        let batch = view.try_read_batch([id::ACCENT, id::THEME]).unwrap();
        assert_eq!(batch.epoch, 1);
        assert_eq!(batch.values, [Some(0x445566), Some(1)]);
    }

    #[test]
    fn concurrent_multithreaded_seqlock_reads_are_tear_free() {
        let arena = Arc::new(SharedConfigArena::new(PKU_DEFAULT_CONFIG_KEY).unwrap());
        let done = Arc::new(AtomicBool::new(false));
        let total_retries = Arc::new(AtomicU64::new(0));
        let total_reads = Arc::new(AtomicU64::new(0));

        // Seed initial correlated triple (volume = k, repeat_rate = 2 + (k % 50), accent = 0x100000 + k).
        let mut init_tx = arena.begin_publish().unwrap();
        init_tx.set(id::VOLUME, 0).unwrap();
        init_tx.set(id::REPEAT_RATE, 2).unwrap();
        init_tx.set(id::ACCENT, 0x100000).unwrap();
        init_tx.commit();

        let mut handles = Vec::new();
        for _ in 0..4 {
            let a = Arc::clone(&arena);
            let d = Arc::clone(&done);
            let r_cnt = Arc::clone(&total_retries);
            let reads = Arc::clone(&total_reads);
            handles.push(thread::spawn(move || {
                let view = a.ro_view().unwrap();
                let mut last_epoch = 0u64;
                let mut local_reads = 0u64;
                let mut local_retries = 0u64;
                while !d.load(Ordering::Acquire) || local_reads < 200 {
                    match view.read_batch([id::VOLUME, id::REPEAT_RATE, id::ACCENT]) {
                        Ok(batch) => {
                            assert!(batch.epoch >= last_epoch, "epochs must never move backwards");
                            last_epoch = batch.epoch;
                            let vol = batch.values[0].unwrap();
                            let rate = batch.values[1].unwrap();
                            let accent = batch.values[2].unwrap();
                            // Correlated invariant across all 3 keys must NEVER tear!
                            assert_eq!(rate, 2 + (vol % 50), "torn read detected: vol={vol}, rate={rate}");
                            assert_eq!(accent, 0x100000 + vol, "torn read detected: vol={vol}, accent={accent:#x}");
                            local_retries += batch.retries as u64;
                            local_reads += 1;
                        }
                        Err(ArenaReadError::SeqlockContended) => {
                            local_retries += 1;
                        }
                        Err(other) => panic!("unexpected arena read error: {other:?}"),
                    }
                }
                r_cnt.fetch_add(local_retries, Ordering::Relaxed);
                reads.fetch_add(local_reads, Ordering::Relaxed);
            }));
        }

        // Writer rapidly publishes 1,200 correlated multi-key epochs.
        for step in 1..=1200i32 {
            let vol = step % 101;
            let rate = 2 + (vol % 50);
            let accent = 0x100000 + vol;
            let mut tx = arena.begin_publish().unwrap();
            tx.set(id::VOLUME, vol).unwrap();
            tx.set(id::REPEAT_RATE, rate).unwrap();
            tx.set(id::ACCENT, accent).unwrap();
            let receipt = tx.commit();
            assert_eq!(receipt.epoch, (step as u64) + 1);
        }
        done.store(true, Ordering::Release);

        for h in handles {
            h.join().unwrap();
        }
        assert!(total_reads.load(Ordering::Relaxed) >= 800);
        let view = arena.ro_view().unwrap();
        assert_eq!(view.epoch(), 1201);
        assert!(view.verify_integrity().is_ok());
    }

    #[test]
    fn seal_violation_and_crc_corruption_fail_closed() {
        let arena = SharedConfigArena::new(PKU_DEFAULT_CONFIG_KEY).unwrap();
        let view = arena.ro_view().unwrap();
        assert!(view.verify_integrity().is_ok());

        // Tamper with snapshot value without updating page CRC-32 -> fails integrity check.
        arena.pages[0].values[id::VOLUME as usize].store(13, Ordering::Release);
        assert_eq!(view.verify_integrity(), Err(ArenaReadError::CorruptedSnapshot));

        // Restore valid snapshot via publish.
        arena.set_key(id::VOLUME, 40).unwrap();
        assert!(view.verify_integrity().is_ok());

        // Clear WD=1 (making PKU key RW instead of RO) -> ro_view() and reads fail closed.
        let rw_pkru = pkru_with_key_rw(arena.reader_pkru(), PKU_DEFAULT_CONFIG_KEY).unwrap();
        arena.header.reader_pkru.store(rw_pkru, Ordering::Release);
        assert!(!arena.is_ro_sealed());
        assert_eq!(arena.ro_view().err(), Some(ArenaReadError::SealViolation));
        assert_eq!(view.try_get(id::VOLUME), Err(ArenaReadError::SealViolation));
    }
}
