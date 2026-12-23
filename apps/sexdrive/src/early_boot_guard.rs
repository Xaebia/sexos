// SPDX-License-Identifier: GPL-3.0-only
//! Strict LBA bounds guard for pre-Files early-boot update metadata writes in `sexdrive`.
//!
//! Plain `core`-only data & predicates so both freestanding `sexdrive` and host unit tests
//! validate identical LBA containment and `/store` non-overlap rules.

pub const SECTOR_BYTES: usize = 512;
pub const GPT_GUARD_SECTORS: u64 = 34;
pub const LEGACY_MENU_SECTORS: u64 = 16384 / SECTOR_BYTES as u64;
pub const MENU_SECTORS: u64 = 65536 / SECTOR_BYTES as u64;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LbaRange {
    pub first: u64,
    pub sectors: u64,
}

impl LbaRange {
    pub const fn new(first: u64, sectors: u64) -> Self {
        Self { first, sectors }
    }

    pub const fn end(&self) -> Option<u64> {
        self.first.checked_add(self.sectors)
    }

    pub fn overlaps(&self, other_first: u64, other_sectors: u64) -> bool {
        if self.sectors == 0 || other_sectors == 0 {
            return false;
        }
        let Some(a_end) = self.end() else { return true };
        let Some(b_end) = other_first.checked_add(other_sectors) else { return true };
        self.first < b_end && other_first < a_end
    }

    pub fn contains(&self, other_first: u64, other_sectors: u64) -> bool {
        if other_sectors == 0 {
            return false;
        }
        let Some(a_end) = self.end() else { return false };
        let Some(b_end) = other_first.checked_add(other_sectors) else { return false };
        other_first >= self.first && b_end <= a_end
    }
}

/// Write window allowing pre-Files early-boot ticks to rewrite ONLY the contiguous
/// `LIMINE.CFG` update metadata extent in place, while refusing GPT headers, ESP
/// kernel/firmware payloads, slots A/B, and the `sexfs` `/store` partition.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EarlyBootMetaGuard {
    pub disk_sectors: u64,
    pub esp: LbaRange,
    pub meta: LbaRange,
    pub slot_a: LbaRange,
    pub slot_b: LbaRange,
    pub store: LbaRange,
}

impl EarlyBootMetaGuard {
    pub fn new(
        disk_sectors: u64,
        esp: LbaRange,
        meta: LbaRange,
        slot_a: LbaRange,
        slot_b: LbaRange,
        store: LbaRange,
    ) -> Option<Self> {
        if disk_sectors <= 2 * GPT_GUARD_SECTORS {
            return None;
        }
        let usable = LbaRange::new(GPT_GUARD_SECTORS, disk_sectors - 2 * GPT_GUARD_SECTORS);
        if meta.sectors != LEGACY_MENU_SECTORS && meta.sectors != MENU_SECTORS {
            return None;
        }
        for r in [esp, meta, slot_a, slot_b, store] {
            if r.sectors == 0 || !usable.contains(r.first, r.sectors) {
                return None;
            }
        }
        if !esp.contains(meta.first, meta.sectors) {
            return None;
        }
        if esp.overlaps(store.first, store.sectors)
            || esp.overlaps(slot_a.first, slot_a.sectors)
            || esp.overlaps(slot_b.first, slot_b.sectors)
            || store.overlaps(slot_a.first, slot_a.sectors)
            || store.overlaps(slot_b.first, slot_b.sectors)
            || slot_a.overlaps(slot_b.first, slot_b.sectors)
        {
            return None;
        }
        Some(Self {
            disk_sectors,
            esp,
            meta,
            slot_a,
            slot_b,
            store,
        })
    }

    /// Returns `true` iff `[lba, lba + bytes / 512)` is sector-aligned, fits strictly
    /// inside `self.meta` (and `self.esp`), and does not overlap GPT headers, `/store`,
    /// Slot A, or Slot B.
    pub fn allows_write(&self, lba: u64, bytes: usize) -> bool {
        if bytes == 0 || bytes % SECTOR_BYTES != 0 {
            return false;
        }
        let sectors = (bytes / SECTOR_BYTES) as u64;
        if self.disk_sectors <= 2 * GPT_GUARD_SECTORS {
            return false;
        }
        let usable = LbaRange::new(GPT_GUARD_SECTORS, self.disk_sectors - 2 * GPT_GUARD_SECTORS);
        if !usable.contains(lba, sectors) {
            return false;
        }
        if !self.meta.contains(lba, sectors) || !self.esp.contains(lba, sectors) {
            return false;
        }
        if self.store.overlaps(lba, sectors)
            || self.slot_a.overlaps(lba, sectors)
            || self.slot_b.overlaps(lba, sectors)
        {
            return false;
        }
        true
    }
}
