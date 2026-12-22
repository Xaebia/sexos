// SPDX-License-Identifier: GPL-3.0-only
//! Host tests for `apps/sexdrive/src/early_boot_guard.rs` proving LBA bounds against
//! a realistic Alienware x17 GPT layout (ESP + Slot A + Slot B + /store).

#[path = "../apps/sexdrive/src/early_boot_guard.rs"]
mod early_boot_guard;

use early_boot_guard::{EarlyBootMetaGuard, LbaRange, LEGACY_MENU_SECTORS, MENU_SECTORS, SECTOR_BYTES};

fn x17_layout() -> (u64, LbaRange, LbaRange, LbaRange, LbaRange, LbaRange) {
    // Realistic 512 GiB NVMe disk (512-byte LBAs):
    // - Primary GPT: LBAs 0..34
    // - ESP (260 MiB): LBAs 2048..534528; LIMINE.CFG (64 KiB = 128 sectors) at LBA 10000..10128
    // - Slot A (512 MiB): LBAs 534528..1583104
    // - Slot B (512 MiB): LBAs 1583104..2631680
    // - sexfs /store (remaining disk up to backup GPT): LBAs 2631680..1_000_215_182
    // - Backup GPT: 1_000_215_182..1_000_215_216
    let disk_sectors = 1_000_215_216u64;
    let esp = LbaRange::new(2048, 532_480);
    let meta = LbaRange::new(10_000, MENU_SECTORS);
    let slot_a = LbaRange::new(534_528, 1_048_576);
    let slot_b = LbaRange::new(1_583_104, 1_048_576);
    let store = LbaRange::new(2_631_680, disk_sectors - 34 - 2_631_680);
    (disk_sectors, esp, meta, slot_a, slot_b, store)
}

#[test]
fn x17_gpt_layout_allows_only_update_metadata_extent_and_refuses_store_slots_and_esp_payloads() {
    let (disk, esp, meta, slot_a, slot_b, store) = x17_layout();
    let guard = EarlyBootMetaGuard::new(disk, esp, meta, slot_a, slot_b, store)
        .expect("realistic x17 GPT layout must produce a valid EarlyBootMetaGuard");

    // 1. Exact LIMINE.CFG extent (full 64 KiB or single-sector slice inside extent) is allowed.
    assert!(guard.allows_write(meta.first, MENU_SECTORS as usize * SECTOR_BYTES));
    assert!(guard.allows_write(meta.first, SECTOR_BYTES));
    assert!(guard.allows_write(meta.first + MENU_SECTORS - 1, SECTOR_BYTES));

    // 2. Any write overlapping /store (start, middle, end, or spanning boundary) is refused.
    assert!(!guard.allows_write(store.first, SECTOR_BYTES));
    assert!(!guard.allows_write(store.first + 1024, 4096));
    assert!(!guard.allows_write(store.first + store.sectors - 1, SECTOR_BYTES));
    assert!(!guard.allows_write(slot_b.first + slot_b.sectors - 1, 4096));

    // 3. Any write to ESP payloads (FAT tables, BOOTX64.EFI, NVGSP.PAK) outside LIMINE.CFG is refused.
    assert!(!guard.allows_write(esp.first, 4096)); // FAT / VBR
    assert!(!guard.allows_write(meta.first - 1, 4096)); // spills before LIMINE.CFG
    assert!(!guard.allows_write(meta.first + MENU_SECTORS, 4096)); // immediately after LIMINE.CFG
    assert!(!guard.allows_write(meta.first + MENU_SECTORS - 1, 4096)); // spills past LIMINE.CFG end

    // 4. Slot A, Slot B, primary GPT, and backup GPT are refused.
    assert!(!guard.allows_write(slot_a.first, 4096));
    assert!(!guard.allows_write(slot_b.first, 4096));
    assert!(!guard.allows_write(0, 4096));
    assert!(!guard.allows_write(33, SECTOR_BYTES));
    assert!(!guard.allows_write(disk - 34, 4096));

    // 5. Unaligned, zero-length, or overflowing writes are refused.
    assert!(!guard.allows_write(meta.first, 0));
    assert!(!guard.allows_write(meta.first, 511));
    assert!(!guard.allows_write(u64::MAX - 2, 4096));
}

#[test]
fn guard_rejects_legacy_or_overlapping_metadata_configurations() {
    let (disk, esp, _meta, slot_a, slot_b, store) = x17_layout();

    // Legacy 16 KiB menu extent inside ESP is valid.
    let legacy_meta = LbaRange::new(10_000, LEGACY_MENU_SECTORS);
    let legacy_guard = EarlyBootMetaGuard::new(disk, esp, legacy_meta, slot_a, slot_b, store).unwrap();
    assert!(legacy_guard.allows_write(legacy_meta.first, LEGACY_MENU_SECTORS as usize * SECTOR_BYTES));
    assert!(!legacy_guard.allows_write(legacy_meta.first, MENU_SECTORS as usize * SECTOR_BYTES));

    // Refuses constructing a guard if meta overlaps /store, slots, GPT headers, or leaves ESP.
    assert!(EarlyBootMetaGuard::new(disk, esp, LbaRange::new(store.first, MENU_SECTORS), slot_a, slot_b, store).is_none());
    assert!(EarlyBootMetaGuard::new(disk, esp, LbaRange::new(slot_a.first, MENU_SECTORS), slot_a, slot_b, store).is_none());
    assert!(EarlyBootMetaGuard::new(disk, esp, LbaRange::new(0, MENU_SECTORS), slot_a, slot_b, store).is_none());
    assert!(EarlyBootMetaGuard::new(disk, esp, LbaRange::new(esp.first, 17), slot_a, slot_b, store).is_none());
}
