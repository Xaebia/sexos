// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Program image region sizing and disk program store bounds (`program_store`).
use sex_pdx::fs;
use sex_pdx::program_store::{
    directory_end_lba, fs_base_for_store, image_bytes, DIRECTORY_LBA, ENTRY_BYTES,
    EXPANDED_FS_BASE_LBA, EXPANDED_MIN_SECTORS, IMAGE_BYTES, IMAGE_BYTES_MAX,
    LEGACY_FS_BASE_LBA, LEGACY_STORE_SECTORS, MAGIC, MIN_FS_SECTORS, SECTOR, STORE_BYTES,
    STORE_SECTORS,
};

#[test]
fn region_follows_the_machine() {
    const GIB: u64 = 1 << 30;
    assert_eq!(image_bytes(0), IMAGE_BYTES);
    assert_eq!(image_bytes(GIB / 2), IMAGE_BYTES);
    assert_eq!(image_bytes(GIB), IMAGE_BYTES);
    assert_eq!(image_bytes(4 * GIB - (100 << 20)), 128 << 20);
    assert_eq!(image_bytes(16 * GIB - (300 << 20)), 512 << 20);
    assert_eq!(image_bytes(16 * GIB), 1 << 30);
    assert_eq!(image_bytes(31 * GIB), 1 << 30);
    assert_eq!(image_bytes(u64::MAX), IMAGE_BYTES_MAX);
    for free in [GIB, 3 * GIB, 7 * GIB, 13 * GIB, 64 * GIB] {
        let bytes = image_bytes(free);
        assert!(bytes.is_power_of_two() && (IMAGE_BYTES..=IMAGE_BYTES_MAX).contains(&bytes));
    }
}

fn dir_with_entries(sectors: usize, entries: &[(u32, u32, u64)]) -> Vec<u8> {
    let mut buf = vec![0u8; sectors * SECTOR];
    for s in 0..sectors {
        buf[s * SECTOR..s * SECTOR + 8].copy_from_slice(&MAGIC);
    }
    buf[8..12].copy_from_slice(&(sectors as u32).to_le_bytes());
    let per = (SECTOR - 16) / ENTRY_BYTES;
    for (i, &(lba, len, hash)) in entries.iter().enumerate() {
        let at = (i / per) * SECTOR + 16 + (i % per) * ENTRY_BYTES;
        buf[at..at + 4].copy_from_slice(b"prog");
        buf[at + 16..at + 20].copy_from_slice(&lba.to_le_bytes());
        buf[at + 20..at + 24].copy_from_slice(&len.to_le_bytes());
        buf[at + 24..at + 32].copy_from_slice(&hash.to_le_bytes());
    }
    buf
}

#[test]
fn expanded_store_layout_and_selection() {
    assert_eq!(LEGACY_FS_BASE_LBA, fs::BASE_LBA);
    assert_eq!(MIN_FS_SECTORS, fs::MIN_SECTORS - fs::BASE_LBA);
    assert_eq!(LEGACY_STORE_SECTORS * SECTOR as u64, 63 * 1024 * 1024);
    assert_eq!(STORE_BYTES, 128 * 1024 * 1024);
    assert_eq!(STORE_SECTORS * SECTOR as u64, STORE_BYTES as u64);
    assert_eq!(EXPANDED_FS_BASE_LBA, DIRECTORY_LBA + STORE_SECTORS);
    assert_eq!(EXPANDED_FS_BASE_LBA % 8, 0);
    assert_eq!(EXPANDED_MIN_SECTORS, EXPANDED_FS_BASE_LBA + MIN_FS_SECTORS);

    // Invalid headers and out-of-bounds directory entries fail closed.
    assert_eq!(directory_end_lba(&[]), None);
    assert_eq!(directory_end_lba(&vec![0u8; SECTOR]), None);
    let mut bad_sec = dir_with_entries(2, &[]);
    bad_sec[SECTOR..SECTOR + 8].fill(0);
    assert_eq!(directory_end_lba(&bad_sec), None);
    assert_eq!(directory_end_lba(&dir_with_entries(1, &[(DIRECTORY_LBA as u32, 16, 1)])), None);
    let past_u32 = directory_end_lba(&dir_with_entries(1, &[(u32::MAX, 1024, 1)])).unwrap();
    assert_eq!(past_u32, u32::MAX as u64 + 2);
    assert_eq!(fs_base_for_store(1 << 21, past_u32), None);

    // Legacy store stays eligible for legacy BASE_LBA (existing x17 disks untouched).
    let legacy = dir_with_entries(1, &[(2049, 10 * 1024 * 1024, 1)]);
    let legacy_end = directory_end_lba(&legacy).unwrap();
    assert!(legacy_end <= fs::BASE_LBA);
    assert_eq!(fs_base_for_store(fs::MIN_SECTORS, legacy_end), Some(fs::BASE_LBA));
    assert_eq!(fs_base_for_store(1 << 21, 0), Some(fs::BASE_LBA));

    // Expanded store (70 MiB and exact 128 MiB - 1 sector) selects EXPANDED_FS_BASE_LBA.
    let mid = dir_with_entries(1, &[(2049, 70 * 1024 * 1024, 1)]);
    let mid_end = directory_end_lba(&mid).unwrap();
    assert!(mid_end > fs::BASE_LBA && mid_end <= EXPANDED_FS_BASE_LBA);
    assert_eq!(fs_base_for_store(EXPANDED_MIN_SECTORS, mid_end), Some(EXPANDED_FS_BASE_LBA));
    assert_eq!(fs_base_for_store(EXPANDED_MIN_SECTORS - 1, mid_end), None);

    let full_bytes = (STORE_SECTORS - 1) * SECTOR as u64;
    let full = dir_with_entries(1, &[(2049, full_bytes as u32, 1)]);
    assert_eq!(directory_end_lba(&full), Some(EXPANDED_FS_BASE_LBA));
    assert_eq!(fs_base_for_store(1 << 21, EXPANDED_FS_BASE_LBA), Some(EXPANDED_FS_BASE_LBA));

    // Store overflowing 128 MiB fails closed (never clobbers SexFS).
    let over = dir_with_entries(1, &[(2049, full_bytes as u32 + 1, 1)]);
    let over_end = directory_end_lba(&over).unwrap();
    assert_eq!(over_end, EXPANDED_FS_BASE_LBA + 1);
    assert_eq!(fs_base_for_store(1 << 21, over_end), None);
    assert_eq!(fs_base_for_store(fs::MIN_SECTORS - 1, 0), None);
}
