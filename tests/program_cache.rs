// SPDX-License-Identifier: GPL-3.0-only
// Host unit tests for `servers/sexfiles/src/program_cache.rs`.
extern crate alloc;

#[path = "../servers/sexfiles/src/elastic_cache.rs"]
mod elastic_cache;
#[path = "../servers/sexfiles/src/program_cache.rs"]
mod program_cache;

use program_cache::{
    budget_for_heap, ProgramCache, FIXED_HEAP_BYTES, GROWN_HEAP_BASE_BYTES, GROWN_HEAP_HIGH_BYTES,
    GROWN_HEAP_MID_BYTES, GROWN_HEAP_MIN_FREE, MAX_PATH_BYTES, MAX_SLOTS,
};

fn fake_elf(tag: u8, len: usize) -> Vec<u8> {
    let mut v = vec![0u8; len];
    for (i, b) in v.iter_mut().enumerate() {
        *b = tag.wrapping_add((i.wrapping_mul(31) ^ (i >> 3)) as u8);
    }
    if len >= 4 {
        v[..4].copy_from_slice(&[0x7f, b'E', b'L', b'F']);
    }
    v
}

#[test]
fn cache_hit_and_exact_byte_parity() {
    let mut cache = ProgramCache::new(64 * 1024);
    let img_a = fake_elf(0x11, 12_345);
    let img_b = fake_elf(0x22, 8_192);
    let mut out = vec![0u8; 32 * 1024];

    // Miss before insert
    assert_eq!(cache.get_path(b"/bin/spindle", &mut out), None);
    assert_eq!(cache.stats().misses, 1);

    // Insert and hit with exact byte parity
    assert!(cache.put_path(b"/bin/spindle", &img_a));
    assert_eq!(cache.get_path(b"/bin/spindle", &mut out), Some(Ok(img_a.len())));
    assert_eq!(&out[..img_a.len()], &img_a[..]);
    assert_eq!(cache.stats().hits, 1);
    assert_eq!(cache.stats().used_bytes, img_a.len());

    // Store entry with hash + len verification
    let store_name = [0x6162_6364_0000_0000u64, 0];
    let hash = 0xDEAD_BEEF_CAFE_BABEu64;
    assert!(cache.put_store(store_name, hash, &img_b));
    assert_eq!(
        cache.get_store(store_name, img_b.len() as u32, hash, &mut out),
        Some(Ok(img_b.len()))
    );
    assert_eq!(&out[..img_b.len()], &img_b[..]);

    // Destination buffer too small returns Some(Err(()))
    let mut tiny = [0u8; 16];
    assert_eq!(cache.get_path(b"/bin/spindle", &mut tiny), Some(Err(())));
}

#[test]
fn lru_eviction_by_bytes_and_slots() {
    // 1. Byte-budget LRU eviction: budget holds 2 x 4 KiB images, not 3.
    let mut cache = ProgramCache::new(8 * 1024);
    let a = fake_elf(1, 4096);
    let b = fake_elf(2, 4096);
    let c = fake_elf(3, 4096);
    let mut out = vec![0u8; 4096];

    assert!(cache.put_path(b"/bin/a", &a));
    assert!(cache.put_path(b"/bin/b", &b));
    // Touch /bin/a so /bin/b becomes the least-recently-used entry.
    assert_eq!(cache.get_path(b"/bin/a", &mut out), Some(Ok(4096)));

    // Inserting /bin/c must evict /bin/b, keeping /bin/a and /bin/c.
    assert!(cache.put_path(b"/bin/c", &c));
    assert_eq!(cache.stats().evictions, 1);
    assert_eq!(cache.stats().used_bytes, 8 * 1024);
    assert_eq!(cache.get_path(b"/bin/b", &mut out), None);
    assert_eq!(cache.get_path(b"/bin/a", &mut out), Some(Ok(4096)));
    assert_eq!(&out[..], &a[..]);
    assert_eq!(cache.get_path(b"/bin/c", &mut out), Some(Ok(4096)));
    assert_eq!(&out[..], &c[..]);

    // 2. Slot-count LRU eviction (MAX_SLOTS = 8).
    let mut slot_cache = ProgramCache::new(1024 * 1024);
    for i in 0..MAX_SLOTS {
        let path = format!("/bin/p{i}");
        let img = fake_elf(i as u8, 128);
        assert!(slot_cache.put_path(path.as_bytes(), &img));
    }
    assert_eq!(slot_cache.stats().entries, MAX_SLOTS);
    // Touch p0 so p1 becomes the LRU victim.
    assert_eq!(slot_cache.get_path(b"/bin/p0", &mut out), Some(Ok(128)));
    let extra = fake_elf(99, 128);
    assert!(slot_cache.put_path(b"/bin/extra", &extra));
    assert_eq!(slot_cache.stats().entries, MAX_SLOTS);
    assert_eq!(slot_cache.get_path(b"/bin/p1", &mut out), None);
    assert_eq!(slot_cache.get_path(b"/bin/p0", &mut out), Some(Ok(128)));
    assert_eq!(slot_cache.get_path(b"/bin/extra", &mut out), Some(Ok(128)));
}

#[test]
fn invalidation_on_write_unlink_rename_and_ota() {
    let mut cache = ProgramCache::new(64 * 1024);
    let v1 = fake_elf(0xA1, 2048);
    let v2 = fake_elf(0xB2, 3072);
    let mut out = vec![0u8; 4096];

    assert!(cache.put_path(b"/bin/edit", &v1));
    assert!(cache.put_path(b"/bin/other", &v1));
    assert_eq!(cache.stats().entries, 2);

    // Exact path invalidation (simulates write/overwrite/unlink/rename on /bin/edit).
    assert_eq!(cache.invalidate_path(b"/bin/edit"), 1);
    assert_eq!(cache.get_path(b"/bin/edit", &mut out), None);
    assert_eq!(cache.get_path(b"/bin/other", &mut out), Some(Ok(v1.len())));

    // Re-insert updated version and verify new bytes are served.
    assert!(cache.put_path(b"/bin/edit", &v2));
    assert_eq!(cache.get_path(b"/bin/edit", &mut out), Some(Ok(v2.len())));
    assert_eq!(&out[..v2.len()], &v2[..]);

    // Directory prefix invalidation (e.g. /bin renamed or replaced).
    assert_eq!(cache.invalidate_path(b"/bin"), 2);
    assert_eq!(cache.stats().entries, 0);
    assert_eq!(cache.stats().used_bytes, 0);

    // Store hash mismatch auto-invalidates stale entry.
    let name = [0x7465_7374u64, 0];
    assert!(cache.put_store(name, 111, &v1));
    assert_eq!(cache.get_store(name, v1.len() as u32, 222, &mut out), None);
    assert_eq!(cache.stats().entries, 0);

    // Clear (simulates OTA update or remount).
    assert!(cache.put_path(b"/bin/a", &v1));
    assert!(cache.put_store(name, 111, &v1));
    cache.clear();
    assert_eq!(cache.stats().entries, 0);
    assert_eq!(cache.stats().used_bytes, 0);
}

#[test]
fn bounded_budget_and_oversized_images_never_evict_hot_entries() {
    // Fixed 128 KiB heap or memory pressure -> 0 (disabled).
    assert_eq!(budget_for_heap(FIXED_HEAP_BYTES, 96 * 1024, false, 0), 0);
    assert_eq!(budget_for_heap(64 * 1024 * 1024, 32 * 1024 * 1024, true, 1), 0);
    assert_eq!(budget_for_heap(8 * 1024 * 1024, GROWN_HEAP_MIN_FREE - 1, true, 0), 0);

    // Grown arena scales cleanly.
    assert_eq!(
        budget_for_heap(8 * 1024 * 1024, 6 * 1024 * 1024, true, 0),
        GROWN_HEAP_BASE_BYTES
    );
    assert_eq!(
        budget_for_heap(16 * 1024 * 1024, 10 * 1024 * 1024, true, 0),
        GROWN_HEAP_MID_BYTES
    );
    assert_eq!(
        budget_for_heap(64 * 1024 * 1024, 40 * 1024 * 1024, true, 0),
        GROWN_HEAP_HIGH_BYTES
    );

    // Disabled cache is pure pass-through.
    let mut off = ProgramCache::new(0);
    let img = fake_elf(7, 512);
    let mut out = vec![0u8; 512];
    assert!(!off.put_path(b"/bin/x", &img));
    assert_eq!(off.get_path(b"/bin/x", &mut out), None);

    // Oversized image (> max_bytes) is skipped without evicting existing hot entries.
    let mut cache = ProgramCache::new(4096);
    assert!(cache.put_path(b"/bin/hot", &img));
    let huge = fake_elf(8, 8192);
    assert!(!cache.put_path(b"/bin/huge", &huge));
    assert_eq!(cache.get_path(b"/bin/hot", &mut out), Some(Ok(512)));

    // Path longer than MAX_PATH_BYTES bypasses cleanly.
    let long_path = vec![b'a'; MAX_PATH_BYTES + 1];
    assert!(!cache.put_path(&long_path, &img));
    assert_eq!(cache.get_path(&long_path, &mut out), None);
}

#[test]
fn elf_warm_meta_parses_pie_program_headers_and_lube_hash() {
    let mut elf = vec![0u8; 256];
    elf[0..4].copy_from_slice(b"\x7fELF");
    elf[4] = 2; // ELF64
    elf[5] = 1; // little-endian
    elf[16..18].copy_from_slice(&3u16.to_le_bytes()); // ET_DYN (PIE)
    elf[24..32].copy_from_slice(&0x4000u64.to_le_bytes()); // e_entry
    elf[32..40].copy_from_slice(&64u64.to_le_bytes()); // e_phoff
    elf[54..56].copy_from_slice(&56u16.to_le_bytes()); // e_phentsize
    elf[56..58].copy_from_slice(&1u16.to_le_bytes()); // e_phnum
    // PT_LOAD segment at offset 64: p_type=1, p_vaddr=0x1000, p_memsz=0x5000
    elf[64..68].copy_from_slice(&1u32.to_le_bytes());
    elf[64 + 16..64 + 24].copy_from_slice(&0x1000u64.to_le_bytes());
    elf[64 + 40..64 + 48].copy_from_slice(&0x5000u64.to_le_bytes());

    let mut cache = ProgramCache::new(64 * 1024);
    assert!(cache.put_path(b"/bin/jot", &elf));
    let meta = cache.warm_meta_path(b"/bin/jot").expect("warm ELF meta");
    assert!(meta.valid_elf);
    assert!(meta.is_pie);
    assert_eq!(meta.phnum, 1);
    assert_eq!(meta.entry, 0x4000);
    assert_eq!(meta.total_mem_bytes, 0x6000);
    assert_ne!(meta.lube_hash, 0);
}
