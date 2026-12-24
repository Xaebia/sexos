// SPDX-License-Identifier: GPL-3.0-only
//! Host unit tests and 26 MiB release micro-benchmark for MW9-C:
//! - Unrolled `program_store::fnv` exactness
//! - RFC 7693 `Blake2b256` & `cavcc_digest` run-boundary sensitivity + tamper rejection
//! - 16-entry LRU `Cavcc` hit, eviction, and clear
//! - Production `servers/sexfiles/src/program_store.rs` multi-sector directory cache,
//!   invalidation, and warm `LAST_IMAGE` zero-rehash relaunch.
#![allow(dead_code, static_mut_refs)]
extern crate self as sex_pdx;

use std::sync::Mutex;
use std::time::Instant;

#[path = "../crates/sex-pdx/src/program_store.rs"]
pub mod program_store;
#[path = "../crates/sex-pdx/src/program_code.rs"]
pub mod program_code;
#[path = "../crates/sex-pdx/src/app_permissions.rs"]
pub mod app_permissions;
#[path = "../crates/sex-pdx/src/spotlight.rs"]
pub mod spotlight;
#[path = "../servers/sexfiles/src/program_store.rs"]
mod production_store;

#[macro_export]
macro_rules! serial_record {
    ($($arg:tt)*) => {{ let _ = format_args!($($arg)*); }};
}

pub const BLOCK_MAX_XFER: u64 = 4096;
pub const SLOT_BUF_LEND: u64 = 7;
pub fn sys_yield() {}

pub mod memory_region {
    pub const QUERY_VIEW: u32 = 1;
    pub const READ: u32 = 2;
    pub const WRITE: u32 = 4;
    pub struct View {
        pub virtual_address: u64,
    }
}

mod restricted_image {
    pub struct Writer;
    pub fn writer() -> Option<Writer> { Some(Writer) }
}

struct HostWorld {
    image: Vec<u8>,
    bridge: Vec<u8>,
    disk: Vec<u8>,
    reads: usize,
    read_bytes: usize,
}
static WORLD: Mutex<Option<HostWorld>> = Mutex::new(None);
static TEST_LOCK: Mutex<()> = Mutex::new(());

pub struct MemoryRegionInfo {
    pub length: u64,
}
pub fn memory_region_info(_: u64) -> Result<MemoryRegionInfo, ()> {
    Ok(MemoryRegionInfo {
        length: WORLD.lock().unwrap().as_ref().unwrap().image.len() as u64,
    })
}
pub fn memory_region_view(_: u64, _: u64, len: u64, _: u32) -> Result<memory_region::View, ()> {
    let w = WORLD.lock().unwrap();
    let w = w.as_ref().unwrap();
    assert_eq!(len as usize, w.image.len());
    Ok(memory_region::View {
        virtual_address: w.image.as_ptr() as u64,
    })
}

mod vfs {
    pub fn diskfs_bridge_get_buf_va() -> u64 {
        crate::WORLD.lock().unwrap().as_ref().unwrap().bridge.as_ptr() as u64
    }
    pub fn diskfs_bridge_buf_len() -> u64 {
        crate::WORLD.lock().unwrap().as_ref().unwrap().bridge.len() as u64
    }
}

mod backends {
    pub mod diskfs {
        pub struct DiskFs;
        impl DiskFs {
            pub fn diskfs_block_read(offset: u64, len: u64, _: u64) -> u64 {
                let mut w = crate::WORLD.lock().unwrap();
                let w = w.as_mut().unwrap();
                let start = offset as usize;
                let end = start + len as usize;
                if end > w.disk.len() || len as usize > w.bridge.len() {
                    return 1;
                }
                let data = w.disk[start..end].to_vec();
                w.bridge[..data.len()].copy_from_slice(&data);
                w.reads += 1;
                w.read_bytes += len as usize;
                0
            }
        }
    }
}

mod fs_service {
    pub enum Program {
        Loaded(u32),
        Failed(u32),
        Absent,
    }
    pub fn load_failed() {}
    pub fn forget_loaded() {}
    pub fn grant_terminal_launch() {}
    pub fn loaded_from_store(_: &[u8]) {}
    pub fn read_own(_: &[u8], _: &mut [u8]) -> Option<usize> { None }
    pub fn replace_own(_: &[u8], _: &[u8]) -> bool { false }
    pub fn read_ticket(_: u64, _: u32, _: &mut [u8]) -> (Program, Option<[u64; 2]>) {
        (Program::Absent, None)
    }
    pub fn read_override(_: &[u8], _: &mut [u8], _: bool) -> Program { Program::Absent }
    pub fn read_named(_: &[u8], _: &mut [u8]) -> Program { Program::Absent }
    pub fn read_named_unbound(_: &[u8], _: &mut [u8]) -> Program { Program::Absent }
    pub fn read_media_program(_: &[u8], _: &mut [u8], _: bool) -> Program { Program::Absent }
    pub mod image_cache {
        pub fn get_store(_: [u64; 2], _: u32, _: u64, _: &mut [u8]) -> Option<Result<usize, ()>> {
            None
        }
        pub fn put_store(_: [u64; 2], _: u64, _: &[u8]) {}
    }
}

fn ref_fnv(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    for &b in bytes {
        h = (h ^ b as u64).wrapping_mul(0x100000001b3);
    }
    h
}

fn hex(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        use std::fmt::Write;
        let _ = write!(&mut s, "{:02x}", b);
    }
    s
}

fn build_multi_sector_disk(dir_sectors: usize, name: &[u8], entry_slot: usize, blob: &[u8], corrupt_hash: bool) -> Vec<u8> {
    let base_lba = program_store::DIRECTORY_LBA as usize;
    let prog_lba = base_lba + dir_sectors;
    let prog_sectors = blob.len().div_ceil(program_store::SECTOR);
    let mut disk = vec![0u8; (prog_lba + prog_sectors) * program_store::SECTOR];
    for s in 0..dir_sectors {
        let off = (base_lba + s) * program_store::SECTOR;
        disk[off..off + 8].copy_from_slice(&program_store::MAGIC);
    }
    let dir0 = base_lba * program_store::SECTOR;
    disk[dir0 + 8..dir0 + 12].copy_from_slice(&(dir_sectors as u32).to_le_bytes());

    let sector_idx = entry_slot / program_store::MAX_ENTRIES;
    let in_sector = entry_slot % program_store::MAX_ENTRIES;
    let at = (base_lba + sector_idx) * program_store::SECTOR + 16 + in_sector * program_store::ENTRY_BYTES;
    disk[at..at + name.len()].copy_from_slice(name);
    disk[at + 16..at + 20].copy_from_slice(&(prog_lba as u32).to_le_bytes());
    disk[at + 20..at + 24].copy_from_slice(&(blob.len() as u32).to_le_bytes());
    let hash = program_store::fnv(blob) ^ u64::from(corrupt_hash);
    disk[at + 24..at + 32].copy_from_slice(&hash.to_le_bytes());

    let data_off = prog_lba * program_store::SECTOR;
    disk[data_off..data_off + blob.len()].copy_from_slice(blob);
    disk
}

#[test]
fn fnv_unrolled_matches_reference_exact() {
    for len in 0..=64 {
        let buf: Vec<u8> = (0..len).map(|i| (i as u8).wrapping_mul(37).wrapping_add(11)).collect();
        assert_eq!(program_store::fnv(&buf), ref_fnv(&buf), "len={len}");
    }
    let big: Vec<u8> = (0..131_077usize).map(|i| (i.wrapping_mul(251) ^ (i >> 7)) as u8).collect();
    assert_eq!(program_store::fnv(&big), ref_fnv(&big));
}

#[test]
fn blake2b256_rfc7693_vectors_and_streaming() {
    assert_eq!(
        hex(&program_store::blake2b256(b"")),
        "0e5751c026e543b2e8ab2eb06099daa1d1e5df47778f7787faab45cdf12fe3a8"
    );
    assert_eq!(
        hex(&program_store::blake2b256(b"abc")),
        "bddd813c634239723171ef3fee98579b94964e3bb1cb3e427262c8c068d52319"
    );
    let data: Vec<u8> = (0..5000usize).map(|i| (i.wrapping_mul(131) ^ 0x5A) as u8).collect();
    let oneshot = program_store::blake2b256(&data);
    for chunk in [1, 7, 64, 127, 128, 129, 4096] {
        let mut h = program_store::Blake2b256::new();
        for part in data.chunks(chunk) {
            h.update(part);
        }
        assert_eq!(h.finalize(), oneshot, "chunk={chunk}");
    }
}

#[test]
fn cavcc_lru_eviction_and_clear() {
    let mut cache = program_store::Cavcc::new();
    let digest = |i: u8| -> [u8; 32] {
        let mut d = [0u8; 32];
        d[0] = i;
        d[31] = i.wrapping_mul(7);
        d
    };
    for i in 0..program_store::CAVCC_SLOTS as u8 {
        assert!(!cache.lookup(&digest(i)));
        cache.insert(digest(i));
    }
    // Refresh slot 0 so slot 1 becomes the LRU victim.
    assert!(cache.lookup(&digest(0)));
    cache.insert(digest(99));
    assert!(cache.lookup(&digest(0)), "recently used entry 0 must stay");
    assert!(cache.lookup(&digest(99)), "newly inserted entry must hit");
    assert!(!cache.lookup(&digest(1)), "LRU entry 1 must be evicted");
    cache.clear();
    assert!(!cache.lookup(&digest(0)));
    assert!(!cache.lookup(&digest(99)));
}

#[test]
fn cavcc_digest_rejects_tamper_and_boundary_merge() {
    let mut p0 = vec![0x90u8; 4096];
    let mut p1 = vec![0x90u8; 4096];
    // Split WRPKRU (0F 01 EF) across p0 end and p1 start.
    p0[4094] = 0x0F;
    p0[4095] = 0x01;
    p1[0] = 0xEF;

    // Layout A: p0 (exec), gap (non-exec), p1 (exec) -> SAFE!
    let pages_a = |i: u64| match i {
        0 => Some(p0.as_slice()),
        2 => Some(p1.as_slice()),
        _ => None,
    };
    assert!(program_code::scan_pages(3, pages_a).is_none());
    let digest_a = program_store::cavcc_digest(3, pages_a);

    // Layout B: p0 (exec), p1 (exec) adjacent -> UNSAFE (WRPKRU across boundary)!
    let pages_b = |i: u64| match i {
        0 => Some(p0.as_slice()),
        1 => Some(p1.as_slice()),
        _ => None,
    };
    assert!(program_code::scan_pages(2, pages_b).is_some());
    let digest_b = program_store::cavcc_digest(2, pages_b);
    assert_ne!(digest_a, digest_b, "run-boundary change MUST change CAVCC digest");

    // Single-bit tamper inside a clean executable page must miss CAVCC and be caught.
    let mut cache = program_store::Cavcc::new();
    cache.insert(digest_a);
    let mut tampered = p0.clone();
    tampered[100] = 0x0F;
    tampered[101] = 0x01;
    tampered[102] = 0xEF;
    let pages_tampered = |i: u64| match i {
        0 => Some(tampered.as_slice()),
        2 => Some(p1.as_slice()),
        _ => None,
    };
    let digest_t = program_store::cavcc_digest(3, pages_tampered);
    assert!(!cache.lookup(&digest_t), "tampered page must miss CAVCC");
    assert!(program_code::scan_pages(3, pages_tampered).is_some(), "tampered page must be rejected");
}

#[test]
fn cavcc_digest_rejects_64b_chunk_swap_wrpkru() {
    // Regression: swapping two 64-byte chunks inside a single executable page so that
    // WRPKRU (0F 01 EF) is assembled across the 64-byte boundary MUST change the digest
    // and miss CAVCC (catches any commutative chunk-order bug).
    let mut clean = vec![0x90u8; 4096];
    // Chunk 0 (0..64): starts with 0xEF (harmless alone)
    clean[0] = 0xEF;
    // Chunk 1 (64..128): ends with 0x0F, 0x01 (harmless before 0x90 at byte 128)
    clean[126] = 0x0F;
    clean[127] = 0x01;
    assert!(program_code::scan_pages(1, |_| Some(clean.as_slice())).is_none());

    let mut cache = program_store::Cavcc::new();
    let d_clean = program_store::cavcc_digest(1, |_| Some(clean.as_slice()));
    cache.insert(d_clean);

    // Swap chunk 0 and chunk 1 -> bytes 62..65 become [0x0F, 0x01, 0xEF] = WRPKRU!
    let mut swapped = clean.clone();
    let (c0, rest) = swapped.split_at_mut(64);
    c0.swap_with_slice(&mut rest[..64]);
    let d_swapped = program_store::cavcc_digest(1, |_| Some(swapped.as_slice()));

    assert_ne!(d_clean, d_swapped, "64-byte chunk swap must change CAVCC digest");
    assert!(!cache.lookup(&d_swapped), "swapped page must miss CAVCC");
    assert!(
        program_code::scan_pages(1, |_| Some(swapped.as_slice())).is_some(),
        "swapped page must be rejected for WRPKRU across chunk boundary"
    );
}

#[test]
fn program_store_directory_cache_invalidation_and_warm_zero_rehash() {
    let _guard = TEST_LOCK.lock().unwrap();
    production_store::invalidate_directory();

    // Put "assuit" in directory sector 3 (slot 46) across a 4-sector directory.
    let blob: Vec<u8> = (0..65_536usize).map(|i| (i.wrapping_mul(17) ^ (i >> 5)) as u8).collect();
    let disk = build_multi_sector_disk(4, b"assuit", 46, &blob, false);
    *WORLD.lock().unwrap() = Some(HostWorld {
        image: vec![0u8; 256 * 1024],
        bridge: vec![0u8; 128 * 1024],
        disk,
        reads: 0,
        read_bytes: 0,
    });

    let name = program_store::pack_name(b"assuit").unwrap();

    // 1. Cold load: sector 0 (1 read) + sectors 1..4 (1 DMA read) + 64 KiB program (1 DMA read) = 3 reads.
    let r1 = production_store::load_unbound(name);
    assert_eq!(program_store::decode_reply(r1), Some(Ok(blob.len() as u32)));
    {
        let mut w = WORLD.lock().unwrap();
        let w = w.as_mut().unwrap();
        assert_eq!(w.reads, 3, "cold multi-sector dir + program load should be 3 DMA reads");
        assert_eq!(&w.image[..blob.len()], blob.as_slice());
        w.reads = 0;
        w.read_bytes = 0;
    }

    // 2. Warm relaunch: 1 single DMA read covering all 4 cached directory sectors (2048 B),
    //    0 program reads, and 0 re-hash!
    let r2 = production_store::load_unbound(name);
    assert_eq!(program_store::decode_reply(r2), Some(Ok(blob.len() as u32)));
    {
        let mut w = WORLD.lock().unwrap();
        let w = w.as_mut().unwrap();
        assert_eq!(w.reads, 1, "warm relaunch must verify full directory in 1 single DMA read");
        assert_eq!(
            w.read_bytes,
            4 * program_store::SECTOR,
            "warm relaunch must read only the 4-sector directory, zero program bytes"
        );
        w.reads = 0;
        w.read_bytes = 0;
    }

    // 3. External mutation of the image buffer must be detected by sample check and re-read from disk.
    {
        let mut w = WORLD.lock().unwrap();
        w.as_mut().unwrap().image[0] ^= 0xFF;
    }
    let r3 = production_store::load_unbound(name);
    assert_eq!(program_store::decode_reply(r3), Some(Ok(blob.len() as u32)));
    {
        let mut w = WORLD.lock().unwrap();
        let w = w.as_mut().unwrap();
        assert_eq!(w.reads, 2, "clobbered image must re-read program from disk (dir cached)");
        assert_eq!(&w.image[..blob.len()], blob.as_slice());
        w.reads = 0;
        w.read_bytes = 0;
    }

    // 4. Explicit invalidation forces full directory + program reload.
    production_store::invalidate_directory();
    let r4 = production_store::load_unbound(name);
    assert_eq!(program_store::decode_reply(r4), Some(Ok(blob.len() as u32)));
    {
        let mut w = WORLD.lock().unwrap();
        let w = w.as_mut().unwrap();
        assert_eq!(w.reads, 3, "invalidated directory must reload sectors 0..4 and program");
        w.reads = 0;
        w.read_bytes = 0;
    }

    // 5. On-disk store replacement (corrupted hash in directory) is detected on sector-0 change.
    {
        let mut w = WORLD.lock().unwrap();
        let w = w.as_mut().unwrap();
        w.disk = build_multi_sector_disk(1, b"assuit", 0, &blob, true);
    }
    let r5 = production_store::load_unbound(name);
    assert_eq!(program_store::decode_reply(r5), Some(Err(program_store::CORRUPT)));
}

#[test]
fn program_store_sector1_mutation_invalidates_directory_and_last_image() {
    let _guard = TEST_LOCK.lock().unwrap();
    production_store::invalidate_directory();

    // Place "assuit" in directory sector 1 (slot 15 = first entry of sector 1), leaving sector 0 untouched.
    let blob: Vec<u8> = (0..16_384usize).map(|i| (i.wrapping_mul(29) ^ 0x3C) as u8).collect();
    let disk = build_multi_sector_disk(2, b"assuit", program_store::MAX_ENTRIES, &blob, false);
    *WORLD.lock().unwrap() = Some(HostWorld {
        image: vec![0u8; 64 * 1024],
        bridge: vec![0u8; 128 * 1024],
        disk,
        reads: 0,
        read_bytes: 0,
    });
    let name = program_store::pack_name(b"assuit").unwrap();

    // Cold load populates DIRECTORY_HELD = 2 and LAST_IMAGE.
    assert_eq!(
        program_store::decode_reply(production_store::load_unbound(name)),
        Some(Ok(blob.len() as u32))
    );

    // Mutate ONLY sector 1 (flip entry hash bit); sector 0 stays byte-for-byte identical.
    {
        let mut w = WORLD.lock().unwrap();
        let w = w.as_mut().unwrap();
        let dir0 = (program_store::DIRECTORY_LBA as usize) * program_store::SECTOR;
        let sec0_before = w.disk[dir0..dir0 + program_store::SECTOR].to_vec();
        let sec1_hash_off = (program_store::DIRECTORY_LBA as usize + 1) * program_store::SECTOR + 16 + 24;
        w.disk[sec1_hash_off] ^= 1;
        assert_eq!(&w.disk[dir0..dir0 + program_store::SECTOR], sec0_before.as_slice());
        w.reads = 0;
    }

    // Must detect sector 1 mutation, invalidate LAST_IMAGE, re-read program, and report CORRUPT!
    let r = production_store::load_unbound(name);
    assert_eq!(program_store::decode_reply(r), Some(Err(program_store::CORRUPT)));
    assert_eq!(WORLD.lock().unwrap().as_ref().unwrap().reads, 2);
}

#[test]
fn bench_26mib_launch_wall() {
    let _guard = TEST_LOCK.lock().unwrap();
    const TOTAL_MIB: usize = 26;
    const EXEC_MIB: usize = 16;
    const TOTAL_BYTES: usize = TOTAL_MIB * 1024 * 1024;
    const EXEC_PAGES: u64 = (EXEC_MIB * 1024 * 1024 / 4096) as u64;

    // Synthetic 26 MiB x86-64 binary with realistic ~4% 0x0F opcode-escape density (no WRPKRU/XRSTOR).
    let mut image = vec![0x90u8; TOTAL_BYTES];
    for (i, b) in image.iter_mut().enumerate() {
        *b = if i % 25 == 0 {
            0x0F
        } else if i % 25 == 1 {
            0x84 // JZ rel32 (harmless 0x0F 0x84)
        } else {
            ((i.wrapping_mul(31) ^ (i >> 6)) & 0xFF) as u8 | 0x40
        };
    }

    // 1. Cold FNV-1a (unrolled) vs Warm LAST_IMAGE (no re-hash).
    let t0 = Instant::now();
    let fnv_hash = program_store::fnv(&image);
    let cold_fnv_us = t0.elapsed().as_micros();
    assert_ne!(fnv_hash, 0);

    // 2. Compare SWAR scan_pages vs scalar Blake2b-256 CAVCC lookup over 16 MiB .text.
    //    For unpinned loads where executable pages are re-copied every spawn, SWAR
    //    scan_pages (~4-5 ms) beats scalar Blake2b-256 (~21 ms), so load_program runs
    //    scan_pages directly while Blake2b256/Cavcc stays ready for pinned-frame caching.
    let mut cavcc = program_store::Cavcc::new();
    let page_fn = |p: u64| {
        let off = (p as usize) * 4096;
        Some(&image[off..off + 4096])
    };

    let t1 = Instant::now();
    let d1 = program_store::cavcc_digest(EXEC_PAGES, page_fn);
    assert!(!cavcc.lookup(&d1));
    assert!(program_code::scan_pages(EXEC_PAGES, page_fn).is_none());
    cavcc.insert(d1);
    let cold_cavcc_us = t1.elapsed().as_micros();

    let t2 = Instant::now();
    let d2 = program_store::cavcc_digest(EXEC_PAGES, page_fn);
    assert!(cavcc.lookup(&d2));
    let warm_cavcc_us = t2.elapsed().as_micros();

    let t3 = Instant::now();
    assert!(program_code::scan_pages(EXEC_PAGES, page_fn).is_none());
    let scan_only_us = t3.elapsed().as_micros();

    eprintln!(
        "[mw9-c.bench.26mib] fnv_26mib_saved={}us scan_16mib_swar={}us blake2b_16mib_warm={}us blake2b_16mib_cold={}us",
        cold_fnv_us, scan_only_us, warm_cavcc_us, cold_cavcc_us
    );
}
