// SPDX-License-Identifier: GPL-3.0-only
//! Unit tests and before/after benchmarks for the `moonshot-io` non-POSIX I/O upgrades:
//! 1. `sexfs::Fs::save_atomic` (single-transaction atomic file replace, power-cut safe)
//! 2. `sexfs::Device::write_scatter` (coalesced CoW metadata commits)
//! 3. `sexfs::checksum_4way` (4-lane interleaved block checksums)
//! 4. 8-byte `u64` volatile shared-region copy (replacing byte-by-byte volatile loops)

#[path = "../crates/sexfs/src/lib.rs"]
mod sexfs;

use sexfs::{checksum, checksum_4way, Device, Error, Fs, Memory, Slot, BLOCK};
use std::time::Instant;

struct CountingDisk {
    blocks: Vec<[u8; BLOCK]>,
    run_cap: usize,
    write_cmds: u64,
    scatter_cmds: u64,
    scatter_blocks: u64,
    read_cmds: u64,
    flush_cmds: u64,
}

impl CountingDisk {
    fn new(n: usize, run_cap: usize) -> Self {
        Self {
            blocks: vec![[0u8; BLOCK]; n],
            run_cap,
            write_cmds: 0,
            scatter_cmds: 0,
            scatter_blocks: 0,
            read_cmds: 0,
            flush_cmds: 0,
        }
    }
    fn reset_counts(&mut self) {
        self.write_cmds = 0;
        self.scatter_cmds = 0;
        self.scatter_blocks = 0;
        self.read_cmds = 0;
        self.flush_cmds = 0;
    }
    fn total_write_cmds(&self) -> u64 {
        self.write_cmds + self.scatter_cmds
    }
}

impl Device for CountingDisk {
    fn blocks(&self) -> u64 {
        self.blocks.len() as u64
    }
    fn run_blocks(&self) -> usize {
        self.run_cap
    }
    fn read(&mut self, block: u64, out: &mut [u8; BLOCK]) -> Result<(), ()> {
        self.read_cmds += 1;
        out.copy_from_slice(&self.blocks[block as usize]);
        Ok(())
    }
    fn read_run(&mut self, first: u64, out: &mut [u8]) -> Result<(), ()> {
        self.read_cmds += 1;
        for (i, chunk) in out.chunks_exact_mut(BLOCK).enumerate() {
            chunk.copy_from_slice(&self.blocks[first as usize + i]);
        }
        Ok(())
    }
    fn write(&mut self, block: u64, data: &[u8; BLOCK]) -> Result<(), ()> {
        self.write_cmds += 1;
        self.blocks[block as usize].copy_from_slice(data);
        Ok(())
    }
    fn write_run(&mut self, first: u64, data: &[u8]) -> Result<(), ()> {
        self.write_cmds += 1;
        for (i, chunk) in data.chunks_exact(BLOCK).enumerate() {
            self.blocks[first as usize + i].copy_from_slice(chunk);
        }
        Ok(())
    }
    fn write_scatter(&mut self, first: u64, blocks: &[&[u8; BLOCK]]) -> Result<(), ()> {
        self.scatter_cmds += 1;
        self.scatter_blocks += blocks.len() as u64;
        for (i, b) in blocks.iter().enumerate() {
            self.blocks[first as usize + i].copy_from_slice(*b);
        }
        Ok(())
    }
    fn flush(&mut self) -> Result<(), ()> {
        self.flush_cmds += 1;
        Ok(())
    }
}

struct Arena {
    cache: Vec<[u8; BLOCK]>,
    slots: Vec<Slot>,
    used: Vec<u64>,
    pending: Vec<u64>,
    scratch: Box<[u8; BLOCK]>,
}

impl Arena {
    fn new(disk_blocks: usize, cache_slots: usize) -> Self {
        let words = disk_blocks.div_ceil(64) + 1;
        Self {
            cache: vec![[0u8; BLOCK]; cache_slots],
            slots: vec![Slot::EMPTY; cache_slots],
            used: vec![0u64; words],
            pending: vec![0u64; words],
            scratch: Box::new([0u8; BLOCK]),
        }
    }
    fn mem(&mut self) -> Memory<'_> {
        Memory {
            cache: &mut self.cache,
            slots: &mut self.slots,
            used: &mut self.used,
            pending: &mut self.pending,
            scratch: &mut self.scratch,
        }
    }
}

/// Power-cut test device that records every write and lets us snapshot after any write #k.
struct CutDisk {
    blocks: Vec<[u8; BLOCK]>,
    log: Vec<(u64, [u8; BLOCK])>,
}

impl CutDisk {
    fn new(n: usize) -> Self {
        Self { blocks: vec![[0u8; BLOCK]; n], log: Vec::new() }
    }
}

impl Device for CutDisk {
    fn blocks(&self) -> u64 { self.blocks.len() as u64 }
    fn run_blocks(&self) -> usize { 64 }
    fn read(&mut self, block: u64, out: &mut [u8; BLOCK]) -> Result<(), ()> {
        out.copy_from_slice(&self.blocks[block as usize]);
        Ok(())
    }
    fn write(&mut self, block: u64, data: &[u8; BLOCK]) -> Result<(), ()> {
        self.blocks[block as usize].copy_from_slice(data);
        self.log.push((block, *data));
        Ok(())
    }
    fn write_scatter(&mut self, first: u64, blocks: &[&[u8; BLOCK]]) -> Result<(), ()> {
        for (i, b) in blocks.iter().enumerate() {
            self.blocks[first as usize + i].copy_from_slice(*b);
            self.log.push((first + i as u64, **b));
        }
        Ok(())
    }
    fn flush(&mut self) -> Result<(), ()> { Ok(()) }
}

// Mirror of `servers/sexfiles/src/restricted_io.rs` volatile copy helpers.
#[inline]
unsafe fn copy_to_shared_volatile(dst: *mut u8, src: &[u8]) {
    let mut i = 0usize;
    let len = src.len();
    while i < len && ((dst as usize + i) & 7) != 0 {
        core::ptr::write_volatile(dst.add(i), src[i]);
        i += 1;
    }
    while i + 8 <= len {
        let word = u64::from_ne_bytes(src[i..i + 8].try_into().unwrap());
        core::ptr::write_volatile(dst.add(i) as *mut u64, word);
        i += 8;
    }
    while i < len {
        core::ptr::write_volatile(dst.add(i), src[i]);
        i += 1;
    }
}

#[inline]
unsafe fn copy_from_shared_volatile(dst: &mut [u8], src: *const u8) {
    let mut i = 0usize;
    let len = dst.len();
    while i < len && ((src as usize + i) & 7) != 0 {
        dst[i] = core::ptr::read_volatile(src.add(i));
        i += 1;
    }
    while i + 8 <= len {
        let word = core::ptr::read_volatile(src.add(i) as *const u64);
        dst[i..i + 8].copy_from_slice(&word.to_ne_bytes());
        i += 8;
    }
    while i < len {
        dst[i] = core::ptr::read_volatile(src.add(i));
        i += 1;
    }
}

#[test]
fn test_save_atomic_create_replace_empty_and_errors() {
    let disk = CountingDisk::new(2048, 64);
    let mut arena = Arena::new(2048, 256);
    let mut fs = Fs::format(disk, arena.mem()).unwrap();
    fs.mkdir(b"/data", 1).unwrap();
    fs.commit().unwrap();

    // 1. Create new file via save_atomic
    let payload1 = vec![0xA5u8; 4096];
    let id1 = fs.save_atomic(b"/data/doc.txt", &payload1, 10).unwrap();
    fs.commit().unwrap();
    let st = fs.open(b"/data/doc.txt").unwrap();
    assert_eq!(st.id, id1);
    assert_eq!(st.size, 4096);
    let mut buf = vec![0u8; 4096];
    assert_eq!(fs.read(st.id, 0, &mut buf).unwrap(), 4096);
    assert_eq!(buf, payload1);

    // 2. Replace with larger multi-block payload (32 KiB + 17 bytes)
    let payload2: Vec<u8> = (0..(32 * 1024 + 17)).map(|i| (i * 31 + 7) as u8).collect();
    let id2 = fs.save_atomic(b"/data/doc.txt", &payload2, 20).unwrap();
    fs.commit().unwrap();
    assert_eq!(id2, id1);
    let st2 = fs.open(b"/data/doc.txt").unwrap();
    assert_eq!(st2.size, payload2.len() as u64);
    let mut buf2 = vec![0u8; payload2.len()];
    assert_eq!(fs.read(st2.id, 0, &mut buf2).unwrap(), payload2.len());
    assert_eq!(buf2, payload2);

    // 3. Replace with empty payload
    fs.save_atomic(b"/data/doc.txt", b"", 30).unwrap();
    fs.commit().unwrap();
    assert_eq!(fs.open(b"/data/doc.txt").unwrap().size, 0);

    // 4. Refuse saving over a directory
    assert_eq!(fs.save_atomic(b"/data", b"nope", 40), Err(Error::IsDir));
}

#[test]
fn test_save_atomic_power_cut_leaves_old_or_new_whole() {
    let disk = CutDisk::new(2048);
    let mut arena = Arena::new(2048, 256);
    let mut fs = Fs::format(disk, arena.mem()).unwrap();
    fs.mkdir(b"/data", 1).unwrap();
    let old_data = vec![0x11u8; 12 * 1024];
    fs.save_atomic(b"/data/doc.bin", &old_data, 1).unwrap();
    fs.commit().unwrap();

    let (mut disk, _) = fs.into_parts();
    let base_blocks = disk.blocks.clone();
    disk.log.clear();

    let mut arena2 = Arena::new(2048, 256);
    let mut fs2 = Fs::mount(disk, arena2.mem()).unwrap();
    let new_data = vec![0x99u8; 16 * 1024];
    fs2.save_atomic(b"/data/doc.bin", &new_data, 2).unwrap();
    fs2.commit().unwrap();
    let (disk_after, _) = fs2.into_parts();
    let writes = disk_after.log;
    assert!(!writes.is_empty());

    let mut saw_old = 0usize;
    let mut saw_new = 0usize;
    for cut in 0..=writes.len() {
        let mut snap = CountingDisk::new(2048, 64);
        snap.blocks = base_blocks.clone();
        for (blk, data) in &writes[..cut] {
            snap.blocks[*blk as usize] = *data;
        }
        let mut a = Arena::new(2048, 256);
        let mut mfs = Fs::mount(snap, a.mem()).unwrap();
        let st = mfs.open(b"/data/doc.bin").unwrap();
        let mut got = vec![0u8; st.size as usize];
        assert_eq!(mfs.read(st.id, 0, &mut got).unwrap(), got.len());
        if got == old_data {
            saw_old += 1;
        } else if got == new_data {
            saw_new += 1;
        } else {
            panic!("power cut at write {cut} produced torn file!");
        }
    }
    assert!(saw_old > 0 && saw_new > 0, "expected both old ({saw_old}) and new ({saw_new}) states");
}

#[test]
fn test_coalesced_commit_reduces_device_write_calls() {
    // Compare uncoalesced (run_cap=1) vs coalesced (run_cap=64) on a realistic
    // multi-level B+tree (300 pre-existing files so commits dirty multiple leaves + internal nodes).
    let run_batch = |run_cap: usize| -> (u64, u64, u64) {
        let disk = CountingDisk::new(8192, run_cap);
        let mut arena = Arena::new(8192, 512);
        let mut fs = Fs::format(disk, arena.mem()).unwrap();
        fs.mkdir(b"/d", 1).unwrap();
        for i in 0..300 {
            let name = format!("/d/seed_{i:04}_with_longer_filename_to_fill_leaves.dat");
            fs.create(name.as_bytes(), 1).unwrap();
        }
        fs.commit().unwrap();
        fs.device().reset_counts();
        for i in 0..40 {
            let name = format!("/d/new_{i:04}_with_longer_filename_to_dirty_leaves.dat");
            fs.create(name.as_bytes(), 2).unwrap();
        }
        fs.commit().unwrap();
        let d = fs.device();
        (d.total_write_cmds(), d.scatter_cmds, d.scatter_blocks)
    };
    let (uncoalesced_cmds, _, _) = run_batch(1);
    let (coalesced_cmds, scatter_cmds, scatter_blocks) = run_batch(64);
    assert!(
        coalesced_cmds < uncoalesced_cmds,
        "expected coalescing ({coalesced_cmds}) < uncoalesced ({uncoalesced_cmds})"
    );
    assert!(scatter_cmds >= 1 && scatter_blocks >= 2);
}

#[test]
fn test_checksum_4way_matches_scalar() {
    let mut data = vec![0u8; 4 * BLOCK];
    for (i, b) in data.iter_mut().enumerate() {
        *b = ((i.wrapping_mul(2654435761)) >> 24) as u8;
    }
    let got = checksum_4way(&data);
    for lane in 0..4 {
        let expected = checksum(&data[lane * BLOCK..(lane + 1) * BLOCK]);
        assert_eq!(got[lane], expected, "lane {lane} mismatch");
    }
}

#[test]
fn test_volatile_word_copy_all_alignments_and_lengths() {
    let mut shared = vec![0u8; 8192];
    for offset in 0..8usize {
        for &len in &[0usize, 1, 3, 7, 8, 9, 15, 16, 17, 63, 64, 4096] {
            let src: Vec<u8> = (0..len).map(|i| ((i * 37 + offset * 13 + 5) & 0xff) as u8).collect();
            let mut dst = vec![0u8; len];
            unsafe {
                copy_to_shared_volatile(shared.as_mut_ptr().add(offset), &src);
                copy_from_shared_volatile(&mut dst, shared.as_ptr().add(offset));
            }
            assert_eq!(dst, src, "mismatch at offset={offset} len={len}");
        }
    }
}

#[test]
fn bench_moonshot_io_before_after() {
    // 1. Small Save Benchmark: POSIX 5-step (remove+create+write4k+rename+commit, uncoalesced)
    //    vs Non-POSIX SexOS (save_atomic + coalesced write_scatter commit)
    const ROUNDS: usize = 200;
    let payload = [0x5Au8; 4096];

    // BEFORE: POSIX 5-step dance, uncoalesced metadata writes (run_cap = 1)
    // Seed a realistic 300-file multi-level B+tree so commits dirty multiple CoW tree nodes.
    let disk_before = CountingDisk::new(8192, 1);
    let mut arena_before = Arena::new(8192, 512);
    let mut fs_before = Fs::format(disk_before, arena_before.mem()).unwrap();
    fs_before.mkdir(b"/data", 1).unwrap();
    for i in 0..300 {
        let name = format!("/data/seed_{i:04}_realistic_directory_entry.dat");
        fs_before.create(name.as_bytes(), 1).unwrap();
    }
    fs_before.commit().unwrap();
    fs_before.device().reset_counts();

    let t0 = Instant::now();
    for r in 0..ROUNDS {
        let _ = fs_before.remove_path(b"/data/.doc.saving");
        let id = fs_before.create(b"/data/.doc.saving", r as u64).unwrap();
        fs_before.write(id, 0, &payload, r as u64).unwrap();
        fs_before.rename(b"/data/.doc.saving", b"/data/doc.txt").unwrap();
        fs_before.commit().unwrap();
    }
    let dt_before = t0.elapsed();
    let writes_before = fs_before.device().total_write_cmds();
    let flushes_before = fs_before.device().flush_cmds;

    // AFTER: Non-POSIX save_atomic + coalesced write_scatter commit (run_cap = 64)
    let disk_after = CountingDisk::new(8192, 64);
    let mut arena_after = Arena::new(8192, 512);
    let mut fs_after = Fs::format(disk_after, arena_after.mem()).unwrap();
    fs_after.mkdir(b"/data", 1).unwrap();
    for i in 0..300 {
        let name = format!("/data/seed_{i:04}_realistic_directory_entry.dat");
        fs_after.create(name.as_bytes(), 1).unwrap();
    }
    fs_after.commit().unwrap();
    fs_after.device().reset_counts();

    let t1 = Instant::now();
    for r in 0..ROUNDS {
        fs_after.save_atomic(b"/data/doc.txt", &payload, r as u64).unwrap();
        fs_after.commit().unwrap();
    }
    let dt_after = t1.elapsed();
    let writes_after = fs_after.device().total_write_cmds();
    let flushes_after = fs_after.device().flush_cmds;

    let cpu_before_us = dt_before.as_secs_f64() * 1e6 / ROUNDS as f64;
    let cpu_after_us = dt_after.as_secs_f64() * 1e6 / ROUNDS as f64;
    let w_per_save_before = writes_before as f64 / ROUNDS as f64;
    let w_per_save_after = writes_after as f64 / ROUNDS as f64;

    println!(
        "[bench.save_small] BEFORE (POSIX 5-op + uncoalesced): cpu={:.1}us/save dev_writes={:.2}/save flushes={:.1}/save ipcs=5",
        cpu_before_us,
        w_per_save_before,
        flushes_before as f64 / ROUNDS as f64
    );
    println!(
        "[bench.save_small] AFTER  (save_atomic + coalesced):  cpu={:.1}us/save dev_writes={:.2}/save flushes={:.1}/save ipcs=1",
        cpu_after_us,
        w_per_save_after,
        flushes_after as f64 / ROUNDS as f64
    );
    println!(
        "[bench.save_small] GAIN: cpu={:.2}x dev_writes={:.2}x ipcs=5.00x",
        cpu_before_us / cpu_after_us,
        w_per_save_before / w_per_save_after
    );

    // 2. Coalesced Metadata Commit on 40-file batch in a multi-level tree
    let batch_bench = |run_cap: usize| -> (u64, f64) {
        let d = CountingDisk::new(8192, run_cap);
        let mut a = Arena::new(8192, 512);
        let mut fs = Fs::format(d, a.mem()).unwrap();
        fs.mkdir(b"/b", 1).unwrap();
        for i in 0..300 {
            let p = format!("/b/seed_{i:04}_realistic_directory_entry.dat");
            fs.create(p.as_bytes(), 1).unwrap();
        }
        fs.commit().unwrap();
        fs.device().reset_counts();
        let t = Instant::now();
        for i in 0..40 {
            let p = format!("/b/new_{i:04}_realistic_directory_entry.dat");
            fs.create(p.as_bytes(), 2).unwrap();
        }
        fs.commit().unwrap();
        (fs.device().total_write_cmds(), t.elapsed().as_secs_f64() * 1e6)
    };
    let (bw_before, bt_before) = batch_bench(1);
    let (bw_after, bt_after) = batch_bench(64);
    println!(
        "[bench.commit_40files] BEFORE dev_writes={} ({:.1}us) -> AFTER dev_writes={} ({:.1}us) | {:.2}x fewer device writes",
        bw_before, bt_before, bw_after, bt_after, bw_before as f64 / bw_after as f64
    );

    // 3. 4-Lane Interleaved Checksum Benchmark (4 MiB buffer, 64 iters = 256 MiB)
    let buf_4m = vec![0x3Cu8; 4 * 1024 * 1024];
    const CK_ITERS: usize = 64;
    let tc0 = Instant::now();
    let mut acc0 = 0u64;
    for _ in 0..CK_ITERS {
        for blk in buf_4m.chunks_exact(BLOCK) {
            acc0 ^= checksum(blk);
        }
    }
    let dt_ck_scalar = tc0.elapsed().as_secs_f64();
    let tc1 = Instant::now();
    let mut acc1 = 0u64;
    for _ in 0..CK_ITERS {
        for four in buf_4m.chunks_exact(4 * BLOCK) {
            let s = checksum_4way(four);
            acc1 ^= s[0] ^ s[1] ^ s[2] ^ s[3];
        }
    }
    let dt_ck_4way = tc1.elapsed().as_secs_f64();
    assert_eq!(acc0, acc1);
    let total_mib = (buf_4m.len() * CK_ITERS) as f64 / (1024.0 * 1024.0);
    println!(
        "[bench.checksum] BEFORE scalar={:.0} MiB/s -> AFTER 4way={:.0} MiB/s | {:.2}x speedup",
        total_mib / dt_ck_scalar,
        total_mib / dt_ck_4way,
        dt_ck_scalar / dt_ck_4way
    );

    // 4. Restricted-IO Volatile Copy Benchmark (64 KiB, 2000 iters = 128 MiB)
    let src64 = vec![0x7Eu8; 64 * 1024];
    let mut shm64 = vec![0u8; 64 * 1024];
    let mut dst64 = vec![0u8; 64 * 1024];
    const VC_ITERS: usize = 2000;

    let tv0 = Instant::now();
    for _ in 0..VC_ITERS {
        for (i, b) in src64.iter().enumerate() {
            unsafe { core::ptr::write_volatile(shm64.as_mut_ptr().add(i), *b); }
        }
        for i in 0..dst64.len() {
            dst64[i] = unsafe { core::ptr::read_volatile(shm64.as_ptr().add(i)) };
        }
        core::hint::black_box(&dst64);
    }
    let dt_vc_byte = tv0.elapsed().as_secs_f64();

    let tv1 = Instant::now();
    for _ in 0..VC_ITERS {
        unsafe {
            copy_to_shared_volatile(shm64.as_mut_ptr(), &src64);
            copy_from_shared_volatile(&mut dst64, shm64.as_ptr());
        }
        core::hint::black_box(&dst64);
    }
    let dt_vc_word = tv1.elapsed().as_secs_f64();
    let vc_mib = (2 * src64.len() * VC_ITERS) as f64 / (1024.0 * 1024.0);
    println!(
        "[bench.volatile_copy] BEFORE byte-volatile={:.0} MiB/s -> AFTER u64-volatile={:.0} MiB/s | {:.2}x speedup",
        vc_mib / dt_vc_byte,
        vc_mib / dt_vc_word,
        dt_vc_byte / dt_vc_word
    );

    // Assertions: verify real, substantial gains
    assert!(w_per_save_before / w_per_save_after >= 1.5);
    assert!(dt_ck_scalar / dt_ck_4way >= 1.5);
    assert!(dt_vc_byte / dt_vc_word >= 4.0);
}
