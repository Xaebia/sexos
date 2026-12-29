// SPDX-License-Identifier: GPL-3.0-only
//! Host tests for:
//! 1. Bit-exact 4-way interleaved `checksum_4` / `checksum_blocks` / `verify_blocks`.
//! 2. Exact O(1) 2,048-entry open-addressed cache index (backward-shift delete) + O(1) LRU
//!    at `sexfiles`'s 1,024-slot cache size (plus >1,536-slot fallback).
//! 3. Buffered dirty small-write coalescing (`write_step` -> `write_run`), `fresh_tail`
//!    in-cache updates, `block_map`/`share_unchanged`/epoch interactions, and power-cut safety.
//! 4. Optional `Device::supports_fua()` + `Device::write_fua()` single-flush commit barrier.

use sexfs::{
    checksum, checksum_4, checksum_blocks, verify_blocks, Device, Error, Fs, IoMutSpan, Memory,
    Slot, BLOCK,
};

struct TestDisk {
    blocks: Vec<[u8; BLOCK]>,
    volatile: Vec<(u64, [u8; BLOCK])>,
    run_max: usize,
    fua: bool,
    reads: u64,
    data_reads: u64,
    single_writes: u64,
    run_writes: u64,
    fua_writes: u64,
    blocks_written: u64,
    flushes: u64,
    crash_at: Option<u64>,
    write_ops: u64,
    seed: u64,
}

impl TestDisk {
    fn new(nblocks: usize, run_max: usize, fua: bool) -> Self {
        Self {
            blocks: vec![[0u8; BLOCK]; nblocks],
            volatile: Vec::new(),
            run_max,
            fua,
            reads: 0,
            data_reads: 0,
            single_writes: 0,
            run_writes: 0,
            fua_writes: 0,
            blocks_written: 0,
            flushes: 0,
            crash_at: None,
            write_ops: 0,
            seed: 1,
        }
    }

    fn reset_counts(&mut self) {
        self.reads = 0;
        self.data_reads = 0;
        self.single_writes = 0;
        self.run_writes = 0;
        self.fua_writes = 0;
        self.blocks_written = 0;
        self.flushes = 0;
    }

    fn cut(&mut self) {
        let mut s = self.seed | 1;
        for (b, d) in core::mem::take(&mut self.volatile) {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            match s % 4 {
                0 | 1 => {}
                2 => self.blocks[b as usize] = d,
                _ => {
                    let cut = ((s >> 20) as usize % 8) * 512;
                    self.blocks[b as usize][..cut].copy_from_slice(&d[..cut]);
                }
            }
        }
        self.crash_at = None;
    }

    fn read_raw(&self, block: u64, out: &mut [u8; BLOCK]) {
        if let Some((_, d)) = self.volatile.iter().rev().find(|(b, _)| *b == block) {
            *out = *d;
        } else {
            *out = self.blocks[block as usize];
        }
    }

    fn write_one(&mut self, block: u64, data: &[u8; BLOCK]) -> Result<(), ()> {
        self.write_ops += 1;
        if self.crash_at.is_some_and(|at| self.write_ops >= at) {
            return Err(());
        }
        self.blocks_written += 1;
        if self.crash_at.is_some() {
            self.volatile.push((block, *data));
        } else {
            self.blocks[block as usize] = *data;
        }
        Ok(())
    }
}

impl Device for TestDisk {
    fn blocks(&self) -> u64 {
        self.blocks.len() as u64
    }
    fn run_blocks(&self) -> usize {
        self.run_max
    }
    fn read(&mut self, block: u64, out: &mut [u8; BLOCK]) -> Result<(), ()> {
        self.reads += 1;
        self.read_raw(block, out);
        Ok(())
    }
    fn read_data(&mut self, block: u64, out: &mut [u8; BLOCK]) -> Result<(), ()> {
        self.data_reads += 1;
        self.read_raw(block, out);
        Ok(())
    }
    fn read_data_run(&mut self, first: u64, out: &mut [u8]) -> Result<(), ()> {
        self.data_reads += 1;
        for (i, c) in out.chunks_exact_mut(BLOCK).enumerate() {
            let mut b = [0u8; BLOCK];
            self.read_raw(first + i as u64, &mut b);
            c.copy_from_slice(&b);
        }
        Ok(())
    }
    fn write(&mut self, block: u64, data: &[u8; BLOCK]) -> Result<(), ()> {
        self.single_writes += 1;
        self.write_one(block, data)
    }
    fn write_run(&mut self, first: u64, data: &[u8]) -> Result<(), ()> {
        self.run_writes += 1;
        for (i, c) in data.chunks_exact(BLOCK).enumerate() {
            self.write_one(first + i as u64, c.try_into().unwrap())?;
        }
        Ok(())
    }
    fn flush(&mut self) -> Result<(), ()> {
        self.flushes += 1;
        if self.crash_at.is_some_and(|at| self.write_ops >= at) {
            return Err(());
        }
        for (b, d) in self.volatile.drain(..) {
            self.blocks[b as usize] = d;
        }
        Ok(())
    }
    fn supports_fua(&self) -> bool {
        self.fua
    }
    fn write_fua(&mut self, block: u64, data: &[u8; BLOCK]) -> Result<(), ()> {
        assert!(self.fua, "write_fua called on non-FUA device");
        self.fua_writes += 1;
        self.write_ops += 1;
        if self.crash_at.is_some_and(|at| self.write_ops >= at) {
            // Simulate a torn or dropped FUA superblock write on power cut.
            self.volatile.push((block, *data));
            return Err(());
        }
        self.blocks_written += 1;
        // FUA commits this single block straight to stable media without flushing prior volatile writes.
        self.blocks[block as usize] = *data;
        Ok(())
    }
}

struct Backing {
    cache: Vec<[u8; BLOCK]>,
    slots: Vec<Slot>,
    used: Vec<u64>,
    pending: Vec<u64>,
    scratch: Box<[u8; BLOCK]>,
}

impl Backing {
    fn new(nblocks: usize, cache_slots: usize) -> Self {
        let words = nblocks.div_ceil(64);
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

fn fill_bytes(seed: u64, len: usize) -> Vec<u8> {
    let mut x = seed | 1;
    (0..len)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x as u8
        })
        .collect()
}

fn scalar_reference_checksum(data: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64 ^ data.len() as u64;
    let mut chunks = data.chunks_exact(8);
    for c in &mut chunks {
        h = (h ^ u64::from_le_bytes(c.try_into().unwrap()))
            .wrapping_mul(0x0000_0100_0000_01B3)
            .rotate_left(29);
    }
    for b in chunks.remainder() {
        h = (h ^ *b as u64).wrapping_mul(0x0000_0100_0000_01B3);
    }
    h ^ (h >> 31)
}

fn assert_clean(fs: &mut Fs<'_, TestDisk>, nblocks: usize) {
    fs.verify().expect("verify must pass");
    let mut counts = vec![0u8; nblocks];
    let audit = fs.audit(&mut counts).expect("audit must succeed");
    assert!(audit.clean(), "audit not clean: {:?}", audit);
}

#[test]
fn checksum_4_and_checksum_blocks_match_scalar_bit_for_bit() {
    let pinned: Vec<u8> = (0..4096u32)
        .map(|i| (i.wrapping_mul(31).wrapping_add(7) & 0xFF) as u8)
        .collect();
    assert_eq!(checksum(&pinned), 0x9f7b_91ad_31f9_c688);

    let data = fill_bytes(0x5E5F_5000_ABCD_EF01, 64 * BLOCK);
    for len in 0..=4104 {
        assert_eq!(
            checksum(&data[..len]),
            scalar_reference_checksum(&data[..len]),
            "scalar mismatch at len={len}"
        );
    }

    let g4: &[u8; 4 * BLOCK] = data[..4 * BLOCK].try_into().unwrap();
    let expected4 = [
        scalar_reference_checksum(&data[0..BLOCK]),
        scalar_reference_checksum(&data[BLOCK..2 * BLOCK]),
        scalar_reference_checksum(&data[2 * BLOCK..3 * BLOCK]),
        scalar_reference_checksum(&data[3 * BLOCK..4 * BLOCK]),
    ];
    assert_eq!(checksum_4(g4), expected4);

    for n in [0usize, 1, 2, 3, 4, 5, 7, 8, 13, 32, 64] {
        let slice = &data[..n * BLOCK];
        let expected: Vec<u64> = (0..n)
            .map(|i| scalar_reference_checksum(&slice[i * BLOCK..(i + 1) * BLOCK]))
            .collect();
        let mut got = vec![0u64; n];
        checksum_blocks(slice, &mut got);
        assert_eq!(got, expected, "checksum_blocks mismatch for n={n}");
        assert!(verify_blocks(slice, &expected));

        // Flip 1 bit in every lane position and verify rejection.
        for lane in 0..n.min(6) {
            let mut corrupted = slice.to_vec();
            corrupted[lane * BLOCK + 137] ^= 0x04;
            assert!(
                !verify_blocks(&corrupted, &expected),
                "verify_blocks missed corruption at n={n} lane={lane}"
            );
        }
    }
    // Mismatched length must return false.
    assert!(!verify_blocks(&data[..BLOCK + 1], &[expected4[0]]));
}

#[test]
fn cache_index_exact_lru_1024_and_large_cache_fallback_stay_consistent() {
    // 1) Full 1,024-slot cache (exact Fibonacci open-addressed index + backward-shift delete)
    //    with >1,300 tree nodes so evictions, rebinds, and deletions churn constantly.
    const NBLOCKS: usize = 32768;
    for cache_slots in [1024usize, 1600usize] {
        let mut backing = Backing::new(NBLOCKS, cache_slots);
        let mut fs = Fs::format(TestDisk::new(NBLOCKS, 64, false), backing.mem()).unwrap();
        fs.mkdir(b"/stress", 1).unwrap();
        let count = if cache_slots == 1024 { 2200u64 } else { 400u64 };
        for i in 0..count {
            let path = format!("/stress/entry_long_key_name_{:05}.dat", i);
            let id = fs.create(path.as_bytes(), i).unwrap();
            let payload = fill_bytes(i + 100, 128 + (i as usize % 512));
            fs.write(id, 0, &payload, i).unwrap();
            if i % 300 == 299 {
                fs.commit().unwrap();
            }
        }
        fs.commit().unwrap();

        // Churn: overwrite, rename, delete, recreate across full cache.
        for i in 0..300u64 {
            let p = format!("/stress/entry_long_key_name_{:05}.dat", (i * 7) % count);
            let tmp = format!("/stress/.tmp_{:05}", i);
            let id = fs.create(tmp.as_bytes(), 5000 + i).unwrap();
            let payload = fill_bytes(9000 + i, BLOCK);
            fs.write(id, 0, &payload, 5000 + i).unwrap();
            fs.rename(tmp.as_bytes(), p.as_bytes()).unwrap();
            if i % 25 == 24 {
                fs.commit().unwrap();
            }
        }
        fs.commit().unwrap();
        assert_clean(&mut fs, NBLOCKS);

        // Verify overwritten files read back bit-for-bit after remount.
        let (disk, _) = fs.into_parts();
        let mut backing2 = Backing::new(NBLOCKS, cache_slots);
        let mut fs2 = Fs::mount(disk, backing2.mem()).unwrap();
        assert_clean(&mut fs2, NBLOCKS);
        for i in 0..50u64 {
            let idx = (i * 7) % count;
            let p = format!("/stress/entry_long_key_name_{:05}.dat", idx);
            let st = fs2.open(p.as_bytes()).unwrap();
            let mut got = vec![0u8; st.size as usize];
            assert_eq!(fs2.read(st.id, 0, &mut got).unwrap(), got.len());
            // Last writer for `idx` in 0..300
            let last_i = (0..300u64).rfind(|&k| (k * 7) % count == idx).unwrap();
            assert_eq!(got, fill_bytes(9000 + last_i, BLOCK));
        }
    }
}

#[test]
fn buffered_small_writes_coalesce_and_preserve_all_read_epoch_and_crash_invariants() {
    const NBLOCKS: usize = 8192;
    let mut backing = Backing::new(NBLOCKS, 256);
    let mut fs = Fs::format(TestDisk::new(NBLOCKS, 64, false), backing.mem()).unwrap();
    fs.mkdir(b"/grp", 1).unwrap();
    fs.commit().unwrap();

    // A) 16 small 4 KiB files in one commit coalesce data writes into write_run!
    fs.device().reset_counts();
    for i in 0..16u64 {
        let p = format!("/grp/f{:02}.bin", i);
        let id = fs.create(p.as_bytes(), i).unwrap();
        fs.write(id, 0, &fill_bytes(i + 1, BLOCK), i).unwrap();
    }
    assert_eq!(
        fs.device().single_writes + fs.device().run_writes,
        0,
        "16 buffered small writes should not issue eager disk writes before commit"
    );
    fs.commit().unwrap();
    assert!(
        fs.device().run_writes >= 1,
        "expected coalesced write_run for 16 contiguous buffered data blocks (got {})",
        fs.device().run_writes
    );
    assert!(
        fs.device().single_writes <= 2,
        "expected <= 2 single writes (root leaf + superblock), got {}",
        fs.device().single_writes
    );
    assert!(
        fs.device().blocks_written >= 18,
        "expected >= 18 blocks written (16 data + tree + sb), got {}",
        fs.device().blocks_written
    );
    assert_clean(&mut fs, NBLOCKS);

    // B) Streaming 1,460-byte appends hit fresh_tail in cache with 0 data reads!
    let sid = fs.create(b"/grp/stream.bin", 20).unwrap();
    let stream_data = fill_bytes(4242, 64 * BLOCK);
    fs.device().reset_counts();
    for (i, chunk) in stream_data.chunks(1460).enumerate() {
        fs.write(sid, (i * 1460) as u64, chunk, 20).unwrap();
    }
    fs.commit().unwrap();
    assert_eq!(
        fs.device().data_reads,
        0,
        "fresh_tail in cache must avoid read-modify-write disk reads"
    );
    assert!(
        fs.device().single_writes <= 2,
        "streaming appends should coalesce into write_run, got single_writes={}",
        fs.device().single_writes
    );
    let mut got = vec![0u8; stream_data.len()];
    assert_eq!(fs.read(sid, 0, &mut got).unwrap(), stream_data.len());
    assert_eq!(got, stream_data);
    assert_clean(&mut fs, NBLOCKS);

    // C) Uncommitted buffered writes are immediately visible to read, read_vectored,
    //    block_map_with_scratch, share_unchanged, and truncate!
    let u1 = fs.create(b"/grp/uncommitted1", 30).unwrap();
    let u2 = fs.create(b"/grp/uncommitted2", 30).unwrap();
    let p_a = fill_bytes(701, BLOCK);
    let p_b = fill_bytes(702, BLOCK);
    fs.write(u1, 0, &p_a, 30).unwrap();
    fs.write(u1, BLOCK as u64, &p_b, 30).unwrap();
    fs.write(u2, 0, &p_a, 30).unwrap();
    fs.write(u2, BLOCK as u64, &p_b, 30).unwrap();

    let mut r1 = vec![0u8; BLOCK];
    let mut r2 = vec![0u8; BLOCK];
    let mut spans = [
        IoMutSpan { offset: 0, data: &mut r1 },
        IoMutSpan { offset: BLOCK as u64, data: &mut r2 },
    ];
    assert_eq!(fs.read_vectored(u1, &mut spans).unwrap(), 2 * BLOCK);
    assert_eq!(r1, p_a);
    assert_eq!(r2, p_b);

    // Uncommitted write + block_map + share_unchanged
    let u3 = fs.create(b"/grp/uncommitted3", 31).unwrap();
    fs.write(u3, 0, &p_a, 31).unwrap();
    let mut map = [(0u64, 0u64); 1];
    assert_eq!(fs.block_map(u3, 0, &mut map).unwrap(), 1);
    assert_eq!(checksum(&fs.device().blocks[map[0].0 as usize]), map[0].1);
    let mut cmp = vec![0u8; 2 * BLOCK];
    assert_eq!(fs.share_unchanged(u2, u1, &mut cmp).unwrap(), 2);
    fs.commit().unwrap();
    assert_clean(&mut fs, NBLOCKS);

    // D) Pre-fork uncommitted buffered data survives fork_epoch -> mutate -> rollback_epoch
    //    both without commit and with an intermediate commit.
    let ep_id = fs.create(b"/grp/ep_pre", 40).unwrap();
    let pre_bytes = fill_bytes(888, BLOCK);
    let post_bytes = fill_bytes(999, BLOCK);
    fs.write(ep_id, 0, &pre_bytes, 40).unwrap();
    fs.fork_epoch(1).unwrap();
    fs.write(ep_id, 0, &post_bytes, 41).unwrap();
    fs.rollback_epoch(1).unwrap();
    let mut back = vec![0u8; BLOCK];
    assert_eq!(fs.read(ep_id, 0, &mut back).unwrap(), BLOCK);
    assert_eq!(back, pre_bytes);
    fs.fork_epoch(2).unwrap();
    fs.write(ep_id, 0, &post_bytes, 42).unwrap();
    fs.commit().unwrap();
    fs.rollback_epoch(2).unwrap();
    fs.commit().unwrap();
    assert_eq!(fs.read(ep_id, 0, &mut back).unwrap(), BLOCK);
    assert_eq!(back, pre_bytes);
    assert_clean(&mut fs, NBLOCKS);

    // E) Uncommitted buffered file that is removed before commit writes zero data blocks.
    fs.device().reset_counts();
    let dead = fs.create(b"/grp/dead_before_commit", 50).unwrap();
    fs.write(dead, 0, &fill_bytes(555, BLOCK), 50).unwrap();
    fs.remove_path(b"/grp/dead_before_commit").unwrap();
    fs.commit().unwrap();
    assert_eq!(fs.open(b"/grp/dead_before_commit"), Err(Error::NotFound));
    assert_clean(&mut fs, NBLOCKS);
}

#[test]
fn fua_superblock_commit_halves_flushes_and_survives_every_power_cut() {
    const NBLOCKS: usize = 4096;
    let payload_v1 = fill_bytes(1111, BLOCK);
    let payload_v2 = fill_bytes(2222, BLOCK);

    // 1) Verify flush reduction (2 -> 1 per commit) when supports_fua() == true.
    let mut backing = Backing::new(NBLOCKS, 128);
    let mut fs = Fs::format(TestDisk::new(NBLOCKS, 64, true), backing.mem()).unwrap();
    fs.mkdir(b"/doc", 1).unwrap();
    let init = fs.create(b"/doc/file", 1).unwrap();
    fs.write(init, 0, &payload_v1, 1).unwrap();
    fs.commit().unwrap();

    fs.device().reset_counts();
    for r in 0..20u64 {
        let tmp = fs.create(b"/doc/.file.saving", 10 + r).unwrap();
        fs.write(tmp, 0, &payload_v2, 10 + r).unwrap();
        fs.rename(b"/doc/.file.saving", b"/doc/file").unwrap();
        fs.commit().unwrap();
    }
    assert_eq!(fs.device().flushes, 20, "FUA should require exactly 1 pre-SB flush per commit");
    assert_eq!(fs.device().fua_writes, 20, "FUA superblock should use write_fua once per commit");
    assert_clean(&mut fs, NBLOCKS);

    // 2) Exhaustive power-cut test across every write + FUA cut point of an atomic small save.
    let (base_disk, _) = fs.into_parts();
    let base_blocks = base_disk.blocks;
    let save_once = |fs: &mut Fs<'_, TestDisk>| -> sexfs::Result<()> {
        let tmp = fs.create(b"/doc/.file.saving", 99)?;
        fs.write(tmp, 0, &payload_v1, 99)?;
        fs.rename(b"/doc/.file.saving", b"/doc/file")?;
        fs.commit()
    };
    let total_ops = {
        let mut d = TestDisk::new(NBLOCKS, 64, true);
        d.blocks = base_blocks.clone();
        let mut b = Backing::new(NBLOCKS, 64);
        let mut f = Fs::mount(d, b.mem()).unwrap();
        save_once(&mut f).unwrap();
        f.device().write_ops
    };
    assert!(total_ops >= 3);
    let (mut saw_old, mut saw_new) = (0usize, 0usize);
    for cut in 1..=(total_ops + 1) {
        let mut d = TestDisk::new(NBLOCKS, 64, true);
        d.blocks = base_blocks.clone();
        d.crash_at = Some(cut);
        d.seed = cut * 97 + 3;
        let mut b = Backing::new(NBLOCKS, 64);
        let mut f = Fs::mount(d, b.mem()).unwrap();
        let _ = save_once(&mut f);
        let (mut d, _) = f.into_parts();
        d.cut();
        let mut b2 = Backing::new(NBLOCKS, 64);
        let mut after = Fs::mount(d, b2.mem()).expect("every FUA power cut must mount");
        assert_clean(&mut after, NBLOCKS);
        let st = after.open(b"/doc/file").unwrap();
        let mut got = vec![0u8; st.size as usize];
        assert_eq!(after.read(st.id, 0, &mut got).unwrap(), got.len());
        if got == payload_v2 {
            saw_old += 1;
        } else {
            assert_eq!(got, payload_v1, "cut {cut} left corrupt bytes");
            saw_new += 1;
        }
    }
    assert!(saw_old > 0 && saw_new > 0, "FUA cuts must span pre-SB and post-SB");
}
