// SPDX-License-Identifier: GPL-3.0-only
//! Tests and micro-benchmarks for:
//! 1. Batched contiguous `write_run` commits in `Fs::commit_inner`.
//! 2. O(1) `<50 µs` ephemeral root-pointer CoW `WorldEpoch` (`fork_epoch`, `rollback_epoch`, `drop_epoch`).

use core::hint::black_box;
use sexfs::{Device, Error, Fs, Memory, Slot, BLOCK, MAX_EPOCHS};
use std::time::Instant;

struct CountingDisk {
    blocks: Vec<[u8; BLOCK]>,
    run_max: usize,
    reads: usize,
    read_runs: usize,
    single_writes: usize,
    run_writes: usize,
    run_blocks_written: usize,
    flushes: usize,
    fail_on_run_write: Option<usize>,
    fail_on_single_write: Option<usize>,
}

impl CountingDisk {
    fn new(nblocks: usize, run_max: usize) -> Self {
        Self {
            blocks: vec![[0u8; BLOCK]; nblocks],
            run_max,
            reads: 0,
            read_runs: 0,
            single_writes: 0,
            run_writes: 0,
            run_blocks_written: 0,
            flushes: 0,
            fail_on_run_write: None,
            fail_on_single_write: None,
        }
    }

    fn reset_counters(&mut self) {
        self.reads = 0;
        self.read_runs = 0;
        self.single_writes = 0;
        self.run_writes = 0;
        self.run_blocks_written = 0;
        self.flushes = 0;
    }

    fn total_write_cmds(&self) -> usize {
        self.single_writes + self.run_writes
    }

    fn total_io_cmds(&self) -> usize {
        self.reads + self.read_runs + self.single_writes + self.run_writes + self.flushes
    }
}

impl Device for CountingDisk {
    fn blocks(&self) -> u64 {
        self.blocks.len() as u64
    }
    fn read(&mut self, block: u64, out: &mut [u8; BLOCK]) -> Result<(), ()> {
        self.reads += 1;
        *out = self.blocks[block as usize];
        Ok(())
    }
    fn read_run(&mut self, first: u64, out: &mut [u8]) -> Result<(), ()> {
        self.read_runs += 1;
        for (i, chunk) in out.chunks_exact_mut(BLOCK).enumerate() {
            chunk.copy_from_slice(&self.blocks[first as usize + i]);
        }
        Ok(())
    }
    fn write(&mut self, block: u64, data: &[u8; BLOCK]) -> Result<(), ()> {
        self.single_writes += 1;
        if self.fail_on_single_write == Some(self.single_writes) {
            return Err(());
        }
        self.blocks[block as usize] = *data;
        Ok(())
    }
    fn write_run(&mut self, first: u64, data: &[u8]) -> Result<(), ()> {
        self.run_writes += 1;
        if self.fail_on_run_write == Some(self.run_writes) {
            return Err(());
        }
        let n = data.len() / BLOCK;
        self.run_blocks_written += n;
        for (i, chunk) in data.chunks_exact(BLOCK).enumerate() {
            self.blocks[first as usize + i].copy_from_slice(chunk);
        }
        Ok(())
    }
    fn flush(&mut self) -> Result<(), ()> {
        self.flushes += 1;
        Ok(())
    }
    fn run_blocks(&self) -> usize {
        self.run_max
    }
}

struct Backing {
    cache: Vec<[u8; BLOCK]>,
    slots: Vec<Slot>,
    used: Vec<u64>,
    pending: Vec<u64>,
    scratch: [u8; BLOCK],
}

impl Backing {
    fn new(nblocks: usize, cache_slots: usize) -> Self {
        let words = nblocks.div_ceil(64);
        Self {
            cache: vec![[0u8; BLOCK]; cache_slots],
            slots: vec![Slot::EMPTY; cache_slots],
            used: vec![0u64; words],
            pending: vec![0u64; words],
            scratch: [0u8; BLOCK],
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

fn pattern(seed: u64, len: usize) -> Vec<u8> {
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

fn assert_audit_clean(fs: &mut Fs<'_, CountingDisk>, nblocks: usize) {
    fs.verify().expect("tree verify must pass");
    let mut counts = vec![0u8; nblocks];
    let a = fs.audit(&mut counts).expect("audit must succeed");
    assert!(
        a.clean(),
        "audit not clean: leaked={} missing={} bad_counts={} double={}",
        a.leaked,
        a.missing,
        a.bad_counts,
        a.double
    );
}

#[test]
fn commit_inner_batches_contiguous_dirty_nodes_into_write_run() {
    const NBLOCKS: usize = 8192;
    let run_workload = |run_max: usize| -> (usize, usize, usize, Vec<[u8; BLOCK]>) {
        let mut backing = Backing::new(NBLOCKS, 128);
        let mut fs = Fs::format(CountingDisk::new(NBLOCKS, run_max), backing.mem()).unwrap();
        fs.mkdir(b"/docs", 1).unwrap();
        for i in 0..160u64 {
            let path = format!("/docs/file_{:03}.txt", i);
            let id = fs.create(path.as_bytes(), i).unwrap();
            let payload = pattern(i + 1, 512);
            fs.write(id, 0, &payload, i).unwrap();
        }
        // Reset counters right before commit() so we measure commit_inner exclusively.
        fs.device().reset_counters();
        fs.commit().unwrap();
        let total_cmds = fs.device().total_write_cmds();
        let run_writes = fs.device().run_writes;
        let run_blocks = fs.device().run_blocks_written;
        assert_audit_clean(&mut fs, NBLOCKS);
        let (disk, _) = fs.into_parts();
        (total_cmds, run_writes, run_blocks, disk.blocks)
    };

    let (unbatched_cmds, unbatched_runs, _, _) = run_workload(1);
    let (batched_cmds, batched_runs, batched_run_blocks, blocks) = run_workload(64);

    assert_eq!(unbatched_runs, 0);
    assert!(batched_runs >= 1, "expected batched write_run calls, got 0");
    assert!(
        batched_run_blocks >= 4,
        "expected >= 4 contiguous metadata blocks written via write_run, got {}",
        batched_run_blocks
    );
    assert!(
        batched_cmds * 2 < unbatched_cmds,
        "expected dramatic write command reduction: batched={} vs unbatched={}",
        batched_cmds,
        unbatched_cmds
    );

    // Remount and verify every file survived intact.
    let mut backing = Backing::new(NBLOCKS, 128);
    let mut disk = CountingDisk::new(NBLOCKS, 64);
    disk.blocks = blocks;
    let mut fs = Fs::mount(disk, backing.mem()).unwrap();
    assert_audit_clean(&mut fs, NBLOCKS);
    for i in 0..160u64 {
        let path = format!("/docs/file_{:03}.txt", i);
        let st = fs.open(path.as_bytes()).unwrap();
        let mut got = vec![0u8; st.size as usize];
        assert_eq!(fs.read(st.id, 0, &mut got).unwrap(), 512);
        assert_eq!(got, pattern(i + 1, 512));
    }
}

#[test]
fn commit_inner_small_save_batches_metadata_writes() {
    const NBLOCKS: usize = 8192;
    let mut backing = Backing::new(NBLOCKS, 128);
    let mut fs = Fs::format(CountingDisk::new(NBLOCKS, 64), backing.mem()).unwrap();
    fs.mkdir(b"/work", 1).unwrap();
    // Populate a multi-level B+tree so a small save touches multiple tree nodes.
    for i in 0..250u64 {
        let path = format!("/work/item_{:03}", i);
        let id = fs.create(path.as_bytes(), i).unwrap();
        fs.write(id, 0, &pattern(i + 10, 256), i).unwrap();
    }
    fs.commit().unwrap();

    // Small save: create temp file, write 1 block, rename over existing file, commit.
    let tmp = fs.create(b"/work/item_042.tmp", 999).unwrap();
    let new_data = pattern(999, 4096);
    fs.write(tmp, 0, &new_data, 999).unwrap();
    fs.rename(b"/work/item_042.tmp", b"/work/item_042").unwrap();

    fs.device().reset_counters();
    fs.commit().unwrap();
    let d = fs.device();
    // Superblock is 1 single write; tree nodes should coalesce into write_run(s).
    assert!(d.run_writes >= 1, "small save should batch dirty tree nodes via write_run");
    assert!(
        d.total_write_cmds() <= 4,
        "small save should take <= 4 write commands total (got single={}, run={})",
        d.single_writes,
        d.run_writes
    );
    assert_eq!(d.flushes, 2, "must preserve 2-flush crash-consistency barrier");

    assert_audit_clean(&mut fs, NBLOCKS);
    let st = fs.open(b"/work/item_042").unwrap();
    let mut got = vec![0u8; 4096];
    assert_eq!(fs.read(st.id, 0, &mut got).unwrap(), 4096);
    assert_eq!(got, new_data);
}

#[test]
fn commit_inner_write_run_error_preserves_crash_consistency_and_poisons() {
    const NBLOCKS: usize = 4096;
    let mut backing = Backing::new(NBLOCKS, 64);
    let mut fs = Fs::format(CountingDisk::new(NBLOCKS, 32), backing.mem()).unwrap();
    let id0 = fs.create(b"/stable.txt", 1).unwrap();
    fs.write(id0, 0, b"before-crash", 1).unwrap();
    fs.commit().unwrap();
    let committed_gen = fs.statfs().generation;

    // Create enough files to dirty multiple contiguous metadata blocks.
    for i in 0..80u64 {
        let p = format!("/new_{:02}", i);
        let id = fs.create(p.as_bytes(), i).unwrap();
        fs.write(id, 0, b"payload", i).unwrap();
    }
    fs.device().reset_counters();
    fs.device().fail_on_run_write = Some(1);
    assert_eq!(fs.commit(), Err(Error::Io));
    // Must NOT have flushed or written a new superblock after the failed write_run.
    assert_eq!(fs.device().flushes, 0);
    assert_eq!(fs.statfs().generation, committed_gen);
    // Fs is poisoned until rollback.
    assert_eq!(fs.open(b"/stable.txt"), Err(Error::Poisoned));

    // Clear fault and rollback: previous committed state is 100% intact.
    fs.device().fail_on_run_write = None;
    fs.rollback().unwrap();
    assert_audit_clean(&mut fs, NBLOCKS);
    let st = fs.open(b"/stable.txt").unwrap();
    let mut buf = [0u8; 12];
    assert_eq!(fs.read(st.id, 0, &mut buf).unwrap(), 12);
    assert_eq!(&buf, b"before-crash");
    assert_eq!(fs.open(b"/new_00"), Err(Error::NotFound));
}

#[test]
fn commit_inner_all_dirty_cache_uses_stack_fallback_cleanly() {
    const NBLOCKS: usize = 4096;
    // Tiny 8-slot cache where all 8 slots become dirty simultaneously.
    let mut backing = Backing::new(NBLOCKS, 8);
    let mut fs = Fs::format(CountingDisk::new(NBLOCKS, 32), backing.mem()).unwrap();
    for i in 0..120u64 {
        let p = format!("/f_{:03}", i);
        let id = fs.create(p.as_bytes(), i).unwrap();
        fs.write(id, 0, &pattern(i + 5, 128), i).unwrap();
    }
    fs.device().reset_counters();
    fs.commit().unwrap();
    assert!(fs.device().run_writes >= 1, "expected write_run even with full-dirty cache");
    assert_audit_clean(&mut fs, NBLOCKS);
}

#[test]
fn world_epoch_fork_mutate_100_files_rollback_is_exact_and_audit_clean() {
    const NBLOCKS: usize = 8192;
    let mut backing = Backing::new(NBLOCKS, 128);
    let mut fs = Fs::format(CountingDisk::new(NBLOCKS, 64), backing.mem()).unwrap();
    fs.mkdir(b"/base", 1).unwrap();
    fs.mkdir(b"/tmp", 1).unwrap();

    // Create 50 baseline files.
    for i in 0..50u64 {
        let p = format!("/base/orig_{:02}.dat", i);
        let id = fs.create(p.as_bytes(), i).unwrap();
        fs.write(id, 0, &pattern(1000 + i, 2048 + (i as usize * 37)), i).unwrap();
    }
    fs.commit().unwrap();
    let free_before = fs.statfs().free;

    // Fork epoch: MUST perform ZERO disk I/O.
    fs.device().reset_counters();
    let h = fs.fork_epoch(1).unwrap();
    assert_eq!(h.name, 1);
    assert_eq!(fs.active_epochs(), 1);
    assert_eq!(fs.device().total_io_cmds(), 0, "fork_epoch must do zero disk I/O");

    // Mutate heavily: create 100 new files, overwrite 25 baseline, delete 15 baseline, rename 10 baseline.
    for i in 0..100u64 {
        let p = format!("/tmp/new_{:03}.dat", i);
        let id = fs.create(p.as_bytes(), 500 + i).unwrap();
        fs.write(id, 0, &pattern(5000 + i, 4096), 500 + i).unwrap();
    }
    for i in 0..25u64 {
        let p = format!("/base/orig_{:02}.dat", i);
        let st = fs.open(p.as_bytes()).unwrap();
        fs.truncate(st.id, 0, 600).unwrap();
        fs.write(st.id, 0, &pattern(9000 + i, 512), 600).unwrap();
    }
    for i in 25..40u64 {
        let p = format!("/base/orig_{:02}.dat", i);
        fs.remove_path(p.as_bytes()).unwrap();
    }
    for i in 40..50u64 {
        let from = format!("/base/orig_{:02}.dat", i);
        let to = format!("/tmp/renamed_{:02}.dat", i);
        fs.rename(from.as_bytes(), to.as_bytes()).unwrap();
    }

    // Rollback to epoch 1.
    fs.rollback_epoch(1).unwrap();
    assert_eq!(fs.active_epochs(), 0);
    assert_eq!(fs.statfs().free, free_before, "free blocks must be fully restored");
    assert_audit_clean(&mut fs, NBLOCKS);

    // Every baseline file must be intact with original bytes.
    for i in 0..50u64 {
        let p = format!("/base/orig_{:02}.dat", i);
        let want = pattern(1000 + i, 2048 + (i as usize * 37));
        let st = fs.open(p.as_bytes()).unwrap_or_else(|e| panic!("missing {}: {:?}", p, e));
        assert_eq!(st.size, want.len() as u64);
        let mut got = vec![0u8; want.len()];
        assert_eq!(fs.read(st.id, 0, &mut got).unwrap(), want.len());
        assert_eq!(got, want);
    }
    // Every new/renamed file must be gone.
    for i in 0..100u64 {
        let p = format!("/tmp/new_{:03}.dat", i);
        assert_eq!(fs.open(p.as_bytes()), Err(Error::NotFound));
    }
    for i in 40..50u64 {
        let p = format!("/tmp/renamed_{:02}.dat", i);
        assert_eq!(fs.open(p.as_bytes()), Err(Error::NotFound));
    }

    // Commit and remount to confirm on-disk consistency.
    fs.commit().unwrap();
    assert_audit_clean(&mut fs, NBLOCKS);
}

#[test]
fn world_epoch_fork_mutate_drop_commit_is_audit_clean() {
    const NBLOCKS: usize = 8192;
    let mut backing = Backing::new(NBLOCKS, 128);
    let mut fs = Fs::format(CountingDisk::new(NBLOCKS, 64), backing.mem()).unwrap();
    fs.mkdir(b"/d", 1).unwrap();
    for i in 0..30u64 {
        let p = format!("/d/f_{:02}", i);
        let id = fs.create(p.as_bytes(), i).unwrap();
        fs.write(id, 0, &pattern(100 + i, 4096), i).unwrap();
    }
    fs.commit().unwrap();

    fs.fork_epoch(42).unwrap();
    for i in 0..50u64 {
        let p = format!("/d/added_{:02}", i);
        let id = fs.create(p.as_bytes(), i).unwrap();
        fs.write(id, 0, &pattern(200 + i, 2048), i).unwrap();
    }
    for i in 0..15u64 {
        let p = format!("/d/f_{:02}", i);
        let st = fs.open(p.as_bytes()).unwrap();
        fs.write(st.id, 0, &pattern(300 + i, 4096), 99).unwrap();
    }
    for i in 15..25u64 {
        let p = format!("/d/f_{:02}", i);
        fs.remove_path(p.as_bytes()).unwrap();
    }

    fs.drop_epoch(42).unwrap();
    assert_eq!(fs.active_epochs(), 0);
    fs.commit().unwrap();
    assert_audit_clean(&mut fs, NBLOCKS);

    for i in 0..50u64 {
        let p = format!("/d/added_{:02}", i);
        let st = fs.open(p.as_bytes()).unwrap();
        let mut got = vec![0u8; 2048];
        assert_eq!(fs.read(st.id, 0, &mut got).unwrap(), 2048);
        assert_eq!(got, pattern(200 + i, 2048));
    }
    for i in 15..25u64 {
        let p = format!("/d/f_{:02}", i);
        assert_eq!(fs.open(p.as_bytes()), Err(Error::NotFound));
    }
}

#[test]
fn world_epoch_shared_blocks_k_ref_preserved_on_rollback_and_drop() {
    const NBLOCKS: usize = 4096;
    let mut backing = Backing::new(NBLOCKS, 64);
    let mut fs = Fs::format(CountingDisk::new(NBLOCKS, 32), backing.mem()).unwrap();
    let payload = pattern(777, 8 * BLOCK);
    let a = fs.create(b"/a.bin", 1).unwrap();
    fs.write(a, 0, &payload, 1).unwrap();
    let b = fs.create(b"/b.bin", 1).unwrap();
    fs.write(b, 0, &payload, 1).unwrap();
    let mut cmp_buf = vec![0u8; 2 * BLOCK];
    let shared = fs.share_unchanged(b, a, &mut cmp_buf).unwrap();
    assert_eq!(shared, 8);
    fs.commit().unwrap();
    assert_audit_clean(&mut fs, NBLOCKS);

    // Fork, delete BOTH shared files, then rollback: K_REF and data blocks must be intact.
    fs.fork_epoch(7).unwrap();
    fs.remove_path(b"/a.bin").unwrap();
    fs.remove_path(b"/b.bin").unwrap();
    fs.rollback_epoch(7).unwrap();
    assert_audit_clean(&mut fs, NBLOCKS);
    for path in [&b"/a.bin"[..], &b"/b.bin"[..]] {
        let st = fs.open(path).unwrap();
        let mut got = vec![0u8; payload.len()];
        assert_eq!(fs.read(st.id, 0, &mut got).unwrap(), payload.len());
        assert_eq!(got, payload);
    }

    // Fork, delete one shared file, drop epoch, commit: refcount drops cleanly, no leaks.
    fs.fork_epoch(8).unwrap();
    fs.remove_path(b"/a.bin").unwrap();
    fs.drop_epoch(8).unwrap();
    fs.commit().unwrap();
    assert_audit_clean(&mut fs, NBLOCKS);
    assert_eq!(fs.open(b"/a.bin"), Err(Error::NotFound));
    let st = fs.open(b"/b.bin").unwrap();
    let mut got = vec![0u8; payload.len()];
    assert_eq!(fs.read(st.id, 0, &mut got).unwrap(), payload.len());
    assert_eq!(got, payload);
}

#[test]
fn world_epoch_uncommitted_dirty_nodes_before_fork_survive_rollback() {
    const NBLOCKS: usize = 4096;
    let mut backing = Backing::new(NBLOCKS, 64);
    let mut fs = Fs::format(CountingDisk::new(NBLOCKS, 32), backing.mem()).unwrap();

    // Uncommitted edits sitting dirty in cache before fork_epoch.
    let pre = fs.create(b"/pre.txt", 1).unwrap();
    fs.write(pre, 0, b"uncommitted-before-fork", 1).unwrap();

    fs.device().reset_counters();
    fs.fork_epoch(9).unwrap();
    assert_eq!(fs.device().total_io_cmds(), 0);

    // Overwrite and add post-fork files.
    fs.write(pre, 0, b"mutated-after-fork!!!!!", 2).unwrap();
    let post = fs.create(b"/post.txt", 2).unwrap();
    fs.write(post, 0, b"ephemeral", 2).unwrap();

    fs.rollback_epoch(9).unwrap();
    let st = fs.open(b"/pre.txt").unwrap();
    let mut got = vec![0u8; st.size as usize];
    assert_eq!(fs.read(st.id, 0, &mut got).unwrap(), 23);
    assert_eq!(&got, b"uncommitted-before-fork");
    assert_eq!(fs.open(b"/post.txt"), Err(Error::NotFound));

    fs.commit().unwrap();
    assert_audit_clean(&mut fs, NBLOCKS);
}

#[test]
fn world_epoch_nested_stacked_epochs_and_out_of_order_drop() {
    const NBLOCKS: usize = 4096;
    let mut backing = Backing::new(NBLOCKS, 64);
    let mut fs = Fs::format(CountingDisk::new(NBLOCKS, 32), backing.mem()).unwrap();
    let id_a = fs.create(b"/a", 1).unwrap();
    fs.write(id_a, 0, b"alpha", 1).unwrap();
    fs.commit().unwrap();

    // 1) Nested rollback of inner epoch, then drop outer epoch.
    fs.fork_epoch(10).unwrap();
    let id_b = fs.create(b"/b", 2).unwrap();
    fs.write(id_b, 0, b"bravo", 2).unwrap();
    fs.fork_epoch(20).unwrap();
    let id_c = fs.create(b"/c", 3).unwrap();
    fs.write(id_c, 0, b"charlie", 3).unwrap();
    fs.remove_path(b"/a").unwrap();

    fs.rollback_epoch(20).unwrap();
    assert_eq!(fs.active_epochs(), 1);
    assert!(fs.open(b"/a").is_ok());
    assert!(fs.open(b"/b").is_ok());
    assert_eq!(fs.open(b"/c"), Err(Error::NotFound));
    fs.drop_epoch(10).unwrap();
    fs.commit().unwrap();
    assert_audit_clean(&mut fs, NBLOCKS);

    // 2) Rolling back outer epoch unwinds inner epoch deterministically.
    fs.fork_epoch(30).unwrap();
    fs.create(b"/d", 4).unwrap();
    fs.fork_epoch(40).unwrap();
    fs.create(b"/e", 5).unwrap();
    fs.rollback_epoch(30).unwrap();
    assert_eq!(fs.active_epochs(), 0);
    assert_eq!(fs.open(b"/d"), Err(Error::NotFound));
    assert_eq!(fs.open(b"/e"), Err(Error::NotFound));
    assert_audit_clean(&mut fs, NBLOCKS);

    // 3) Out-of-order drop of older epoch, then rollback of newer epoch.
    fs.fork_epoch(50).unwrap();
    let id_f = fs.create(b"/f", 6).unwrap();
    fs.write(id_f, 0, b"foxtrot", 6).unwrap();
    fs.fork_epoch(60).unwrap();
    let id_g = fs.create(b"/g", 7).unwrap();
    fs.write(id_g, 0, b"golf", 7).unwrap();
    fs.remove_path(b"/a").unwrap();

    fs.drop_epoch(50).unwrap();
    assert_eq!(fs.active_epochs(), 1);
    fs.rollback_epoch(60).unwrap();
    assert_eq!(fs.active_epochs(), 0);
    assert!(fs.open(b"/a").is_ok());
    assert!(fs.open(b"/f").is_ok());
    assert_eq!(fs.open(b"/g"), Err(Error::NotFound));
    fs.commit().unwrap();
    assert_audit_clean(&mut fs, NBLOCKS);
}

#[test]
fn world_epoch_error_paths() {
    const NBLOCKS: usize = 2048;
    let mut backing = Backing::new(NBLOCKS, 32);
    let mut fs = Fs::format(CountingDisk::new(NBLOCKS, 32), backing.mem()).unwrap();

    assert_eq!(fs.fork_epoch(0), Err(Error::Name));
    assert_eq!(fs.rollback_epoch(0), Err(Error::Name));
    assert_eq!(fs.drop_epoch(0), Err(Error::Name));
    assert_eq!(fs.rollback_epoch(1234), Err(Error::NotFound));
    assert_eq!(fs.drop_epoch(1234), Err(Error::NotFound));

    for i in 1..=(MAX_EPOCHS as u64) {
        fs.fork_epoch(i).unwrap();
    }
    assert_eq!(fs.active_epochs(), MAX_EPOCHS);
    assert_eq!(fs.fork_epoch(1), Err(Error::NoSpace));
    fs.drop_epoch(1).unwrap();
    assert_eq!(fs.fork_epoch(2), Err(Error::Exists));
    fs.fork_epoch(999).unwrap();
    assert_eq!(fs.active_epochs(), MAX_EPOCHS);
    fs.rollback_epoch(2).unwrap();
    assert_eq!(fs.active_epochs(), 0);
    assert_audit_clean(&mut fs, NBLOCKS);
}

#[test]
fn world_epoch_drop_evicts_stale_retained_cache_slots_before_reuse() {
    // Regression test for P0 #1: uncommitted dirty node -> fork_epoch -> CoW/drop ->
    // drop_epoch -> commit -> allocate/mutate many nodes (reusing freed metadata blocks).
    const NBLOCKS: usize = 1024;
    let mut backing = Backing::new(NBLOCKS, 64);
    let mut fs = Fs::format(CountingDisk::new(NBLOCKS, 32), backing.mem()).unwrap();

    // Create uncommitted dirty nodes in cache before forking.
    for i in 0..10u64 {
        let p = format!("/u_{:02}", i);
        let id = fs.create(p.as_bytes(), i).unwrap();
        fs.write(id, 0, b"pre-fork-uncommitted", i).unwrap();
    }
    fs.fork_epoch(1).unwrap();
    // Mutate and remove pre-fork entries so their dirty nodes are CoW'd / dropped and retained.
    for i in 0..10u64 {
        let p = format!("/u_{:02}", i);
        fs.remove_path(p.as_bytes()).unwrap();
    }
    fs.drop_epoch(1).unwrap();
    fs.commit().unwrap();
    assert_audit_clean(&mut fs, NBLOCKS);

    // Now allocate/mutate heavily across multiple commits to force metadata block reuse.
    for round in 0..10u64 {
        for i in 0..30u64 {
            let p = format!("/r{}_{:02}", round, i);
            let id = fs.create(p.as_bytes(), round).unwrap();
            fs.write(id, 0, &pattern(round * 100 + i, 512), round).unwrap();
        }
        fs.commit().unwrap();
        for i in 0..30u64 {
            let p = format!("/r{}_{:02}", round, i);
            fs.remove_path(p.as_bytes()).unwrap();
        }
        fs.commit().unwrap();
    }
    assert_audit_clean(&mut fs, NBLOCKS);
}

#[test]
fn world_epoch_commit_during_active_epoch_then_rollback_rebuilds_k_map() {
    // Regression test for P0 #2: uncommitted /pre write -> fork_epoch -> commit ->
    // rollback_epoch -> commit -> verify_map() + remount + read /pre intact.
    const NBLOCKS: usize = 4096;
    let mut backing = Backing::new(NBLOCKS, 64);
    let mut fs = Fs::format(CountingDisk::new(NBLOCKS, 32), backing.mem()).unwrap();

    let pre = fs.create(b"/pre", 1).unwrap();
    let want = pattern(12345, 8192);
    fs.write(pre, 0, &want, 1).unwrap();

    fs.fork_epoch(1).unwrap();
    let post = fs.create(b"/post", 2).unwrap();
    fs.write(post, 0, &pattern(99999, 8192), 2).unwrap();
    fs.remove_path(b"/pre").unwrap();
    // Commit while epoch 1 is active.
    fs.commit().unwrap();

    // Now rollback to epoch 1 and commit the restored state.
    fs.rollback_epoch(1).unwrap();
    fs.commit().unwrap();
    assert_audit_clean(&mut fs, NBLOCKS);

    // Remount and verify /pre is intact, /post is gone, and audit is clean.
    let (disk, _) = fs.into_parts();
    let mut backing2 = Backing::new(NBLOCKS, 64);
    let mut fs2 = Fs::mount(disk, backing2.mem()).unwrap();
    assert_audit_clean(&mut fs2, NBLOCKS);
    assert_eq!(fs2.open(b"/post"), Err(Error::NotFound));
    let st = fs2.open(b"/pre").unwrap();
    let mut got = vec![0u8; want.len()];
    assert_eq!(fs2.read(st.id, 0, &mut got).unwrap(), want.len());
    assert_eq!(got, want);
}

#[test]
fn world_epoch_commit_while_retained_omits_flag_map_so_remount_has_zero_leaks() {
    // Regression test for P1 #3: commit() while retain_len > 0 omits FLAG_MAP so
    // a crash/remount walks the live tree and reports audit.leaked == 0.
    const NBLOCKS: usize = 4096;
    let mut backing = Backing::new(NBLOCKS, 64);
    let mut fs = Fs::format(CountingDisk::new(NBLOCKS, 32), backing.mem()).unwrap();

    let id = fs.create(b"/victim", 1).unwrap();
    fs.write(id, 0, &pattern(77, 4 * BLOCK), 1).unwrap();
    fs.commit().unwrap();

    fs.fork_epoch(1).unwrap();
    fs.remove_path(b"/victim").unwrap();
    // Commit while epoch 1 still pins /victim's old blocks in retain_log.
    fs.commit().unwrap();

    // Simulate power-cut / remount directly from disk (ephemeral epochs vanish).
    let (disk, _) = fs.into_parts();
    let mut backing2 = Backing::new(NBLOCKS, 64);
    let mut fs2 = Fs::mount(disk, backing2.mem()).unwrap();
    assert_eq!(fs2.open(b"/victim"), Err(Error::NotFound));
    assert_audit_clean(&mut fs2, NBLOCKS);
}

#[test]
fn world_epoch_drop_after_commit_marks_changed_reclaims_pending_and_restores_flag_map() {
    // Regression test for R2 P1: fork -> remove_path -> commit -> drop_epoch -> commit
    // must NOT early-return as a no-op; it must reclaim pending blocks and restore FLAG_MAP.
    const NBLOCKS: usize = 4096;
    let mut backing = Backing::new(NBLOCKS, 64);
    let mut fs = Fs::format(CountingDisk::new(NBLOCKS, 32), backing.mem()).unwrap();
    let free_empty = fs.statfs().free;

    let id = fs.create(b"/ephemeral", 1).unwrap();
    fs.write(id, 0, &pattern(88, 8 * BLOCK), 1).unwrap();
    fs.commit().unwrap();
    assert!(fs.statfs().free < free_empty);

    fs.fork_epoch(1).unwrap();
    fs.remove_path(b"/ephemeral").unwrap();
    // Commit while epoch 1 still pins /ephemeral's blocks (clears `changed`, omits FLAG_MAP).
    fs.commit().unwrap();
    let gen_before_drop = fs.statfs().generation;

    // Dropping epoch 1 releases retained blocks into pending and marks `changed = true`.
    fs.drop_epoch(1).unwrap();
    assert!(fs.has_changes(), "drop_epoch releasing retained blocks must set has_changes()");
    fs.commit().unwrap();
    assert_eq!(fs.statfs().generation, gen_before_drop + 1, "commit after drop_epoch must advance generation");
    assert_eq!(fs.statfs().free, free_empty, "all blocks from /ephemeral must be reclaimed");
    assert_audit_clean(&mut fs, NBLOCKS);

    // Remount: FLAG_MAP is restored, so mount loads from saved map (scrubbed() == false) with 0 leaks.
    let (disk, _) = fs.into_parts();
    let mut backing2 = Backing::new(NBLOCKS, 64);
    let mut fs2 = Fs::mount(disk, backing2.mem()).unwrap();
    assert!(!fs2.scrubbed(), "FLAG_MAP should be restored on disk so mount uses saved map");
    assert_eq!(fs2.statfs().free, free_empty);
    assert_audit_clean(&mut fs2, NBLOCKS);
}

#[test]
fn world_epoch_seq_resets_and_fs_size_is_compact() {
    // Regression test for P2 #4: repeated fork/drop cycles reset epoch_seq cleanly,
    // and size_of::<Fs>() stays compact for small no_std stacks.
    let fs_bytes = core::mem::size_of::<Fs<'_, CountingDisk>>();
    println!("[sexfs.size] size_of::<Fs>()={} bytes", fs_bytes);
    assert!(
        fs_bytes <= 16 * 1024,
        "size_of::<Fs>()={} bytes exceeds 16 KiB stack budget",
        fs_bytes
    );

    const NBLOCKS: usize = 2048;
    let mut backing = Backing::new(NBLOCKS, 32);
    let mut fs = Fs::format(CountingDisk::new(NBLOCKS, 32), backing.mem()).unwrap();
    for i in 1..=200u64 {
        fs.fork_epoch(i).unwrap();
        if i % 2 == 0 {
            fs.rollback_epoch(i).unwrap();
        } else {
            fs.drop_epoch(i).unwrap();
        }
        assert_eq!(fs.active_epochs(), 0);
    }
    assert_audit_clean(&mut fs, NBLOCKS);
}

#[test]
fn bench_world_epoch_fork_and_rollback_under_50us() {
    const NBLOCKS: usize = 8192;
    const ITERS: usize = 1000;
    let mut backing = Backing::new(NBLOCKS, 128);
    let mut fs = Fs::format(CountingDisk::new(NBLOCKS, 64), backing.mem()).unwrap();
    fs.mkdir(b"/bench", 1).unwrap();
    for i in 0..64u64 {
        let p = format!("/bench/f_{:02}", i);
        let id = fs.create(p.as_bytes(), i).unwrap();
        fs.write(id, 0, &pattern(i + 1, 1024), i).unwrap();
    }
    fs.commit().unwrap();

    // Warmup
    for i in 1..=32u64 {
        let h = fs.fork_epoch(black_box(i)).unwrap();
        black_box(h);
        fs.rollback_epoch(black_box(i)).unwrap();
    }

    let mut fork_ns = Vec::with_capacity(ITERS);
    let mut rollback_ns = Vec::with_capacity(ITERS);
    let mut roundtrip_ns = Vec::with_capacity(ITERS);
    for i in 1..=(ITERS as u64) {
        let t0 = Instant::now();
        let h = fs.fork_epoch(black_box(i)).unwrap();
        let t1 = Instant::now();
        black_box(h);
        fs.rollback_epoch(black_box(i)).unwrap();
        let t2 = Instant::now();
        fork_ns.push(t1.duration_since(t0).as_nanos() as u64);
        rollback_ns.push(t2.duration_since(t1).as_nanos() as u64);
        roundtrip_ns.push(t2.duration_since(t0).as_nanos() as u64);
    }

    // Also measure fork + 1 file create/write + rollback.
    let mut mut_rollback_ns = Vec::with_capacity(ITERS);
    for i in 1..=(ITERS as u64) {
        let h = fs.fork_epoch(black_box(i)).unwrap();
        black_box(h);
        let id = fs.create(b"/bench/speculative", i).unwrap();
        fs.write(id, 0, b"speculative-world-state", i).unwrap();
        let t0 = Instant::now();
        fs.rollback_epoch(black_box(i)).unwrap();
        let t1 = Instant::now();
        mut_rollback_ns.push(t1.duration_since(t0).as_nanos() as u64);
    }

    let stats = |v: &mut Vec<u64>| -> (f64, f64, f64) {
        v.sort_unstable();
        let min_us = v[0] as f64 / 1000.0;
        let p50_us = v[v.len() / 2] as f64 / 1000.0;
        let p99_us = v[(v.len() * 99) / 100] as f64 / 1000.0;
        (min_us, p50_us, p99_us)
    };
    let (f_min, f_p50, f_p99) = stats(&mut fork_ns);
    let (r_min, r_p50, r_p99) = stats(&mut rollback_ns);
    let (rt_min, rt_p50, rt_p99) = stats(&mut roundtrip_ns);
    let (mr_min, mr_p50, mr_p99) = stats(&mut mut_rollback_ns);

    println!(
        "[sexfs.bench.epoch] fork_us(min/p50/p99)={:.3}/{:.3}/{:.3} rollback_us={:.3}/{:.3}/{:.3} roundtrip_us={:.3}/{:.3}/{:.3} mutated_rollback_us={:.3}/{:.3}/{:.3}",
        f_min, f_p50, f_p99, r_min, r_p50, r_p99, rt_min, rt_p50, rt_p99, mr_min, mr_p50, mr_p99
    );

    assert_audit_clean(&mut fs, NBLOCKS);
    #[cfg(not(debug_assertions))]
    {
        assert!(rt_p99 < 50.0, "fork+rollback p99 {:.3} us exceeded 50 us budget", rt_p99);
        assert!(mr_p99 < 50.0, "mutated rollback p99 {:.3} us exceeded 50 us budget", mr_p99);
    }
}
