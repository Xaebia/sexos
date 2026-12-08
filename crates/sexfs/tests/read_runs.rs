//! Large reads stay large: a file read in big requests reaches the device in big
//! commands, also when appends left one unused block here and there, and the tree is
//! walked once per leaf, not once per 4 KiB block.
use sexfs::{Device, Fs, Memory, Slot, BLOCK};
use std::cell::Cell;
use std::rc::Rc;

#[derive(Default)]
struct Counts { data_calls: Cell<u64>, data_blocks: Cell<u64>, tree_reads: Cell<u64>, tree_blocks: Cell<u64>, tree_runs: Cell<u64>, fail_runs: Cell<bool>, corrupt_runs: Cell<bool> }
struct Disk { blocks: Vec<[u8; BLOCK]>, counts: Rc<Counts>, keep: bool, held: Option<(u64, usize)> }
impl Device for Disk {
    fn blocks(&self) -> u64 { self.blocks.len() as u64 }
    fn read(&mut self, b: u64, out: &mut [u8; BLOCK]) -> Result<(), ()> {
        self.counts.tree_reads.set(self.counts.tree_reads.get() + 1);
        self.counts.tree_blocks.set(self.counts.tree_blocks.get() + 1);
        *out = self.blocks[b as usize];
        Ok(())
    }
    fn read_run(&mut self, first: u64, out: &mut [u8]) -> Result<(), ()> {
        let n = out.len() / BLOCK;
        self.counts.tree_reads.set(self.counts.tree_reads.get() + 1);
        self.counts.tree_blocks.set(self.counts.tree_blocks.get() + n as u64);
        self.counts.tree_runs.set(self.counts.tree_runs.get() + 1);
        if self.counts.fail_runs.get() { return Err(()); }
        for (dst, src) in out.chunks_exact_mut(BLOCK).zip(&self.blocks[first as usize..first as usize + n]) {
            dst.copy_from_slice(src);
            if self.counts.corrupt_runs.get() { dst[0] ^= 1; }
        }
        Ok(())
    }
    fn write(&mut self, b: u64, d: &[u8; BLOCK]) -> Result<(), ()> { self.held = None; self.blocks[b as usize] = *d; Ok(()) }
    // As Files does: a long sequential read is kept and serves the next requests.
    fn holds(&self, first: u64, n: usize) -> bool {
        self.held.is_some_and(|(at, len)| first >= at && first + n as u64 <= at + len as u64)
    }
    fn read_data_ahead(&mut self, first: u64, out: &mut [u8], ahead: usize) -> Result<(), ()> {
        if !self.keep { return self.read_data_run(first, out); }
        let n = out.len() / BLOCK;
        if !self.holds(first, n) {
            let c = &self.counts;
            c.data_calls.set(c.data_calls.get() + 1);
            c.data_blocks.set(c.data_blocks.get() + (n + ahead) as u64);
            self.held = Some((first, (n + ahead).min(1024)));
        }
        for (i, b) in out.chunks_mut(BLOCK).enumerate() { b.copy_from_slice(&self.blocks[first as usize + i]); }
        Ok(())
    }
    fn flush(&mut self) -> Result<(), ()> { Ok(()) }
    fn run_blocks(&self) -> usize { 1024 }
    fn read_data(&mut self, b: u64, out: &mut [u8; BLOCK]) -> Result<(), ()> { self.read_data_run(b, out) }
    fn read_data_run(&mut self, first: u64, out: &mut [u8]) -> Result<(), ()> {
        if self.holds(first, out.len() / BLOCK) {
            for (i, b) in out.chunks_mut(BLOCK).enumerate() { b.copy_from_slice(&self.blocks[first as usize + i]); }
            return Ok(());
        }
        let c = &self.counts;
        c.data_calls.set(c.data_calls.get() + 1);
        c.data_blocks.set(c.data_blocks.get() + (out.len() / BLOCK) as u64);
        for (i, b) in out.chunks_mut(BLOCK).enumerate() { b.copy_from_slice(&self.blocks[first as usize + i]); }
        Ok(())
    }
    // One command for the span, gaps and all, as Files does.
    fn read_data_gather(&mut self, first: u64, at: &[u16], out: &mut [u8]) -> Result<(), ()> {
        let c = &self.counts;
        c.data_calls.set(c.data_calls.get() + 1);
        c.data_blocks.set(c.data_blocks.get() + *at.last().unwrap() as u64 + 1);
        for (k, a) in at.iter().enumerate() { out[k * BLOCK..(k + 1) * BLOCK].copy_from_slice(&self.blocks[first as usize + *a as usize]); }
        Ok(())
    }
}

fn read_back(append: usize, commit_each: bool, backwards: bool) -> (Rc<Counts>, u64) {
    read_back_with(append, commit_each, backwards, false, 256 * 1024)
}

fn read_back_with(append: usize, commit_each: bool, backwards: bool, keep: bool, request: usize) -> (Rc<Counts>, u64) {
    let counts = Rc::new(Counts::default());
    let disk = Disk { blocks: vec![[0; BLOCK]; 16384], counts: counts.clone(), keep, held: None };
    let (mut cache, mut slots) = (vec![[0; BLOCK]; 256], vec![Slot::EMPTY; 256]);
    let (mut used, mut pending, mut scratch) = (vec![0u64; 512], vec![0u64; 512], [0; BLOCK]);
    let memory = Memory { cache: &mut cache, slots: &mut slots, used: &mut used, pending: &mut pending, scratch: &mut scratch };
    let mut fs = Fs::format(disk, memory).unwrap();
    let id = fs.create(b"/model", 0).unwrap();
    const SIZE: u64 = 32 << 20;
    let piece: Vec<u8> = (0..append).map(|i| (i * 7 + 3) as u8).collect();
    let mut at = 0u64;
    while at < SIZE {
        let n = (piece.len() as u64).min(SIZE - at) as usize;
        assert_eq!(fs.write(id, at, &piece[..n], 0).unwrap(), n);
        if commit_each { fs.commit().unwrap(); }
        at += n as u64;
    }
    fs.commit().unwrap();
    counts.data_calls.set(0); counts.data_blocks.set(0); counts.tree_reads.set(0);
    let mut out = vec![0u8; request];
    let requests = SIZE / out.len() as u64;
    for r in 0..requests {
        let at = if backwards { (requests - 1 - r) * out.len() as u64 } else { r * out.len() as u64 };
        let n = fs.read(id, at, &mut out).unwrap();
        assert_eq!(n, out.len());
        for (i, b) in out[..n].iter().enumerate() {
            let pos = (at as usize + i) % append;
            assert_eq!(*b, (pos * 7 + 3) as u8, "byte {}", at as usize + i);
        }
    }
    (counts, SIZE.div_ceil(request as u64))
}

#[test]
fn a_device_that_keeps_readahead_gets_4_mib_commands() {
    // Files' request size (sex_pdx::fs::IO_MAX, 240 KiB): the sequential reader's long
    // reads stay in the block buffer, so 32 MiB takes about one command per 4 MiB.
    let (c, requests) = read_back_with(1 << 20, false, false, true, 240 * 1024);
    assert!(c.data_calls.get() <= 32 / 4 + 3, "{} device reads for {} requests", c.data_calls.get(), requests);
}

#[test]
fn whole_block_appends_read_in_one_command_per_request() {
    let (c, requests) = read_back(1 << 20, false, false);
    assert!(c.data_calls.get() <= requests + 2, "{} device reads for {} requests", c.data_calls.get(), requests);
}

#[test]
fn network_sized_appends_lay_the_file_out_side_by_side() {
    // 1,460 bytes at a time, as a download writes. The partial last block is rewritten
    // in place while no commit holds it, so nothing is left between a file's blocks.
    let (c, requests) = read_back(1460, false, false);
    assert!(c.data_calls.get() <= requests + 2, "{} device reads for {} requests", c.data_calls.get(), requests);
    assert!(c.data_blocks.get() <= (32 << 20) / BLOCK as u64 + 8, "{} blocks read", c.data_blocks.get());
}

#[test]
fn a_file_with_a_gap_after_every_append_still_reads_in_one_command_per_request() {
    // A commit after every 10,000-byte append: each commit's partial block is copied, so
    // a gap follows every few blocks. Reads out of order take the span in one command.
    let (c, requests) = read_back(10_000, true, true);
    assert!(c.data_calls.get() <= requests + 2, "{} device reads for {} requests", c.data_calls.get(), requests);
    // The unused blocks read across stay under one per block kept.
    assert!(c.data_blocks.get() <= (32 << 20) / BLOCK as u64 * 2, "{} blocks read", c.data_blocks.get());
}

#[test]
fn a_download_into_scattered_free_space_still_lands_side_by_side() {
    // An old file was written one block in three and removed: the free space near the
    // cursor is one-block holes. A new file streamed in small appends must not fill them.
    let counts = Rc::new(Counts::default());
    let disk = Disk { blocks: vec![[0; BLOCK]; 32768], counts: counts.clone(), keep: false, held: None };
    let (mut cache, mut slots) = (vec![[0; BLOCK]; 256], vec![Slot::EMPTY; 256]);
    let (mut used, mut pending, mut scratch) = (vec![0u64; 512], vec![0u64; 512], [0; BLOCK]);
    let memory = Memory { cache: &mut cache, slots: &mut slots, used: &mut used, pending: &mut pending, scratch: &mut scratch };
    let mut fs = Fs::format(disk, memory).unwrap();
    let (a, b) = (fs.create(b"/a", 0).unwrap(), fs.create(b"/b", 0).unwrap());
    let block = [5u8; BLOCK];
    for i in 0..3000u64 {
        fs.write(a, i * BLOCK as u64, &block, 0).unwrap();
        fs.write(b, i * BLOCK as u64, &block, 0).unwrap();
        fs.write(b, (i + 1) * BLOCK as u64 - 1, &[6], 0).unwrap();
        fs.commit().unwrap();
    }
    fs.remove_path(b"/a").unwrap();
    fs.commit().unwrap();
    let id = fs.create(b"/model", 0).unwrap();
    let piece = [9u8; 1460];
    for i in 0..(8 << 20) / 1460u64 { fs.write(id, i * 1460, &piece, 0).unwrap(); }
    fs.commit().unwrap();
    counts.data_calls.set(0);
    let mut out = vec![0u8; 256 * 1024];
    for r in 0..((8 << 20) / out.len() as u64) - 1 { assert_eq!(fs.read(id, r * out.len() as u64, &mut out).unwrap(), out.len()); }
    assert!(counts.data_calls.get() <= 40, "{} device reads for 31 requests", counts.data_calls.get());
}

#[test]
fn checksum_matches_what_programs_check() {
    // sex_pdx::fs::block_sum pins the same value (crates/sex-pdx/tests/direct_read.rs).
    let block: Vec<u8> = (0..4096u32).map(|i| (i.wrapping_mul(31).wrapping_add(7) & 0xFF) as u8).collect();
    assert_eq!(sexfs::checksum(&block), 0x9f7b_91ad_31f9_c688);
}

#[test]
fn block_map_names_each_block_and_its_checksum() {
    let counts = Rc::new(Counts::default());
    let disk = Disk { blocks: vec![[0; BLOCK]; 16384], counts: counts.clone(), keep: false, held: None };
    let (mut cache, mut slots) = (vec![[0; BLOCK]; 256], vec![Slot::EMPTY; 256]);
    let (mut used, mut pending, mut scratch) = (vec![0u64; 512], vec![0u64; 512], [0; BLOCK]);
    let memory = Memory { cache: &mut cache, slots: &mut slots, used: &mut used, pending: &mut pending, scratch: &mut scratch };
    let mut fs = Fs::format(disk, memory).unwrap();
    let id = fs.create(b"/model", 0).unwrap();
    // A download's appends, a commit now and then: blocks not all side by side.
    let piece: Vec<u8> = (0..1460usize).map(|i| (i * 13 + 1) as u8).collect();
    let size = 6 << 20;
    let mut at = 0usize;
    while at < size {
        let n = piece.len().min(size - at);
        fs.write(id, at as u64, &piece[..n], 0).unwrap();
        if at % (64 * 1460) == 0 { fs.commit().unwrap(); }
        at += n;
    }
    fs.commit().unwrap();
    let mut map = vec![(0u64, 0u64); 1000];
    let n = fs.block_map(id, 10, &mut map).unwrap();
    assert_eq!(n, 1000);
    let mut want = vec![0u8; BLOCK];
    for (k, (block, sum)) in map.iter().enumerate() {
        assert_eq!(fs.read(id, ((10 + k) * BLOCK) as u64, &mut want).unwrap(), BLOCK);
        let disk = &fs.device().blocks[*block as usize];
        assert_eq!(&disk[..], &want[..], "block {}", 10 + k);
        assert_eq!(sexfs::checksum(disk), *sum);
    }
    // Past the end: only the blocks that exist.
    let last = (size / BLOCK) as u64;
    assert_eq!(fs.block_map(id, last - 2, &mut map).unwrap(), 2);
}

#[test]
fn cold_direct_map_groups_nearby_leaves_and_retries_a_failed_prefetch() {
    let counts = Rc::new(Counts::default());
    let disk = Disk { blocks: vec![[0; BLOCK]; 16384], counts: counts.clone(), keep: false, held: None };
    let (mut cache, mut slots) = (vec![[0; BLOCK]; 32], vec![Slot::EMPTY; 32]);
    let (mut used, mut pending, mut scratch) = (vec![0u64; 512], vec![0u64; 512], [0; BLOCK]);
    let memory = Memory { cache: &mut cache, slots: &mut slots, used: &mut used, pending: &mut pending, scratch: &mut scratch };
    let mut fs = Fs::format(disk, memory).unwrap();
    let id = fs.create(b"/model", 0).unwrap();
    const BLOCKS: usize = 8192;
    let piece = vec![13u8; 256 * BLOCK];
    for first in (0..BLOCKS).step_by(256) {
        fs.write(id, (first * BLOCK) as u64, &piece, 0).unwrap();
    }
    // Leave an actual hole after the model.
    fs.write(id, ((BLOCKS + 1) * BLOCK) as u64, &[42], 0).unwrap();
    fs.commit().unwrap();
    let mut expected = vec![(0, 0); BLOCKS + 2];
    let mut actual = expected.clone();
    let mut buffer = vec![0; 128 << 10];
    fn remount<'a>(fs: Fs<'a, Disk>, counts: &Counts) -> Fs<'a, Disk> {
        let (disk, memory) = fs.into_parts();
        let fs = Fs::mount(disk, memory).unwrap();
        counts.tree_reads.set(0);
        counts.tree_blocks.set(0);
        counts.tree_runs.set(0);
        fs
    }

    fs = remount(fs, &counts);
    assert_eq!(fs.block_map(id, 0, &mut expected).unwrap(), BLOCKS);
    let baseline = counts.tree_reads.get();
    fs = remount(fs, &counts);
    assert_eq!(fs.block_map_with_scratch(id, 0, &mut actual, &mut buffer).unwrap(), BLOCKS);
    assert_eq!(actual, expected);
    let (calls, blocks) = (counts.tree_reads.get(), counts.tree_blocks.get());
    eprintln!("cold 32 MiB map: {baseline} individual calls, {calls} grouped calls ({blocks} metadata blocks)");
    assert!(calls * 3 < baseline, "{calls} grouped calls, {baseline} individual");
    assert!(blocks <= baseline * 2, "{blocks} metadata blocks for {baseline} individual reads");

    fs = remount(fs, &counts);
    counts.fail_runs.set(true);
    actual.fill((0, 0));
    assert_eq!(fs.block_map_with_scratch(id, 0, &mut actual, &mut buffer).unwrap(), BLOCKS);
    assert_eq!(actual, expected);
    assert_eq!(counts.tree_runs.get(), 1);
    counts.fail_runs.set(false);

    counts.tree_runs.set(0);
    fs.write(id, (777 * BLOCK) as u64, &[99; BLOCK], 1).unwrap();
    fs.block_map_with_scratch(id, 0, &mut actual, &mut buffer).unwrap();
    assert_eq!(counts.tree_runs.get(), 0);
    assert_eq!(actual[777].1, sexfs::checksum(&[99; BLOCK]));
    fs.commit().unwrap();

    fs = remount(fs, &counts);
    counts.corrupt_runs.set(true);
    assert_eq!(fs.block_map_with_scratch(id, 0, &mut actual, &mut buffer), Err(sexfs::Error::Corrupt));
}

#[test]
fn mount_tree_walk_batches_metadata_reads_and_preserves_integrity() {
    struct SingleBlockDisk {
        blocks: Vec<[u8; BLOCK]>,
        reads: Rc<Cell<u64>>,
    }
    impl Device for SingleBlockDisk {
        fn blocks(&self) -> u64 { self.blocks.len() as u64 }
        fn read(&mut self, b: u64, out: &mut [u8; BLOCK]) -> Result<(), ()> {
            self.reads.set(self.reads.get() + 1);
            *out = self.blocks[b as usize];
            Ok(())
        }
        fn write(&mut self, b: u64, d: &[u8; BLOCK]) -> Result<(), ()> {
            self.blocks[b as usize] = *d;
            Ok(())
        }
        fn flush(&mut self) -> Result<(), ()> { Ok(()) }
        fn run_blocks(&self) -> usize { 1 }
    }

    // Build a 3-level tree with hundreds of leaves across multiple commits.
    let counts = Rc::new(Counts::default());
    let disk = Disk { blocks: vec![[0; BLOCK]; 32768], counts: counts.clone(), keep: false, held: None };
    let (mut cache, mut slots) = (vec![[0; BLOCK]; 1024], vec![Slot::EMPTY; 1024]);
    let (mut used, mut pending, mut scratch) = (vec![0u64; 512], vec![0u64; 512], [0; BLOCK]);
    let memory = Memory { cache: &mut cache, slots: &mut slots, used: &mut used, pending: &mut pending, scratch: &mut scratch };
    let mut fs = Fs::format(disk, memory).unwrap();
    let payload = [0xA5u8; BLOCK];
    for f in 0..2500u32 {
        let name = format!("/file_with_long_name_for_many_leaves_{f:05}");
        let id = fs.create(name.as_bytes(), f as u64).unwrap();
        // Sparse 2-block writes (separated by a hole) create distinct K_EXT records per file.
        fs.write(id, 0, &payload, f as u64).unwrap();
        fs.write(id, 2 * BLOCK as u64, &payload, f as u64).unwrap();
        if f % 250 == 249 {
            fs.commit().unwrap();
        }
    }
    fs.commit().unwrap();

    // Force a full tree walk on mount (as format=1 or a format=2 volume without FLAG_MAP does):
    // clear superblock flags (offset 48) and recompute the superblock checksum (offset 56).
    let (mut disk, _) = fs.into_parts();
    for sb in 0..2usize {
        if u64::from_le_bytes(disk.blocks[sb][0..8].try_into().unwrap()) == 0x3142_5346_5845_53 {
            disk.blocks[sb][48..56].copy_from_slice(&0u64.to_le_bytes());
            let sum = sexfs::checksum(&disk.blocks[sb][..56]);
            disk.blocks[sb][56..64].copy_from_slice(&sum.to_le_bytes());
        }
    }
    let image = disk.blocks.clone();

    // 1. Baseline: mount with run_blocks() == 1 (1 block per device read).
    let single_reads = Rc::new(Cell::new(0u64));
    let (mut c1, mut s1) = (vec![[0; BLOCK]; 1024], vec![Slot::EMPTY; 1024]);
    let (mut u1, mut p1, mut sc1) = (vec![0u64; 512], vec![0u64; 512], [0; BLOCK]);
    let mem1 = Memory { cache: &mut c1, slots: &mut s1, used: &mut u1, pending: &mut p1, scratch: &mut sc1 };
    let mut single_fs = Fs::mount(
        SingleBlockDisk { blocks: image.clone(), reads: single_reads.clone() },
        mem1,
    ).unwrap();
    let single_stat = single_fs.statfs();
    let single_misplaced = single_fs.misplaced();
    let mut single_audit_buf = vec![0u8; image.len()];
    let single_audit = single_fs.audit(&mut single_audit_buf).unwrap();
    let single_calls = single_reads.get();

    // 2. Batched: mount with run_blocks() == 1024 (matching sexfiles 4 MiB DMA window).
    let batch_counts = Rc::new(Counts::default());
    let (mut c2, mut s2) = (vec![[0; BLOCK]; 1024], vec![Slot::EMPTY; 1024]);
    let (mut u2, mut p2, mut sc2) = (vec![0u64; 512], vec![0u64; 512], [0; BLOCK]);
    let mem2 = Memory { cache: &mut c2, slots: &mut s2, used: &mut u2, pending: &mut p2, scratch: &mut sc2 };
    let mut batched_fs = Fs::mount(
        Disk { blocks: image.clone(), counts: batch_counts.clone(), keep: false, held: None },
        mem2,
    ).unwrap();
    let batched_calls = batch_counts.tree_reads.get();
    let batched_runs = batch_counts.tree_runs.get();
    let batched_stat = batched_fs.statfs();
    let batched_misplaced = batched_fs.misplaced();
    let mut batched_audit_buf = vec![0u8; image.len()];
    let batched_audit = batched_fs.audit(&mut batched_audit_buf).unwrap();

    eprintln!(
        "mount walk_mark: single={single_calls} reads, batched={batched_calls} reads ({batched_runs} runs)"
    );
    assert_eq!(batched_stat, single_stat);
    assert_eq!(batched_misplaced, single_misplaced);
    assert_eq!(batched_audit.nodes, single_audit.nodes);
    assert_eq!(batched_audit.data, single_audit.data);
    assert_eq!(batched_audit.leaked, 0);
    assert_eq!(batched_audit.missing, 0);
    assert_eq!(batched_audit.bad_counts, 0);
    assert_eq!(batched_audit.double, 0);
    assert_eq!(batched_audit_buf, single_audit_buf);
    assert!(batched_runs >= 1, "expected batched read_run calls during walk_mark");
    assert!(
        batched_calls * 10 < single_calls,
        "expected >10x reduction in mount reads: batched={batched_calls}, single={single_calls}"
    );

    // 3. Fallback safety: if read_run fails (e.g. unreadable speculative gap block), mount still succeeds.
    let fail_counts = Rc::new(Counts::default());
    fail_counts.fail_runs.set(true);
    let (mut c3, mut s3) = (vec![[0; BLOCK]; 1024], vec![Slot::EMPTY; 1024]);
    let (mut u3, mut p3, mut sc3) = (vec![0u64; 512], vec![0u64; 512], [0; BLOCK]);
    let mem3 = Memory { cache: &mut c3, slots: &mut s3, used: &mut u3, pending: &mut p3, scratch: &mut sc3 };
    let fallback_fs = Fs::mount(
        Disk { blocks: image.clone(), counts: fail_counts.clone(), keep: false, held: None },
        mem3,
    ).unwrap();
    assert_eq!(fallback_fs.statfs(), single_stat);

    // 4. Integrity: corrupting a real tree leaf is still caught as Error::Corrupt.
    let mut bad_image = image;
    // Find a valid tree leaf block (magic "SXN1" = 0x314E_5853, level == 0) and corrupt its checksum.
    let leaf_idx = (2..bad_image.len())
        .find(|&b| {
            u32::from_le_bytes(bad_image[b][0..4].try_into().unwrap()) == 0x314E_5853
                && bad_image[b][4] == 0
                && single_audit_buf[b] != 0
        })
        .expect("at least one live leaf");
    bad_image[leaf_idx][24] ^= 0xFF;
    let corrupt_counts = Rc::new(Counts::default());
    let (mut c4, mut s4) = (vec![[0; BLOCK]; 1024], vec![Slot::EMPTY; 1024]);
    let (mut u4, mut p4, mut sc4) = (vec![0u64; 512], vec![0u64; 512], [0; BLOCK]);
    let mem4 = Memory { cache: &mut c4, slots: &mut s4, used: &mut u4, pending: &mut p4, scratch: &mut sc4 };
    assert_eq!(
        Fs::mount(
            Disk { blocks: bad_image, counts: corrupt_counts, keep: false, held: None },
            mem4,
        )
        .err(),
        Some(sexfs::Error::Corrupt)
    );
}
