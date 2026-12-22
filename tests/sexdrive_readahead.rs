// SPDX-License-Identifier: GPL-3.0-only
// Host tests for SexDrive's bounded 64 KiB sequential NVMe read-ahead prefetcher:
// sequential hit rate, command reduction, disk/MDTS boundary clamping, overflow safety,
// and write-invalidation coherence. Run by scripts/sexdrive_dma_host_gate.sh.
#[path = "../apps/sexdrive/src/readahead.rs"]
mod readahead;

use readahead::{FetchPlan, ReadAheadCache, READAHEAD_BYTES, READAHEAD_SECTORS, SECTOR_BYTES};

/// Simulated NVMe disk backing store counting every device command issued.
struct MockDisk {
    sectors: u64,
    max_cmd_sectors: u64,
    data: Vec<u8>,
    nvme_reads: u64,
    nvme_sectors_read: u64,
}

impl MockDisk {
    fn new(sectors: u64, max_cmd_sectors: u64) -> Self {
        let mut data = vec![0u8; (sectors as usize) * SECTOR_BYTES];
        // Stamp each sector with a unique deterministic pattern tied to its LBA.
        for lba in 0..sectors {
            let base = (lba as usize) * SECTOR_BYTES;
            for b in 0..SECTOR_BYTES {
                data[base + b] = ((lba.wrapping_mul(31).wrapping_add(b as u64)) & 0xFF) as u8;
            }
        }
        Self {
            sectors,
            max_cmd_sectors,
            data,
            nvme_reads: 0,
            nvme_sectors_read: 0,
        }
    }

    fn raw_read(&mut self, lba: u64, sectors: u64, dst: &mut [u8]) {
        assert!(lba + sectors <= self.sectors, "NVMe read past disk end");
        assert!(sectors <= self.max_cmd_sectors, "NVMe read exceeded MDTS");
        assert_eq!(dst.len(), (sectors as usize) * SECTOR_BYTES);
        let start = (lba as usize) * SECTOR_BYTES;
        dst.copy_from_slice(&self.data[start..start + dst.len()]);
        self.nvme_reads += 1;
        self.nvme_sectors_read += sectors;
    }

    fn raw_write(&mut self, lba: u64, sectors: u64, src: &[u8]) {
        assert!(lba + sectors <= self.sectors);
        assert_eq!(src.len(), (sectors as usize) * SECTOR_BYTES);
        let start = (lba as usize) * SECTOR_BYTES;
        self.data[start..start + src.len()].copy_from_slice(src);
    }

    fn read_cached(&mut self, cache: &mut ReadAheadCache, lba: u64, sectors: u64) -> Vec<u8> {
        let mut out = vec![0u8; (sectors as usize) * SECTOR_BYTES];
        if cache.try_serve(lba, sectors, &mut out) {
            return out;
        }
        match cache.plan_miss(lba, sectors, self.sectors, self.max_cmd_sectors) {
            FetchPlan::Direct => {
                self.raw_read(lba, sectors, &mut out);
            }
            FetchPlan::Prefetch {
                start_lba,
                fetch_sectors,
                serve_sectors,
            } => {
                let bytes = (fetch_sectors as usize) * SECTOR_BYTES;
                self.raw_read(start_lba, fetch_sectors, &mut cache.buffer_mut()[..bytes]);
                assert!(cache.commit_prefetch(start_lba, fetch_sectors, serve_sectors, &mut out));
            }
        }
        out
    }

    fn write_cached(&mut self, cache: &mut ReadAheadCache, lba: u64, sectors: u64, data: &[u8]) {
        cache.invalidate_range(lba, sectors);
        self.raw_write(lba, sectors, data);
    }
}

#[test]
fn sequential_4k_stream_achieves_high_hit_rate_and_16x_fewer_nvme_reads() {
    // 1 MiB disk = 2048 sectors, 256-sector MDTS (128 KiB).
    let mut disk = MockDisk::new(2048, 256);
    let mut cache = ReadAheadCache::new();

    // Read 512 KiB sequentially in 4 KiB (8-sector) chunks = 128 logical reads.
    let chunk_sectors = 8u64;
    let total_chunks = 128u64;
    for i in 0..total_chunks {
        let lba = i * chunk_sectors;
        let got = disk.read_cached(&mut cache, lba, chunk_sectors);
        let start = (lba as usize) * SECTOR_BYTES;
        assert_eq!(got.as_slice(), &disk.data[start..start + got.len()]);
    }

    let stats = cache.stats();
    // Chunk 0 is direct (cold); chunk 1 triggers first 64 KiB prefetch (covers chunks 1..17);
    // each subsequent 64 KiB window covers 16 chunks (1 miss + 15 hits).
    // Total misses across 128 chunks: 1 (cold) + 8 (prefetches) = 9 misses, 119 hits!
    assert_eq!(stats.hits + stats.misses, total_chunks);
    assert_eq!(disk.nvme_reads, stats.misses);
    assert!(
        stats.hit_rate_permille() >= 920,
        "expected >= 92.0% hit rate, got {} permille ({:?})",
        stats.hit_rate_permille(),
        stats
    );
    assert_eq!(stats.prefetches, 8);
    assert_eq!(stats.hits, 119);
    assert_eq!(stats.misses, 9);
}

#[test]
fn random_reads_do_not_trigger_wasted_prefetches() {
    let mut disk = MockDisk::new(4096, 256);
    let mut cache = ReadAheadCache::new();

    let random_lbas = [10u64, 500, 32, 2000, 128, 3500, 77, 1024, 0, 999];
    for &lba in &random_lbas {
        let got = disk.read_cached(&mut cache, lba, 8);
        let start = (lba as usize) * SECTOR_BYTES;
        assert_eq!(got.as_slice(), &disk.data[start..start + got.len()]);
    }

    let stats = cache.stats();
    assert_eq!(stats.prefetches, 0, "random reads must not prefetch");
    assert_eq!(stats.hits, 0);
    assert_eq!(stats.misses, random_lbas.len() as u64);
    assert_eq!(disk.nvme_reads, random_lbas.len() as u64);
    assert_eq!(cache.cached_range(), None);
}

#[test]
fn prefetch_clamps_to_disk_eof_and_controller_mdts() {
    // Disk has 200 sectors; start sequential reads near EOF.
    let mut disk = MockDisk::new(200, 256);
    let mut cache = ReadAheadCache::new();

    // First read at LBA 160 (8 sectors) -> Direct.
    let _ = disk.read_cached(&mut cache, 160, 8);
    // Second contiguous read at LBA 168 (8 sectors) -> only 32 sectors remain to EOF (168..200)!
    let _ = disk.read_cached(&mut cache, 168, 8);
    assert_eq!(cache.cached_range(), Some((168, 32)));

    // Remaining 3 chunks (176, 184, 192) must all hit from cache without reading past LBA 200.
    for lba in [176u64, 184, 192] {
        let before = disk.nvme_reads;
        let got = disk.read_cached(&mut cache, lba, 8);
        assert_eq!(disk.nvme_reads, before, "expected cache hit at LBA {lba}");
        let start = (lba as usize) * SECTOR_BYTES;
        assert_eq!(got.as_slice(), &disk.data[start..start + got.len()]);
    }

    // Now test controller MDTS smaller than 64 KiB (e.g., 32 sectors = 16 KiB).
    let mut small_mdts_disk = MockDisk::new(1024, 32);
    let mut cache2 = ReadAheadCache::new();
    let _ = small_mdts_disk.read_cached(&mut cache2, 0, 8);
    let _ = small_mdts_disk.read_cached(&mut cache2, 8, 8);
    assert_eq!(cache2.cached_range(), Some((8, 32)));
}

#[test]
fn write_invalidation_preserves_strict_read_after_write_coherence() {
    let mut disk = MockDisk::new(1024, 256);
    let mut cache = ReadAheadCache::new();

    // Trigger 64 KiB prefetch covering LBAs 8..136.
    let _ = disk.read_cached(&mut cache, 0, 8);
    let _ = disk.read_cached(&mut cache, 8, 8);
    assert_eq!(cache.cached_range(), Some((8, READAHEAD_SECTORS)));

    // Non-overlapping writes (strictly before LBA 8 and strictly at/after LBA 136) keep cache valid.
    let before_payload = vec![0x11u8; 8 * SECTOR_BYTES];
    disk.write_cached(&mut cache, 0, 8, &before_payload);
    assert_eq!(cache.cached_range(), Some((8, READAHEAD_SECTORS)));

    let after_payload = vec![0x22u8; 8 * SECTOR_BYTES];
    disk.write_cached(&mut cache, 136, 8, &after_payload);
    assert_eq!(cache.cached_range(), Some((8, READAHEAD_SECTORS)));
    assert_eq!(cache.stats().invalidations, 0);

    // Overlapping write in the middle (LBA 40..48) MUST invalidate the cache.
    let new_payload = vec![0xFEu8; 8 * SECTOR_BYTES];
    disk.write_cached(&mut cache, 40, 8, &new_payload);
    assert_eq!(cache.cached_range(), None);
    assert_eq!(cache.stats().invalidations, 1);

    // Reading LBA 40..48 must return the newly written 0xFE bytes, never stale cached data.
    let got = disk.read_cached(&mut cache, 40, 8);
    assert_eq!(got, new_payload);

    // Re-populate cache at 108..236 and test boundary-straddling write at 100..112.
    let _ = disk.read_cached(&mut cache, 100, 8);
    let _ = disk.read_cached(&mut cache, 108, 8);
    assert_eq!(cache.cached_range(), Some((108, READAHEAD_SECTORS)));

    let straddle_payload = vec![0xABu8; 12 * SECTOR_BYTES];
    disk.write_cached(&mut cache, 100, 12, &straddle_payload);
    assert_eq!(cache.cached_range(), None);
    assert_eq!(cache.stats().invalidations, 2);

    let got_edge = disk.read_cached(&mut cache, 108, 4);
    assert_eq!(got_edge, vec![0xABu8; 4 * SECTOR_BYTES]);
}

#[test]
fn overflow_wrap_and_oversized_requests_are_handled_safely() {
    let mut cache = ReadAheadCache::new();
    let mut buf = vec![0u8; 8 * SECTOR_BYTES];

    // Near u64::MAX must never panic or wrap.
    assert!(!cache.try_serve(u64::MAX - 2, 8, &mut buf));
    assert_eq!(
        cache.plan_miss(u64::MAX - 2, 8, u64::MAX, 256),
        FetchPlan::Direct
    );
    assert!(!cache.commit_prefetch(u64::MAX - 4, 8, 8, &mut buf));

    // Oversized request (>= 64 KiB) bypasses read-ahead directly.
    assert_eq!(
        cache.plan_miss(0, READAHEAD_SECTORS, 4096, 256),
        FetchPlan::Direct
    );
    assert_eq!(
        cache.plan_miss(READAHEAD_SECTORS, READAHEAD_SECTORS, 4096, 256),
        FetchPlan::Direct
    );

    // Zero-sector requests return Direct / false safely.
    assert!(!cache.try_serve(0, 0, &mut []));
    assert_eq!(cache.plan_miss(0, 0, 4096, 256), FetchPlan::Direct);
    assert!(!cache.invalidate_range(0, 0));

    // Fixed memory footprint check: buffer is bounded to exactly 64 KiB.
    assert_eq!(cache.buffer_mut().len(), READAHEAD_BYTES);
    cache.invalidate_all();
    assert_eq!(cache.seq_streak(), 0);
}

#[test]
fn adaptive_readahead_ramps_to_256kib_and_maintains_write_coherence() {
    let mut disk = MockDisk::new(4096, 512);
    let mut cache = ReadAheadCache::new();
    let chunk_sectors = 8u64; // 4 KiB
    for i in 0..128u64 {
        let lba = i * chunk_sectors;
        let mut out = vec![0u8; (chunk_sectors as usize) * SECTOR_BYTES];
        if !cache.try_serve(lba, chunk_sectors, &mut out) {
            match cache.plan_miss_adaptive(lba, chunk_sectors, disk.sectors, disk.max_cmd_sectors) {
                FetchPlan::Direct => disk.raw_read(lba, chunk_sectors, &mut out),
                FetchPlan::Prefetch { start_lba, fetch_sectors, serve_sectors } => {
                    let bytes = (fetch_sectors as usize) * SECTOR_BYTES;
                    disk.raw_read(start_lba, fetch_sectors, &mut cache.adaptive_buffer_mut()[..bytes]);
                    assert!(cache.commit_prefetch(start_lba, fetch_sectors, serve_sectors, &mut out));
                }
            }
        }
        let start = (lba as usize) * SECTOR_BYTES;
        assert_eq!(out.as_slice(), &disk.data[start..start + out.len()]);
    }
    // With 256 KiB adaptive scaling, 512 KiB sequential stream needs <= 6 NVMe commands!
    assert!(disk.nvme_reads <= 6, "expected <= 6 NVMe reads, got {}", disk.nvme_reads);
    assert!(cache.stats().hit_rate_permille() >= 950);

    // Overlapping write immediately invalidates the active 256 KiB window.
    let new_data = vec![0x7Eu8; 8 * SECTOR_BYTES];
    disk.write_cached(&mut cache, 1000, 8, &new_data);
    assert_eq!(cache.cached_range(), None);
}
