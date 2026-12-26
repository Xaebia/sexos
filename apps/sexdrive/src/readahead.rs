// SPDX-License-Identifier: GPL-3.0-only
//! Bounded 64 KiB sequential NVMe read-ahead prefetcher for SexDrive.
//!
//! Detects contiguous sequential LBA read streams (`lba == previous_end_lba`) and
//! upgrades small sequential reads into a single batched multi-sector NVMe read of
//! up to 64 KiB (128 x 512-byte sectors), clamped to both controller `MDTS`
//! (`max_cmd_sectors`) and the active partition/disk boundary (`disk_sectors`).
//!
//! Subsequent sequential reads covered by the 64 KiB window are served directly
//! from the bounded static buffer with zero NVMe round-trips. Any overlapping write
//! immediately invalidates the cached window to preserve strict read-after-write
//! coherence.
//!
//! Zero heap allocation, `#![no_std]`, and 100% safe Rust.

/// Logical sector size in bytes (standard 512-byte NVMe LBA format).
pub const SECTOR_BYTES: usize = 512;

/// Fixed read-ahead window size in bytes (64 KiB) for legacy `plan_miss`.
pub const READAHEAD_BYTES: usize = 64 * 1024;

/// Maximum adaptive read-ahead window in bytes (256 KiB = 512 sectors).
pub const ADAPTIVE_MAX_BYTES: usize = 256 * 1024;

/// Fixed read-ahead window size in 512-byte sectors (128 sectors = 64 KiB).
pub const READAHEAD_SECTORS: u64 = (READAHEAD_BYTES / SECTOR_BYTES) as u64;

/// Maximum adaptive read-ahead window in 512-byte sectors (512 sectors = 256 KiB).
pub const ADAPTIVE_MAX_SECTORS: u64 = (ADAPTIVE_MAX_BYTES / SECTOR_BYTES) as u64;

/// Consecutive contiguous reads required before triggering a 64 KiB batched prefetch.
///
/// A value of 2 ensures isolated/random single reads incur zero extra I/O while any
/// sequential stream immediately upgrades on the second contiguous read.
pub const SEQ_STREAK_THRESHOLD: u32 = 2;

/// Action returned by [`ReadAheadCache::plan_miss`] after a cache miss.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FetchPlan {
    /// Bypass the read-ahead buffer and issue a normal direct NVMe read.
    Direct,
    /// Sequential pattern detected: issue ONE batched multi-sector NVMe read of
    /// `fetch_sectors` starting at `start_lba` into [`ReadAheadCache::buffer_mut`],
    /// then call [`ReadAheadCache::commit_prefetch`] to serve `serve_sectors`.
    Prefetch {
        start_lba: u64,
        fetch_sectors: u64,
        serve_sectors: u64,
    },
}

/// Telemetry counters for read-ahead effectiveness and write-invalidation coherence.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ReadAheadStats {
    /// Reads satisfied entirely from the 64 KiB buffer (zero NVMe round-trips).
    pub hits: u64,
    /// Reads that missed the buffer and required a device command.
    pub misses: u64,
    /// Number of batched multi-sector prefetch reads committed.
    pub prefetches: u64,
    /// Total sectors fetched via batched prefetch commands.
    pub prefetch_sectors: u64,
    /// Total sectors served from cache without touching the NVMe controller.
    pub served_sectors_from_cache: u64,
    /// Number of cache invalidations triggered by overlapping writes or resets.
    pub invalidations: u64,
}

impl ReadAheadStats {
    /// Hit rate in permille (`0..=1000`, e.g. `937` = 93.7%).
    #[allow(dead_code)]
    #[inline]
    pub const fn hit_rate_permille(&self) -> u32 {
        let total = self.hits.saturating_add(self.misses);
        if total == 0 {
            return 0;
        }
        ((self.hits.saturating_mul(1000)) / total) as u32
    }
}

/// Bounded, fixed-memory sequential NVMe read-ahead cache (up to 256 KiB adaptive).
pub struct ReadAheadCache {
    buf: [u8; ADAPTIVE_MAX_BYTES],
    valid: bool,
    start_lba: u64,
    sectors: u64,
    last_end_lba: u64,
    has_last: bool,
    seq_streak: u32,
    stats: ReadAheadStats,
}

impl ReadAheadCache {
    /// Creates an empty, invalid read-ahead cache suitable for `static` storage.
    pub const fn new() -> Self {
        Self {
            buf: [0u8; ADAPTIVE_MAX_BYTES],
            valid: false,
            start_lba: 0,
            sectors: 0,
            last_end_lba: 0,
            has_last: false,
            seq_streak: 0,
            stats: ReadAheadStats {
                hits: 0,
                misses: 0,
                prefetches: 0,
                prefetch_sectors: 0,
                served_sectors_from_cache: 0,
                invalidations: 0,
            },
        }
    }

    /// Attempts to satisfy a read of `sectors` starting at `lba` directly from the
    /// bounded read-ahead buffer into `dst`.
    ///
    /// Returns `true` on a full cache hit (zero NVMe round-trips), or `false` on a miss
    /// (leaving `dst` untouched).
    pub fn try_serve(&mut self, lba: u64, sectors: u64, dst: &mut [u8]) -> bool {
        if !self.valid || sectors == 0 || sectors > ADAPTIVE_MAX_SECTORS {
            return false;
        }
        let Some(byte_len) = (sectors as usize).checked_mul(SECTOR_BYTES) else {
            return false;
        };
        if dst.len() != byte_len {
            return false;
        }
        let Some(req_end) = lba.checked_add(sectors) else {
            return false;
        };
        let Some(buf_end) = self.start_lba.checked_add(self.sectors) else {
            return false;
        };
        if lba < self.start_lba || req_end > buf_end {
            return false;
        }

        let rel_sectors = (lba - self.start_lba) as usize;
        let byte_off = rel_sectors * SECTOR_BYTES;
        dst.copy_from_slice(&self.buf[byte_off..byte_off + byte_len]);

        if self.has_last && lba == self.last_end_lba {
            self.seq_streak = self.seq_streak.saturating_add(1);
        } else {
            self.seq_streak = 1;
        }
        self.has_last = true;
        self.last_end_lba = req_end;
        self.stats.hits = self.stats.hits.saturating_add(1);
        self.stats.served_sectors_from_cache = self
            .stats
            .served_sectors_from_cache
            .saturating_add(sectors);
        true
    }

    /// Records a cache miss at `(lba, sectors)` and decides whether to issue a batched
    /// multi-sector prefetch (up to 64 KiB) or fall back to a direct NVMe read.
    ///
    /// `disk_sectors` is the total number of valid sectors in the active lens/disk.
    /// `max_cmd_sectors` is the controller's per-command maximum (`cmd_run() / 512`).
    pub fn plan_miss(
        &mut self,
        lba: u64,
        sectors: u64,
        disk_sectors: u64,
        max_cmd_sectors: u64,
    ) -> FetchPlan {
        self.stats.misses = self.stats.misses.saturating_add(1);

        if self.has_last && lba == self.last_end_lba {
            self.seq_streak = self.seq_streak.saturating_add(1);
        } else {
            self.seq_streak = 1;
        }
        self.has_last = true;
        self.last_end_lba = lba.saturating_add(sectors);

        if sectors == 0
            || sectors >= READAHEAD_SECTORS
            || max_cmd_sectors < sectors
            || lba >= disk_sectors
        {
            return FetchPlan::Direct;
        }

        let avail = disk_sectors.saturating_sub(lba);
        if avail < sectors || self.seq_streak < SEQ_STREAK_THRESHOLD {
            return FetchPlan::Direct;
        }

        let fetch_sectors = READAHEAD_SECTORS.min(max_cmd_sectors).min(avail);
        if fetch_sectors <= sectors {
            return FetchPlan::Direct;
        }

        // Invalidate stale buffer contents before caller refills `self.buf`.
        self.valid = false;
        self.sectors = 0;

        FetchPlan::Prefetch {
            start_lba: lba,
            fetch_sectors,
            serve_sectors: sectors,
        }
    }

    /// Adaptive sequential read-ahead planner: ramps the prefetch window dynamically
    /// (`64 KiB -> 128 KiB -> 256 KiB`) as `seq_streak` grows, clamped to `disk_sectors`
    /// and `max_cmd_sectors`.
    pub fn plan_miss_adaptive(
        &mut self,
        lba: u64,
        sectors: u64,
        disk_sectors: u64,
        max_cmd_sectors: u64,
    ) -> FetchPlan {
        self.stats.misses = self.stats.misses.saturating_add(1);

        if self.has_last && lba == self.last_end_lba {
            self.seq_streak = self.seq_streak.saturating_add(1);
        } else {
            self.seq_streak = 1;
        }
        self.has_last = true;
        self.last_end_lba = lba.saturating_add(sectors);

        let target_sectors = if self.seq_streak >= 8 {
            ADAPTIVE_MAX_SECTORS // 256 KiB
        } else if self.seq_streak >= 4 {
            READAHEAD_SECTORS * 2 // 128 KiB
        } else {
            READAHEAD_SECTORS // 64 KiB
        };

        if sectors == 0
            || sectors >= target_sectors
            || max_cmd_sectors < sectors
            || lba >= disk_sectors
        {
            return FetchPlan::Direct;
        }

        let avail = disk_sectors.saturating_sub(lba);
        if avail < sectors || self.seq_streak < SEQ_STREAK_THRESHOLD {
            return FetchPlan::Direct;
        }

        let fetch_sectors = target_sectors.min(max_cmd_sectors).min(avail);
        if fetch_sectors <= sectors {
            return FetchPlan::Direct;
        }

        self.valid = false;
        self.sectors = 0;

        FetchPlan::Prefetch {
            start_lba: lba,
            fetch_sectors,
            serve_sectors: sectors,
        }
    }

    /// Mutable access to the 64 KiB backing slice for legacy callers.
    #[inline]
    pub fn buffer_mut(&mut self) -> &mut [u8; READAHEAD_BYTES] {
        (&mut self.buf[..READAHEAD_BYTES]).try_into().unwrap()
    }

    /// Mutable access to the full 256 KiB adaptive backing buffer.
    #[inline]
    pub fn adaptive_buffer_mut(&mut self) -> &mut [u8; ADAPTIVE_MAX_BYTES] {
        &mut self.buf
    }

    /// Commits a completed batched prefetch read of `fetch_sectors` at `start_lba` and
    /// copies the initial `serve_sectors` into `dst`.
    ///
    /// Returns `false` (and leaves the cache invalid) if parameters are out of bounds.
    pub fn commit_prefetch(
        &mut self,
        start_lba: u64,
        fetch_sectors: u64,
        serve_sectors: u64,
        dst: &mut [u8],
    ) -> bool {
        if fetch_sectors == 0
            || fetch_sectors > ADAPTIVE_MAX_SECTORS
            || serve_sectors == 0
            || serve_sectors > fetch_sectors
            || start_lba.checked_add(fetch_sectors).is_none()
        {
            self.valid = false;
            self.sectors = 0;
            return false;
        }
        let Some(serve_bytes) = (serve_sectors as usize).checked_mul(SECTOR_BYTES) else {
            self.valid = false;
            self.sectors = 0;
            return false;
        };
        if dst.len() != serve_bytes {
            self.valid = false;
            self.sectors = 0;
            return false;
        }

        self.valid = true;
        self.start_lba = start_lba;
        self.sectors = fetch_sectors;
        self.stats.prefetches = self.stats.prefetches.saturating_add(1);
        self.stats.prefetch_sectors = self.stats.prefetch_sectors.saturating_add(fetch_sectors);
        dst.copy_from_slice(&self.buf[..serve_bytes]);
        true
    }

    /// Invalidates the cached window if `[write_lba, write_lba + write_sectors)` overlaps
    /// the cached range `[start_lba, start_lba + sectors)`.
    ///
    /// Returns `true` if an active cached window was invalidated.
    pub fn invalidate_range(&mut self, write_lba: u64, write_sectors: u64) -> bool {
        if !self.valid || write_sectors == 0 {
            return false;
        }
        let buf_end = self.start_lba.saturating_add(self.sectors);
        let write_end = write_lba.saturating_add(write_sectors);
        if write_lba < buf_end && self.start_lba < write_end {
            self.valid = false;
            self.sectors = 0;
            self.stats.invalidations = self.stats.invalidations.saturating_add(1);
            return true;
        }
        false
    }

    /// Unconditionally invalidates the cache and resets sequential stream tracking.
    pub fn invalidate_all(&mut self) {
        if self.valid {
            self.stats.invalidations = self.stats.invalidations.saturating_add(1);
        }
        self.valid = false;
        self.sectors = 0;
        self.has_last = false;
        self.seq_streak = 0;
    }

    /// Returns the currently cached `(start_lba, sectors)` range if valid.
    #[allow(dead_code)]
    #[inline]
    pub const fn cached_range(&self) -> Option<(u64, u64)> {
        if self.valid {
            Some((self.start_lba, self.sectors))
        } else {
            None
        }
    }

    /// Returns a snapshot of read-ahead telemetry counters.
    #[allow(dead_code)]
    #[inline]
    pub const fn stats(&self) -> ReadAheadStats {
        self.stats
    }

    /// Returns the current sequential streak count.
    #[allow(dead_code)]
    #[inline]
    pub const fn seq_streak(&self) -> u32 {
        self.seq_streak
    }
}

impl Default for ReadAheadCache {
    fn default() -> Self {
        Self::new()
    }
}
