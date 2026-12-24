// SPDX-License-Identifier: GPL-3.0-only
//! Fixed-budget, `no_std`+`alloc` file data page cache and multi-stream adaptive
//! read-ahead tracker for `sexfiles`.
//!
//! - O(1) lookup, insert, and eviction via open-addressing hash table with
//!   backward-shift deletion (no tombstones, no rehashing).
//! - CLOCK (second-chance) eviction; speculatively prefetched blocks enter with
//!   `referenced = false` until consumed by a demand read so unused read-ahead
//!   yields before hot demand-read pages.
//! - Multi-stream adaptive read-ahead tracks up to [`MAX_STREAMS`] concurrent
//!   sequential readers and grows each stream's window (`4 -> 8 -> 16 -> 32`
//!   blocks) independently, populating the page cache directly instead of
//!   relying on a single volatile span in the shared DMA buffer.

use alloc::vec::Vec;
use core::sync::atomic::{fence, AtomicU32, AtomicU64, AtomicU8, Ordering};
use crate::elastic_cache::{
    exceeds_shrink_hysteresis, page_cache_ceiling, page_cache_ceiling_with_self, probe_system_ram,
    ElasticTelemetry, RamSnapshot, MIB, PAGE_CACHE_INITIAL_ELASTIC_BLOCKS,
};

/// Filesystem block size (4 KiB, matching `sexfs::BLOCK`).
pub const BLOCK_SIZE: usize = 4096;

/// Default page cache budget: 1024 blocks = 4 MiB.
#[allow(dead_code)]
pub const DEFAULT_CAPACITY: usize = 1024;

/// Graceful fallback capacities when `sexfiles`'s heap cannot satisfy 4 MiB.
#[allow(dead_code)]
pub const FALLBACK_CAPACITIES: [usize; 4] = [1024, 256, 64, 16];

/// Fixed ELF heap threshold (`sex-rt` `HEAP_BYTES = 128 KiB`).
pub const FIXED_HEAP_BYTES: usize = 128 * 1024;

/// Maximum cache blocks when `sexfiles` is on its fixed 128 KiB ELF heap (16 KiB max).
pub const TIGHT_HEAP_MAX_BLOCKS: usize = 4;

/// Minimum free heap bytes required before allocating even a tiny cache in a fixed 128 KiB heap.
pub const TIGHT_HEAP_MIN_FREE: usize = 64 * 1024;

/// Base cache capacity when `sexfiles`'s service arena grew (256 blocks = 1 MiB).
/// Exceeds `FIXED_HEAP_BYTES` so `data` allocates from the grown service arena rather than
/// eating the 128 KiB fixed ELF heap, while staying small enough for tight QEMU gates.
pub const GROWN_HEAP_BASE_CAPACITY: usize = 256;
/// The smallest a grown-arena cache falls back to when the larger tiers do not fit.
pub const GROWN_HEAP_FLOOR_CAPACITY: usize = 64;

/// Medium cache capacity when grown heap already exceeds 16 MiB (512 blocks = 2 MiB).
pub const GROWN_HEAP_MID_CAPACITY: usize = 512;

/// High cache capacity when grown heap already exceeds 64 MiB (1024 blocks = 4 MiB).
pub const GROWN_HEAP_HIGH_CAPACITY: usize = 1024;

/// Heap snapshot used to size the lazy page cache without starving `sexfiles`'s 128 KiB
/// fixed ELF heap or tight QEMU `program_frames`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HeapBudget {
    /// Total heap bytes currently owned by `sexfiles` (fixed + grown arena).
    pub heap_total_bytes: usize,
    /// Free heap bytes currently available without growing.
    pub heap_free_bytes: usize,
    /// Whether `sexfiles`'s service arena successfully grew during mount (`place()`).
    pub arena_grown: bool,
    /// Machine memory pressure (`0` = normal, `> 0` = low/critical).
    pub pressure: u64,
}

/// Computes a safe page-cache capacity (in 4 KiB blocks) for the given heap snapshot.
///
/// - Under any memory pressure (`pressure > 0`), returns `0` (pass-through, 0 heap bytes).
/// - On an ungrown 128 KiB fixed heap, returns `0` if free space is below `TIGHT_HEAP_MIN_FREE`,
///   otherwise caps at `min(free / 4 / BLOCK_SIZE, TIGHT_HEAP_MAX_BLOCKS)` (at most 16 KiB).
/// - When the service arena grew, scales `64 -> 256 -> 512` blocks (256 KiB -> 1 MiB -> 2 MiB)
///   so `data` always lives in the grown arena and never eats the 128 KiB fixed heap.
pub const fn budget_for_heap(budget: HeapBudget) -> usize {
    if budget.pressure > 0 {
        return 0;
    }
    if !budget.arena_grown || budget.heap_total_bytes <= FIXED_HEAP_BYTES {
        if budget.heap_free_bytes < TIGHT_HEAP_MIN_FREE {
            return 0;
        }
        let quarter_blocks = (budget.heap_free_bytes / 4) / BLOCK_SIZE;
        if quarter_blocks > TIGHT_HEAP_MAX_BLOCKS {
            TIGHT_HEAP_MAX_BLOCKS
        } else {
            quarter_blocks
        }
    } else if budget.heap_total_bytes >= 64 * 1024 * 1024 {
        GROWN_HEAP_HIGH_CAPACITY
    } else if budget.heap_total_bytes >= 16 * 1024 * 1024 {
        GROWN_HEAP_MID_CAPACITY
    } else {
        GROWN_HEAP_BASE_CAPACITY
    }
}

/// Concurrent sequential streams tracked for adaptive read-ahead.
pub const MAX_STREAMS: usize = 8;

/// Initial adaptive read-ahead window (blocks) once a sequential stream is detected.
pub const INITIAL_AHEAD_WINDOW: usize = 4;

/// Maximum adaptive read-ahead window (128 blocks = 512 KiB): on NVMe one command's
/// fixed cost (~60-150 µs on the x17's drive) is worth 100+ KiB of transfer, so small
/// windows made sequential reads command-bound at ~60 MiB/s.
pub const MAX_AHEAD_WINDOW: usize = 128;

/// Small forward gap (in blocks) still recognized as part of the same sequential stream.
const STREAM_GAP_TOLERANCE: u64 = 2;

const EMPTY_SLOT: u32 = u32::MAX;

/// Diagnostic counters for the page cache.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CacheStats {
    pub hits: u64,
    pub misses: u64,
    pub readahead_hits: u64,
    pub evictions: u64,
    pub writes_updated: u64,
    pub invalidations: u64,
    pub capacity: usize,
    pub used: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PeekResult {
    Hit,
    Miss,
    Invalid,
}

const WORDS_PER_BLOCK: usize = BLOCK_SIZE / 8;

struct CacheEntry {
    block: AtomicU64,
    valid: AtomicU8,
    referenced: bool,
    prefetched: bool,
    dirty: bool,
}

impl CacheEntry {
    fn empty() -> Self {
        Self {
            block: AtomicU64::new(0),
            valid: AtomicU8::new(0),
            referenced: false,
            prefetched: false,
            dirty: false,
        }
    }

    fn reset(&mut self) {
        self.block.store(0, Ordering::Relaxed);
        self.valid.store(0, Ordering::Relaxed);
        self.referenced = false;
        self.prefetched = false;
        self.dirty = false;
    }

    fn clone_relaxed(&self) -> Self {
        Self {
            block: AtomicU64::new(self.block.load(Ordering::Relaxed)),
            valid: AtomicU8::new(self.valid.load(Ordering::Relaxed)),
            referenced: self.referenced,
            prefetched: self.prefetched,
            dirty: self.dirty,
        }
    }
}

#[derive(Clone, Copy, Default)]
struct CompactElastic {
    shrinks: u32,
    grows: u32,
    oom_fallbacks: u32,
    dirty_retained_on_shrink: u32,
    last_failed_ceiling: u32,
    last_oom_free_mib: u32,
    peak_capacity: usize,
    peak_used: usize,
    last_pressure: u8,
    ops_since_refresh: u8,
}

struct SeqWriteGuard<'a> {
    seq: &'a AtomicU64,
    odd: u64,
}

impl Drop for SeqWriteGuard<'_> {
    fn drop(&mut self) {
        self.seq.store(self.odd.wrapping_add(1), Ordering::Release);
    }
}

/// Elastic-budget file data page cache indexed by block LBA, with lock-free seqlock
/// read-only peeking for PKU gate callers.
struct PageCacheInner {
    data: Vec<[AtomicU64; WORDS_PER_BLOCK]>,
    entries: Vec<CacheEntry>,
    table: Vec<AtomicU32>,
    table_mask: usize,
    cap: usize,
    used: usize,
    clock_hand: usize,
    ceiling: usize,
    elastic: bool,
    oom_capped: bool,
    stats: CacheStats,
    telemetry: CompactElastic,
}

pub struct PageCache {
    seqlock: AtomicU64,
    inner: PageCacheInner,
}

impl PageCache {
    /// Creates an empty pass-through cache (capacity 0, no heap allocation).
    pub const fn empty() -> Self {
        Self {
            seqlock: AtomicU64::new(0),
            inner: PageCacheInner {
                data: Vec::new(),
                entries: Vec::new(),
                table: Vec::new(),
                table_mask: 0,
                cap: 0,
                used: 0,
                clock_hand: 0,
                ceiling: 0,
                elastic: false,
                oom_capped: false,
                stats: CacheStats {
                    hits: 0,
                    misses: 0,
                    readahead_hits: 0,
                    evictions: 0,
                    writes_updated: 0,
                    invalidations: 0,
                    capacity: 0,
                    used: 0,
                },
                telemetry: CompactElastic {
                    shrinks: 0,
                    grows: 0,
                    oom_fallbacks: 0,
                    dirty_retained_on_shrink: 0,
                    last_failed_ceiling: 0,
                    last_oom_free_mib: 0,
                    peak_capacity: 0,
                    peak_used: 0,
                    last_pressure: 0,
                    ops_since_refresh: 0,
                },
            },
        }
    }

    /// Creates an empty elastic cache (`elastic = true`) that can warm up later
    /// when transient startup memory pressure clears.
    #[allow(dead_code)]
    pub const fn empty_elastic() -> Self {
        let mut c = Self::empty();
        c.inner.elastic = true;
        c
    }

    /// Fallibly allocates a page cache holding `capacity` blocks.
    /// Returns `None` without panicking if memory is insufficient.
    pub fn try_new(capacity: usize) -> Option<Self> {
        if capacity == 0 {
            return Some(Self::empty());
        }
        // Keep hash load factor <= 0.5 for O(1) probing.
        let table_len = capacity.checked_mul(2)?.checked_next_power_of_two()?;

        let mut data: Vec<[AtomicU64; WORDS_PER_BLOCK]> = Vec::new();
        data.try_reserve_exact(capacity).ok()?;
        data.resize_with(capacity, || core::array::from_fn(|_| AtomicU64::new(0)));

        let mut entries: Vec<CacheEntry> = Vec::new();
        entries.try_reserve_exact(capacity).ok()?;
        entries.resize_with(capacity, CacheEntry::empty);

        let mut table: Vec<AtomicU32> = Vec::new();
        table.try_reserve_exact(table_len).ok()?;
        table.resize_with(table_len, || AtomicU32::new(EMPTY_SLOT));

        Some(Self {
            seqlock: AtomicU64::new(0),
            inner: PageCacheInner {
                data,
                entries,
                table,
                table_mask: table_len - 1,
                cap: capacity,
                used: 0,
                clock_hand: 0,
                ceiling: capacity,
                elastic: false,
                oom_capped: false,
                stats: CacheStats {
                    capacity,
                    ..CacheStats::default()
                },
                telemetry: CompactElastic {
                    peak_capacity: capacity,
                    ..CompactElastic::default()
                },
            },
        })
    }

    /// Creates an elastic page cache capped at `ceiling` blocks.
    /// Starts at a small initial step (`min(ceiling, PAGE_CACHE_INITIAL_ELASTIC_BLOCKS)`)
    /// and grows on demand via `try_reserve_exact` up to `ceiling`.
    #[allow(dead_code)]
    pub fn new_elastic(ceiling: usize) -> Self {
        let initial = ceiling.min(PAGE_CACHE_INITIAL_ELASTIC_BLOCKS);
        let mut cache = if initial == 0 {
            Self::empty()
        } else if let Some(c) = Self::try_new(initial) {
            c
        } else {
            Self::new_with_fallback(initial)
        };
        cache.inner.elastic = true;
        cache.inner.ceiling = ceiling;
        cache.inner.telemetry.peak_capacity = cache.inner.cap;
        cache
    }

    /// Allocates `preferred` blocks, falling back to smaller budgets on tight memory.
    #[allow(dead_code)]
    pub fn new_with_fallback(preferred: usize) -> Self {
        if let Some(cache) = Self::try_new(preferred) {
            return cache;
        }
        for &tier in &FALLBACK_CAPACITIES {
            if tier < preferred {
                if let Some(cache) = Self::try_new(tier) {
                    return cache;
                }
            }
        }
        Self::empty()
    }

    /// Allocates a page cache sized safely to `budget`.
    ///
    /// Never exceeds `budget_for_heap(budget)` on an ungrown 128 KiB fixed heap, and
    /// scales elastically from live system RAM when the service arena grew.
    /// Even if transient startup pressure clamps initial capacity to `0`, keeps
    /// `elastic = true` so the cache warms cleanly once pressure clears.
    pub fn new_for_budget(budget: HeapBudget) -> Self {
        if budget.arena_grown && budget.heap_total_bytes > FIXED_HEAP_BYTES {
            if let Some(ram) = probe_system_ram(budget.heap_total_bytes as u64) {
                let effective_pressure = (budget.pressure.min(u8::MAX as u64) as u8).max(ram.pressure);
                let ceiling = page_cache_ceiling(ram.total_ram_bytes, ram.free_ram_bytes, effective_pressure);
                let mut cache = Self::new_elastic(ceiling);
                cache.inner.telemetry.last_pressure = effective_pressure;
                return cache;
            }
        }
        let target = budget_for_heap(budget);
        if target == 0 {
            return if budget.arena_grown && budget.heap_total_bytes > FIXED_HEAP_BYTES {
                Self::empty_elastic()
            } else {
                Self::empty()
            };
        }
        if let Some(cache) = Self::try_new(target) {
            return cache;
        }
        if budget.arena_grown {
            for &tier in &[
                GROWN_HEAP_MID_CAPACITY,
                GROWN_HEAP_BASE_CAPACITY,
                GROWN_HEAP_FLOOR_CAPACITY,
            ] {
                if tier < target {
                    if let Some(cache) = Self::try_new(tier) {
                        return cache;
                    }
                }
            }
        }
        Self::empty()
    }

    /// Returns real elastic cache telemetry (ceilings, shrinks, grows, OOM fallbacks, peaks).
    #[inline]
    pub fn elastic_stats(&self) -> ElasticTelemetry {
        ElasticTelemetry {
            current_ceiling: self.inner.ceiling,
            current_slots_ceiling: self.inner.ceiling,
            active_capacity: self.inner.cap,
            active_used: self.inner.used,
            shrinks: self.inner.telemetry.shrinks as u64,
            grows: self.inner.telemetry.grows as u64,
            oom_fallbacks: self.inner.telemetry.oom_fallbacks as u64,
            dirty_retained_on_shrink: self.inner.telemetry.dirty_retained_on_shrink as u64,
            peak_capacity: self.inner.telemetry.peak_capacity,
            peak_used: self.inner.telemetry.peak_used,
            last_pressure: self.inner.telemetry.last_pressure,
        }
    }

    /// Number of dirty (unflushed) blocks currently resident.
    #[inline]
    pub fn dirty_count(&self) -> usize {
        self.inner
            .entries
            .iter()
            .filter(|e| e.valid.load(Ordering::Relaxed) != 0 && e.dirty)
            .count()
    }

    /// Applies an updated system RAM snapshot, accounting for `self`'s own cache
    /// footprint and hysteresis so `pressure == 0` never causes self-eviction thrash.
    pub fn apply_ram_snapshot(&mut self, ram: RamSnapshot) {
        self.inner.telemetry.last_pressure = ram.pressure;
        let self_bytes = (self.inner.cap as u64).saturating_mul(BLOCK_SIZE as u64);
        let target = page_cache_ceiling_with_self(
            ram.total_ram_bytes,
            ram.free_ram_bytes,
            self_bytes,
            ram.pressure,
        );
        if self.inner.oom_capped
            && ram.pressure == 0
            && (target > self.inner.telemetry.last_failed_ceiling as usize
                || (ram.free_ram_bytes / MIB)
                    >= (self.inner.telemetry.last_oom_free_mib as u64).saturating_add(64))
        {
            self.inner.oom_capped = false;
        }
        self.apply_ceiling_with_pressure(target, ram.pressure);
    }

    /// Queries live system RAM/pressure on SexOS and adjusts the ceiling accordingly.
    pub fn refresh_from_system(&mut self) {
        if !self.inner.elastic {
            return;
        }
        #[cfg(target_os = "none")]
        let heap_total = sex_rt::heap_usage().total as u64;
        #[cfg(not(target_os = "none"))]
        let heap_total = 0u64;
        if let Some(ram) = probe_system_ram(heap_total) {
            if self.inner.oom_capped && self.inner.telemetry.last_oom_free_mib == 0 {
                self.inner.telemetry.last_oom_free_mib =
                    (ram.free_ram_bytes / MIB).min(u32::MAX as u64) as u32;
            }
            self.apply_ram_snapshot(ram);
        }
    }

    /// Polls live pressure (rate-limited by caller/idle loop) without touching hot hits.
    #[allow(dead_code)]
    pub fn poll_pressure(&mut self) {
        if !self.inner.elastic {
            return;
        }
        #[cfg(target_os = "none")]
        {
            let p = sex_pdx::program_memory::pressure().min(u8::MAX as u64) as u8;
            if p != self.inner.telemetry.last_pressure
                || (p == 0 && self.inner.cap == 0 && self.inner.ceiling == 0)
            {
                self.refresh_from_system();
            }
        }
    }

    fn note_elastic_io(&mut self) {
        if !self.inner.elastic {
            return;
        }
        if self.inner.cap == 0 && self.inner.ceiling == 0 {
            self.inner.telemetry.ops_since_refresh =
                self.inner.telemetry.ops_since_refresh.wrapping_add(1);
            if self.inner.telemetry.ops_since_refresh >= 16 {
                self.inner.telemetry.ops_since_refresh = 0;
                self.refresh_from_system();
            }
            return;
        }
        self.inner.telemetry.ops_since_refresh =
            self.inner.telemetry.ops_since_refresh.saturating_add(1);
        if self.inner.telemetry.ops_since_refresh >= 64 {
            self.inner.telemetry.ops_since_refresh = 0;
            self.refresh_from_system();
        }
    }

    fn apply_ceiling_with_pressure(&mut self, new_ceiling: usize, pressure: u8) {
        self.inner.elastic = true;
        self.inner.ceiling = new_ceiling;
        if new_ceiling < self.inner.cap
            && exceeds_shrink_hysteresis(self.inner.cap, new_ceiling, pressure)
        {
            let _ = self.shrink_to(new_ceiling);
        }
    }

    /// Updates the elastic block ceiling; shrinks if `new_ceiling` drops below hysteresis
    /// (or immediately when `new_ceiling == 0`).
    #[allow(dead_code)]
    pub fn apply_ceiling(&mut self, new_ceiling: usize) {
        if self.inner.oom_capped && new_ceiling > self.inner.telemetry.last_failed_ceiling as usize {
            self.inner.oom_capped = false;
        }
        self.apply_ceiling_with_pressure(new_ceiling, if new_ceiling == 0 { 2 } else { 0 });
    }

    /// Fallibly expands cache capacity to `new_cap` using `try_reserve_exact`.
    /// On OOM, leaves existing cache capacity and entries completely intact.
    ///
    /// SAFETY (PR #1734 rebase contract): When rebasing over #1734 (`AtomicPtr<PageCache>` +
    /// `UnsafeCell<WriterMeta>`), `grow_capacity` mutates `data`, `entries`, and `table`
    /// backing allocations and MUST NOT run in-place while lockless readers dereference
    /// `data`. Under #1734, construct/resize a fresh `PageCache` and publish via
    /// `AtomicPtr::store(..., Release)` after quiescent reclamation.
    pub fn grow_capacity(&mut self, new_cap: usize) -> bool {
        if new_cap <= self.inner.cap {
            return true;
        }
        let Some(new_table_len) = new_cap.checked_mul(2).and_then(|n| n.checked_next_power_of_two())
        else {
            self.inner.telemetry.oom_fallbacks =
                self.inner.telemetry.oom_fallbacks.saturating_add(1);
            self.inner.telemetry.last_failed_ceiling = new_cap.min(u32::MAX as usize) as u32;
            return false;
        };
        let add = new_cap - self.inner.cap;

        let mut new_table: Vec<AtomicU32> = Vec::new();
        if new_table.try_reserve_exact(new_table_len).is_err() {
            self.inner.telemetry.oom_fallbacks =
                self.inner.telemetry.oom_fallbacks.saturating_add(1);
            self.inner.telemetry.last_failed_ceiling = new_cap.min(u32::MAX as usize) as u32;
            return false;
        }
        if self.inner.data.try_reserve_exact(add).is_err() {
            self.inner.telemetry.oom_fallbacks =
                self.inner.telemetry.oom_fallbacks.saturating_add(1);
            self.inner.telemetry.last_failed_ceiling = new_cap.min(u32::MAX as usize) as u32;
            return false;
        }
        if self.inner.entries.try_reserve_exact(add).is_err() {
            self.inner.telemetry.oom_fallbacks =
                self.inner.telemetry.oom_fallbacks.saturating_add(1);
            self.inner.telemetry.last_failed_ceiling = new_cap.min(u32::MAX as usize) as u32;
            return false;
        }

        let _guard = Self::seq_begin(&self.seqlock);
        self.inner
            .data
            .resize_with(new_cap, || core::array::from_fn(|_| AtomicU64::new(0)));
        self.inner.entries.resize_with(new_cap, CacheEntry::empty);
        new_table.resize_with(new_table_len, || AtomicU32::new(EMPTY_SLOT));

        let old_cap = self.inner.cap;
        self.inner.table = new_table;
        self.inner.table_mask = new_table_len - 1;
        self.inner.cap = new_cap;
        self.inner.clock_hand = old_cap;
        for slot in 0..new_cap {
            if self.inner.entries[slot].valid.load(Ordering::Relaxed) != 0 {
                let b = self.inner.entries[slot].block.load(Ordering::Relaxed);
                self.inner.table_insert(b, slot as u32);
            }
        }
        self.inner.telemetry.grows = self.inner.telemetry.grows.saturating_add(1);
        self.inner.telemetry.peak_capacity =
            self.inner.telemetry.peak_capacity.max(self.inner.cap);
        true
    }

    /// Fallibly repacks `data`, `entries`, and `table` into smaller allocations using
    /// `try_reserve_exact`. Never calls `Vec::shrink_to_fit()` (which could abort on
    /// allocators without `realloc`). If any `try_reserve_exact` fails, keeps existing
    /// truncated storage 100% intact.
    fn try_repack_smaller(inner: &mut PageCacheInner) {
        if inner.cap == 0 || inner.data.capacity() <= inner.cap.saturating_mul(2) {
            return;
        }
        let new_table_len = inner.table.len();
        let mut new_data: Vec<[AtomicU64; WORDS_PER_BLOCK]> = Vec::new();
        if new_data.try_reserve_exact(inner.cap).is_err() {
            inner.telemetry.oom_fallbacks = inner.telemetry.oom_fallbacks.saturating_add(1);
            return;
        }
        let mut new_entries: Vec<CacheEntry> = Vec::new();
        if new_entries.try_reserve_exact(inner.cap).is_err() {
            inner.telemetry.oom_fallbacks = inner.telemetry.oom_fallbacks.saturating_add(1);
            return;
        }
        let mut new_table: Vec<AtomicU32> = Vec::new();
        if new_table.try_reserve_exact(new_table_len).is_err() {
            inner.telemetry.oom_fallbacks = inner.telemetry.oom_fallbacks.saturating_add(1);
            return;
        }

        for slot in 0..inner.cap {
            new_data.push(core::array::from_fn(|w| {
                AtomicU64::new(inner.data[slot][w].load(Ordering::Relaxed))
            }));
            new_entries.push(inner.entries[slot].clone_relaxed());
        }
        for t in &inner.table[..new_table_len] {
            new_table.push(AtomicU32::new(t.load(Ordering::Relaxed)));
        }

        inner.data = new_data;
        inner.entries = new_entries;
        inner.table = new_table;
    }

    /// Shrinks cache capacity to `target_cap`, evicting clean blocks first and never
    /// dropping dirty/in-flight blocks. Logically truncates/compacts first with zero
    /// allocations and never calls `Vec::shrink_to_fit()`; when backing capacity is >2x
    /// oversized, attempts fallible `try_reserve_exact` repack and keeps existing
    /// buffers intact on OOM.
    ///
    /// SAFETY (PR #1734 rebase contract): Must not mutate buffers in-place while lockless
    /// readers exist; under #1734 publish a shrunk clone via `AtomicPtr` swap.
    pub fn shrink_to(&mut self, target_cap: usize) -> usize {
        if target_cap >= self.inner.cap {
            return 0;
        }
        let _guard = Self::seq_begin(&self.seqlock);
        let mut evicted = 0usize;
        if self.inner.used > target_cap {
            let max_steps = self.inner.cap.saturating_mul(2).max(1);
            let mut steps = 0usize;
            while self.inner.used > target_cap && steps < max_steps {
                let slot = self.inner.clock_hand;
                self.inner.clock_hand = (slot + 1) % self.inner.cap;
                steps += 1;
                if self.inner.entries[slot].valid.load(Ordering::Relaxed) == 0
                    || self.inner.entries[slot].dirty
                {
                    continue;
                }
                if self.inner.entries[slot].referenced {
                    self.inner.entries[slot].referenced = false;
                } else {
                    let old_block = self.inner.entries[slot].block.load(Ordering::Relaxed);
                    self.inner.table_remove(old_block);
                    self.inner.entries[slot].reset();
                    self.inner.used -= 1;
                    self.inner.stats.evictions = self.inner.stats.evictions.saturating_add(1);
                    evicted += 1;
                }
            }
        }

        let dirty_remaining = self.dirty_count();
        let effective_target = target_cap.max(dirty_remaining);
        if dirty_remaining > target_cap {
            self.inner.telemetry.dirty_retained_on_shrink = self
                .inner
                .telemetry
                .dirty_retained_on_shrink
                .saturating_add(dirty_remaining.min(u32::MAX as usize) as u32);
        }
        if effective_target >= self.inner.cap {
            self.inner.telemetry.shrinks = self.inner.telemetry.shrinks.saturating_add(1);
            return evicted;
        }

        if effective_target == 0 {
            self.inner.data = Vec::new();
            self.inner.entries = Vec::new();
            self.inner.table = Vec::new();
            self.inner.table_mask = 0;
            self.inner.cap = 0;
            self.inner.used = 0;
            self.inner.clock_hand = 0;
            self.inner.telemetry.shrinks = self.inner.telemetry.shrinks.saturating_add(1);
            return evicted;
        }

        // Compact surviving entries from [effective_target..self.inner.cap) into [0..effective_target).
        let mut dst = 0usize;
        for src in effective_target..self.inner.cap {
            if self.inner.entries[src].valid.load(Ordering::Relaxed) == 0 {
                continue;
            }
            while dst < effective_target
                && self.inner.entries[dst].valid.load(Ordering::Relaxed) != 0
            {
                dst += 1;
            }
            if dst < effective_target {
                self.inner.data.swap(dst, src);
                self.inner.entries.swap(dst, src);
                dst += 1;
            }
        }

        let new_table_len = (effective_target * 2)
            .next_power_of_two()
            .min(self.inner.table.len());
        for slot in &mut self.inner.table[..new_table_len] {
            slot.store(EMPTY_SLOT, Ordering::Relaxed);
        }
        self.inner.table_mask = new_table_len - 1;
        for slot in 0..effective_target {
            if self.inner.entries[slot].valid.load(Ordering::Relaxed) != 0 {
                let b = self.inner.entries[slot].block.load(Ordering::Relaxed);
                self.inner.table_insert(b, slot as u32);
            }
        }

        self.inner.data.truncate(effective_target);
        self.inner.entries.truncate(effective_target);
        self.inner.table.truncate(new_table_len);
        self.inner.cap = effective_target;
        self.inner.clock_hand %= effective_target;
        Self::try_repack_smaller(&mut self.inner);
        self.inner.telemetry.shrinks = self.inner.telemetry.shrinks.saturating_add(1);
        evicted
    }

    /// Approximate heap bytes currently owned by this cache (`0` for `PageCache::empty()`).
    #[inline]
    #[allow(dead_code)]
    pub fn heap_bytes(&self) -> usize {
        self.inner.data.capacity() * BLOCK_SIZE
            + self.inner.entries.capacity() * core::mem::size_of::<CacheEntry>()
            + self.inner.table.capacity() * core::mem::size_of::<AtomicU32>()
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        self.inner.cap
    }

    #[inline]
    #[allow(dead_code)]
    pub fn len(&self) -> usize {
        self.inner.used
    }

    #[inline]
    #[allow(dead_code)]
    pub fn is_empty(&self) -> bool {
        self.inner.used == 0
    }

    #[inline]
    pub fn stats(&self) -> CacheStats {
        CacheStats {
            capacity: self.inner.cap,
            used: self.inner.used,
            ..self.inner.stats
        }
    }

    fn seq_begin(seqlock: &AtomicU64) -> SeqWriteGuard<'_> {
        let g = seqlock.load(Ordering::Relaxed);
        let odd = g | 1;
        seqlock.store(odd, Ordering::Release);
        fence(Ordering::Release);
        SeqWriteGuard { seq: seqlock, odd }
    }

    #[cfg(test)]
    #[inline]
    pub fn seqlock_generation(&self) -> u64 {
        self.seqlock.load(Ordering::Acquire)
    }

    #[cfg(test)]
    #[inline]
    pub fn set_seqlock_for_test(&self, gen_val: u64) {
        self.seqlock.store(gen_val, Ordering::Release);
    }

    /// Checks whether `block` is resident without updating stats or CLOCK bits.
    #[inline]
    pub fn contains(&self, block: u64) -> bool {
        self.inner.find_slot(block).is_some()
    }

    #[inline]
    pub fn record_miss(&mut self) {
        self.inner.stats.misses = self.inner.stats.misses.saturating_add(1);
    }

    /// Lock-free, zero-allocation seqlock peek of `[offset_in_block .. offset_in_block + out.len())`
    /// in cached block `block`. Never spins on odd generation; zeroes `out` and returns
    /// `PeekResult::Miss` on odd/changed generation or miss.
    #[inline]
    pub fn peek_seqlock(&self, block: u64, offset_in_block: usize, out: &mut [u8]) -> PeekResult {
        self.peek_seqlock_inner(block, offset_in_block, out, || {})
    }

    /// Seqlock peek with an observation hook invoked between payload copy and `gen2` check
    /// so host tests can inject concurrent torn writes deterministically.
    #[cfg(test)]
    pub fn peek_seqlock_observed(
        &self,
        block: u64,
        offset_in_block: usize,
        out: &mut [u8],
        mid_copy_hook: impl FnMut(),
    ) -> PeekResult {
        self.peek_seqlock_inner(block, offset_in_block, out, mid_copy_hook)
    }

    fn peek_seqlock_inner(
        &self,
        block: u64,
        offset_in_block: usize,
        out: &mut [u8],
        mut mid_copy_hook: impl FnMut(),
    ) -> PeekResult {
        if out.is_empty()
            || offset_in_block
                .checked_add(out.len())
                .is_none_or(|end| end > BLOCK_SIZE)
        {
            return PeekResult::Invalid;
        }
        if self.inner.cap == 0 {
            return PeekResult::Miss;
        }
        let gen1 = self.seqlock.load(Ordering::Acquire);
        if gen1 & 1 != 0 {
            return PeekResult::Miss;
        }
        let Some(slot) = self.inner.find_slot(block) else {
            return PeekResult::Miss;
        };
        self.inner.read_slot_slice(slot, offset_in_block, out);
        mid_copy_hook();
        fence(Ordering::Acquire);
        let gen2 = self.seqlock.load(Ordering::Relaxed);
        if gen1 != gen2 {
            out.fill(0);
            return PeekResult::Miss;
        }
        PeekResult::Hit
    }

    /// Looks up `block`. On hit, copies into `out`, marks the page referenced,
    /// and returns `Some(was_prefetched)`. On miss, increments `misses` and returns `None`.
    pub fn get(&mut self, block: u64, out: &mut [u8; BLOCK_SIZE]) -> Option<bool> {
        let Some(slot) = self.inner.find_slot(block) else {
            self.inner.stats.misses = self.inner.stats.misses.saturating_add(1);
            return None;
        };
        let entry = &mut self.inner.entries[slot];
        let was_prefetched = entry.prefetched;
        entry.referenced = true;
        entry.prefetched = false;
        self.inner.stats.hits = self.inner.stats.hits.saturating_add(1);
        if was_prefetched {
            self.inner.stats.readahead_hits = self.inner.stats.readahead_hits.saturating_add(1);
        }
        self.inner.read_slot_slice(slot, 0, out);
        Some(was_prefetched)
    }

    /// Inserts `block` into the cache.
    ///
    /// When `prefetched == true`, an already-cached block is left untouched so
    /// speculative read-ahead never demotes hot pages or resets their state.
    pub fn insert(&mut self, block: u64, src: &[u8; BLOCK_SIZE], prefetched: bool) {
        let _ = self.insert_inner(block, src, prefetched, false);
    }

    /// Inserts a dirty (unflushed) block that must never be evicted by shrink or CLOCK.
    /// Returns `true` if stored/updated, `false` if the cache is disabled or full of
    /// dirty blocks and could not accept it.
    #[allow(dead_code)]
    pub fn insert_dirty(&mut self, block: u64, src: &[u8; BLOCK_SIZE]) -> bool {
        self.insert_inner(block, src, false, true)
    }

    /// Marks an already-resident block clean once flushed to disk.
    #[allow(dead_code)]
    pub fn mark_clean(&mut self, block: u64) -> bool {
        let Some(slot) = self.inner.find_slot(block) else {
            return false;
        };
        self.inner.entries[slot].dirty = false;
        true
    }

    fn insert_inner(
        &mut self,
        block: u64,
        src: &[u8; BLOCK_SIZE],
        prefetched: bool,
        dirty: bool,
    ) -> bool {
        if self.inner.cap == 0 {
            if self.inner.elastic && self.inner.ceiling > 0 && !self.inner.oom_capped {
                let init = self
                    .inner
                    .ceiling
                    .min(PAGE_CACHE_INITIAL_ELASTIC_BLOCKS)
                    .max(1);
                if !self.grow_capacity(init) {
                    self.inner.oom_capped = true;
                    self.inner.telemetry.last_failed_ceiling =
                        self.inner.ceiling.min(u32::MAX as usize) as u32;
                    return false;
                }
            } else {
                return false;
            }
        }
        if let Some(slot) = self.inner.find_slot(block) {
            if !prefetched || dirty {
                let _guard = Self::seq_begin(&self.seqlock);
                self.inner.write_slot_data(slot, src);
                self.inner.entries[slot].referenced = true;
                self.inner.entries[slot].prefetched = false;
                if dirty {
                    self.inner.entries[slot].dirty = true;
                }
            }
            return true;
        }
        if self.inner.used == self.inner.cap
            && self.inner.elastic
            && self.inner.cap < self.inner.ceiling
            && !self.inner.oom_capped
        {
            let next_cap = self
                .inner
                .cap
                .saturating_mul(2)
                .max(1)
                .min(self.inner.ceiling);
            if !self.grow_capacity(next_cap) {
                self.inner.oom_capped = true;
                self.inner.telemetry.last_failed_ceiling =
                    self.inner.ceiling.min(u32::MAX as usize) as u32;
            }
        }
        let _guard = Self::seq_begin(&self.seqlock);
        let Some(slot) = self.inner.alloc_slot() else {
            return false;
        };
        self.inner.write_slot_data(slot, src);
        self.inner.entries[slot].block.store(block, Ordering::Relaxed);
        self.inner.entries[slot].valid.store(1, Ordering::Relaxed);
        self.inner.entries[slot].referenced = !prefetched;
        self.inner.entries[slot].prefetched = prefetched;
        self.inner.entries[slot].dirty = dirty;
        self.inner.table_insert(block, slot as u32);
        self.inner.used += 1;
        self.inner.telemetry.peak_used = self.inner.telemetry.peak_used.max(self.inner.used);
        true
    }

    /// Write-through update: updates cached blocks (and populates the cache)
    /// for a contiguous write starting at `first`.
    #[allow(dead_code)]
    pub fn write_through(&mut self, first: u64, data: &[u8]) {
        if self.inner.cap == 0 || data.len() % BLOCK_SIZE != 0 {
            return;
        }
        let blocks = data.len() / BLOCK_SIZE;
        for i in 0..blocks {
            let chunk: &[u8; BLOCK_SIZE] = data[i * BLOCK_SIZE..(i + 1) * BLOCK_SIZE]
                .try_into()
                .expect("chunk is BLOCK_SIZE");
            self.insert(first + i as u64, chunk, false);
            self.inner.stats.writes_updated = self.inner.stats.writes_updated.saturating_add(1);
        }
    }

    /// Invalidates a single block if present. Returns `true` if it was evicted.
    pub fn invalidate_block(&mut self, block: u64) -> bool {
        if self.inner.cap == 0 || self.inner.used == 0 {
            return false;
        }
        let _guard = Self::seq_begin(&self.seqlock);
        self.inner.invalidate_block_inner(block)
    }

    /// Invalidates `[first, first + count)` from the cache.
    pub fn invalidate_range(&mut self, first: u64, count: u64) {
        if self.inner.cap == 0 || self.inner.used == 0 || count == 0 {
            return;
        }
        let _guard = Self::seq_begin(&self.seqlock);
        // If invalidating more blocks than currently resident, scanning entries is faster.
        if count >= self.inner.cap as u64 {
            let end = first.saturating_add(count);
            for slot in 0..self.inner.cap {
                if self.inner.entries[slot].valid.load(Ordering::Relaxed) != 0 {
                    let b = self.inner.entries[slot].block.load(Ordering::Relaxed);
                    if b >= first && b < end {
                        self.inner.table_remove(b);
                        self.inner.entries[slot].reset();
                        self.inner.used -= 1;
                        self.inner.stats.invalidations = self.inner.stats.invalidations.saturating_add(1);
                    }
                }
            }
            return;
        }
        for i in 0..count {
            let _ = self.inner.invalidate_block_inner(first.saturating_add(i));
        }
    }

    /// Drops all cached blocks cleanly (e.g. on remount or device reset).
    pub fn clear(&mut self) {
        if self.inner.cap == 0 {
            return;
        }
        let _guard = Self::seq_begin(&self.seqlock);
        for e in self.inner.entries.iter_mut() {
            e.reset();
        }
        for t in self.inner.table.iter_mut() {
            t.store(EMPTY_SLOT, Ordering::Relaxed);
        }
        self.inner.used = 0;
        self.inner.clock_hand = 0;
    }
}

impl PageCacheInner {
    #[inline]
    fn hash_index(&self, block: u64) -> usize {
        // Fibonacci / splitmix64 finalizer step for uniform distribution over sequential LBAs.
        let mut h = block.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        h ^= h >> 30;
        h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        h ^= h >> 27;
        (h as usize) & self.table_mask
    }

    fn write_slot_data(&self, slot: usize, src: &[u8; BLOCK_SIZE]) {
        for (dst_w, chunk) in self.data[slot].iter().zip(src.chunks_exact(8)) {
            dst_w.store(u64::from_le_bytes(chunk.try_into().unwrap()), Ordering::Relaxed);
        }
    }

    fn read_slot_slice(&self, slot: usize, offset_in_block: usize, out: &mut [u8]) {
        let words = &self.data[slot];
        let mut off = offset_in_block;
        let mut dst_pos = 0usize;
        while dst_pos < out.len() {
            let word = words[off / 8].load(Ordering::Relaxed).to_le_bytes();
            let in_word = off % 8;
            let take = (8 - in_word).min(out.len() - dst_pos);
            out[dst_pos..dst_pos + take].copy_from_slice(&word[in_word..in_word + take]);
            off += take;
            dst_pos += take;
        }
    }

    fn find_slot(&self, block: u64) -> Option<usize> {
        if self.cap == 0 {
            return None;
        }
        let mut idx = self.hash_index(block);
        for _ in 0..=self.table_mask {
            let slot = self.table[idx].load(Ordering::Relaxed);
            if slot == EMPTY_SLOT {
                return None;
            }
            let s = slot as usize;
            if s < self.cap
                && self.entries[s].valid.load(Ordering::Relaxed) != 0
                && self.entries[s].block.load(Ordering::Relaxed) == block
            {
                return Some(s);
            }
            idx = (idx + 1) & self.table_mask;
        }
        None
    }

    fn table_insert(&mut self, block: u64, slot: u32) {
        let mut idx = self.hash_index(block);
        while self.table[idx].load(Ordering::Relaxed) != EMPTY_SLOT {
            idx = (idx + 1) & self.table_mask;
        }
        self.table[idx].store(slot, Ordering::Relaxed);
    }

    /// Removes `block` from the open-addressing hash table using backward-shift deletion.
    fn table_remove(&mut self, block: u64) {
        let mut i = self.hash_index(block);
        loop {
            let slot = self.table[i].load(Ordering::Relaxed);
            if slot == EMPTY_SLOT {
                return;
            }
            if self.entries[slot as usize].block.load(Ordering::Relaxed) == block {
                break;
            }
            i = (i + 1) & self.table_mask;
        }
        self.table[i].store(EMPTY_SLOT, Ordering::Relaxed);
        let mut j = (i + 1) & self.table_mask;
        loop {
            let moved_slot = self.table[j].load(Ordering::Relaxed);
            if moved_slot == EMPTY_SLOT {
                break;
            }
            let natural = self.hash_index(self.entries[moved_slot as usize].block.load(Ordering::Relaxed));
            let dist_from_natural = j.wrapping_sub(natural) & self.table_mask;
            let dist_from_hole = j.wrapping_sub(i) & self.table_mask;
            if dist_from_natural >= dist_from_hole {
                self.table[i].store(moved_slot, Ordering::Relaxed);
                self.table[j].store(EMPTY_SLOT, Ordering::Relaxed);
                i = j;
            }
            j = (j + 1) & self.table_mask;
        }
    }

    fn alloc_slot(&mut self) -> Option<usize> {
        if self.cap == 0 {
            return None;
        }
        if self.used < self.cap {
            for _ in 0..self.cap {
                let slot = self.clock_hand;
                self.clock_hand = (slot + 1) % self.cap;
                if self.entries[slot].valid.load(Ordering::Relaxed) == 0 {
                    return Some(slot);
                }
            }
        }
        let max_steps = self.cap.saturating_mul(2).max(1);
        for _ in 0..max_steps {
            let slot = self.clock_hand;
            self.clock_hand = (slot + 1) % self.cap;
            if self.entries[slot].valid.load(Ordering::Relaxed) == 0 {
                return Some(slot);
            }
            if self.entries[slot].dirty {
                continue;
            }
            if self.entries[slot].referenced {
                self.entries[slot].referenced = false;
            } else {
                let old_block = self.entries[slot].block.load(Ordering::Relaxed);
                self.table_remove(old_block);
                self.entries[slot].reset();
                self.used -= 1;
                self.stats.evictions = self.stats.evictions.saturating_add(1);
                return Some(slot);
            }
        }
        None
    }

    fn invalidate_block_inner(&mut self, block: u64) -> bool {
        let Some(slot) = self.find_slot(block) else {
            return false;
        };
        self.table_remove(block);
        self.entries[slot].reset();
        self.used -= 1;
        self.stats.invalidations = self.stats.invalidations.saturating_add(1);
        true
    }
}

/// One tracked sequential read stream.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StreamState {
    pub next_block: u64,
    pub window: usize,
    pub streak: u32,
    pub last_used: u64,
    pub active: bool,
}

impl StreamState {
    const EMPTY: Self = Self {
        next_block: 0,
        window: 0,
        streak: 0,
        last_used: 0,
        active: false,
    };
}

/// Multi-stream adaptive read-ahead tracker (up to [`MAX_STREAMS`] concurrent streams).
pub struct ReadAheadTracker {
    streams: [StreamState; MAX_STREAMS],
    tick: u64,
}

impl ReadAheadTracker {
    pub const fn new() -> Self {
        Self {
            streams: [StreamState::EMPTY; MAX_STREAMS],
            tick: 0,
        }
    }

    #[allow(dead_code)]
    pub fn reset(&mut self) {
        self.streams = [StreamState::EMPTY; MAX_STREAMS];
        self.tick = 0;
    }

    #[allow(dead_code)]
    pub fn active_streams(&self) -> usize {
        self.streams.iter().filter(|s| s.active).count()
    }

    #[allow(dead_code)]
    pub fn streams(&self) -> &[StreamState; MAX_STREAMS] {
        &self.streams
    }

    fn find_matching(&self, first: u64) -> Option<usize> {
        // Prefer exact sequential continuation over small forward gap.
        let mut gap_match = None;
        for (i, s) in self.streams.iter().enumerate() {
            if !s.active {
                continue;
            }
            if s.next_block == first {
                return Some(i);
            }
            if first > s.next_block && first <= s.next_block.saturating_add(STREAM_GAP_TOLERANCE) {
                gap_match = Some(i);
            }
        }
        gap_match
    }

    fn alloc_stream(&self) -> usize {
        if let Some(i) = self.streams.iter().position(|s| !s.active) {
            return i;
        }
        // Evict least-recently-used stream.
        let mut victim = 0;
        let mut oldest = self.streams[0].last_used;
        for i in 1..MAX_STREAMS {
            if self.streams[i].last_used < oldest {
                oldest = self.streams[i].last_used;
                victim = i;
            }
        }
        victim
    }

    /// Observes a read that required device I/O and returns the adaptive number of
    /// additional read-ahead blocks to fetch in the same batched device command.
    pub fn observe_miss(
        &mut self,
        first: u64,
        count: u64,
        hint_ahead: usize,
        max_ahead: usize,
    ) -> usize {
        self.tick = self.tick.saturating_add(1);
        let next = first.saturating_add(count);

        if let Some(idx) = self.find_matching(first) {
            let s = &mut self.streams[idx];
            s.streak = s.streak.saturating_add(1);
            s.window = if s.window == 0 {
                INITIAL_AHEAD_WINDOW
            } else {
                (s.window.saturating_mul(2)).min(MAX_AHEAD_WINDOW)
            };
            s.next_block = next;
            s.last_used = self.tick;
            return s.window.max(hint_ahead).min(max_ahead);
        }

        let idx = self.alloc_stream();
        let initial_window = if hint_ahead > 0 { INITIAL_AHEAD_WINDOW } else { 0 };
        self.streams[idx] = StreamState {
            next_block: next,
            window: initial_window,
            streak: 0,
            last_used: self.tick,
            active: true,
        };
        if hint_ahead > 0 {
            initial_window.max(hint_ahead).min(max_ahead)
        } else {
            0
        }
    }

    /// Observes a read that was fully satisfied from the page cache, advancing the
    /// matching stream's expected next LBA without prematurely doubling its window.
    pub fn observe_hit(&mut self, first: u64, count: u64) {
        self.tick = self.tick.saturating_add(1);
        let next = first.saturating_add(count);
        if let Some(idx) = self.find_matching(first) {
            let s = &mut self.streams[idx];
            s.next_block = next;
            s.last_used = self.tick;
        }
    }
}

/// Accounting summary returned by [`read_cached_run`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ReadOutcome {
    /// Number of device read commands issued.
    pub device_calls: u64,
    /// Demand payload bytes fetched from the device (excludes speculative ahead bytes).
    pub demand_device_bytes: usize,
    /// Bytes satisfied from previously read-ahead (prefetched) cache pages.
    pub readahead_hit_bytes: usize,
    /// Bytes satisfied from already-warm demand-cached pages.
    pub cache_hit_bytes: usize,
}

/// Reads `[first, first + out.len() / BLOCK_SIZE)` using `cache` and `tracker`,
/// issuing `read_device` only for contiguous missing ranges (and batching adaptive
/// read-ahead onto the tail miss when `enable_readahead` is true).
pub fn read_cached_run<F>(
    cache: &mut PageCache,
    tracker: &mut ReadAheadTracker,
    disk_blocks: u64,
    first: u64,
    out: &mut [u8],
    staging: &mut [u8],
    enable_readahead: bool,
    hint_ahead: usize,
    mut read_device: F,
) -> Result<ReadOutcome, ()>
where
    F: FnMut(u64, usize, &mut [u8]) -> Result<(), ()>,
{
    if out.is_empty() || out.len() % BLOCK_SIZE != 0 || staging.len() < BLOCK_SIZE {
        return Err(());
    }
    let count = out.len() / BLOCK_SIZE;
    let max_run_blocks = staging.len() / BLOCK_SIZE;
    let mut outcome = ReadOutcome::default();

    let mut i = 0usize;
    while i < count {
        let block = first.saturating_add(i as u64);
        let dst: &mut [u8; BLOCK_SIZE] = (&mut out[i * BLOCK_SIZE..(i + 1) * BLOCK_SIZE])
            .try_into()
            .map_err(|_| ())?;
        if let Some(was_prefetched) = cache.get(block, dst) {
            if was_prefetched {
                outcome.readahead_hit_bytes += BLOCK_SIZE;
            } else {
                outcome.cache_hit_bytes += BLOCK_SIZE;
            }
            i += 1;
            continue;
        }

        // Contiguous missing range starting at `i`, bounded by `max_run_blocks`.
        let start = i;
        let mut end = i + 1;
        while end < count && (end - start) < max_run_blocks {
            if cache.contains(first.saturating_add(end as u64)) {
                break;
            }
            cache.record_miss();
            end += 1;
        }

        let run_blocks = end - start;
        let run_first = first.saturating_add(start as u64);

        // Attach adaptive read-ahead to the trailing miss when enabled and cache is active.
        let extra_ahead = if enable_readahead && end == count && cache.capacity() > 0 {
            let room_in_buf = max_run_blocks.saturating_sub(run_blocks);
            let room_on_disk = disk_blocks
                .saturating_sub(first.saturating_add(count as u64))
                .min(usize::MAX as u64) as usize;
            let room_in_cache = (cache.capacity() / 2).max(1);
            let max_ahead = room_in_buf.min(room_on_disk).min(room_in_cache);
            tracker.observe_miss(first, count as u64, hint_ahead, max_ahead)
        } else {
            0
        };

        let fetch_blocks = run_blocks + extra_ahead;
        let fetch_bytes = fetch_blocks * BLOCK_SIZE;
        read_device(run_first, fetch_blocks, &mut staging[..fetch_bytes])?;

        outcome.device_calls += 1;
        outcome.demand_device_bytes += run_blocks * BLOCK_SIZE;

        // Copy demand blocks to caller and populate cache.
        let demand_bytes = run_blocks * BLOCK_SIZE;
        out[start * BLOCK_SIZE..end * BLOCK_SIZE].copy_from_slice(&staging[..demand_bytes]);
        for k in 0..run_blocks {
            let chunk: &[u8; BLOCK_SIZE] = staging[k * BLOCK_SIZE..(k + 1) * BLOCK_SIZE]
                .try_into()
                .map_err(|_| ())?;
            cache.insert(run_first.saturating_add(k as u64), chunk, false);
        }

        // Populate read-ahead blocks into the page cache directly.
        for k in 0..extra_ahead {
            let off = (run_blocks + k) * BLOCK_SIZE;
            let chunk: &[u8; BLOCK_SIZE] = staging[off..off + BLOCK_SIZE]
                .try_into()
                .map_err(|_| ())?;
            cache.insert(
                run_first.saturating_add((run_blocks + k) as u64),
                chunk,
                true,
            );
        }

        i = end;
    }

    if outcome.device_calls == 0 {
        if enable_readahead {
            tracker.observe_hit(first, count as u64);
        }
    } else {
        cache.note_elastic_io();
    }

    Ok(outcome)
}
