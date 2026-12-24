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

#[derive(Clone, Copy)]
struct CacheEntry {
    block: u64,
    valid: bool,
    referenced: bool,
    prefetched: bool,
    dirty: bool,
}

impl CacheEntry {
    const EMPTY: Self = Self {
        block: 0,
        valid: false,
        referenced: false,
        prefetched: false,
        dirty: false,
    };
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

/// Elastic-budget file data page cache indexed by block LBA.
pub struct PageCache {
    data: Vec<[u8; BLOCK_SIZE]>,
    entries: Vec<CacheEntry>,
    table: Vec<u32>,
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

impl PageCache {
    /// Creates an empty pass-through cache (capacity 0, no heap allocation).
    pub const fn empty() -> Self {
        Self {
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
        }
    }

    /// Creates an empty elastic cache (`elastic = true`) that can warm up later
    /// when transient startup memory pressure clears.
    #[allow(dead_code)]
    pub const fn empty_elastic() -> Self {
        let mut c = Self::empty();
        c.elastic = true;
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

        let mut data: Vec<[u8; BLOCK_SIZE]> = Vec::new();
        data.try_reserve_exact(capacity).ok()?;
        data.resize(capacity, [0u8; BLOCK_SIZE]);

        let mut entries: Vec<CacheEntry> = Vec::new();
        entries.try_reserve_exact(capacity).ok()?;
        entries.resize(capacity, CacheEntry::EMPTY);

        let mut table: Vec<u32> = Vec::new();
        table.try_reserve_exact(table_len).ok()?;
        table.resize(table_len, EMPTY_SLOT);

        Some(Self {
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
        cache.elastic = true;
        cache.ceiling = ceiling;
        cache.telemetry.peak_capacity = cache.cap;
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
                cache.telemetry.last_pressure = effective_pressure;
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
            current_ceiling: self.ceiling,
            current_slots_ceiling: self.ceiling,
            active_capacity: self.cap,
            active_used: self.used,
            shrinks: self.telemetry.shrinks as u64,
            grows: self.telemetry.grows as u64,
            oom_fallbacks: self.telemetry.oom_fallbacks as u64,
            dirty_retained_on_shrink: self.telemetry.dirty_retained_on_shrink as u64,
            peak_capacity: self.telemetry.peak_capacity,
            peak_used: self.telemetry.peak_used,
            last_pressure: self.telemetry.last_pressure,
        }
    }

    /// Number of dirty (unflushed) blocks currently resident.
    #[inline]
    pub fn dirty_count(&self) -> usize {
        self.entries.iter().filter(|e| e.valid && e.dirty).count()
    }

    /// Applies an updated system RAM snapshot, accounting for `self`'s own cache
    /// footprint and hysteresis so `pressure == 0` never causes self-eviction thrash.
    pub fn apply_ram_snapshot(&mut self, ram: RamSnapshot) {
        self.telemetry.last_pressure = ram.pressure;
        let self_bytes = (self.cap as u64).saturating_mul(BLOCK_SIZE as u64);
        let target = page_cache_ceiling_with_self(
            ram.total_ram_bytes,
            ram.free_ram_bytes,
            self_bytes,
            ram.pressure,
        );
        if self.oom_capped
            && ram.pressure == 0
            && (target > self.telemetry.last_failed_ceiling as usize
                || (ram.free_ram_bytes / MIB)
                    >= (self.telemetry.last_oom_free_mib as u64).saturating_add(64))
        {
            self.oom_capped = false;
        }
        self.apply_ceiling_with_pressure(target, ram.pressure);
    }

    /// Queries live system RAM/pressure on SexOS and adjusts the ceiling accordingly.
    pub fn refresh_from_system(&mut self) {
        if !self.elastic {
            return;
        }
        #[cfg(target_os = "none")]
        let heap_total = sex_rt::heap_usage().total as u64;
        #[cfg(not(target_os = "none"))]
        let heap_total = 0u64;
        if let Some(ram) = probe_system_ram(heap_total) {
            if self.oom_capped && self.telemetry.last_oom_free_mib == 0 {
                self.telemetry.last_oom_free_mib = (ram.free_ram_bytes / MIB).min(u32::MAX as u64) as u32;
            }
            self.apply_ram_snapshot(ram);
        }
    }

    /// Polls live pressure (rate-limited by caller/idle loop) without touching hot hits.
    #[allow(dead_code)]
    pub fn poll_pressure(&mut self) {
        if !self.elastic {
            return;
        }
        #[cfg(target_os = "none")]
        {
            let p = sex_pdx::program_memory::pressure().min(u8::MAX as u64) as u8;
            if p != self.telemetry.last_pressure || (p == 0 && self.cap == 0 && self.ceiling == 0) {
                self.refresh_from_system();
            }
        }
    }

    fn note_elastic_io(&mut self) {
        if !self.elastic {
            return;
        }
        if self.cap == 0 && self.ceiling == 0 {
            self.telemetry.ops_since_refresh = self.telemetry.ops_since_refresh.wrapping_add(1);
            if self.telemetry.ops_since_refresh >= 16 {
                self.telemetry.ops_since_refresh = 0;
                self.refresh_from_system();
            }
            return;
        }
        self.telemetry.ops_since_refresh = self.telemetry.ops_since_refresh.saturating_add(1);
        if self.telemetry.ops_since_refresh >= 64 {
            self.telemetry.ops_since_refresh = 0;
            self.refresh_from_system();
        }
    }

    fn apply_ceiling_with_pressure(&mut self, new_ceiling: usize, pressure: u8) {
        self.elastic = true;
        self.ceiling = new_ceiling;
        if new_ceiling < self.cap && exceeds_shrink_hysteresis(self.cap, new_ceiling, pressure) {
            let _ = self.shrink_to(new_ceiling);
        }
    }

    /// Updates the elastic block ceiling; shrinks if `new_ceiling` drops below hysteresis
    /// (or immediately when `new_ceiling == 0`).
    #[allow(dead_code)]
    pub fn apply_ceiling(&mut self, new_ceiling: usize) {
        if self.oom_capped && new_ceiling > self.telemetry.last_failed_ceiling as usize {
            self.oom_capped = false;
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
        if new_cap <= self.cap {
            return true;
        }
        let Some(new_table_len) = new_cap.checked_mul(2).and_then(|n| n.checked_next_power_of_two()) else {
            self.telemetry.oom_fallbacks = self.telemetry.oom_fallbacks.saturating_add(1);
            self.telemetry.last_failed_ceiling = new_cap.min(u32::MAX as usize) as u32;
            return false;
        };
        let add = new_cap - self.cap;

        let mut new_table: Vec<u32> = Vec::new();
        if new_table.try_reserve_exact(new_table_len).is_err() {
            self.telemetry.oom_fallbacks = self.telemetry.oom_fallbacks.saturating_add(1);
            self.telemetry.last_failed_ceiling = new_cap.min(u32::MAX as usize) as u32;
            return false;
        }
        if self.data.try_reserve_exact(add).is_err() {
            self.telemetry.oom_fallbacks = self.telemetry.oom_fallbacks.saturating_add(1);
            self.telemetry.last_failed_ceiling = new_cap.min(u32::MAX as usize) as u32;
            return false;
        }
        if self.entries.try_reserve_exact(add).is_err() {
            self.telemetry.oom_fallbacks = self.telemetry.oom_fallbacks.saturating_add(1);
            self.telemetry.last_failed_ceiling = new_cap.min(u32::MAX as usize) as u32;
            return false;
        }

        self.data.resize(new_cap, [0u8; BLOCK_SIZE]);
        self.entries.resize(new_cap, CacheEntry::EMPTY);
        new_table.resize(new_table_len, EMPTY_SLOT);

        let old_cap = self.cap;
        self.table = new_table;
        self.table_mask = new_table_len - 1;
        self.cap = new_cap;
        self.clock_hand = old_cap;
        for slot in 0..new_cap {
            if self.entries[slot].valid {
                self.table_insert(self.entries[slot].block, slot as u32);
            }
        }
        self.telemetry.grows = self.telemetry.grows.saturating_add(1);
        self.telemetry.peak_capacity = self.telemetry.peak_capacity.max(self.cap);
        true
    }

    /// Fallibly repacks `data`, `entries`, and `table` into smaller allocations using
    /// `try_reserve_exact`. Never calls `Vec::shrink_to_fit()` (which could abort on
    /// allocators without `realloc`). If any `try_reserve_exact` fails, keeps existing
    /// truncated storage 100% intact.
    fn try_repack_smaller(&mut self) {
        if self.cap == 0 || self.data.capacity() <= self.cap.saturating_mul(2) {
            return;
        }
        let new_table_len = self.table.len();
        let mut new_data: Vec<[u8; BLOCK_SIZE]> = Vec::new();
        if new_data.try_reserve_exact(self.cap).is_err() {
            self.telemetry.oom_fallbacks = self.telemetry.oom_fallbacks.saturating_add(1);
            return;
        }
        let mut new_entries: Vec<CacheEntry> = Vec::new();
        if new_entries.try_reserve_exact(self.cap).is_err() {
            self.telemetry.oom_fallbacks = self.telemetry.oom_fallbacks.saturating_add(1);
            return;
        }
        let mut new_table: Vec<u32> = Vec::new();
        if new_table.try_reserve_exact(new_table_len).is_err() {
            self.telemetry.oom_fallbacks = self.telemetry.oom_fallbacks.saturating_add(1);
            return;
        }

        new_data.extend_from_slice(&self.data[..self.cap]);
        new_entries.extend_from_slice(&self.entries[..self.cap]);
        new_table.extend_from_slice(&self.table[..new_table_len]);

        self.data = new_data;
        self.entries = new_entries;
        self.table = new_table;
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
        if target_cap >= self.cap {
            return 0;
        }
        let mut evicted = 0usize;
        if self.used > target_cap {
            let max_steps = self.cap.saturating_mul(2).max(1);
            let mut steps = 0usize;
            while self.used > target_cap && steps < max_steps {
                let slot = self.clock_hand;
                self.clock_hand = (slot + 1) % self.cap;
                steps += 1;
                if !self.entries[slot].valid || self.entries[slot].dirty {
                    continue;
                }
                if self.entries[slot].referenced {
                    self.entries[slot].referenced = false;
                } else {
                    let old_block = self.entries[slot].block;
                    self.table_remove(old_block);
                    self.entries[slot] = CacheEntry::EMPTY;
                    self.used -= 1;
                    self.stats.evictions = self.stats.evictions.saturating_add(1);
                    evicted += 1;
                }
            }
        }

        let dirty_remaining = self.dirty_count();
        let effective_target = target_cap.max(dirty_remaining);
        if dirty_remaining > target_cap {
            self.telemetry.dirty_retained_on_shrink = self
                .telemetry
                .dirty_retained_on_shrink
                .saturating_add(dirty_remaining.min(u32::MAX as usize) as u32);
        }
        if effective_target >= self.cap {
            self.telemetry.shrinks = self.telemetry.shrinks.saturating_add(1);
            return evicted;
        }

        if effective_target == 0 {
            self.data = Vec::new();
            self.entries = Vec::new();
            self.table = Vec::new();
            self.table_mask = 0;
            self.cap = 0;
            self.used = 0;
            self.clock_hand = 0;
            self.telemetry.shrinks = self.telemetry.shrinks.saturating_add(1);
            return evicted;
        }

        // Compact surviving entries from [effective_target..self.cap) into [0..effective_target).
        let mut dst = 0usize;
        for src in effective_target..self.cap {
            if !self.entries[src].valid {
                continue;
            }
            while dst < effective_target && self.entries[dst].valid {
                dst += 1;
            }
            if dst < effective_target {
                self.data.swap(dst, src);
                self.entries.swap(dst, src);
                dst += 1;
            }
        }

        let new_table_len = (effective_target * 2).next_power_of_two().min(self.table.len());
        for slot in &mut self.table[..new_table_len] {
            *slot = EMPTY_SLOT;
        }
        self.table_mask = new_table_len - 1;
        for slot in 0..effective_target {
            if self.entries[slot].valid {
                self.table_insert(self.entries[slot].block, slot as u32);
            }
        }

        self.data.truncate(effective_target);
        self.entries.truncate(effective_target);
        self.table.truncate(new_table_len);
        self.cap = effective_target;
        self.clock_hand %= effective_target;
        self.try_repack_smaller();
        self.telemetry.shrinks = self.telemetry.shrinks.saturating_add(1);
        evicted
    }

    /// Approximate heap bytes currently owned by this cache (`0` for `PageCache::empty()`).
    #[inline]
    #[allow(dead_code)]
    pub fn heap_bytes(&self) -> usize {
        self.data.capacity() * BLOCK_SIZE
            + self.entries.capacity() * core::mem::size_of::<CacheEntry>()
            + self.table.capacity() * core::mem::size_of::<u32>()
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        self.cap
    }

    #[inline]
    #[allow(dead_code)]
    pub fn len(&self) -> usize {
        self.used
    }

    #[inline]
    #[allow(dead_code)]
    pub fn is_empty(&self) -> bool {
        self.used == 0
    }

    #[inline]
    pub fn stats(&self) -> CacheStats {
        CacheStats {
            capacity: self.cap,
            used: self.used,
            ..self.stats
        }
    }

    #[inline]
    fn hash_index(&self, block: u64) -> usize {
        // Fibonacci / splitmix64 finalizer step for uniform distribution over sequential LBAs.
        let mut h = block.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        h ^= h >> 30;
        h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        h ^= h >> 27;
        (h as usize) & self.table_mask
    }

    fn find_slot(&self, block: u64) -> Option<usize> {
        if self.cap == 0 {
            return None;
        }
        let mut idx = self.hash_index(block);
        loop {
            let slot = self.table[idx];
            if slot == EMPTY_SLOT {
                return None;
            }
            let s = slot as usize;
            if self.entries[s].valid && self.entries[s].block == block {
                return Some(s);
            }
            idx = (idx + 1) & self.table_mask;
        }
    }

    fn table_insert(&mut self, block: u64, slot: u32) {
        let mut idx = self.hash_index(block);
        while self.table[idx] != EMPTY_SLOT {
            idx = (idx + 1) & self.table_mask;
        }
        self.table[idx] = slot;
    }

    /// Removes `block` from the open-addressing hash table using backward-shift deletion.
    fn table_remove(&mut self, block: u64) {
        let mut i = self.hash_index(block);
        loop {
            let slot = self.table[i];
            if slot == EMPTY_SLOT {
                return;
            }
            if self.entries[slot as usize].block == block {
                break;
            }
            i = (i + 1) & self.table_mask;
        }
        self.table[i] = EMPTY_SLOT;
        let mut j = (i + 1) & self.table_mask;
        while self.table[j] != EMPTY_SLOT {
            let moved_slot = self.table[j];
            let natural = self.hash_index(self.entries[moved_slot as usize].block);
            let dist_from_natural = j.wrapping_sub(natural) & self.table_mask;
            let dist_from_hole = j.wrapping_sub(i) & self.table_mask;
            if dist_from_natural >= dist_from_hole {
                self.table[i] = moved_slot;
                self.table[j] = EMPTY_SLOT;
                i = j;
            }
            j = (j + 1) & self.table_mask;
        }
    }

    /// Checks whether `block` is resident without updating stats or CLOCK bits.
    #[inline]
    pub fn contains(&self, block: u64) -> bool {
        self.find_slot(block).is_some()
    }

    #[inline]
    pub fn record_miss(&mut self) {
        self.stats.misses = self.stats.misses.saturating_add(1);
    }

    /// Looks up `block`. On hit, copies into `out`, marks the page referenced,
    /// and returns `Some(was_prefetched)`. On miss, increments `misses` and returns `None`.
    pub fn get(&mut self, block: u64, out: &mut [u8; BLOCK_SIZE]) -> Option<bool> {
        let Some(slot) = self.find_slot(block) else {
            self.stats.misses = self.stats.misses.saturating_add(1);
            return None;
        };
        let entry = &mut self.entries[slot];
        let was_prefetched = entry.prefetched;
        entry.referenced = true;
        entry.prefetched = false;
        self.stats.hits = self.stats.hits.saturating_add(1);
        if was_prefetched {
            self.stats.readahead_hits = self.stats.readahead_hits.saturating_add(1);
        }
        out.copy_from_slice(&self.data[slot]);
        Some(was_prefetched)
    }

    fn alloc_slot(&mut self) -> Option<usize> {
        if self.cap == 0 {
            return None;
        }
        if self.used < self.cap {
            for _ in 0..self.cap {
                let slot = self.clock_hand;
                self.clock_hand = (slot + 1) % self.cap;
                if !self.entries[slot].valid {
                    return Some(slot);
                }
            }
        }
        let max_steps = self.cap.saturating_mul(2).max(1);
        for _ in 0..max_steps {
            let slot = self.clock_hand;
            self.clock_hand = (slot + 1) % self.cap;
            if !self.entries[slot].valid {
                return Some(slot);
            }
            if self.entries[slot].dirty {
                continue;
            }
            if self.entries[slot].referenced {
                self.entries[slot].referenced = false;
            } else {
                let old_block = self.entries[slot].block;
                self.table_remove(old_block);
                self.entries[slot] = CacheEntry::EMPTY;
                self.used -= 1;
                self.stats.evictions = self.stats.evictions.saturating_add(1);
                return Some(slot);
            }
        }
        None
    }

    fn insert_inner(&mut self, block: u64, src: &[u8; BLOCK_SIZE], prefetched: bool, dirty: bool) -> bool {
        if self.cap == 0 {
            if self.elastic && self.ceiling > 0 && !self.oom_capped {
                let init = self.ceiling.min(PAGE_CACHE_INITIAL_ELASTIC_BLOCKS).max(1);
                if !self.grow_capacity(init) {
                    self.oom_capped = true;
                    self.telemetry.last_failed_ceiling = self.ceiling.min(u32::MAX as usize) as u32;
                    return false;
                }
            } else {
                return false;
            }
        }
        if let Some(slot) = self.find_slot(block) {
            if !prefetched || dirty {
                self.data[slot].copy_from_slice(src);
                self.entries[slot].referenced = true;
                self.entries[slot].prefetched = false;
                if dirty {
                    self.entries[slot].dirty = true;
                }
            }
            return true;
        }
        if self.used == self.cap && self.elastic && self.cap < self.ceiling && !self.oom_capped {
            let next_cap = self.cap.saturating_mul(2).max(1).min(self.ceiling);
            if !self.grow_capacity(next_cap) {
                self.oom_capped = true;
                self.telemetry.last_failed_ceiling = self.ceiling.min(u32::MAX as usize) as u32;
            }
        }
        let Some(slot) = self.alloc_slot() else {
            return false;
        };
        self.data[slot].copy_from_slice(src);
        self.entries[slot] = CacheEntry {
            block,
            valid: true,
            referenced: !prefetched,
            prefetched,
            dirty,
        };
        self.table_insert(block, slot as u32);
        self.used += 1;
        self.telemetry.peak_used = self.telemetry.peak_used.max(self.used);
        true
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
        let Some(slot) = self.find_slot(block) else {
            return false;
        };
        self.entries[slot].dirty = false;
        true
    }

    /// Write-through update: updates cached blocks (and populates the cache)
    /// for a contiguous write starting at `first`.
    #[allow(dead_code)]
    pub fn write_through(&mut self, first: u64, data: &[u8]) {
        if self.cap == 0 || data.len() % BLOCK_SIZE != 0 {
            return;
        }
        let blocks = data.len() / BLOCK_SIZE;
        for i in 0..blocks {
            let chunk: &[u8; BLOCK_SIZE] = data[i * BLOCK_SIZE..(i + 1) * BLOCK_SIZE]
                .try_into()
                .expect("chunk is BLOCK_SIZE");
            self.insert(first + i as u64, chunk, false);
            self.stats.writes_updated = self.stats.writes_updated.saturating_add(1);
        }
    }

    /// Invalidates a single block if present. Returns `true` if it was evicted.
    pub fn invalidate_block(&mut self, block: u64) -> bool {
        let Some(slot) = self.find_slot(block) else {
            return false;
        };
        self.table_remove(block);
        self.entries[slot] = CacheEntry::EMPTY;
        self.used -= 1;
        self.stats.invalidations = self.stats.invalidations.saturating_add(1);
        true
    }

    /// Invalidates `[first, first + count)` from the cache.
    pub fn invalidate_range(&mut self, first: u64, count: u64) {
        if self.cap == 0 || self.used == 0 || count == 0 {
            return;
        }
        // If invalidating more blocks than currently resident, scanning entries is faster.
        if count >= self.cap as u64 {
            let end = first.saturating_add(count);
            for slot in 0..self.cap {
                if self.entries[slot].valid {
                    let b = self.entries[slot].block;
                    if b >= first && b < end {
                        self.table_remove(b);
                        self.entries[slot] = CacheEntry::EMPTY;
                        self.used -= 1;
                        self.stats.invalidations = self.stats.invalidations.saturating_add(1);
                    }
                }
            }
            return;
        }
        for i in 0..count {
            let _ = self.invalidate_block(first.saturating_add(i));
        }
    }

    /// Drops all cached blocks cleanly (e.g. on remount or device reset).
    pub fn clear(&mut self) {
        if self.cap == 0 {
            return;
        }
        for e in self.entries.iter_mut() {
            *e = CacheEntry::EMPTY;
        }
        for t in self.table.iter_mut() {
            *t = EMPTY_SLOT;
        }
        self.used = 0;
        self.clock_hand = 0;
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
