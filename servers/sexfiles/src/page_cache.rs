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
use core::cell::UnsafeCell;
use core::sync::atomic::{fence, AtomicBool, AtomicU32, AtomicU64, AtomicU8, Ordering};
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
}

impl CacheEntry {
    fn empty() -> Self {
        Self {
            block: AtomicU64::new(0),
            valid: AtomicU8::new(0),
        }
    }

    fn reset(&self) {
        self.block.store(0, Ordering::Relaxed);
        self.valid.store(0, Ordering::Relaxed);
    }

    fn clone_relaxed(&self) -> Self {
        Self {
            block: AtomicU64::new(self.block.load(Ordering::Relaxed)),
            valid: AtomicU8::new(self.valid.load(Ordering::Relaxed)),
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
    peak_capacity: u32,
    peak_used: u32,
    last_pressure: u8,
    ops_since_refresh: u8,
}

#[derive(Clone, Copy, Default)]
struct CacheEntryFlags {
    referenced: bool,
    prefetched: bool,
    dirty: bool,
}

#[derive(Clone, Copy, Default)]
struct WriterStats {
    hits: u64,
    misses: u64,
    readahead_hits: u64,
    evictions: u64,
    writes_updated: u64,
    invalidations: u64,
}

struct WriterMeta {
    used: usize,
    clock_hand: usize,
    ceiling: usize,
    elastic: bool,
    oom_capped: bool,
    stats: WriterStats,
    telemetry: CompactElastic,
    flags: Vec<CacheEntryFlags>,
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
    meta: UnsafeCell<WriterMeta>,
}

pub struct PageCache {
    seqlock: AtomicU64,
    published: AtomicBool,
    inner: UnsafeCell<PageCacheInner>,
}

// SAFETY: All non-atomic `WriterMeta` mutations happen exclusively from `sexfiles`'s
// single service writer loop; concurrent lock-free readers inside `EXPORT_FILES_PEEK`
// only read immutable `cap`/`table_mask` and atomic `seqlock`/`table`/`entries`/`data`.
unsafe impl Send for PageCache {}
unsafe impl Sync for PageCache {}

impl PageCache {
    #[inline]
    fn inner(&self) -> &PageCacheInner {
        unsafe { &*self.inner.get() }
    }

    #[inline]
    #[allow(clippy::mut_from_ref)]
    fn inner_mut(&self) -> &mut PageCacheInner {
        unsafe { &mut *self.inner.get() }
    }

    /// Marks this `PageCache` as published to lockless PKU gate readers (`AtomicPtr<PageCache>`).
    /// Once published, `data`, `entries`, and `table` backing buffers are frozen in place
    /// and never reallocated or freed by `grow_capacity` or `shrink_to`.
    #[inline]
    pub fn mark_published(&self) {
        self.published.store(true, Ordering::Release);
    }

    /// Returns raw backing buffer pointers `(data_ptr, entries_ptr, table_ptr)` for host tests
    /// verifying zero-reallocation invariants on published caches.
    #[cfg(test)]
    #[allow(dead_code)]
    pub fn backing_ptrs(&self) -> (usize, usize, usize) {
        let inner = self.inner();
        (
            inner.data.as_ptr() as usize,
            inner.entries.as_ptr() as usize,
            inner.table.as_ptr() as usize,
        )
    }

    /// Creates an empty pass-through cache (capacity 0, no heap allocation).
    pub const fn empty() -> Self {
        Self {
            seqlock: AtomicU64::new(0),
            published: AtomicBool::new(false),
            inner: UnsafeCell::new(PageCacheInner {
                data: Vec::new(),
                entries: Vec::new(),
                table: Vec::new(),
                table_mask: 0,
                cap: 0,
                meta: UnsafeCell::new(WriterMeta {
                    used: 0,
                    clock_hand: 0,
                    ceiling: 0,
                    elastic: false,
                    oom_capped: false,
                    stats: WriterStats {
                        hits: 0,
                        misses: 0,
                        readahead_hits: 0,
                        evictions: 0,
                        writes_updated: 0,
                        invalidations: 0,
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
                    flags: Vec::new(),
                }),
            }),
        }
    }

    /// Creates an empty elastic cache (`elastic = true`) that can warm up later
    /// when transient startup memory pressure clears.
    #[allow(dead_code)]
    pub const fn empty_elastic() -> Self {
        let mut c = Self::empty();
        c.inner.get_mut().meta.get_mut().elastic = true;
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

        let mut flags: Vec<CacheEntryFlags> = Vec::new();
        flags.try_reserve_exact(capacity).ok()?;
        flags.resize(capacity, CacheEntryFlags::default());

        let mut table: Vec<AtomicU32> = Vec::new();
        table.try_reserve_exact(table_len).ok()?;
        table.resize_with(table_len, || AtomicU32::new(EMPTY_SLOT));

        Some(Self {
            seqlock: AtomicU64::new(0),
            published: AtomicBool::new(false),
            inner: UnsafeCell::new(PageCacheInner {
                data,
                entries,
                table,
                table_mask: table_len - 1,
                cap: capacity,
                meta: UnsafeCell::new(WriterMeta {
                    used: 0,
                    clock_hand: 0,
                    ceiling: capacity,
                    elastic: false,
                    oom_capped: false,
                    stats: WriterStats::default(),
                    telemetry: CompactElastic {
                        peak_capacity: capacity.min(u32::MAX as usize) as u32,
                        ..CompactElastic::default()
                    },
                    flags,
                }),
            }),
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
        let inner = cache.inner();
        let meta = unsafe { &mut *inner.meta.get() };
        meta.elastic = true;
        meta.ceiling = ceiling;
        meta.telemetry.peak_capacity = inner.cap.min(u32::MAX as usize) as u32;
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
                let cache = Self::new_elastic(ceiling);
                unsafe { (*cache.inner().meta.get()).telemetry.last_pressure = effective_pressure };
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
        let inner = self.inner();
        let meta = unsafe { &*inner.meta.get() };
        ElasticTelemetry {
            current_ceiling: meta.ceiling,
            current_slots_ceiling: meta.ceiling,
            active_capacity: inner.cap,
            active_used: meta.used,
            shrinks: meta.telemetry.shrinks as u64,
            grows: meta.telemetry.grows as u64,
            oom_fallbacks: meta.telemetry.oom_fallbacks as u64,
            dirty_retained_on_shrink: meta.telemetry.dirty_retained_on_shrink as u64,
            peak_capacity: meta.telemetry.peak_capacity as usize,
            peak_used: meta.telemetry.peak_used as usize,
            last_pressure: meta.telemetry.last_pressure,
        }
    }

    /// Number of dirty (unflushed) blocks currently resident.
    #[inline]
    pub fn dirty_count(&self) -> usize {
        let inner = self.inner();
        let meta = unsafe { &*inner.meta.get() };
        inner
            .entries
            .iter()
            .zip(meta.flags.iter())
            .filter(|(e, f)| e.valid.load(Ordering::Relaxed) != 0 && f.dirty)
            .count()
    }

    /// Applies an updated system RAM snapshot, accounting for `self`'s own cache
    /// footprint and hysteresis so `pressure == 0` never causes self-eviction thrash.
    pub fn apply_ram_snapshot(&self, ram: RamSnapshot) {
        let target = {
            let inner = self.inner();
            let meta = unsafe { &mut *inner.meta.get() };
            meta.telemetry.last_pressure = ram.pressure;
            let self_bytes = (inner.cap as u64).saturating_mul(BLOCK_SIZE as u64);
            let target = page_cache_ceiling_with_self(
                ram.total_ram_bytes,
                ram.free_ram_bytes,
                self_bytes,
                ram.pressure,
            );
            if meta.oom_capped
                && ram.pressure == 0
                && (target > meta.telemetry.last_failed_ceiling as usize
                    || (ram.free_ram_bytes / MIB)
                        >= (meta.telemetry.last_oom_free_mib as u64).saturating_add(64))
            {
                meta.oom_capped = false;
            }
            target
        };
        self.apply_ceiling_with_pressure(target, ram.pressure);
    }

    /// Queries live system RAM/pressure on SexOS and adjusts the ceiling accordingly.
    pub fn refresh_from_system(&self) {
        let elastic = {
            let meta = unsafe { &*self.inner().meta.get() };
            meta.elastic
        };
        if !elastic {
            return;
        }
        #[cfg(target_os = "none")]
        let heap_total = sex_rt::heap_usage().total as u64;
        #[cfg(not(target_os = "none"))]
        let heap_total = 0u64;
        if let Some(ram) = probe_system_ram(heap_total) {
            {
                let meta = unsafe { &mut *self.inner().meta.get() };
                if meta.oom_capped && meta.telemetry.last_oom_free_mib == 0 {
                    meta.telemetry.last_oom_free_mib =
                        (ram.free_ram_bytes / MIB).min(u32::MAX as u64) as u32;
                }
            }
            self.apply_ram_snapshot(ram);
        }
    }

    /// Polls live pressure (rate-limited by caller/idle loop) without touching hot hits.
    #[allow(dead_code)]
    pub fn poll_pressure(&self) {
        let should_refresh = {
            let inner = self.inner();
            let meta = unsafe { &*inner.meta.get() };
            if !meta.elastic {
                false
            } else {
                #[cfg(target_os = "none")]
                {
                    let p = sex_pdx::program_memory::pressure().min(u8::MAX as u64) as u8;
                    p != meta.telemetry.last_pressure
                        || (p == 0 && inner.cap == 0 && meta.ceiling == 0)
                }
                #[cfg(not(target_os = "none"))]
                {
                    false
                }
            }
        };
        if should_refresh {
            self.refresh_from_system();
        }
    }

    fn note_elastic_io(&self) {
        let should_refresh = {
            let inner = self.inner();
            let meta = unsafe { &mut *inner.meta.get() };
            if !meta.elastic {
                false
            } else if inner.cap == 0 && meta.ceiling == 0 {
                meta.telemetry.ops_since_refresh =
                    meta.telemetry.ops_since_refresh.wrapping_add(1);
                if meta.telemetry.ops_since_refresh >= 16 {
                    meta.telemetry.ops_since_refresh = 0;
                    true
                } else {
                    false
                }
            } else {
                meta.telemetry.ops_since_refresh =
                    meta.telemetry.ops_since_refresh.saturating_add(1);
                if meta.telemetry.ops_since_refresh >= 64 {
                    meta.telemetry.ops_since_refresh = 0;
                    true
                } else {
                    false
                }
            }
        };
        if should_refresh {
            self.refresh_from_system();
        }
    }

    fn apply_ceiling_with_pressure(&self, new_ceiling: usize, pressure: u8) {
        let should_shrink = {
            let inner = self.inner();
            let meta = unsafe { &mut *inner.meta.get() };
            meta.elastic = true;
            meta.ceiling = new_ceiling;
            new_ceiling < inner.cap
                && exceeds_shrink_hysteresis(inner.cap, new_ceiling, pressure)
        };
        if should_shrink {
            let _ = self.shrink_to(new_ceiling);
        }
    }

    /// Updates the elastic block ceiling; shrinks if `new_ceiling` drops below hysteresis
    /// (or immediately when `new_ceiling == 0`).
    #[allow(dead_code)]
    pub fn apply_ceiling(&self, new_ceiling: usize) {
        {
            let meta = unsafe { &mut *self.inner().meta.get() };
            if meta.oom_capped && new_ceiling > meta.telemetry.last_failed_ceiling as usize {
                meta.oom_capped = false;
            }
        }
        self.apply_ceiling_with_pressure(new_ceiling, if new_ceiling == 0 { 2 } else { 0 });
    }

    /// Fallibly expands cache capacity to `new_cap` using `try_reserve_exact`.
    /// On OOM (or when already published to lockless PKU gate readers), leaves existing
    /// cache capacity and entries completely intact and returns `false`.
    pub fn grow_capacity(&self, new_cap: usize) -> bool {
        if self.published.load(Ordering::Acquire) {
            return false;
        }
        let inner = self.inner_mut();
        let meta = unsafe { &mut *inner.meta.get() };
        if new_cap <= inner.cap {
            return true;
        }
        let Some(new_table_len) = new_cap.checked_mul(2).and_then(|n| n.checked_next_power_of_two())
        else {
            meta.telemetry.oom_fallbacks = meta.telemetry.oom_fallbacks.saturating_add(1);
            meta.telemetry.last_failed_ceiling = new_cap.min(u32::MAX as usize) as u32;
            return false;
        };
        let add = new_cap - inner.cap;

        let mut new_table: Vec<AtomicU32> = Vec::new();
        if new_table.try_reserve_exact(new_table_len).is_err() {
            meta.telemetry.oom_fallbacks = meta.telemetry.oom_fallbacks.saturating_add(1);
            meta.telemetry.last_failed_ceiling = new_cap.min(u32::MAX as usize) as u32;
            return false;
        }
        if inner.data.try_reserve_exact(add).is_err() {
            meta.telemetry.oom_fallbacks = meta.telemetry.oom_fallbacks.saturating_add(1);
            meta.telemetry.last_failed_ceiling = new_cap.min(u32::MAX as usize) as u32;
            return false;
        }
        if inner.entries.try_reserve_exact(add).is_err() {
            meta.telemetry.oom_fallbacks = meta.telemetry.oom_fallbacks.saturating_add(1);
            meta.telemetry.last_failed_ceiling = new_cap.min(u32::MAX as usize) as u32;
            return false;
        }
        if meta.flags.try_reserve_exact(add).is_err() {
            meta.telemetry.oom_fallbacks = meta.telemetry.oom_fallbacks.saturating_add(1);
            meta.telemetry.last_failed_ceiling = new_cap.min(u32::MAX as usize) as u32;
            return false;
        }

        let _guard = Self::seq_begin(&self.seqlock);
        inner
            .data
            .resize_with(new_cap, || core::array::from_fn(|_| AtomicU64::new(0)));
        inner.entries.resize_with(new_cap, CacheEntry::empty);
        meta.flags.resize(new_cap, CacheEntryFlags::default());
        new_table.resize_with(new_table_len, || AtomicU32::new(EMPTY_SLOT));

        let old_cap = inner.cap;
        inner.table = new_table;
        inner.table_mask = new_table_len - 1;
        inner.cap = new_cap;
        meta.clock_hand = old_cap;
        for slot in 0..new_cap {
            if inner.entries[slot].valid.load(Ordering::Relaxed) != 0 {
                let b = inner.entries[slot].block.load(Ordering::Relaxed);
                inner.table_insert(b, slot as u32);
            }
        }
        meta.telemetry.grows = meta.telemetry.grows.saturating_add(1);
        meta.telemetry.peak_capacity = meta
            .telemetry
            .peak_capacity
            .max(inner.cap.min(u32::MAX as usize) as u32);
        true
    }

    /// Fallibly repacks `data`, `entries`, and `table` into smaller allocations using
    /// `try_reserve_exact`. Never calls `Vec::shrink_to_fit()` (which could abort on
    /// allocators without `realloc`). If any `try_reserve_exact` fails, keeps existing
    /// truncated storage 100% intact.
    fn try_repack_smaller(inner: &mut PageCacheInner) {
        let meta = unsafe { &mut *inner.meta.get() };
        if inner.cap == 0 || inner.data.capacity() <= inner.cap.saturating_mul(2) {
            return;
        }
        let new_table_len = inner.table.len();
        let mut new_data: Vec<[AtomicU64; WORDS_PER_BLOCK]> = Vec::new();
        if new_data.try_reserve_exact(inner.cap).is_err() {
            meta.telemetry.oom_fallbacks = meta.telemetry.oom_fallbacks.saturating_add(1);
            return;
        }
        let mut new_entries: Vec<CacheEntry> = Vec::new();
        if new_entries.try_reserve_exact(inner.cap).is_err() {
            meta.telemetry.oom_fallbacks = meta.telemetry.oom_fallbacks.saturating_add(1);
            return;
        }
        let mut new_flags: Vec<CacheEntryFlags> = Vec::new();
        if new_flags.try_reserve_exact(inner.cap).is_err() {
            meta.telemetry.oom_fallbacks = meta.telemetry.oom_fallbacks.saturating_add(1);
            return;
        }
        let mut new_table: Vec<AtomicU32> = Vec::new();
        if new_table.try_reserve_exact(new_table_len).is_err() {
            meta.telemetry.oom_fallbacks = meta.telemetry.oom_fallbacks.saturating_add(1);
            return;
        }

        for slot in 0..inner.cap {
            new_data.push(core::array::from_fn(|w| {
                AtomicU64::new(inner.data[slot][w].load(Ordering::Relaxed))
            }));
            new_entries.push(inner.entries[slot].clone_relaxed());
            new_flags.push(meta.flags[slot]);
        }
        for t in &inner.table[..new_table_len] {
            new_table.push(AtomicU32::new(t.load(Ordering::Relaxed)));
        }

        inner.data = new_data;
        inner.entries = new_entries;
        meta.flags = new_flags;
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
    pub fn shrink_to(&self, target_cap: usize) -> usize {
        let inner = self.inner();
        let meta = unsafe { &mut *inner.meta.get() };
        if target_cap >= inner.cap {
            return 0;
        }
        let _guard = Self::seq_begin(&self.seqlock);
        let mut evicted = 0usize;
        if meta.used > target_cap {
            let max_steps = inner.cap.saturating_mul(2).max(1);
            let mut steps = 0usize;
            while meta.used > target_cap && steps < max_steps {
                let slot = meta.clock_hand;
                meta.clock_hand = (slot + 1) % inner.cap;
                steps += 1;
                if inner.entries[slot].valid.load(Ordering::Relaxed) == 0 || meta.flags[slot].dirty {
                    continue;
                }
                if meta.flags[slot].referenced {
                    meta.flags[slot].referenced = false;
                } else {
                    let old_block = inner.entries[slot].block.load(Ordering::Relaxed);
                    inner.table_remove(old_block);
                    inner.entries[slot].reset();
                    meta.flags[slot] = CacheEntryFlags::default();
                    meta.used -= 1;
                    meta.stats.evictions = meta.stats.evictions.saturating_add(1);
                    evicted += 1;
                }
            }
        }

        let dirty_remaining = inner
            .entries
            .iter()
            .zip(meta.flags.iter())
            .filter(|(e, f)| e.valid.load(Ordering::Relaxed) != 0 && f.dirty)
            .count();
        let effective_target = target_cap.max(dirty_remaining);
        if dirty_remaining > target_cap {
            meta.telemetry.dirty_retained_on_shrink = meta
                .telemetry
                .dirty_retained_on_shrink
                .saturating_add(dirty_remaining.min(u32::MAX as usize) as u32);
        }
        if self.published.load(Ordering::Acquire) || effective_target >= inner.cap {
            meta.telemetry.shrinks = meta.telemetry.shrinks.saturating_add(1);
            return evicted;
        }
        let inner = self.inner_mut();
        let meta = unsafe { &mut *inner.meta.get() };

        if effective_target == 0 {
            inner.data = Vec::new();
            inner.entries = Vec::new();
            meta.flags = Vec::new();
            inner.table = Vec::new();
            inner.table_mask = 0;
            inner.cap = 0;
            meta.used = 0;
            meta.clock_hand = 0;
            meta.telemetry.shrinks = meta.telemetry.shrinks.saturating_add(1);
            return evicted;
        }

        // Compact surviving entries from [effective_target..inner.cap) into [0..effective_target).
        let mut dst = 0usize;
        for src in effective_target..inner.cap {
            if inner.entries[src].valid.load(Ordering::Relaxed) == 0 {
                continue;
            }
            while dst < effective_target && inner.entries[dst].valid.load(Ordering::Relaxed) != 0 {
                dst += 1;
            }
            if dst < effective_target {
                inner.data.swap(dst, src);
                inner.entries.swap(dst, src);
                meta.flags.swap(dst, src);
                dst += 1;
            }
        }

        let new_table_len = (effective_target * 2)
            .next_power_of_two()
            .min(inner.table.len());
        for slot in &mut inner.table[..new_table_len] {
            slot.store(EMPTY_SLOT, Ordering::Relaxed);
        }
        inner.table_mask = new_table_len - 1;
        for slot in 0..effective_target {
            if inner.entries[slot].valid.load(Ordering::Relaxed) != 0 {
                let b = inner.entries[slot].block.load(Ordering::Relaxed);
                inner.table_insert(b, slot as u32);
            }
        }

        inner.data.truncate(effective_target);
        inner.entries.truncate(effective_target);
        meta.flags.truncate(effective_target);
        inner.table.truncate(new_table_len);
        inner.cap = effective_target;
        meta.clock_hand %= effective_target;
        Self::try_repack_smaller(inner);
        meta.telemetry.shrinks = meta.telemetry.shrinks.saturating_add(1);
        evicted
    }

    /// Approximate heap bytes currently owned by this cache (`0` for `PageCache::empty()`).
    #[inline]
    #[allow(dead_code)]
    pub fn heap_bytes(&self) -> usize {
        let inner = self.inner();
        inner.data.capacity() * BLOCK_SIZE
            + inner.entries.capacity() * core::mem::size_of::<CacheEntry>()
            + inner.table.capacity() * core::mem::size_of::<AtomicU32>()
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        self.inner().cap
    }

    #[inline]
    #[allow(dead_code)]
    pub fn len(&self) -> usize {
        unsafe { (*self.inner().meta.get()).used }
    }

    #[inline]
    #[allow(dead_code)]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline]
    pub fn stats(&self) -> CacheStats {
        let inner = self.inner();
        let meta = unsafe { &*inner.meta.get() };
        CacheStats {
            hits: meta.stats.hits,
            misses: meta.stats.misses,
            readahead_hits: meta.stats.readahead_hits,
            evictions: meta.stats.evictions,
            writes_updated: meta.stats.writes_updated,
            invalidations: meta.stats.invalidations,
            capacity: inner.cap,
            used: meta.used,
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
        self.inner().find_slot(block).is_some()
    }

    #[inline]
    pub fn record_miss(&self) {
        let meta = unsafe { &mut *self.inner().meta.get() };
        meta.stats.misses = meta.stats.misses.saturating_add(1);
    }

    /// Lock-free, zero-allocation seqlock peek of `[offset_in_block .. offset_in_block + out.len())`
    /// in cached block `block`. Never spins on odd generation; zeroes `out` and returns
    /// `PeekResult::Miss` on odd/changed generation or miss.
    #[inline]
    pub fn peek_seqlock(&self, block: u64, offset_in_block: usize, out: &mut [u8]) -> PeekResult {
        self.peek_seqlock_inner(block, offset_in_block, out, || {})
    }

    /// Lock-free seqlock peek writing via atomic byte stores (`&[AtomicU8]`) so callers
    /// mapping shared IPC regions never construct overlapping `&mut [u8]` aliases.
    #[inline]
    #[allow(dead_code)]
    pub fn peek_seqlock_atomic(
        &self,
        block: u64,
        offset_in_block: usize,
        out: &[AtomicU8],
    ) -> PeekResult {
        if out.is_empty()
            || offset_in_block
                .checked_add(out.len())
                .is_none_or(|end| end > BLOCK_SIZE)
        {
            return PeekResult::Invalid;
        }
        let inner = self.inner();
        if inner.cap == 0 {
            return PeekResult::Miss;
        }
        let gen1 = self.seqlock.load(Ordering::Acquire);
        if gen1 & 1 != 0 {
            return PeekResult::Miss;
        }
        let Some(slot) = inner.find_slot(block) else {
            return PeekResult::Miss;
        };
        inner.read_slot_atomic(slot, offset_in_block, out);
        fence(Ordering::Acquire);
        let gen2 = self.seqlock.load(Ordering::Relaxed);
        if gen1 != gen2 {
            for b in out {
                b.store(0, Ordering::Relaxed);
            }
            return PeekResult::Miss;
        }
        PeekResult::Hit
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
        let inner = self.inner();
        if inner.cap == 0 {
            return PeekResult::Miss;
        }
        let gen1 = self.seqlock.load(Ordering::Acquire);
        if gen1 & 1 != 0 {
            return PeekResult::Miss;
        }
        let Some(slot) = inner.find_slot(block) else {
            return PeekResult::Miss;
        };
        inner.read_slot_slice(slot, offset_in_block, out);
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
    pub fn get(&self, block: u64, out: &mut [u8; BLOCK_SIZE]) -> Option<bool> {
        let inner = self.inner();
        let meta = unsafe { &mut *inner.meta.get() };
        let Some(slot) = inner.find_slot(block) else {
            meta.stats.misses = meta.stats.misses.saturating_add(1);
            return None;
        };
        let f = &mut meta.flags[slot];
        let was_prefetched = f.prefetched;
        f.referenced = true;
        f.prefetched = false;
        meta.stats.hits = meta.stats.hits.saturating_add(1);
        if was_prefetched {
            meta.stats.readahead_hits = meta.stats.readahead_hits.saturating_add(1);
        }
        inner.read_slot_slice(slot, 0, out);
        Some(was_prefetched)
    }

    /// Inserts `block` into the cache.
    ///
    /// When `prefetched == true`, an already-cached block is left untouched so
    /// speculative read-ahead never demotes hot pages or resets their state.
    pub fn insert(&self, block: u64, src: &[u8; BLOCK_SIZE], prefetched: bool) {
        let _ = self.insert_inner(block, src, prefetched, false);
    }

    /// Inserts a dirty (unflushed) block that must never be evicted by shrink or CLOCK.
    /// Returns `true` if stored/updated, `false` if the cache is disabled or full of
    /// dirty blocks and could not accept it.
    #[allow(dead_code)]
    pub fn insert_dirty(&self, block: u64, src: &[u8; BLOCK_SIZE]) -> bool {
        self.insert_inner(block, src, false, true)
    }

    /// Marks an already-resident block clean once flushed to disk.
    #[allow(dead_code)]
    pub fn mark_clean(&self, block: u64) -> bool {
        let inner = self.inner();
        let Some(slot) = inner.find_slot(block) else {
            return false;
        };
        let meta = unsafe { &mut *inner.meta.get() };
        meta.flags[slot].dirty = false;
        true
    }

    fn insert_inner(
        &self,
        block: u64,
        src: &[u8; BLOCK_SIZE],
        prefetched: bool,
        dirty: bool,
    ) -> bool {
        let grow_init = {
            let inner = self.inner();
            let meta = unsafe { &*inner.meta.get() };
            if inner.cap == 0 {
                if meta.elastic && meta.ceiling > 0 && !meta.oom_capped {
                    Some(meta.ceiling.min(PAGE_CACHE_INITIAL_ELASTIC_BLOCKS).max(1))
                } else {
                    return false;
                }
            } else {
                None
            }
        };
        if let Some(init) = grow_init {
            if !self.grow_capacity(init) {
                let meta = unsafe { &mut *self.inner().meta.get() };
                meta.oom_capped = true;
                meta.telemetry.last_failed_ceiling =
                    meta.ceiling.min(u32::MAX as usize) as u32;
                return false;
            }
        }
        let grow_next = {
            let inner = self.inner();
            let meta = unsafe { &mut *inner.meta.get() };
            if let Some(slot) = inner.find_slot(block) {
                if !prefetched || dirty {
                    let _guard = Self::seq_begin(&self.seqlock);
                    inner.write_slot_data(slot, src);
                    meta.flags[slot].referenced = true;
                    meta.flags[slot].prefetched = false;
                    if dirty {
                        meta.flags[slot].dirty = true;
                    }
                }
                return true;
            }
            if meta.used == inner.cap
                && meta.elastic
                && inner.cap < meta.ceiling
                && !meta.oom_capped
            {
                Some(inner.cap.saturating_mul(2).max(1).min(meta.ceiling))
            } else {
                None
            }
        };
        if let Some(next_cap) = grow_next {
            if !self.grow_capacity(next_cap) {
                let meta = unsafe { &mut *self.inner().meta.get() };
                meta.oom_capped = true;
                meta.telemetry.last_failed_ceiling = meta.ceiling.min(u32::MAX as usize) as u32;
            }
        }
        let inner = self.inner();
        let meta = unsafe { &mut *inner.meta.get() };
        let _guard = Self::seq_begin(&self.seqlock);
        let Some(slot) = inner.alloc_slot(meta) else {
            return false;
        };
        inner.write_slot_data(slot, src);
        inner.entries[slot].block.store(block, Ordering::Relaxed);
        inner.entries[slot].valid.store(1, Ordering::Relaxed);
        meta.flags[slot].referenced = !prefetched;
        meta.flags[slot].prefetched = prefetched;
        meta.flags[slot].dirty = dirty;
        inner.table_insert(block, slot as u32);
        meta.used += 1;
        meta.telemetry.peak_used = meta
            .telemetry
            .peak_used
            .max(meta.used.min(u32::MAX as usize) as u32);
        true
    }

    /// Write-through update: updates cached blocks (and populates the cache)
    /// for a contiguous write starting at `first`.
    #[allow(dead_code)]
    pub fn write_through(&self, first: u64, data: &[u8]) {
        let inner = self.inner();
        if inner.cap == 0 || data.len() % BLOCK_SIZE != 0 {
            return;
        }
        let blocks = data.len() / BLOCK_SIZE;
        for i in 0..blocks {
            let chunk: &[u8; BLOCK_SIZE] = data[i * BLOCK_SIZE..(i + 1) * BLOCK_SIZE]
                .try_into()
                .expect("chunk is BLOCK_SIZE");
            self.insert(first + i as u64, chunk, false);
        }
        let meta = unsafe { &mut *self.inner().meta.get() };
        meta.stats.writes_updated = meta.stats.writes_updated.saturating_add(blocks as u64);
    }

    /// Invalidates a single block if present. Returns `true` if it was evicted.
    pub fn invalidate_block(&self, block: u64) -> bool {
        let inner = self.inner();
        let meta = unsafe { &mut *inner.meta.get() };
        if inner.cap == 0 || meta.used == 0 {
            return false;
        }
        let _guard = Self::seq_begin(&self.seqlock);
        inner.invalidate_block_inner(meta, block)
    }

    /// Invalidates `[first, first + count)` from the cache.
    pub fn invalidate_range(&self, first: u64, count: u64) {
        let inner = self.inner();
        let meta = unsafe { &mut *inner.meta.get() };
        if inner.cap == 0 || meta.used == 0 || count == 0 {
            return;
        }
        let _guard = Self::seq_begin(&self.seqlock);
        // If invalidating more blocks than currently resident, scanning entries is faster.
        if count >= inner.cap as u64 {
            let end = first.saturating_add(count);
            for slot in 0..inner.cap {
                if inner.entries[slot].valid.load(Ordering::Relaxed) != 0 {
                    let b = inner.entries[slot].block.load(Ordering::Relaxed);
                    if b >= first && b < end {
                        inner.table_remove(b);
                        inner.entries[slot].reset();
                        meta.flags[slot] = CacheEntryFlags::default();
                        meta.used -= 1;
                        meta.stats.invalidations = meta.stats.invalidations.saturating_add(1);
                    }
                }
            }
            return;
        }
        for i in 0..count {
            let _ = inner.invalidate_block_inner(meta, first.saturating_add(i));
        }
    }

    /// Drops all cached blocks cleanly (e.g. on remount or device reset).
    pub fn clear(&self) {
        let inner = self.inner();
        if inner.cap == 0 {
            return;
        }
        let meta = unsafe { &mut *inner.meta.get() };
        let _guard = Self::seq_begin(&self.seqlock);
        for (e, f) in inner.entries.iter().zip(meta.flags.iter_mut()) {
            e.reset();
            *f = CacheEntryFlags::default();
        }
        for t in inner.table.iter() {
            t.store(EMPTY_SLOT, Ordering::Relaxed);
        }
        meta.used = 0;
        meta.clock_hand = 0;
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

    #[allow(dead_code)]
    fn read_slot_atomic(&self, slot: usize, offset_in_block: usize, out: &[AtomicU8]) {
        let words = &self.data[slot];
        let mut off = offset_in_block;
        let mut dst_pos = 0usize;
        while dst_pos < out.len() {
            let word = words[off / 8].load(Ordering::Relaxed).to_le_bytes();
            let in_word = off % 8;
            let take = (8 - in_word).min(out.len() - dst_pos);
            for k in 0..take {
                out[dst_pos + k].store(word[in_word + k], Ordering::Relaxed);
            }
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

    fn table_insert(&self, block: u64, slot: u32) {
        let mut idx = self.hash_index(block);
        while self.table[idx].load(Ordering::Relaxed) != EMPTY_SLOT {
            idx = (idx + 1) & self.table_mask;
        }
        self.table[idx].store(slot, Ordering::Relaxed);
    }

    /// Removes `block` from the open-addressing hash table using backward-shift deletion.
    fn table_remove(&self, block: u64) {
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

    fn alloc_slot(&self, meta: &mut WriterMeta) -> Option<usize> {
        if self.cap == 0 {
            return None;
        }
        if meta.used < self.cap {
            for _ in 0..self.cap {
                let slot = meta.clock_hand;
                meta.clock_hand = (slot + 1) % self.cap;
                if self.entries[slot].valid.load(Ordering::Relaxed) == 0 {
                    return Some(slot);
                }
            }
        }
        let max_steps = self.cap.saturating_mul(2).max(1);
        for _ in 0..max_steps {
            let slot = meta.clock_hand;
            meta.clock_hand = (slot + 1) % self.cap;
            if self.entries[slot].valid.load(Ordering::Relaxed) == 0 {
                return Some(slot);
            }
            if meta.flags[slot].dirty {
                continue;
            }
            if meta.flags[slot].referenced {
                meta.flags[slot].referenced = false;
            } else {
                let old_block = self.entries[slot].block.load(Ordering::Relaxed);
                self.table_remove(old_block);
                self.entries[slot].reset();
                meta.flags[slot] = CacheEntryFlags::default();
                meta.used -= 1;
                meta.stats.evictions = meta.stats.evictions.saturating_add(1);
                return Some(slot);
            }
        }
        None
    }

    fn invalidate_block_inner(&self, meta: &mut WriterMeta, block: u64) -> bool {
        let Some(slot) = self.find_slot(block) else {
            return false;
        };
        self.table_remove(block);
        self.entries[slot].reset();
        meta.flags[slot] = CacheEntryFlags::default();
        meta.used -= 1;
        meta.stats.invalidations = meta.stats.invalidations.saturating_add(1);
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
    cache: &PageCache,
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
