// SPDX-License-Identifier: GPL-3.0-only
//! Speculative 2 MiB huge-page prefetcher (`sexfs` -> `zebra` / NVK).
//!
//! Hides NVMe storage latency when streaming multi-gigabyte LLM weights into
//! `zebra` or 4K textures into NVK by issuing asynchronous DMA descriptors into
//! 2 MiB huge-page slabs ahead of the consumer and flipping x86-64 PKU
//! ownership before the consumer stalls.
//!
//! Pure `#![no_std]` + `alloc`, `#![forbid(unsafe_code)]`, zero external
//! dependencies, and strictly integer arithmetic (`+soft-float` safe).

#![no_std]
#![forbid(unsafe_code)]

extern crate alloc;

#[cfg(test)]
extern crate std;

use alloc::collections::BTreeMap;
use alloc::vec::Vec;

/// Size of one 2 MiB huge-page slab in bytes (`2 * 1024 * 1024`).
pub const HUGE_PAGE_BYTES: u64 = 2_097_152;

/// Maximum speculative lookahead depth in 2 MiB huge pages (`16 * 2 MiB = 32 MiB`),
/// matching `#1140` direct-read 32 MiB batches.
pub const MAX_LOOKAHEAD_PAGES: usize = 16;

/// Maximum speculative lookahead depth in bytes (`32 MiB`).
pub const MAX_LOOKAHEAD_BYTES: u64 = (MAX_LOOKAHEAD_PAGES as u64) * HUGE_PAGE_BYTES;

/// Maximum valid x86-64 PKU protection key (`0..=15`).
pub const MAX_PKU_KEY: u8 = 15;

/// PKU protection key owned by the storage / DMA engine while a slab is in flight.
pub const STORAGE_PKU_KEY: u8 = 0;

/// Classified per-stream access pattern over 2 MiB huge-page chunks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AccessPattern {
    /// Non-predictable or cold-start access; speculative prefetch is suppressed.
    Random,
    /// Consecutive forward 2 MiB chunk reads (`delta == +1`).
    Sequential,
    /// Constant non-zero, non-unit stride (`delta == stride_blocks`, forward or reverse).
    Strided { stride_blocks: i64 },
}

/// System-wide memory pressure level reported by the page allocator.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemoryPressure {
    /// Ample free 2 MiB huge pages; adaptive lookahead runs normally.
    Normal,
    /// Low headroom; immediately clamps lookahead to `0` (no new speculation).
    Elevated,
    /// Critical pressure; clamps lookahead to `0` and immediately reclaims all
    /// unused prefetched 2 MiB slabs.
    Critical,
}

/// Lifecycle state of a tracked 2 MiB prefetch slab.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SlabState {
    /// NVMe DMA into the 2 MiB huge page is currently in flight (`STORAGE_PKU_KEY`).
    InFlight,
    /// DMA completed and PKU ownership has been flipped to `consumer_pku_key`.
    Ready,
}

/// Result of consuming a 2 MiB chunk from [`SpeculativePrefetcher::consume_chunk`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConsumeResult {
    /// The chunk was already prefetched into a 2 MiB huge page and PKU-flipped
    /// to the consumer for zero-copy handoff.
    PrefetchHitZeroCopy { pku_key: u8 },
    /// The chunk was not ready in the prefetch cache; caller must issue a
    /// synchronous read.
    CacheMissSyncRead,
}

/// Asynchronous NVMe DMA descriptor emitted by [`SpeculativePrefetcher`] for
/// one 2 MiB huge-page slab.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DmaPrefetchDescriptor {
    /// Logical stream identifier (e.g. open `sexfs` file/model handle).
    pub stream_id: u64,
    /// 2 MiB chunk index within the stream.
    pub chunk_idx: u64,
    /// Byte offset within the stream (`chunk_idx * HUGE_PAGE_BYTES`).
    pub byte_offset: u64,
    /// Transfer length in bytes (always [`HUGE_PAGE_BYTES`]).
    pub byte_len: u64,
    /// Monotonically assigned slab identifier for matching completions.
    pub slab_id: u64,
    /// Consumer PKU key to flip the huge page to upon DMA completion.
    pub target_pku_key: u8,
}

/// Integer-only telemetry counters for a [`SpeculativePrefetcher`] stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct PrefetchStats {
    /// Number of 2 MiB chunks delivered zero-copy from the prefetch cache.
    pub prefetch_hits: u64,
    /// Number of prefetched 2 MiB slabs evicted or reclaimed without being consumed.
    pub prefetch_wasted: u64,
    /// Number of `consume_chunk` calls that missed and fell back to sync reads.
    pub sync_misses: u64,
    /// Total 2 MiB DMA descriptors issued.
    pub slabs_issued: u64,
    /// Candidate lookahead chunks skipped because they were already cached or in flight.
    pub dedup_skips: u64,
    /// Total bytes delivered zero-copy via speculative prefetch (`prefetch_hits * 2 MiB`).
    pub bytes_prefetched_zero_copy: u64,
}

impl PrefetchStats {
    /// Exact prefetch hit rate in permille (`0..=1000`), computed with pure
    /// integer arithmetic over resolved prefetches (`prefetch_hits + prefetch_wasted`).
    ///
    /// Returns `0` when no prefetched slabs have been resolved yet.
    pub fn hit_rate_permille(&self) -> u32 {
        let total = self.prefetch_hits.saturating_add(self.prefetch_wasted);
        if total == 0 {
            return 0;
        }
        let num = (self.prefetch_hits as u128).saturating_mul(1000);
        (num / (total as u128)) as u32
    }
}

/// Configuration for a [`SpeculativePrefetcher`] instance.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrefetchConfig {
    /// Logical stream identifier attached to emitted DMA descriptors.
    pub stream_id: u64,
    /// Consumer x86-64 PKU protection key (`0..=15`) assigned on DMA completion.
    pub consumer_pku_key: u8,
    /// Maximum speculative lookahead depth in 2 MiB pages (clamped to `0..=16`).
    pub max_lookahead_pages: usize,
    /// Maximum number of 2 MiB slabs allowed in the prefetch cache at once.
    pub max_budget_pages: usize,
    /// Optional total chunk count of the backing file (prevents prefetching past EOF).
    pub file_chunks: Option<u64>,
}

impl Default for PrefetchConfig {
    fn default() -> Self {
        Self {
            stream_id: 0,
            consumer_pku_key: 1,
            max_lookahead_pages: MAX_LOOKAHEAD_PAGES,
            max_budget_pages: MAX_LOOKAHEAD_PAGES,
            file_chunks: None,
        }
    }
}

/// Pure-integer per-stream access pattern classifier over 2 MiB chunks.
///
/// Requires two consecutive identical non-zero deltas to confirm `Sequential`
/// (`delta == +1`) or `Strided { stride_blocks }` (`delta != 0 && delta != 1`).
/// Any unexpected jump immediately resets the pattern to `AccessPattern::Random`
/// so random workloads incur zero speculative overhead.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AccessPatternDetector {
    last_chunk: Option<u64>,
    last_delta: Option<i64>,
    streak: u32,
    pattern: AccessPattern,
}

impl Default for AccessPatternDetector {
    fn default() -> Self {
        Self::new()
    }
}

impl AccessPatternDetector {
    /// Creates a new detector starting in `AccessPattern::Random`.
    pub const fn new() -> Self {
        Self {
            last_chunk: None,
            last_delta: None,
            streak: 0,
            pattern: AccessPattern::Random,
        }
    }

    /// Resets all observed history back to cold start.
    pub fn reset(&mut self) {
        self.last_chunk = None;
        self.last_delta = None;
        self.streak = 0;
        self.pattern = AccessPattern::Random;
    }

    /// Returns the currently classified [`AccessPattern`].
    pub const fn pattern(&self) -> AccessPattern {
        self.pattern
    }

    /// Returns the number of consecutive accesses matching the confirmed pattern.
    pub const fn streak(&self) -> u32 {
        self.streak
    }

    /// Returns the most recently observed 2 MiB chunk index, if any.
    pub const fn last_chunk(&self) -> Option<u64> {
        self.last_chunk
    }

    /// Observes a newly accessed 2 MiB `chunk_idx` and updates the classified pattern.
    pub fn observe(&mut self, chunk_idx: u64) -> AccessPattern {
        let Some(prev) = self.last_chunk else {
            self.last_chunk = Some(chunk_idx);
            self.last_delta = None;
            self.streak = 0;
            self.pattern = AccessPattern::Random;
            return self.pattern;
        };

        let delta_i128 = (chunk_idx as i128) - (prev as i128);
        self.last_chunk = Some(chunk_idx);

        // Re-reading the exact same chunk does not advance the stream and must
        // never fabricate a zero-stride pattern.
        if delta_i128 == 0 {
            self.last_delta = None;
            self.streak = 0;
            self.pattern = AccessPattern::Random;
            return self.pattern;
        }

        // Guard against deltas that cannot fit in i64.
        let Ok(delta) = i64::try_from(delta_i128) else {
            self.last_delta = None;
            self.streak = 0;
            self.pattern = AccessPattern::Random;
            return self.pattern;
        };

        if self.last_delta == Some(delta) {
            self.streak = self.streak.saturating_add(1);
            self.pattern = if delta == 1 {
                AccessPattern::Sequential
            } else {
                AccessPattern::Strided {
                    stride_blocks: delta,
                }
            };
        } else {
            self.last_delta = Some(delta);
            self.streak = 0;
            self.pattern = AccessPattern::Random;
        }

        self.pattern
    }

    /// Predicts the chunk index `step` (`>= 1`) positions ahead of `base_chunk`
    /// under the current pattern. Returns `None` for `Random`, `step == 0`,
    /// underflow below chunk `0`, or overflow beyond `u64::MAX`.
    pub fn predict_chunk(&self, base_chunk: u64, step: usize) -> Option<u64> {
        if step == 0 {
            return None;
        }
        let stride: i128 = match self.pattern {
            AccessPattern::Random => return None,
            AccessPattern::Sequential => 1,
            AccessPattern::Strided { stride_blocks } => stride_blocks as i128,
        };

        let offset = stride.checked_mul(step as i128)?;
        let target = (base_chunk as i128).checked_add(offset)?;
        if target < 0 {
            return None;
        }
        u64::try_from(target).ok()
    }
}

/// Internal tracking metadata for a prefetched 2 MiB slab.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct SlabEntry {
    slab_id: u64,
    state: SlabState,
    pku_key: u8,
    last_touched_tick: u64,
}

/// Speculative 2 MiB huge-page prefetcher with adaptive exponential lookahead,
/// PKU ownership tracking, slab deduplication, bounded RAM budget with LRU
/// eviction, and memory-pressure throttling.
#[derive(Debug, Clone)]
pub struct SpeculativePrefetcher {
    config: PrefetchConfig,
    detector: AccessPatternDetector,
    pressure: MemoryPressure,
    lookahead_depth: usize,
    slabs: BTreeMap<u64, SlabEntry>,
    pending_dma: Vec<DmaPrefetchDescriptor>,
    next_slab_id: u64,
    tick: u64,
    stats: PrefetchStats,
}

impl SpeculativePrefetcher {
    /// Creates a new prefetcher with the given configuration.
    ///
    /// `max_lookahead_pages` is clamped to `0..=MAX_LOOKAHEAD_PAGES` (16 pages = 32 MiB)
    /// and `consumer_pku_key` is clamped to `0..=MAX_PKU_KEY` (15).
    pub fn new(mut config: PrefetchConfig) -> Self {
        if config.max_lookahead_pages > MAX_LOOKAHEAD_PAGES {
            config.max_lookahead_pages = MAX_LOOKAHEAD_PAGES;
        }
        if config.consumer_pku_key > MAX_PKU_KEY {
            config.consumer_pku_key = MAX_PKU_KEY;
        }
        Self {
            config,
            detector: AccessPatternDetector::new(),
            pressure: MemoryPressure::Normal,
            lookahead_depth: 0,
            slabs: BTreeMap::new(),
            pending_dma: Vec::new(),
            next_slab_id: 1,
            tick: 0,
            stats: PrefetchStats::default(),
        }
    }

    /// Returns the effective configuration.
    pub const fn config(&self) -> &PrefetchConfig {
        &self.config
    }

    /// Returns the currently classified [`AccessPattern`].
    pub const fn pattern(&self) -> AccessPattern {
        self.detector.pattern()
    }

    /// Returns the current adaptive lookahead depth in 2 MiB huge pages (`0..=16`).
    pub const fn lookahead_depth(&self) -> usize {
        self.lookahead_depth
    }

    /// Returns the current adaptive lookahead depth in bytes (`0..=32 MiB`).
    pub const fn lookahead_bytes(&self) -> u64 {
        (self.lookahead_depth as u64) * HUGE_PAGE_BYTES
    }

    /// Returns the current [`MemoryPressure`] state.
    pub const fn memory_pressure(&self) -> MemoryPressure {
        self.pressure
    }

    /// Returns the number of 2 MiB slabs currently held in the prefetch cache
    /// (both `InFlight` and `Ready`).
    pub fn cached_slab_count(&self) -> usize {
        self.slabs.len()
    }

    /// Returns the total RAM currently occupied by prefetched 2 MiB slabs in bytes.
    pub fn cached_bytes(&self) -> u64 {
        (self.slabs.len() as u64) * HUGE_PAGE_BYTES
    }

    /// Returns the state and current PKU key of a tracked chunk, if present.
    pub fn slab_info(&self, chunk_idx: u64) -> Option<(SlabState, u8)> {
        self.slabs.get(&chunk_idx).map(|e| (e.state, e.pku_key))
    }

    /// Returns a snapshot of the integer-only telemetry counters.
    pub const fn stats(&self) -> PrefetchStats {
        self.stats
    }

    /// Returns the exact integer prefetch hit rate in permille (`0..=1000`).
    pub fn hit_rate_permille(&self) -> u32 {
        self.stats.hit_rate_permille()
    }

    /// Updates the system [`MemoryPressure`] level.
    ///
    /// - `Elevated`: immediately clamps `lookahead_depth` to `0` so no new
    ///   speculative DMA descriptors are issued.
    /// - `Critical`: clamps `lookahead_depth` to `0` and immediately evicts all
    ///   unused prefetched slabs (counting them as `prefetch_wasted`) to reclaim
    ///   2 MiB huge pages immediately.
    /// - `Normal`: re-enables adaptive lookahead on subsequent accesses.
    pub fn set_memory_pressure(&mut self, pressure: MemoryPressure) {
        self.pressure = pressure;
        match pressure {
            MemoryPressure::Normal => {}
            MemoryPressure::Elevated => {
                self.lookahead_depth = 0;
            }
            MemoryPressure::Critical => {
                self.lookahead_depth = 0;
                let reclaimed = self.slabs.len() as u64;
                if reclaimed > 0 {
                    self.slabs.clear();
                    self.stats.prefetch_wasted = self.stats.prefetch_wasted.saturating_add(reclaimed);
                }
                self.pending_dma.clear();
            }
        }
    }

    /// Drains all newly issued [`DmaPrefetchDescriptor`]s for submission to the
    /// NVMe driver.
    pub fn drain_dma_descriptors(&mut self) -> Vec<DmaPrefetchDescriptor> {
        let mut out = Vec::new();
        core::mem::swap(&mut out, &mut self.pending_dma);
        out
    }

    /// Returns the number of un-drained DMA descriptors queued for submission.
    pub fn pending_dma_count(&self) -> usize {
        self.pending_dma.len()
    }

    /// Marks the NVMe DMA for `chunk_idx` as complete and flips its PKU
    /// ownership from [`STORAGE_PKU_KEY`] to `config.consumer_pku_key`.
    ///
    /// Returns `true` if the slab was `InFlight` and transitioned to `Ready`,
    /// or `false` if the chunk was already ready, consumed, or evicted.
    pub fn complete_dma(&mut self, chunk_idx: u64) -> bool {
        let Some(entry) = self.slabs.get_mut(&chunk_idx) else {
            return false;
        };
        if entry.state != SlabState::InFlight {
            return false;
        }
        entry.state = SlabState::Ready;
        entry.pku_key = self.config.consumer_pku_key;
        true
    }

    /// Marks all currently `InFlight` slabs as `Ready` and flips their PKU
    /// ownership to `config.consumer_pku_key`. Returns the number of slabs completed.
    pub fn complete_all_in_flight(&mut self) -> usize {
        let mut completed = 0;
        let pku = self.config.consumer_pku_key;
        for entry in self.slabs.values_mut() {
            if entry.state == SlabState::InFlight {
                entry.state = SlabState::Ready;
                entry.pku_key = pku;
                completed += 1;
            }
        }
        completed
    }

    /// Consumes a 2 MiB `chunk_idx`, updating the access pattern detector,
    /// handing off a zero-copy PKU-flipped slab on a ready hit (or reporting a
    /// sync miss), adapting the lookahead depth, and automatically issuing the
    /// next lookahead DMA descriptors.
    pub fn consume_chunk(&mut self, chunk_idx: u64) -> ConsumeResult {
        self.tick = self.tick.saturating_add(1);

        let pattern = self.detector.observe(chunk_idx);

        // Check whether the requested 2 MiB slab is already present in cache.
        let result = match self.slabs.remove(&chunk_idx) {
            Some(entry) if entry.state == SlabState::Ready => {
                self.stats.prefetch_hits = self.stats.prefetch_hits.saturating_add(1);
                self.stats.bytes_prefetched_zero_copy = self
                    .stats
                    .bytes_prefetched_zero_copy
                    .saturating_add(HUGE_PAGE_BYTES);
                ConsumeResult::PrefetchHitZeroCopy {
                    pku_key: entry.pku_key,
                }
            }
            Some(_in_flight) => {
                // Slab was in flight when consumer arrived; not ready for zero-copy
                // handoff, so caller falls back to sync read. Do not count as wasted.
                self.stats.sync_misses = self.stats.sync_misses.saturating_add(1);
                ConsumeResult::CacheMissSyncRead
            }
            None => {
                self.stats.sync_misses = self.stats.sync_misses.saturating_add(1);
                ConsumeResult::CacheMissSyncRead
            }
        };

        // Adapt lookahead depth based on pattern, memory pressure, and hit/miss.
        self.update_lookahead_depth(pattern, result);

        // Automatically issue lookahead DMA descriptors when active.
        if self.lookahead_depth > 0 {
            self.issue_lookahead(chunk_idx);
        }

        result
    }

    /// Explicitly evicts the least-recently-used slab from the prefetch cache,
    /// returning its `chunk_idx` if any slab was evicted. Increments
    /// `prefetch_wasted`.
    pub fn evict_lru(&mut self) -> Option<u64> {
        let victim = self
            .slabs
            .iter()
            .min_by_key(|(&chunk, entry)| (entry.last_touched_tick, chunk))
            .map(|(&chunk, _)| chunk)?;
        self.slabs.remove(&victim);
        self.stats.prefetch_wasted = self.stats.prefetch_wasted.saturating_add(1);
        Some(victim)
    }

    fn update_lookahead_depth(&mut self, pattern: AccessPattern, result: ConsumeResult) {
        if self.pressure != MemoryPressure::Normal || pattern == AccessPattern::Random {
            self.lookahead_depth = 0;
            return;
        }

        let cap = self.config.max_lookahead_pages;
        if cap == 0 || self.config.max_budget_pages == 0 {
            self.lookahead_depth = 0;
            return;
        }

        match result {
            ConsumeResult::PrefetchHitZeroCopy { .. } => {
                // Exponential ramp: 0 -> 1 -> 2 -> 4 -> 8 -> 16 (clamped to cap).
                let next = if self.lookahead_depth == 0 {
                    1
                } else {
                    self.lookahead_depth.saturating_mul(2)
                };
                self.lookahead_depth = next.min(cap);
            }
            ConsumeResult::CacheMissSyncRead => {
                // Pattern is confirmed Sequential or Strided (e.g. cold confirmation
                // or DMA lag): ensure lookahead is seeded at least at 1 without
                // ramping further until hits confirm the pipeline is keeping up.
                if self.lookahead_depth == 0 {
                    self.lookahead_depth = 1.min(cap);
                }
            }
        }
    }

    fn issue_lookahead(&mut self, base_chunk: u64) {
        if self.config.max_budget_pages == 0 {
            return;
        }

        // Collect the desired lookahead window (bounded by EOF and u64 bounds).
        let mut desired = Vec::with_capacity(self.lookahead_depth);
        for step in 1..=self.lookahead_depth {
            let Some(target) = self.detector.predict_chunk(base_chunk, step) else {
                break;
            };
            if let Some(limit) = self.config.file_chunks {
                if target >= limit {
                    break;
                }
            }
            desired.push(target);
        }

        for &target_chunk in &desired {
            // Deduplicate already-cached or in-flight 2 MiB slabs.
            if let Some(existing) = self.slabs.get_mut(&target_chunk) {
                self.tick = self.tick.saturating_add(1);
                existing.last_touched_tick = self.tick;
                self.stats.dedup_skips = self.stats.dedup_skips.saturating_add(1);
                continue;
            }

            // Enforce RAM budget: evict LRU unused slab outside the desired window.
            if self.slabs.len() >= self.config.max_budget_pages {
                if !self.evict_lru_outside(&desired) {
                    // Entire RAM budget is already filled with current-window slabs.
                    break;
                }
            }

            // Guard against byte_offset overflow on pathological chunk indices.
            let Some(byte_offset) = target_chunk.checked_mul(HUGE_PAGE_BYTES) else {
                continue;
            };

            self.tick = self.tick.saturating_add(1);
            let slab_id = self.next_slab_id;
            self.next_slab_id = self.next_slab_id.saturating_add(1);

            self.slabs.insert(
                target_chunk,
                SlabEntry {
                    slab_id,
                    state: SlabState::InFlight,
                    pku_key: STORAGE_PKU_KEY,
                    last_touched_tick: self.tick,
                },
            );

            self.pending_dma.push(DmaPrefetchDescriptor {
                stream_id: self.config.stream_id,
                chunk_idx: target_chunk,
                byte_offset,
                byte_len: HUGE_PAGE_BYTES,
                slab_id,
                target_pku_key: self.config.consumer_pku_key,
            });
            self.stats.slabs_issued = self.stats.slabs_issued.saturating_add(1);
        }
    }

    fn evict_lru_outside(&mut self, protected: &[u64]) -> bool {
        let victim = self
            .slabs
            .iter()
            .filter(|(&chunk, _)| !protected.contains(&chunk))
            .min_by_key(|(&chunk, entry)| (entry.last_touched_tick, chunk))
            .map(|(&chunk, _)| chunk);

        let Some(chunk) = victim else {
            return false;
        };
        self.slabs.remove(&chunk);
        self.stats.prefetch_wasted = self.stats.prefetch_wasted.saturating_add(1);
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detector_cold_start_and_sequential_confirmation() {
        let mut det = AccessPatternDetector::new();
        assert_eq!(det.pattern(), AccessPattern::Random);
        assert_eq!(det.last_chunk(), None);
        assert_eq!(det.predict_chunk(0, 1), None);

        assert_eq!(det.observe(0), AccessPattern::Random);
        assert_eq!(det.observe(1), AccessPattern::Random);
        assert_eq!(det.observe(2), AccessPattern::Sequential);
        assert_eq!(det.streak(), 1);
        assert_eq!(det.observe(3), AccessPattern::Sequential);
        assert_eq!(det.streak(), 2);
        assert_eq!(det.last_chunk(), Some(3));
        assert_eq!(det.predict_chunk(3, 1), Some(4));
        assert_eq!(det.predict_chunk(3, 16), Some(19));
        assert_eq!(det.predict_chunk(3, 0), None);
    }

    #[test]
    fn detector_strided_positive_and_negative() {
        let mut det = AccessPatternDetector::new();
        assert_eq!(det.observe(0), AccessPattern::Random);
        assert_eq!(det.observe(4), AccessPattern::Random);
        assert_eq!(
            det.observe(8),
            AccessPattern::Strided { stride_blocks: 4 }
        );
        assert_eq!(det.predict_chunk(8, 1), Some(12));
        assert_eq!(det.predict_chunk(8, 3), Some(20));

        det.reset();
        assert_eq!(det.observe(10), AccessPattern::Random);
        assert_eq!(det.observe(7), AccessPattern::Random);
        assert_eq!(
            det.observe(4),
            AccessPattern::Strided { stride_blocks: -3 }
        );
        assert_eq!(det.predict_chunk(4, 1), Some(1));
        // Step 2 would be 4 - 6 = -2 -> underflow safely returns None.
        assert_eq!(det.predict_chunk(4, 2), None);
    }

    #[test]
    fn detector_random_and_duplicate_chunk_handling() {
        let mut det = AccessPatternDetector::new();
        // Accidental +1 followed by jump must never classify as sequential or strided.
        for chunk in [50, 51, 12, 99, 3, 77, 77, 77, 14] {
            assert_eq!(det.observe(chunk), AccessPattern::Random);
        }
        // Re-reading the same chunk repeatedly must never produce Strided { stride_blocks: 0 }.
        for _ in 0..5 {
            assert_eq!(det.observe(14), AccessPattern::Random);
        }
    }

    #[test]
    fn detector_transitions_between_patterns() {
        let mut det = AccessPatternDetector::new();
        assert_eq!(det.observe(0), AccessPattern::Random);
        assert_eq!(det.observe(1), AccessPattern::Random);
        assert_eq!(det.observe(2), AccessPattern::Sequential);

        // Jump breaks sequential -> Random, then repeating +8 confirms Strided.
        assert_eq!(det.observe(10), AccessPattern::Random);
        assert_eq!(
            det.observe(18),
            AccessPattern::Strided { stride_blocks: 8 }
        );

        // Back to sequential.
        assert_eq!(det.observe(19), AccessPattern::Random);
        assert_eq!(det.observe(20), AccessPattern::Sequential);
    }

    #[test]
    fn sequential_llm_weight_streaming_ramps_to_32_mib() {
        // Simulate streaming an 8B LLM weight file (e.g. Q4_K_M ~ 4.8 GiB = 2400 chunks)
        // into `zebra` using PKU key 3.
        let cfg = PrefetchConfig {
            stream_id: 0x8B_0001,
            consumer_pku_key: 3,
            max_lookahead_pages: MAX_LOOKAHEAD_PAGES,
            max_budget_pages: MAX_LOOKAHEAD_PAGES,
            file_chunks: Some(2400),
        };
        let mut pf = SpeculativePrefetcher::new(cfg);

        // Cold start chunks 0, 1 -> Random, no speculation.
        assert_eq!(pf.consume_chunk(0), ConsumeResult::CacheMissSyncRead);
        assert_eq!(pf.lookahead_depth(), 0);
        assert_eq!(pf.drain_dma_descriptors().len(), 0);

        assert_eq!(pf.consume_chunk(1), ConsumeResult::CacheMissSyncRead);
        assert_eq!(pf.lookahead_depth(), 0);
        assert_eq!(pf.drain_dma_descriptors().len(), 0);

        // Chunk 2 confirms Sequential -> lookahead seeds at 1 (2 MiB), issues chunk 3.
        assert_eq!(pf.consume_chunk(2), ConsumeResult::CacheMissSyncRead);
        assert_eq!(pf.pattern(), AccessPattern::Sequential);
        assert_eq!(pf.lookahead_depth(), 1);
        let dmas = pf.drain_dma_descriptors();
        assert_eq!(dmas.len(), 1);
        assert_eq!(dmas[0].chunk_idx, 3);
        assert_eq!(dmas[0].byte_offset, 3 * HUGE_PAGE_BYTES);
        assert_eq!(dmas[0].byte_len, HUGE_PAGE_BYTES);
        assert_eq!(dmas[0].target_pku_key, 3);

        // Complete DMA and stream chunks 3..=6: lookahead ramps 1 -> 2 -> 4 -> 8 -> 16 (32 MiB)!
        let expected_depths = [2, 4, 8, 16];
        for (i, &expected_depth) in expected_depths.iter().enumerate() {
            let chunk = 3 + i as u64;
            pf.complete_all_in_flight();
            assert_eq!(
                pf.consume_chunk(chunk),
                ConsumeResult::PrefetchHitZeroCopy { pku_key: 3 }
            );
            assert_eq!(pf.lookahead_depth(), expected_depth);
            let _ = pf.drain_dma_descriptors();
        }
        assert_eq!(pf.lookahead_bytes(), 32 * 1024 * 1024);

        // Stream 50 more chunks at full 32 MiB lookahead.
        for chunk in 7..57 {
            pf.complete_all_in_flight();
            assert_eq!(
                pf.consume_chunk(chunk),
                ConsumeResult::PrefetchHitZeroCopy { pku_key: 3 }
            );
            assert_eq!(pf.lookahead_depth(), 16);
            let _ = pf.drain_dma_descriptors();
        }

        let stats = pf.stats();
        assert_eq!(stats.prefetch_hits, 54);
        assert_eq!(stats.prefetch_wasted, 0);
        assert_eq!(stats.bytes_prefetched_zero_copy, 54 * HUGE_PAGE_BYTES);
        assert_eq!(pf.hit_rate_permille(), 1000);
    }

    #[test]
    fn strided_4k_texture_streaming_nvk() {
        // Simulate NVK streaming every 4th 2 MiB tile slab (PKU key 7).
        let cfg = PrefetchConfig {
            stream_id: 0x4B_7E01,
            consumer_pku_key: 7,
            max_lookahead_pages: MAX_LOOKAHEAD_PAGES,
            max_budget_pages: MAX_LOOKAHEAD_PAGES,
            file_chunks: Some(4096),
        };
        let mut pf = SpeculativePrefetcher::new(cfg);

        assert_eq!(pf.consume_chunk(0), ConsumeResult::CacheMissSyncRead);
        assert_eq!(pf.consume_chunk(4), ConsumeResult::CacheMissSyncRead);
        assert_eq!(pf.consume_chunk(8), ConsumeResult::CacheMissSyncRead);
        assert_eq!(
            pf.pattern(),
            AccessPattern::Strided { stride_blocks: 4 }
        );
        assert_eq!(pf.lookahead_depth(), 1);

        let dmas = pf.drain_dma_descriptors();
        assert_eq!(dmas.len(), 1);
        assert_eq!(dmas[0].chunk_idx, 12);
        assert_eq!(dmas[0].byte_offset, 12 * HUGE_PAGE_BYTES);

        // Consume strided chunks 12, 16, 20, 24 -> ramps 2, 4, 8, 16.
        for step in 3..12u64 {
            pf.complete_all_in_flight();
            let chunk = step * 4;
            assert_eq!(
                pf.consume_chunk(chunk),
                ConsumeResult::PrefetchHitZeroCopy { pku_key: 7 }
            );
            let dmas = pf.drain_dma_descriptors();
            for d in dmas {
                assert_eq!(d.chunk_idx % 4, 0);
                assert_eq!(d.byte_offset, d.chunk_idx * HUGE_PAGE_BYTES);
                assert_eq!(d.target_pku_key, 7);
            }
        }
        assert_eq!(pf.lookahead_depth(), 16);
        assert_eq!(pf.hit_rate_permille(), 1000);
    }

    #[test]
    fn random_access_auto_suppression_zero_wasted_bandwidth() {
        let mut pf = SpeculativePrefetcher::new(PrefetchConfig::default());

        // Pure integer LCG pseudo-random chunk sequence over 100 accesses.
        let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
        for _ in 0..100 {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let chunk = (state >> 16) % 10_000;
            assert_eq!(pf.consume_chunk(chunk), ConsumeResult::CacheMissSyncRead);
            assert_eq!(pf.lookahead_depth(), 0);
            assert_eq!(pf.pending_dma_count(), 0);
        }

        let stats = pf.stats();
        assert_eq!(stats.slabs_issued, 0);
        assert_eq!(stats.prefetch_hits, 0);
        assert_eq!(stats.prefetch_wasted, 0);
        assert_eq!(stats.bytes_prefetched_zero_copy, 0);
        assert_eq!(stats.sync_misses, 100);
        assert_eq!(pf.cached_slab_count(), 0);
        assert_eq!(pf.hit_rate_permille(), 0);
    }

    #[test]
    fn sequential_to_random_immediately_clamps_lookahead_to_zero() {
        let mut pf = SpeculativePrefetcher::new(PrefetchConfig::default());

        // Ramp lookahead up to 16.
        for chunk in 0..8u64 {
            pf.complete_all_in_flight();
            let _ = pf.consume_chunk(chunk);
            let _ = pf.drain_dma_descriptors();
        }
        assert_eq!(pf.lookahead_depth(), 16);

        // Random jump to chunk 5000 must immediately clamp lookahead to 0.
        assert_eq!(pf.consume_chunk(5000), ConsumeResult::CacheMissSyncRead);
        assert_eq!(pf.pattern(), AccessPattern::Random);
        assert_eq!(pf.lookahead_depth(), 0);
        assert_eq!(pf.drain_dma_descriptors().len(), 0);
    }

    #[test]
    fn memory_pressure_throttle_normal_elevated_critical() {
        let mut pf = SpeculativePrefetcher::new(PrefetchConfig::default());

        // Ramp up under Normal pressure.
        for chunk in 0..7u64 {
            pf.complete_all_in_flight();
            let _ = pf.consume_chunk(chunk);
            let _ = pf.drain_dma_descriptors();
        }
        pf.complete_all_in_flight();
        assert_eq!(pf.memory_pressure(), MemoryPressure::Normal);
        assert_eq!(pf.lookahead_depth(), 16);
        assert!(pf.cached_slab_count() > 0);

        // Transition Normal -> Elevated: lookahead clamps to 0, no new DMAs,
        // but already-ready slabs can still be consumed zero-copy.
        pf.set_memory_pressure(MemoryPressure::Elevated);
        assert_eq!(pf.memory_pressure(), MemoryPressure::Elevated);
        assert_eq!(pf.lookahead_depth(), 0);
        assert_eq!(
            pf.consume_chunk(7),
            ConsumeResult::PrefetchHitZeroCopy { pku_key: 1 }
        );
        assert_eq!(pf.lookahead_depth(), 0);
        assert_eq!(pf.drain_dma_descriptors().len(), 0);
        let remaining_before_critical = pf.cached_slab_count();
        assert!(remaining_before_critical > 0);

        // Transition Elevated -> Critical: clamps lookahead to 0 AND reclaims
        // all unused slabs immediately.
        pf.set_memory_pressure(MemoryPressure::Critical);
        assert_eq!(pf.memory_pressure(), MemoryPressure::Critical);
        assert_eq!(pf.lookahead_depth(), 0);
        assert_eq!(pf.cached_slab_count(), 0);
        assert_eq!(pf.cached_bytes(), 0);
        assert_eq!(pf.stats().prefetch_wasted, remaining_before_critical as u64);

        // Next sequential access under Critical still issues 0 DMAs.
        assert_eq!(pf.consume_chunk(8), ConsumeResult::CacheMissSyncRead);
        assert_eq!(pf.lookahead_depth(), 0);
        assert_eq!(pf.drain_dma_descriptors().len(), 0);
    }

    #[test]
    fn memory_pressure_recovery_to_normal_re_ramps() {
        let mut pf = SpeculativePrefetcher::new(PrefetchConfig::default());

        for chunk in 0..6u64 {
            pf.complete_all_in_flight();
            let _ = pf.consume_chunk(chunk);
            let _ = pf.drain_dma_descriptors();
        }
        pf.set_memory_pressure(MemoryPressure::Critical);
        assert_eq!(pf.lookahead_depth(), 0);
        assert_eq!(pf.cached_slab_count(), 0);

        // Recover to Normal and continue streaming sequentially from 6.
        pf.set_memory_pressure(MemoryPressure::Normal);
        assert_eq!(pf.consume_chunk(6), ConsumeResult::CacheMissSyncRead);
        assert_eq!(pf.lookahead_depth(), 1);
        let _ = pf.drain_dma_descriptors();

        for chunk in 7..12u64 {
            pf.complete_all_in_flight();
            assert_eq!(
                pf.consume_chunk(chunk),
                ConsumeResult::PrefetchHitZeroCopy { pku_key: 1 }
            );
            let _ = pf.drain_dma_descriptors();
        }
        assert_eq!(pf.lookahead_depth(), 16);
    }

    #[test]
    fn deduplication_of_cached_and_in_flight_slabs() {
        let mut pf = SpeculativePrefetcher::new(PrefetchConfig::default());

        // Confirm sequential on chunk 2 -> issues chunk 3.
        let _ = pf.consume_chunk(0);
        let _ = pf.consume_chunk(1);
        let _ = pf.consume_chunk(2);
        let _ = pf.drain_dma_descriptors();

        // Complete chunk 3, consume 3 -> lookahead = 2, issues chunks 4 and 5.
        assert!(pf.complete_dma(3));
        assert_eq!(
            pf.consume_chunk(3),
            ConsumeResult::PrefetchHitZeroCopy { pku_key: 1 }
        );
        let dmas = pf.drain_dma_descriptors();
        assert_eq!(dmas.len(), 2);
        assert_eq!(dmas[0].chunk_idx, 4);
        assert_eq!(dmas[1].chunk_idx, 5);

        // Complete only chunk 4 (leave chunk 5 InFlight!).
        assert!(pf.complete_dma(4));
        assert_eq!(pf.slab_info(5), Some((SlabState::InFlight, STORAGE_PKU_KEY)));

        // Consume chunk 4 -> lookahead = 4, wants {5, 6, 7, 8}.
        // Chunk 5 is InFlight and must be deduplicated (NOT re-issued!).
        assert_eq!(
            pf.consume_chunk(4),
            ConsumeResult::PrefetchHitZeroCopy { pku_key: 1 }
        );
        let dmas = pf.drain_dma_descriptors();
        let issued_chunks: Vec<u64> = dmas.iter().map(|d| d.chunk_idx).collect();
        assert_eq!(issued_chunks, alloc::vec![6, 7, 8]);
        assert_eq!(pf.stats().dedup_skips, 1);

        // Complete 5, 6, 7, 8 -> consume 5 -> wants {6, 7, 8, 9, 10, 11, 12, 13}.
        // Ready chunks {6, 7, 8} must all be deduplicated!
        pf.complete_all_in_flight();
        assert_eq!(
            pf.consume_chunk(5),
            ConsumeResult::PrefetchHitZeroCopy { pku_key: 1 }
        );
        let dmas = pf.drain_dma_descriptors();
        let issued_chunks: Vec<u64> = dmas.iter().map(|d| d.chunk_idx).collect();
        assert_eq!(issued_chunks, alloc::vec![9, 10, 11, 12, 13]);
        assert_eq!(pf.stats().dedup_skips, 1 + 3);
    }

    #[test]
    fn ram_budget_enforcement_caps_cached_slabs() {
        let cfg = PrefetchConfig {
            stream_id: 42,
            consumer_pku_key: 2,
            max_lookahead_pages: 16,
            max_budget_pages: 4, // Strictly capped at 8 MiB RAM budget.
            file_chunks: None,
        };
        let mut pf = SpeculativePrefetcher::new(cfg);

        for chunk in 0..30u64 {
            pf.complete_all_in_flight();
            let _ = pf.consume_chunk(chunk);
            let _ = pf.drain_dma_descriptors();
            assert!(pf.cached_slab_count() <= 4);
            assert!(pf.cached_bytes() <= 4 * HUGE_PAGE_BYTES);
        }
        assert_eq!(pf.cached_slab_count(), 4);
        assert_eq!(pf.stats().prefetch_wasted, 0);
    }

    #[test]
    fn lru_eviction_of_unused_prefetches_on_seek() {
        let cfg = PrefetchConfig {
            stream_id: 99,
            consumer_pku_key: 4,
            max_lookahead_pages: 4,
            max_budget_pages: 4,
            file_chunks: None,
        };
        let mut pf = SpeculativePrefetcher::new(cfg);

        // Stream 0..=4 to fill cache with 4 unused slabs {5, 6, 7, 8}.
        for chunk in 0..=4u64 {
            pf.complete_all_in_flight();
            let _ = pf.consume_chunk(chunk);
            let _ = pf.drain_dma_descriptors();
        }
        pf.complete_all_in_flight();
        assert_eq!(pf.cached_slab_count(), 4);
        assert!(pf.slab_info(5).is_some());
        assert!(pf.slab_info(6).is_some());
        assert!(pf.slab_info(7).is_some());
        assert!(pf.slab_info(8).is_some());

        // Seek to a completely different sequential region (100, 101, 102).
        assert_eq!(pf.consume_chunk(100), ConsumeResult::CacheMissSyncRead);
        assert_eq!(pf.consume_chunk(101), ConsumeResult::CacheMissSyncRead);
        // Chunk 102 confirms Sequential, wants chunk 103 -> must evict oldest LRU slab (5)!
        assert_eq!(pf.consume_chunk(102), ConsumeResult::CacheMissSyncRead);
        assert_eq!(pf.cached_slab_count(), 4);
        assert!(pf.slab_info(5).is_none());
        assert!(pf.slab_info(103).is_some());
        assert_eq!(pf.stats().prefetch_wasted, 1);

        // Complete 103, consume 103 -> lookahead = 2, wants {104, 105}.
        // Cache has 3 entries {6, 7, 8}; inserting 104 fits (4/4), inserting 105 evicts oldest (6)!
        pf.complete_all_in_flight();
        assert_eq!(
            pf.consume_chunk(103),
            ConsumeResult::PrefetchHitZeroCopy { pku_key: 4 }
        );
        assert_eq!(pf.cached_slab_count(), 4);
        assert!(pf.slab_info(6).is_none());
        assert!(pf.slab_info(7).is_some());
        assert!(pf.slab_info(8).is_some());
        assert!(pf.slab_info(104).is_some());
        assert!(pf.slab_info(105).is_some());
        assert_eq!(pf.stats().prefetch_wasted, 2);

        // Explicit evict_lru removes chunk 7 next.
        assert_eq!(pf.evict_lru(), Some(7));
        assert_eq!(pf.stats().prefetch_wasted, 3);
    }

    #[test]
    fn in_flight_slab_consumed_before_dma_complete_is_sync_miss() {
        let mut pf = SpeculativePrefetcher::new(PrefetchConfig::default());

        let _ = pf.consume_chunk(0);
        let _ = pf.consume_chunk(1);
        let _ = pf.consume_chunk(2);
        let _ = pf.drain_dma_descriptors();

        // Chunk 3 is still InFlight (DMA did not complete in time).
        assert_eq!(pf.slab_info(3), Some((SlabState::InFlight, STORAGE_PKU_KEY)));
        assert_eq!(pf.consume_chunk(3), ConsumeResult::CacheMissSyncRead);

        // Must not count as wasted, and late completion returns false cleanly.
        assert_eq!(pf.stats().prefetch_wasted, 0);
        assert!(!pf.complete_dma(3));
        // Lookahead stayed active at 1 and issued chunk 4.
        assert_eq!(pf.lookahead_depth(), 1);
        assert!(pf.slab_info(4).is_some());
    }

    #[test]
    fn eof_file_chunks_bound_prevents_over_prefetch() {
        let cfg = PrefetchConfig {
            stream_id: 7,
            consumer_pku_key: 5,
            max_lookahead_pages: 16,
            max_budget_pages: 16,
            file_chunks: Some(10),
        };
        let mut pf = SpeculativePrefetcher::new(cfg);

        for chunk in 0..10u64 {
            pf.complete_all_in_flight();
            let _ = pf.consume_chunk(chunk);
            for d in pf.drain_dma_descriptors() {
                assert!(d.chunk_idx < 10, "prefetched past EOF: {}", d.chunk_idx);
            }
        }
        assert_eq!(pf.cached_slab_count(), 0);
        assert_eq!(pf.stats().prefetch_wasted, 0);
        assert_eq!(pf.hit_rate_permille(), 1000);
    }

    #[test]
    fn exact_hit_rate_permille_telemetry() {
        let mut stats = PrefetchStats::default();
        assert_eq!(stats.hit_rate_permille(), 0);

        stats.prefetch_hits = 10;
        stats.prefetch_wasted = 0;
        assert_eq!(stats.hit_rate_permille(), 1000);

        stats.prefetch_hits = 3;
        stats.prefetch_wasted = 1;
        assert_eq!(stats.hit_rate_permille(), 750);

        stats.prefetch_hits = 2;
        stats.prefetch_wasted = 1;
        assert_eq!(stats.hit_rate_permille(), 666);

        stats.prefetch_hits = 1;
        stats.prefetch_wasted = 1;
        assert_eq!(stats.hit_rate_permille(), 500);

        stats.prefetch_hits = 0;
        stats.prefetch_wasted = 5;
        assert_eq!(stats.hit_rate_permille(), 0);

        // Large values must not overflow u64 multiplication.
        stats.prefetch_hits = u64::MAX / 2;
        stats.prefetch_wasted = u64::MAX / 2;
        assert_eq!(stats.hit_rate_permille(), 500);
    }

    #[test]
    fn pku_key_flip_only_after_dma_completion() {
        let cfg = PrefetchConfig {
            stream_id: 1,
            consumer_pku_key: 11,
            max_lookahead_pages: 4,
            max_budget_pages: 4,
            file_chunks: None,
        };
        let mut pf = SpeculativePrefetcher::new(cfg);

        let _ = pf.consume_chunk(0);
        let _ = pf.consume_chunk(1);
        let _ = pf.consume_chunk(2);

        // Before DMA completion, slab is InFlight with STORAGE_PKU_KEY (0).
        assert_eq!(pf.slab_info(3), Some((SlabState::InFlight, STORAGE_PKU_KEY)));

        // Completing DMA flips state to Ready and PKU key to 11.
        assert!(pf.complete_dma(3));
        assert_eq!(pf.slab_info(3), Some((SlabState::Ready, 11)));
        // Completing an already-Ready slab is a safe no-op returning false.
        assert!(!pf.complete_dma(3));

        // Consuming hands off PKU key 11 zero-copy.
        assert_eq!(
            pf.consume_chunk(3),
            ConsumeResult::PrefetchHitZeroCopy { pku_key: 11 }
        );
    }

    #[test]
    fn config_clamping_and_zero_budget_safety() {
        let cfg = PrefetchConfig {
            stream_id: 0,
            consumer_pku_key: 99,
            max_lookahead_pages: 128,
            max_budget_pages: 0,
            file_chunks: None,
        };
        let mut pf = SpeculativePrefetcher::new(cfg);
        assert_eq!(pf.config().consumer_pku_key, MAX_PKU_KEY);
        assert_eq!(pf.config().max_lookahead_pages, MAX_LOOKAHEAD_PAGES);

        for chunk in 0..10u64 {
            assert_eq!(pf.consume_chunk(chunk), ConsumeResult::CacheMissSyncRead);
            assert_eq!(pf.lookahead_depth(), 0);
            assert_eq!(pf.cached_slab_count(), 0);
            assert_eq!(pf.drain_dma_descriptors().len(), 0);
        }
    }
}
