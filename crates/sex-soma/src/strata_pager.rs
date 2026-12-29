// SPDX-License-Identifier: Apache-2.0
//! Strata-style MoE expert and Tier-2 `.organ`/`.craft` demand-paging primitives.
//!
//! Pure `#![no_std]` + `alloc`, `#![forbid(unsafe_code)]`, bounded memory,
//! deterministic execution, zero external dependencies:
//!
//! - [`plan_coalesced_reads`] aligns requested byte ranges to 4 KiB (`4096`-byte)
//!   boundaries and merges contiguous or within-gap requests into sequential DMA bursts.
//! - [`TinyLfuExpertCache`] implements a fixed-capacity W-TinyLFU cache (4-bit
//!   Count-Min Sketch with periodic halving + Window LRU + Segmented LRU main cache)
//!   tracking `(layer, expert_id)` slots.
//! - [`schedule_expert_centric_prefill`] groups a batch of token-to-expert routing
//!   decisions by `(layer, expert_id)` so each resident/paged expert is loaded once
//!   per layer per batch instead of once per token.
//! - [`KvBudgetHint`] computes 4 KiB page counts for a token budget using any caller-
//!   supplied per-head vector size (pairs cleanly with `soma-kernels::turbo_kv`).

use alloc::collections::{BTreeSet, VecDeque};
use alloc::vec;
use alloc::vec::Vec;

/// Hardware DMA / NVMe / SexOS `sext` page alignment in bytes (4 KiB).
pub const PAGE_BYTES: u64 = 4096;

/// Default maximum hole size between two aligned blocks that will still be merged
/// into a single sequential DMA burst (one 4 KiB page).
pub const DEFAULT_MAX_GAP_BYTES: u64 = 4096;

/// Align `offset` down to the nearest 4 KiB boundary.
#[inline]
pub const fn align_down_4k(offset: u64) -> u64 {
    offset & !(PAGE_BYTES - 1)
}

/// Align `offset` up to the nearest 4 KiB boundary (saturating on `u64` overflow).
#[inline]
pub const fn align_up_4k(offset: u64) -> u64 {
    let rem = offset & (PAGE_BYTES - 1);
    if rem == 0 {
        offset
    } else {
        offset.saturating_add(PAGE_BYTES - rem)
    }
}

/// A requested byte extent belonging to one expert or Tier-2 organ/craft asset.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExpertBlockRequest {
    pub offset_bytes: u64,
    pub len_bytes: u64,
    pub expert_id: u32,
}

/// A single 4 KiB-aligned sequential DMA read covering one or more expert blocks.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CoalescedRead {
    pub offset_bytes: u64,
    pub len_bytes: u64,
    pub expert_ids: Vec<u32>,
}

/// Sort requested `(offset_bytes, len_bytes, expert_id)` blocks and coalesce adjacent
/// or near-adjacent ranges (gap `<= max_gap_bytes`) into 4 KiB-aligned sequential reads.
///
/// # Caller invariant
/// Valid extents must not enter or span the final partial page
/// `0xFFFF_FFFF_FFFF_F000..=u64::MAX` (`align_down_4k(u64::MAX)..=u64::MAX`), because no
/// larger 4 KiB-aligned end offset is representable in `u64`.
///
/// Zero-length requests are ignored. If a caller nevertheless supplies a range whose end
/// exceeds `align_down_4k(u64::MAX)` (or overflows `u64`), the end is saturatingly
/// clamped down to `0xFFFF_FFFF_FFFF_F000` (dropping any tail bytes in the final partial
/// page, or skipping the request entirely if `align_down_4k(offset_bytes)` is already
/// `0xFFFF_FFFF_FFFF_F000`).
///
/// Every emitted [`CoalescedRead`] satisfies:
/// - `offset_bytes % PAGE_BYTES == 0`
/// - `len_bytes % PAGE_BYTES == 0`
/// - `len_bytes > 0`
/// - `offset_bytes.checked_add(len_bytes).is_some()`
pub fn plan_coalesced_reads(
    requests: &[ExpertBlockRequest],
    max_gap_bytes: u64,
) -> Vec<CoalescedRead> {
    let mut normalized: Vec<(u64, u64, u32)> = Vec::with_capacity(requests.len());
    for req in requests {
        if req.len_bytes == 0 {
            continue;
        }
        let start = align_down_4k(req.offset_bytes);
        // Caller invariant: extents must not span 0xFFFF_FFFF_FFFF_F000..=u64::MAX.
        // If one does, saturating align_up_4k hits u64::MAX and align_down_4k clamps
        // end to 0xFFFF_FFFF_FFFF_F000 so emitted len_bytes remains 4 KiB-aligned.
        let end = align_down_4k(align_up_4k(req.offset_bytes.saturating_add(req.len_bytes)));
        if end > start {
            normalized.push((start, end, req.expert_id));
        }
    }
    if normalized.is_empty() {
        return Vec::new();
    }

    normalized.sort_unstable_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));

    let aligned_gap = align_down_4k(max_gap_bytes);
    let mut out: Vec<CoalescedRead> = Vec::new();

    let mut iter = normalized.into_iter();
    let Some((mut cur_start, mut cur_end, first_id)) = iter.next() else {
        return Vec::new();
    };
    let mut cur_ids = vec![first_id];
    let mut cur_seen = BTreeSet::new();
    cur_seen.insert(first_id);

    for (start, end, expert_id) in iter {
        if start <= cur_end.saturating_add(aligned_gap) {
            if end > cur_end {
                cur_end = end;
            }
            if cur_seen.insert(expert_id) {
                cur_ids.push(expert_id);
            }
        } else {
            out.push(CoalescedRead {
                offset_bytes: cur_start,
                len_bytes: cur_end.saturating_sub(cur_start),
                expert_ids: cur_ids,
            });
            cur_start = start;
            cur_end = end;
            cur_ids = vec![expert_id];
            cur_seen.clear();
            cur_seen.insert(expert_id);
        }
    }

    out.push(CoalescedRead {
        offset_bytes: cur_start,
        len_bytes: cur_end.saturating_sub(cur_start),
        expert_ids: cur_ids,
    });
    out
}

/// Unique identifier for a cached expert or Tier-2 organ/craft slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ExpertKey {
    pub layer: u16,
    pub expert_id: u32,
}

impl ExpertKey {
    /// Construct a key for `(layer, expert_id)`.
    #[inline]
    pub const fn new(layer: u16, expert_id: u32) -> Self {
        Self { layer, expert_id }
    }
}

/// Result of calling [`TinyLfuExpertCache::admit`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AdmitResult {
    /// Whether `(layer, expert_id)` is resident in the cache after admission.
    pub admitted: bool,
    /// Key evicted to make room, if any.
    pub evicted: Option<ExpertKey>,
}

/// Compact 4-bit Count-Min Sketch with periodic halving for bounded frequency tracking.
#[derive(Clone, Debug)]
struct CountMinSketch {
    width_mask: usize,
    rows: [Vec<u8>; 4],
    total_increments: usize,
    reset_threshold: usize,
}

impl CountMinSketch {
    const SEEDS: [u64; 4] = [
        0x9e37_79b9_7f4a_7c15,
        0xbf58_476d_1ce4_e5b9,
        0x94d0_49bb_1331_11eb,
        0xd6e8_feb8_6659_fd93,
    ];

    const MAX_WIDTH: usize = 1usize << 20;

    fn new(capacity: usize) -> Self {
        let raw = capacity.saturating_mul(8).max(64).min(Self::MAX_WIDTH);
        let width = match raw.checked_next_power_of_two() {
            Some(w) => w,
            None => Self::MAX_WIDTH,
        };
        let reset_threshold = width.saturating_mul(4);
        Self {
            width_mask: width - 1,
            rows: [
                vec![0u8; width],
                vec![0u8; width],
                vec![0u8; width],
                vec![0u8; width],
            ],
            total_increments: 0,
            reset_threshold,
        }
    }

    #[inline]
    fn hash_row(key: ExpertKey, seed: u64) -> usize {
        let mut x = ((key.layer as u64) << 32) | (key.expert_id as u64);
        x ^= seed;
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        (x ^ (x >> 31)) as usize
    }

    fn increment(&mut self, key: ExpertKey) {
        for (row, &seed) in self.rows.iter_mut().zip(Self::SEEDS.iter()) {
            let col = Self::hash_row(key, seed) & self.width_mask;
            if let Some(cell) = row.get_mut(col) {
                if *cell < 15 {
                    *cell += 1;
                }
            }
        }
        self.total_increments = self.total_increments.saturating_add(1);
        if self.total_increments >= self.reset_threshold {
            self.halve();
        }
    }

    fn estimate(&self, key: ExpertKey) -> u8 {
        let mut min_val = 15u8;
        for (row, &seed) in self.rows.iter().zip(Self::SEEDS.iter()) {
            let col = Self::hash_row(key, seed) & self.width_mask;
            if let Some(&v) = row.get(col) {
                if v < min_val {
                    min_val = v;
                }
            }
        }
        min_val
    }

    fn halve(&mut self) {
        for row in &mut self.rows {
            for cell in row.iter_mut() {
                *cell >>= 1;
            }
        }
        self.total_increments /= 2;
    }
}

/// Fixed-capacity W-TinyLFU expert/organ cache combining a 4-bit Count-Min Sketch
/// with a small admission window and a segmented (probation + protected) recency pool.
///
/// Recency order is stored oldest-at-front, most-recently-used-at-back in each `VecDeque`.
#[derive(Clone, Debug)]
pub struct TinyLfuExpertCache {
    capacity: usize,
    window_cap: usize,
    probation_cap: usize,
    protected_cap: usize,
    window: VecDeque<ExpertKey>,
    probation: VecDeque<ExpertKey>,
    protected: VecDeque<ExpertKey>,
    sketch: CountMinSketch,
    requests: u64,
    hits: u64,
}

impl TinyLfuExpertCache {
    /// Create a W-TinyLFU cache with `capacity` total resident expert slots.
    ///
    /// Allocates ~12.5% of slots (minimum 1 when `capacity >= 8`) to the recency
    /// admission window and ~87.5% to the segmented main cache (80% protected,
    /// 20% probation). For `capacity < 8`, falls back to pure TinyLFU admission
    /// directly into the main pool.
    pub fn new(capacity: usize) -> Self {
        let window_cap = if capacity >= 8 {
            (capacity / 8).max(1)
        } else {
            0
        };
        Self::with_window(capacity, window_cap)
    }

    /// Create a cache with explicit `capacity` and `window_cap` (clamped to `capacity`).
    pub fn with_window(capacity: usize, window_cap: usize) -> Self {
        let window_cap = window_cap.min(capacity);
        let main_cap = capacity - window_cap;
        // Exact floor(main_cap * 4 / 5) without multiplication overflow.
        let protected_cap = (main_cap / 5) * 4 + ((main_cap % 5) * 4) / 5;
        let probation_cap = main_cap - protected_cap;
        Self {
            capacity,
            window_cap,
            probation_cap,
            protected_cap,
            window: VecDeque::with_capacity(window_cap),
            probation: VecDeque::with_capacity(probation_cap),
            protected: VecDeque::with_capacity(protected_cap),
            sketch: CountMinSketch::new(capacity),
            requests: 0,
            hits: 0,
        }
    }

    /// Configured maximum resident slots.
    #[inline]
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Current number of resident slots across window, probation, and protected segments.
    #[inline]
    pub fn len(&self) -> usize {
        self.window.len() + self.probation.len() + self.protected.len()
    }

    /// Whether zero slots are currently occupied.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Whether `(layer, expert_id)` is currently resident without mutating stats.
    pub fn contains(&self, layer: u16, expert_id: u32) -> bool {
        let key = ExpertKey::new(layer, expert_id);
        self.window.contains(&key)
            || self.probation.contains(&key)
            || self.protected.contains(&key)
    }

    /// Total accesses recorded via [`Self::access`].
    #[inline]
    pub fn requests(&self) -> u64 {
        self.requests
    }

    /// Total hits recorded via [`Self::access`].
    #[inline]
    pub fn hits(&self) -> u64 {
        self.hits
    }

    /// Cumulative hit ratio in `[0.0, 1.0]`. Returns `0.0` if no accesses were recorded.
    #[inline]
    pub fn hit_rate(&self) -> f64 {
        if self.requests == 0 {
            0.0
        } else {
            self.hits as f64 / self.requests as f64
        }
    }

    /// Estimated sketch frequency for `(layer, expert_id)`.
    #[inline]
    pub fn estimated_frequency(&self, layer: u16, expert_id: u32) -> u8 {
        self.sketch.estimate(ExpertKey::new(layer, expert_id))
    }

    fn touch_if_resident(&mut self, key: ExpertKey) -> bool {
        if let Some(pos) = self.window.iter().position(|&k| k == key) {
            self.window.remove(pos);
            self.window.push_back(key);
            return true;
        }
        if let Some(pos) = self.protected.iter().position(|&k| k == key) {
            self.protected.remove(pos);
            self.protected.push_back(key);
            return true;
        }
        if let Some(pos) = self.probation.iter().position(|&k| k == key) {
            self.probation.remove(pos);
            self.promote_to_protected(key);
            return true;
        }
        false
    }

    /// Record an access to `(layer, expert_id)`.
    ///
    /// Always updates the frequency sketch. On a hit, refreshes recency (promoting
    /// probation entries into protected) and returns `true`; on a miss, returns `false`.
    pub fn access(&mut self, layer: u16, expert_id: u32) -> bool {
        let key = ExpertKey::new(layer, expert_id);
        self.requests = self.requests.saturating_add(1);
        self.sketch.increment(key);

        if self.touch_if_resident(key) {
            self.hits = self.hits.saturating_add(1);
            true
        } else {
            false
        }
    }

    fn promote_to_protected(&mut self, key: ExpertKey) {
        if self.protected_cap == 0 {
            self.probation.push_back(key);
            return;
        }
        if self.protected.len() >= self.protected_cap {
            if let Some(demoted) = self.protected.pop_front() {
                self.probation.push_back(demoted);
            }
        }
        self.protected.push_back(key);
    }

    fn main_len(&self) -> usize {
        self.probation.len() + self.protected.len()
    }

    fn main_cap(&self) -> usize {
        self.probation_cap + self.protected_cap
    }

    fn main_victim(&self) -> Option<ExpertKey> {
        self.probation
            .front()
            .copied()
            .or_else(|| self.protected.front().copied())
    }

    fn pop_main_victim(&mut self) -> Option<ExpertKey> {
        self.probation
            .pop_front()
            .or_else(|| self.protected.pop_front())
    }

    /// Select the next eviction victim when the cache is at capacity (without mutating state).
    ///
    /// Returns `None` if the cache is not yet full (`len() < capacity()`).
    pub fn select_victim(&self) -> Option<ExpertKey> {
        if self.capacity == 0 || self.len() < self.capacity {
            return None;
        }
        if self.window_cap > 0 && self.window.len() >= self.window_cap {
            let w_victim = self.window.front().copied()?;
            if self.main_cap() > 0 && self.main_len() >= self.main_cap() {
                if let Some(m_victim) = self.main_victim() {
                    if self.sketch.estimate(w_victim) >= self.sketch.estimate(m_victim) {
                        return Some(m_victim);
                    }
                    return Some(w_victim);
                }
            }
            return Some(w_victim);
        }
        self.main_victim().or_else(|| self.window.front().copied())
    }

    /// Admit `(layer, expert_id)` into the cache, applying TinyLFU frequency filtering
    /// against the victim when full.
    ///
    /// # Caller requirement
    /// Call [`Self::access`] **before** `admit` for each request/miss. `admit` does not
    /// increment the internal Count-Min Sketch, so calling it without a prior
    /// [`Self::access`] compares the candidate with a stale (typically `0`) frequency
    /// estimate and can cause premature rejection or eviction.
    pub fn admit(&mut self, layer: u16, expert_id: u32) -> AdmitResult {
        if self.capacity == 0 {
            return AdmitResult {
                admitted: false,
                evicted: None,
            };
        }
        let key = ExpertKey::new(layer, expert_id);
        if self.touch_if_resident(key) {
            return AdmitResult {
                admitted: true,
                evicted: None,
            };
        }

        if self.window_cap > 0 {
            if self.window.len() < self.window_cap {
                self.window.push_back(key);
                return AdmitResult {
                    admitted: true,
                    evicted: None,
                };
            }
            // Window is full: spill window LRU candidate to main cache.
            let Some(candidate) = self.window.pop_front() else {
                self.window.push_back(key);
                return AdmitResult {
                    admitted: true,
                    evicted: None,
                };
            };
            self.window.push_back(key);

            if self.main_cap() == 0 {
                return AdmitResult {
                    admitted: true,
                    evicted: Some(candidate),
                };
            }
            if self.main_len() < self.main_cap() {
                self.probation.push_back(candidate);
                return AdmitResult {
                    admitted: true,
                    evicted: None,
                };
            }
            let Some(m_victim) = self.main_victim() else {
                self.probation.push_back(candidate);
                return AdmitResult {
                    admitted: true,
                    evicted: None,
                };
            };
            if self.sketch.estimate(candidate) >= self.sketch.estimate(m_victim) {
                let evicted = self.pop_main_victim();
                self.probation.push_back(candidate);
                AdmitResult {
                    admitted: true,
                    evicted,
                }
            } else {
                AdmitResult {
                    admitted: true,
                    evicted: Some(candidate),
                }
            }
        } else {
            // Pure TinyLFU mode (window_cap == 0): direct frequency comparison against main victim.
            if self.main_len() < self.main_cap() {
                self.probation.push_back(key);
                return AdmitResult {
                    admitted: true,
                    evicted: None,
                };
            }
            let Some(m_victim) = self.main_victim() else {
                return AdmitResult {
                    admitted: false,
                    evicted: None,
                };
            };
            if self.sketch.estimate(key) >= self.sketch.estimate(m_victim) {
                let evicted = self.pop_main_victim();
                self.probation.push_back(key);
                AdmitResult {
                    admitted: true,
                    evicted,
                }
            } else {
                AdmitResult {
                    admitted: false,
                    evicted: None,
                }
            }
        }
    }
}

/// One token's routing decision for a single layer and expert.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TokenExpertRoute {
    pub token_idx: u32,
    pub layer: u16,
    pub expert_id: u32,
    pub weight: f32,
}

/// One token activation index and gating weight assigned to a grouped expert pass.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TokenWeight {
    pub token_idx: u32,
    pub weight: f32,
}

/// All tokens in a prefill batch that route to `(layer, expert_id)`.
#[derive(Clone, Debug, PartialEq)]
pub struct ExpertPrefillGroup {
    pub layer: u16,
    pub expert_id: u32,
    pub assignments: Vec<TokenWeight>,
}

/// Group token-to-expert routing assignments by `(layer, expert_id)` so each expert
/// weight matrix is fetched once per layer per batch instead of once per token.
///
/// Output is deterministically ordered by `(layer, expert_id)` with each group's
/// `assignments` ordered by `token_idx`.
pub fn schedule_expert_centric_prefill(
    routes: &[TokenExpertRoute],
) -> Vec<ExpertPrefillGroup> {
    if routes.is_empty() {
        return Vec::new();
    }

    let mut sorted: Vec<TokenExpertRoute> = routes.to_vec();
    sorted.sort_unstable_by(|a, b| {
        a.layer
            .cmp(&b.layer)
            .then(a.expert_id.cmp(&b.expert_id))
            .then(a.token_idx.cmp(&b.token_idx))
    });

    let mut groups: Vec<ExpertPrefillGroup> = Vec::new();
    for r in sorted {
        match groups.last_mut() {
            Some(cur) if cur.layer == r.layer && cur.expert_id == r.expert_id => {
                cur.assignments.push(TokenWeight {
                    token_idx: r.token_idx,
                    weight: r.weight,
                });
            }
            _ => {
                groups.push(ExpertPrefillGroup {
                    layer: r.layer,
                    expert_id: r.expert_id,
                    assignments: vec![TokenWeight {
                        token_idx: r.token_idx,
                        weight: r.weight,
                    }],
                });
            }
        }
    }
    groups
}

/// Standalone 4 KiB page-budget helper for paged KV caches.
///
/// Accepts `bytes_per_kv_vector` directly (for example from
/// `soma_kernels::TurboKvCodec::compressed_bytes()` or `head_dim * 2` for FP16)
/// so `sex-soma` stays dependency-free while pairing directly with
/// `soma-kernels::turbo_kv`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvBudgetHint {
    pub num_layers: u32,
    pub num_kv_heads: u32,
    /// Serialized bytes for a single K or V head vector (both K and V are counted).
    pub bytes_per_kv_vector: u64,
}

impl KvBudgetHint {
    /// Construct a KV page-budget hint for `(num_layers, num_kv_heads, bytes_per_kv_vector)`.
    #[inline]
    pub const fn new(num_layers: u32, num_kv_heads: u32, bytes_per_kv_vector: u64) -> Self {
        Self {
            num_layers,
            num_kv_heads,
            bytes_per_kv_vector,
        }
    }

    /// Bytes required per token across all layers and KV heads (K + V), saturating on overflow.
    #[inline]
    pub const fn bytes_per_token(&self) -> u64 {
        (self.num_layers as u64)
            .saturating_mul(self.num_kv_heads as u64)
            .saturating_mul(2)
            .saturating_mul(self.bytes_per_kv_vector)
    }

    /// Total raw bytes required for `token_count` tokens, saturating on overflow.
    #[inline]
    pub const fn total_bytes(&self, token_count: u64) -> u64 {
        self.bytes_per_token().saturating_mul(token_count)
    }

    /// Total 4 KiB-aligned bytes required for `token_count` tokens, saturating on overflow.
    #[inline]
    pub const fn aligned_bytes(&self, token_count: u64) -> u64 {
        align_up_4k(self.total_bytes(token_count))
    }

    /// Number of 4 KiB pages required for `token_count` tokens (exact ceil even at `u64::MAX`).
    #[inline]
    pub const fn pages_needed(&self, token_count: u64) -> u64 {
        let total = self.total_bytes(token_count);
        (total / PAGE_BYTES) + if total & (PAGE_BYTES - 1) != 0 { 1 } else { 0 }
    }
}
