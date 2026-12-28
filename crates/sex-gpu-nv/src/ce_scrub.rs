// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! GA10x Copy-Engine (`AMPERE_DMA_COPY_B`, `0xC7B5`) pipelined VRAM scrub encoder,
//! pending-scrub interval tracker, and 4,096-entry GPFIFO ring state.
//!
//! Ported from MIT-licensed `nvdriver/nvdriver` improvements:
//! - `#2165` (commit `3a47f3c6`): pipelined `phys_memset_zero` batching where intermediate
//!   chunks emit `DATA_TRANSFER_TYPE_PIPELINED` with no flush or semaphore, and only
//!   the final chunk fuses `SET_SEMAPHORE_A/B/PAYLOAD` with `FLUSH_ENABLE | FLUSH_TYPE_SYS
//!   | RELEASE_ONE_WORD_SEMAPHORE`.
//! - `#2720` (commit `225c6145`): single-write `GP_PUT` doorbell contract without
//!   redundant BAR1 readback or FB flush.
//! - `#2942` (commit `3f0fff6a`): 4,096-entry scrub ring (`4064` usable with 32-entry
//!   headroom, replacing the 512/480 limit) and zero-allocation sorted/coalesced
//!   `PendingScrubList`.
//!
//! Method offsets and `LAUNCH_DMA` bitfields match NVIDIA `clc7b5.h` and SexOS
//! [`crate::copy_dma`]. Pure `core`-only `#![no_std]` with zero `unsafe`.

#![forbid(unsafe_code)]
#![deny(warnings)]

/// Subchannel bound to `AMPERE_DMA_COPY_B` (matches `sex_satin::push::SUBC_COPY`).
pub const SUBCH_CE: u32 = 4;

/// NVIDIA Ampere Copy Engine B class (`clc7b5.h`).
pub const AMPERE_DMA_COPY_B: u32 = 0xC7B5;

/// `NVC56F_DMA_SEC_OP_INC_METHOD` (`1`).
pub const SEC_OP_INC_METHOD: u32 = 1;

/// 49-bit physical/virtual address ceiling (`NVC7B5_OFFSET_OUT_UPPER` bits `16:0`).
pub const CE_ADDR_LIMIT: u64 = 1 << 49;

/// Default maximum bytes per CE `LAUNCH_DMA` chunk (4 MiB, matching `program_vram::CE2_MAX_CHUNK_BYTES`).
pub const DEFAULT_SCRUB_CHUNK_BYTES: u64 = 4 * 1024 * 1024;

// `clc7b5.h` method offsets (matching `crate::copy_dma`).
pub const CE_METHOD_SET_OBJECT: u32 = 0x0000;
pub const CE_METHOD_SET_SEMAPHORE_A: u32 = 0x0240;
pub const CE_METHOD_SET_SEMAPHORE_B: u32 = 0x0244;
pub const CE_METHOD_SET_SEMAPHORE_PAYLOAD: u32 = 0x0248;
pub const CE_METHOD_SET_DST_PHYS_MODE: u32 = 0x0264;
pub const CE_METHOD_LAUNCH_DMA: u32 = 0x0300;
pub const CE_METHOD_OFFSET_OUT_UPPER: u32 = 0x0408;
pub const CE_METHOD_OFFSET_OUT_LOWER: u32 = 0x040C;
pub const CE_METHOD_LINE_LENGTH_IN: u32 = 0x0418;
pub const CE_METHOD_SET_REMAP_CONST_A: u32 = 0x0700;
pub const CE_METHOD_SET_REMAP_COMPONENTS: u32 = 0x0708;

/// `NVC7B5_SET_DST_PHYS_MODE_TARGET_LOCAL_FB` (`0`).
pub const SET_DST_PHYS_MODE_LOCAL_FB: u32 = 0;

/// `NVC7B5_SET_REMAP_COMPONENTS`: `DST_X = CONST_A (4)`, `DST_Y/Z/W = NO_WRITE (6)`,
/// `COMPONENT_SIZE = FOUR (3)` (4 bytes per element), `NUM_SRC/DST_COMPONENTS = ONE (0)`.
pub const REMAP_COMPONENTS_ZERO_4B: u32 = 4 | (6 << 4) | (6 << 8) | (6 << 12) | (3 << 16);

/// `NVC7B5_SET_REMAP_COMPONENTS` for 16-byte/pixel fill (`0x0303_5454`, `nvdriver gv100_ce_scrub.rs`):
/// `DST_X/Z = CONST_A (4)`, `DST_Y/W = CONST_B (5)`, `COMPONENT_SIZE = FOUR (3)`,
/// `NUM_SRC_COMPONENTS = ONE (0)`, `NUM_DST_COMPONENTS = FOUR (3)` (4 * 4B = 16B).
pub const REMAP_COMPONENTS_16B: u32 =
    4 | (5 << 4) | (4 << 8) | (5 << 12) | (3 << 16) | (3 << 24);

/// `NVC7B5_SET_REMAP_COMPONENTS` for 8-byte/pixel fill (`0x0103_0054`, `nvdriver gv100_ce_scrub.rs`):
/// `DST_X = CONST_A (4)`, `DST_Y = CONST_B (5)`, `COMPONENT_SIZE = FOUR (3)`,
/// `NUM_DST_COMPONENTS = TWO (1)` (2 * 4B = 8B).
pub const REMAP_COMPONENTS_8B: u32 = 4 | (5 << 4) | (3 << 16) | (1 << 24);

/// `NVC7B5_SET_REMAP_COMPONENTS` for 1-byte/pixel fill (`5`, `nvdriver gv100_ce_scrub.rs`):
/// `DST_X = CONST_B (5)`, `COMPONENT_SIZE = ONE (0)`, `NUM_DST_COMPONENTS = ONE (0)`.
pub const REMAP_COMPONENTS_1B: u32 = 5;

// `NVC7B5_LAUNCH_DMA` bitfields from `clc7b5.h`.
pub const LAUNCH_DMA_TRANSFER_TYPE_MASK: u32 = 0x3;
pub const LAUNCH_DMA_TRANSFER_NONE: u32 = 0;
pub const LAUNCH_DMA_TRANSFER_PIPELINED: u32 = 1;
pub const LAUNCH_DMA_TRANSFER_NON_PIPELINED: u32 = 2;
pub const LAUNCH_DMA_FLUSH_ENABLE: u32 = 1 << 2;
pub const LAUNCH_DMA_SEMAPHORE_TYPE_MASK: u32 = 0x3 << 3;
pub const LAUNCH_DMA_SEMAPHORE_ONE_WORD: u32 = 1 << 3;
pub const LAUNCH_DMA_SRC_PITCH: u32 = 1 << 7;
pub const LAUNCH_DMA_DST_PITCH: u32 = 1 << 8;
pub const LAUNCH_DMA_REMAP_ENABLE: u32 = 1 << 10;
pub const LAUNCH_DMA_DST_PHYSICAL: u32 = 1 << 13;
pub const LAUNCH_DMA_FLUSH_TYPE_MASK: u32 = 1 << 25;
/// `NVC7B5_LAUNCH_DMA_FLUSH_TYPE_SYS` (`0x0` at bit `25:25`).
pub const LAUNCH_DMA_FLUSH_TYPE_SYS: u32 = 0 << 25;
/// `NVC7B5_LAUNCH_DMA_FLUSH_TYPE_GL` (`0x1` at bit `25:25`).
pub const LAUNCH_DMA_FLUSH_TYPE_GL: u32 = 1 << 25;
/// `NVC7B5_LAUNCH_DMA_DISABLE_PLC_TRUE` (`1 << 26`, required on GA10x `0xC7B5`).
pub const LAUNCH_DMA_DISABLE_PLC: u32 = 1 << 26;

/// Base Volta (`GV100`/`0xC3B5`) intermediate chunk `LAUNCH_DMA` word (`0x2581`)
/// for pipelined physical VRAM zero-fill (`nvdriver gv100_ce_scrub.rs` `#2165`):
/// `PIPELINED | SRC_PITCH | DST_PITCH | REMAP_ENABLE | DST_PHYSICAL`.
/// Omits `FLUSH_ENABLE` and `SEMAPHORE_ONE_WORD` to avoid per-chunk barriers.
pub const LAUNCH_DMA_PHYS_MEMSET_PIPELINED_BASE: u32 = LAUNCH_DMA_TRANSFER_PIPELINED
    | LAUNCH_DMA_SRC_PITCH
    | LAUNCH_DMA_DST_PITCH
    | LAUNCH_DMA_REMAP_ENABLE
    | LAUNCH_DMA_DST_PHYSICAL;

/// Base Volta (`GV100`/`0xC3B5`) final chunk `LAUNCH_DMA` word (`0x258d`) with fused
/// system-scope flush (`FLUSH_TYPE_SYS`) and one-word semaphore release (`nvdriver #2165`).
pub const LAUNCH_DMA_PHYS_MEMSET_PIPELINED_SEM_SYS_BASE: u32 =
    LAUNCH_DMA_PHYS_MEMSET_PIPELINED_BASE
        | LAUNCH_DMA_FLUSH_ENABLE
        | LAUNCH_DMA_FLUSH_TYPE_SYS
        | LAUNCH_DMA_SEMAPHORE_ONE_WORD;

/// GA10x (`AMPERE_DMA_COPY_B`/`0xC7B5`) intermediate chunk `LAUNCH_DMA` word (`0x0400_2581`):
/// [`LAUNCH_DMA_PHYS_MEMSET_PIPELINED_BASE`] plus [`LAUNCH_DMA_DISABLE_PLC`]
/// (required by `clc7b5.h` / `uvm_hal_ampere_ce_plc_mode_c7b5`).
pub const LAUNCH_DMA_PHYS_MEMSET_PIPELINED: u32 =
    LAUNCH_DMA_PHYS_MEMSET_PIPELINED_BASE | LAUNCH_DMA_DISABLE_PLC;

/// GA10x (`AMPERE_DMA_COPY_B`/`0xC7B5`) final chunk `LAUNCH_DMA` word (`0x0400_258d`):
/// [`LAUNCH_DMA_PHYS_MEMSET_PIPELINED_SEM_SYS_BASE`] plus [`LAUNCH_DMA_DISABLE_PLC`].
pub const LAUNCH_DMA_PHYS_MEMSET_PIPELINED_SEM_SYS: u32 =
    LAUNCH_DMA_PHYS_MEMSET_PIPELINED_SEM_SYS_BASE | LAUNCH_DMA_DISABLE_PLC;

/// Stock-parity scrub ring capacity (`nvdriver #2942`).
pub const DEFAULT_SCRUB_RING_ENTRIES: u32 = 4096;

/// Reserved headroom entries to avoid full-ring ambiguity and stalls.
pub const DEFAULT_SCRUB_RING_HEADROOM: u32 = 32;

/// Maximum usable in-flight scrub ring entries (`4096 - 32 = 4064`).
pub const DEFAULT_SCRUB_RING_MAX_USABLE: u32 =
    DEFAULT_SCRUB_RING_ENTRIES - DEFAULT_SCRUB_RING_HEADROOM;

/// Errors returned by CE scrub encoding, interval tracking, and ring management.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScrubError {
    InvalidAlignment,
    InvalidRange,
    RangeOverflow,
    AddressOutOfRange,
    InvalidChunkSize,
    BufferTooSmall { need: usize, have: usize },
    ListFull,
    InvalidRingConfig,
    RingFull,
    InvalidProgress,
}

/// Encode an `INC_METHOD` pushbuffer header word for `subch` (`SUBCH_CE`).
#[inline]
pub const fn ce_method_header(subch: u32, method: u32, count: u32) -> u32 {
    assert!(method % 4 == 0 && (method >> 2) <= 0xfff && count <= 0x1fff && subch < 8);
    (SEC_OP_INC_METHOD << 29) | (count << 16) | (subch << 13) | (method >> 2)
}

/// Bind `AMPERE_DMA_COPY_B` (`0xC7B5`) to [`SUBCH_CE`]; emitted once per channel.
#[inline]
pub const fn ce_select_words() -> [u32; 2] {
    [ce_method_header(SUBCH_CE, CE_METHOD_SET_OBJECT, 1), AMPERE_DMA_COPY_B]
}

/// Number of 32-bit pushbuffer words required by [`encode_phys_memset_zero_chunked`].
///
/// Layout: `6` preamble words (`SET_DST_PHYS_MODE`, `SET_REMAP_CONST_A`,
/// `SET_REMAP_COMPONENTS`), `7` words per intermediate chunk, and `11` words
/// for the final fenced chunk (`10 + 7 * chunks`).
pub const fn phys_memset_zero_word_count(len: u64, max_chunk_bytes: u64) -> Option<usize> {
    if len == 0
        || len % 4 != 0
        || max_chunk_bytes == 0
        || max_chunk_bytes % 4 != 0
        || max_chunk_bytes / 4 > u32::MAX as u64
    {
        return None;
    }
    let chunks = len.div_ceil(max_chunk_bytes);
    let mul = match chunks.checked_mul(7) {
        Some(v) => v,
        None => return None,
    };
    let words = match mul.checked_add(10) {
        Some(v) => v,
        None => return None,
    };
    if words > usize::MAX as u64 {
        return None;
    }
    Some(words as usize)
}

/// Encode a pipelined `0xC7B5` physical VRAM zero-fill batch using [`DEFAULT_SCRUB_CHUNK_BYTES`].
///
/// Returns the number of `u32` words written to `out`.
pub fn encode_phys_memset_zero(
    out: &mut [u32],
    dst_phys: u64,
    len: u64,
    fence_va: u64,
    fence_payload: u32,
) -> Result<usize, ScrubError> {
    encode_phys_memset_zero_chunked(
        out,
        dst_phys,
        len,
        DEFAULT_SCRUB_CHUNK_BYTES,
        fence_va,
        fence_payload,
    )
}

/// Encode a pipelined `0xC7B5` physical VRAM zero-fill batch over `[dst_phys, dst_phys + len)`
/// split into contiguous chunks of at most `max_chunk_bytes`.
///
/// Intermediate chunks use [`LAUNCH_DMA_PHYS_MEMSET_PIPELINED`] (no flush, no semaphore);
/// only the final chunk sets `SET_SEMAPHORE_A/B/PAYLOAD` and uses
/// [`LAUNCH_DMA_PHYS_MEMSET_PIPELINED_SEM_SYS`].
pub fn encode_phys_memset_zero_chunked(
    out: &mut [u32],
    dst_phys: u64,
    len: u64,
    max_chunk_bytes: u64,
    fence_va: u64,
    fence_payload: u32,
) -> Result<usize, ScrubError> {
    if len == 0 {
        return Err(ScrubError::InvalidRange);
    }
    if dst_phys % 4 != 0 || len % 4 != 0 || fence_va % 4 != 0 {
        return Err(ScrubError::InvalidAlignment);
    }
    let end_phys = dst_phys.checked_add(len).ok_or(ScrubError::RangeOverflow)?;
    if end_phys > CE_ADDR_LIMIT || fence_va > CE_ADDR_LIMIT - 4 {
        return Err(ScrubError::AddressOutOfRange);
    }
    let need = phys_memset_zero_word_count(len, max_chunk_bytes)
        .ok_or(ScrubError::InvalidChunkSize)?;
    if out.len() < need {
        return Err(ScrubError::BufferTooSmall {
            need,
            have: out.len(),
        });
    }

    let mut pos = 0usize;
    let mut push = |word: u32| {
        out[pos] = word;
        pos += 1;
    };

    // Batch preamble: target local VRAM, inline constant = 0, 4-byte remap fill.
    push(ce_method_header(SUBCH_CE, CE_METHOD_SET_DST_PHYS_MODE, 1));
    push(SET_DST_PHYS_MODE_LOCAL_FB);
    push(ce_method_header(SUBCH_CE, CE_METHOD_SET_REMAP_CONST_A, 1));
    push(0);
    push(ce_method_header(SUBCH_CE, CE_METHOD_SET_REMAP_COMPONENTS, 1));
    push(REMAP_COMPONENTS_ZERO_4B);

    let mut offset = 0u64;
    while offset < len {
        let rem = len - offset;
        let chunk_bytes = rem.min(max_chunk_bytes);
        let chunk_dst = dst_phys + offset;
        let is_final = offset + chunk_bytes == len;

        if is_final {
            push(ce_method_header(SUBCH_CE, CE_METHOD_SET_SEMAPHORE_A, 3));
            push((fence_va >> 32) as u32);
            push(fence_va as u32);
            push(fence_payload);
        }

        push(ce_method_header(SUBCH_CE, CE_METHOD_OFFSET_OUT_UPPER, 2));
        push((chunk_dst >> 32) as u32);
        push(chunk_dst as u32);
        push(ce_method_header(SUBCH_CE, CE_METHOD_LINE_LENGTH_IN, 1));
        push((chunk_bytes / 4) as u32);
        push(ce_method_header(SUBCH_CE, CE_METHOD_LAUNCH_DMA, 1));
        push(if is_final {
            LAUNCH_DMA_PHYS_MEMSET_PIPELINED_SEM_SYS
        } else {
            LAUNCH_DMA_PHYS_MEMSET_PIPELINED
        });

        offset += chunk_bytes;
    }

    debug_assert_eq!(pos, need);
    Ok(pos)
}

/// Half-open `[start, end)` physical VRAM range currently pending or under scrub.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ScrubRange {
    pub start: u64,
    pub end: u64,
}

impl ScrubRange {
    #[inline]
    pub const fn len(self) -> u64 {
        self.end.saturating_sub(self.start)
    }

    #[inline]
    pub const fn is_empty(self) -> bool {
        self.start >= self.end
    }
}

/// Zero-allocation sorted, coalesced, non-overlapping list of active VRAM scrub intervals.
///
/// Invariant over `self.ranges[..self.len]`:
/// - `r.start < r.end` for every entry, and
/// - `ranges[i].end < ranges[i + 1].start` (strictly disjoint and non-adjacent).
///
/// Contiguous or overlapping inserts merge immediately (`nvdriver #2942`), avoiding
/// `O(N log N)` re-sorting on every allocation/free.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PendingScrubList<const MAX_RANGES: usize> {
    ranges: [ScrubRange; MAX_RANGES],
    len: usize,
}

impl<const MAX_RANGES: usize> Default for PendingScrubList<MAX_RANGES> {
    fn default() -> Self {
        Self::new()
    }
}

impl<const MAX_RANGES: usize> PendingScrubList<MAX_RANGES> {
    /// Create an empty pending-scrub interval list.
    pub const fn new() -> Self {
        Self {
            ranges: [ScrubRange { start: 0, end: 0 }; MAX_RANGES],
            len: 0,
        }
    }

    #[inline]
    pub const fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub const fn capacity(&self) -> usize {
        MAX_RANGES
    }

    #[inline]
    pub fn as_slice(&self) -> &[ScrubRange] {
        &self.ranges[..self.len]
    }

    #[inline]
    pub fn clear(&mut self) {
        self.len = 0;
    }

    /// Total bytes across all pending scrub ranges.
    pub fn total_bytes(&self) -> u64 {
        self.ranges[..self.len]
            .iter()
            .fold(0u64, |acc, r| acc.saturating_add(r.len()))
    }

    /// Binary-search check for whether `[base, base + len)` overlaps any pending range.
    pub fn overlaps(&self, base: u64, len: u64) -> bool {
        if len == 0 || self.len == 0 {
            return false;
        }
        let end = base.saturating_add(len);
        let idx = self.ranges[..self.len].partition_point(|r| r.end <= base);
        idx < self.len && self.ranges[idx].start < end
    }

    /// Insert `[base, base + len)` in sorted order, coalescing any overlapping or
    /// adjacent existing ranges immediately.
    pub fn insert(&mut self, base: u64, len: u64) -> Result<(), ScrubError> {
        if len == 0 {
            return Err(ScrubError::InvalidRange);
        }
        let end = base.checked_add(len).ok_or(ScrubError::RangeOverflow)?;

        let active = &self.ranges[..self.len];
        let lo = active.partition_point(|r| r.end < base);
        let hi = lo + active[lo..].partition_point(|r| r.start <= end);

        if lo == hi {
            if self.len >= MAX_RANGES {
                return Err(ScrubError::ListFull);
            }
            self.ranges.copy_within(lo..self.len, lo + 1);
            self.ranges[lo] = ScrubRange { start: base, end };
            self.len += 1;
            return Ok(());
        }

        let merged_start = base.min(self.ranges[lo].start);
        let merged_end = end.max(self.ranges[hi - 1].end);
        self.ranges[lo] = ScrubRange {
            start: merged_start,
            end: merged_end,
        };

        let merged_count = hi - lo;
        if merged_count > 1 {
            self.ranges.copy_within(hi..self.len, lo + 1);
            self.len -= merged_count - 1;
        }
        Ok(())
    }

    /// Remove a completed `[base, base + len)` interval from the pending list.
    ///
    /// Supports exact removal, prefix/suffix trimming, multi-range spanning, and
    /// middle splits (failing cleanly with [`ScrubError::ListFull`] if splitting
    /// would exceed `MAX_RANGES`). Returns the number of bytes removed.
    pub fn remove_completed(&mut self, base: u64, len: u64) -> Result<u64, ScrubError> {
        if len == 0 {
            return Err(ScrubError::InvalidRange);
        }
        let end = base.checked_add(len).ok_or(ScrubError::RangeOverflow)?;

        let active = &self.ranges[..self.len];
        let lo = active.partition_point(|r| r.end <= base);
        let hi = lo + active[lo..].partition_point(|r| r.start < end);

        if lo == hi {
            return Ok(0);
        }

        if hi - lo == 1 {
            let r = self.ranges[lo];
            if base <= r.start && end >= r.end {
                self.ranges.copy_within(lo + 1..self.len, lo);
                self.len -= 1;
                return Ok(r.len());
            }
            if base <= r.start {
                self.ranges[lo].start = end;
                return Ok(end - r.start);
            }
            if end >= r.end {
                self.ranges[lo].end = base;
                return Ok(r.end - base);
            }
            // Middle split: 1 range becomes 2.
            if self.len >= MAX_RANGES {
                return Err(ScrubError::ListFull);
            }
            self.ranges.copy_within(lo + 1..self.len, lo + 2);
            self.ranges[lo] = ScrubRange {
                start: r.start,
                end: base,
            };
            self.ranges[lo + 1] = ScrubRange {
                start: end,
                end: r.end,
            };
            self.len += 1;
            return Ok(end - base);
        }

        // Spans 2 or more ranges: middle entries are wholly contained, ends may trim.
        let mut removed = 0u64;
        for r in &self.ranges[lo..hi] {
            removed += r.end.min(end) - r.start.max(base);
        }

        let first = self.ranges[lo];
        let last = self.ranges[hi - 1];
        let mut kept = 0usize;
        if first.start < base {
            self.ranges[lo] = ScrubRange {
                start: first.start,
                end: base,
            };
            kept += 1;
        }
        if last.end > end {
            self.ranges[lo + kept] = ScrubRange {
                start: end,
                end: last.end,
            };
            kept += 1;
        }

        let drop = (hi - lo) - kept;
        if drop > 0 {
            self.ranges.copy_within(hi..self.len, lo + kept);
            self.len -= drop;
        }
        Ok(removed)
    }
}

/// Monotonic GPFIFO scrub ring state (`nvdriver #2942` & `#2720`).
///
/// Tracks 32-bit wrapping `put`/`get` sequence counters, power-of-2 ring indexing,
/// reserved headroom (`4096` total / `4064` usable by default), and doorbell kick
/// coalescing. [`Self::gp_put_word`] supplies the exact ring index for a single
/// USERD/BAR1 `GP_PUT` write without redundant readback or FB flush.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ScrubRingState {
    capacity: u32,
    headroom: u32,
    put: u32,
    get: u32,
    last_kicked_put: u32,
}

impl Default for ScrubRingState {
    fn default() -> Self {
        Self::new()
    }
}

impl ScrubRingState {
    /// Construct a default 4,096-entry scrub ring with 32-entry headroom (`4064` usable).
    pub const fn new() -> Self {
        Self {
            capacity: DEFAULT_SCRUB_RING_ENTRIES,
            headroom: DEFAULT_SCRUB_RING_HEADROOM,
            put: 0,
            get: 0,
            last_kicked_put: 0,
        }
    }

    /// Construct a scrub ring with an explicit power-of-2 `capacity` and `headroom`.
    pub const fn with_capacity(capacity: u32, headroom: u32) -> Result<Self, ScrubError> {
        Self::with_initial_seq(capacity, headroom, 0)
    }

    /// Construct a scrub ring starting at `initial_seq` (useful for testing `u32::MAX` wraparound).
    pub const fn with_initial_seq(
        capacity: u32,
        headroom: u32,
        initial_seq: u32,
    ) -> Result<Self, ScrubError> {
        if !capacity.is_power_of_two()
            || capacity < 2
            || capacity > (1 << 30)
            || headroom == 0
            || headroom >= capacity
        {
            return Err(ScrubError::InvalidRingConfig);
        }
        Ok(Self {
            capacity,
            headroom,
            put: initial_seq,
            get: initial_seq,
            last_kicked_put: initial_seq,
        })
    }

    #[inline]
    pub const fn capacity(&self) -> u32 {
        self.capacity
    }

    #[inline]
    pub const fn headroom(&self) -> u32 {
        self.headroom
    }

    #[inline]
    pub const fn max_usable(&self) -> u32 {
        self.capacity - self.headroom
    }

    #[inline]
    pub const fn put(&self) -> u32 {
        self.put
    }

    #[inline]
    pub const fn get(&self) -> u32 {
        self.get
    }

    /// Number of submitted entries not yet observed as consumed (`put - get` mod `2^32`).
    #[inline]
    pub const fn in_flight(&self) -> u32 {
        self.put.wrapping_sub(self.get)
    }

    /// Remaining usable GPFIFO slots before hitting the headroom guard.
    #[inline]
    pub const fn available(&self) -> u32 {
        self.max_usable().saturating_sub(self.in_flight())
    }

    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.put == self.get
    }

    #[inline]
    pub const fn is_full(&self) -> bool {
        self.available() == 0
    }

    /// Map a monotonic sequence number into `[0, capacity)`.
    #[inline]
    pub const fn slot_index(&self, seq: u32) -> u32 {
        seq & (self.capacity - 1)
    }

    /// Value to write to `NVC56F_CONTROL.GP_PUT` as a single posted BAR1/USERD write
    /// without a trailing readback or FB flush (`nvdriver #2720`).
    #[inline]
    pub const fn gp_put_word(&self) -> u32 {
        self.slot_index(self.put)
    }

    /// Reserve one ring entry, returning its monotonic sequence number.
    #[inline]
    pub fn try_push(&mut self) -> Result<u32, ScrubError> {
        self.try_reserve(1)
    }

    /// Reserve `count` contiguous ring entries, returning the starting sequence number.
    pub fn try_reserve(&mut self, count: u32) -> Result<u32, ScrubError> {
        if count == 0 {
            return Err(ScrubError::InvalidRange);
        }
        if count > self.available() {
            return Err(ScrubError::RingFull);
        }
        let start = self.put;
        self.put = self.put.wrapping_add(count);
        Ok(start)
    }

    /// Advance the consumer sequence by `completed_count` entries, returning the new `get`.
    pub fn advance_get(&mut self, completed_count: u32) -> Result<u32, ScrubError> {
        if completed_count > self.in_flight() {
            return Err(ScrubError::InvalidProgress);
        }
        self.get = self.get.wrapping_add(completed_count);
        Ok(self.get)
    }

    /// Advance `get` from a hardware `GP_GET` ring index (`0..capacity`), returning
    /// the number of newly retired entries.
    pub fn sync_hw_get(&mut self, hw_gp_get: u32) -> Result<u32, ScrubError> {
        if hw_gp_get >= self.capacity {
            return Err(ScrubError::InvalidProgress);
        }
        let get_idx = self.slot_index(self.get);
        let delta = hw_gp_get.wrapping_sub(get_idx) & (self.capacity - 1);
        if delta > self.in_flight() {
            return Err(ScrubError::InvalidProgress);
        }
        self.get = self.get.wrapping_add(delta);
        Ok(delta)
    }

    /// Returns `true` when `put` has advanced since the last doorbell kick.
    #[inline]
    pub const fn should_kick_doorbell(&self) -> bool {
        self.put != self.last_kicked_put
    }

    /// Record that a doorbell kick has been issued for the current `put`.
    #[inline]
    pub fn mark_doorbell_kicked(&mut self) {
        self.last_kicked_put = self.put;
    }
}
