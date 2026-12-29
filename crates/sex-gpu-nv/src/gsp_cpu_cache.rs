// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! CPU-side fast-path answering for hot GSP-RM read-only/accounting controls
//! and the GPU recovery-action severity lattice.
//!
//! Sources (re-implemented from scratch in pure `#![no_std]` Rust, zero heap,
//! zero `unsafe`):
//! - `nvdriver/nvdriver` PR `#2860` (MIT): CPU-side fast path for
//!   `NV2080_CTRL_CMD_FB_GET_INFO` / `_V2`, cutting RTX 4090 round-trips from
//!   `~166 us` (GSP-RM RPC) to `~5.7 us` (host answer + static cache).
//! - `nvdriver/nvdriver` PR `#2835` (MIT): non-numeric `RecoveryAction`
//!   severity lattice for `NV2080_CTRL_CMD_GPU_GET_RECOVERY_ACTION`
//!   (`0x2080_01b2`).
//! - NVIDIA `open-gpu-kernel-modules` `ctrl2080fb.h` / `ctrl2080gpu.h`
//!   (dual MIT/GPL): command IDs, FB info index definitions, and recovery
//!   action wire values.
//!
//! # Index Provenance & Profile Gating
//! SexOS currently targets GSP-RM `535.113.01` ([`RmProfile::R535`]):
//! - OpenRM R535.113.01 (`ctrl2080fb.h`, max index `0x35`):
//!   `BAR1_SIZE` (`0x05`), `HEAP_SIZE` (`0x09`), `BUS_WIDTH` (`0x0b`),
//!   `RAM_CFG` (`0x0c`), `FB_TAX_SIZE_KB` (`0x10`), `HEAP_FREE` (`0x16`),
//!   `BAR1_AVAIL_SIZE` (`0x1d`), `BAR1_MAX_CONTIGUOUS_AVAIL_SIZE` (`0x1f`).
//! - OpenRM R580 (`ctrl2080fb.h`): max index `0x3b`.
//! - `nvdriver #2860` / OpenRM R615+ (`ctrl2080fb.h`): max index `0x44`,
//!   adding `HEAP_RECLAIMABLE` (`0x44`).
//!
//! Out-of-range indices for a profile (`> 0x35` on R535, `> 0x3b` on R580,
//! `> 0x44` on R615+) MUST be forwarded to GSP-RM and are never answered on the
//! CPU or served from [`RmCtrlCache`].
#![forbid(unsafe_code)]

use core::cmp::Ordering;

/// `NV2080_CTRL_CMD_FB_GET_INFO` (OpenRM `ctrl2080fb.h`).
pub const CMD_FB_GET_INFO_V1: u32 = 0x2080_1301;
/// `NV2080_CTRL_CMD_FB_GET_INFO_V2` (OpenRM `ctrl2080fb.h`).
pub const CMD_FB_GET_INFO_V2: u32 = 0x2080_1303;
/// `NV2080_CTRL_CMD_GPU_GET_RECOVERY_ACTION` (OpenRM `ctrl2080gpu.h`).
pub const CMD_GPU_GET_RECOVERY_ACTION: u32 = 0x2080_01b2;

/// `NV2080_CTRL_FB_INFO_INDEX_TILE_REGION_FREE_COUNT` (dynamic).
pub const FB_INFO_INDEX_TILE_REGION_FREE_COUNT: u32 = 0x03;
/// `NV2080_CTRL_FB_INFO_INDEX_BAR1_SIZE` in KiB (OpenRM `ctrl2080fb.h`, R535+).
pub const FB_INFO_INDEX_BAR1_SIZE: u32 = 0x05;
/// `NV2080_CTRL_FB_INFO_INDEX_HEAP_SIZE` in KiB (OpenRM `ctrl2080fb.h`, R535+).
pub const FB_INFO_INDEX_HEAP_SIZE: u32 = 0x09;
/// `NV2080_CTRL_FB_INFO_INDEX_BUS_WIDTH` (static, cacheable).
pub const FB_INFO_INDEX_BUS_WIDTH: u32 = 0x0b;
/// `NV2080_CTRL_FB_INFO_INDEX_RAM_CFG` (static, cacheable).
pub const FB_INFO_INDEX_RAM_CFG: u32 = 0x0c;
/// `NV2080_CTRL_FB_INFO_INDEX_FB_TAX_SIZE_KB` (static, cacheable; OpenRM R535+).
pub const FB_INFO_INDEX_FB_TAX_SIZE_KB: u32 = 0x10;
/// `NV2080_CTRL_FB_INFO_INDEX_LARGEST_FREE_REGION_SIZE_KB` (dynamic).
pub const FB_INFO_INDEX_LARGEST_FREE_REGION_SIZE_KB: u32 = 0x12;
/// `NV2080_CTRL_FB_INFO_INDEX_LARGEST_FREE_REGION_BASE_KB` (dynamic).
pub const FB_INFO_INDEX_LARGEST_FREE_REGION_BASE_KB: u32 = 0x13;
/// `NV2080_CTRL_FB_INFO_INDEX_HEAP_FREE` in KiB (OpenRM `ctrl2080fb.h`, R535+).
pub const FB_INFO_INDEX_HEAP_FREE: u32 = 0x16;
/// `NV2080_CTRL_FB_INFO_INDEX_BAR1_AVAIL_SIZE` in KiB (OpenRM `ctrl2080fb.h`, R535+).
pub const FB_INFO_INDEX_BAR1_AVAIL_SIZE: u32 = 0x1d;
/// `NV2080_CTRL_FB_INFO_INDEX_BAR1_MAX_CONTIGUOUS_AVAIL_SIZE` (dynamic; forwarded to GSP).
pub const FB_INFO_INDEX_BAR1_MAX_CONTIGUOUS_AVAIL_SIZE: u32 = 0x1f;
/// `NV2080_CTRL_FB_INFO_INDEX_HEAP_OFFLINE_SIZE` (dynamic).
pub const FB_INFO_INDEX_HEAP_OFFLINE_SIZE: u32 = 0x27;
/// `NV2080_CTRL_FB_INFO_INDEX_PROTECTED_MEM_SIZE_FREE_KB` (dynamic).
pub const FB_INFO_INDEX_PROTECTED_MEM_SIZE_FREE_KB: u32 = 0x34;
/// Highest `NV2080_CTRL_FB_INFO_INDEX_*` defined in OpenRM R535.113.01 `ctrl2080fb.h`.
pub const MAX_FB_INFO_INDEX_R535: u32 = 0x35;
/// Highest `NV2080_CTRL_FB_INFO_INDEX_*` defined in OpenRM R580 `ctrl2080fb.h`.
pub const MAX_FB_INFO_INDEX_R580: u32 = 0x3b;
/// Highest `NV2080_CTRL_FB_INFO_INDEX_*` defined in OpenRM R615+ `ctrl2080fb.h`.
pub const MAX_FB_INFO_INDEX_R615_PLUS: u32 = 0x44;
/// `NV2080_CTRL_FB_INFO_INDEX_HEAP_RECLAIMABLE` in KiB (`nvdriver #2860`; R615+ only).
pub const FB_INFO_INDEX_HEAP_RECLAIMABLE: u32 = 0x44;

/// Returns `true` when `cmd` is `CMD_FB_GET_INFO_V1` or `CMD_FB_GET_INFO_V2`.
pub const fn is_fb_get_info_cmd(cmd: u32) -> bool {
    matches!(cmd, CMD_FB_GET_INFO_V1 | CMD_FB_GET_INFO_V2)
}

/// Target GSP-RM firmware generation controlling which FB info indices exist.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RmProfile {
    /// OpenRM 535.113.01 (SexOS's current GSP-RM firmware; max index `0x35`).
    R535,
    /// OpenRM 580.x (max index `0x3b`).
    R580,
    /// OpenRM 615+ (max index `0x44`; adds `HEAP_RECLAIMABLE = 0x44`).
    R615Plus,
}

/// Single source-of-truth check: is `index` answered directly from the host's
/// live [`FbInfoSnapshot`] for `profile`?
///
/// `0x1f` (`BAR1_MAX_CONTIGUOUS_AVAIL_SIZE`) is intentionally NOT host-answered
/// because [`FbInfoSnapshot`] does not track max contiguous BAR1 free span; it
/// must be forwarded to GSP-RM.
pub const fn is_host_answered_fb_index(profile: RmProfile, index: u32) -> bool {
    match index {
        FB_INFO_INDEX_BAR1_SIZE
        | FB_INFO_INDEX_HEAP_SIZE
        | FB_INFO_INDEX_HEAP_FREE
        | FB_INFO_INDEX_BAR1_AVAIL_SIZE => true,
        FB_INFO_INDEX_HEAP_RECLAIMABLE => matches!(profile, RmProfile::R615Plus),
        _ => false,
    }
}

/// Returns `true` for OpenRM dynamic FB info indices that must NEVER enter the
/// static [`RmCtrlCache`] under any profile.
///
/// Static hardware properties such as `FB_INFO_INDEX_BUS_WIDTH` (`0x0b`),
/// `FB_INFO_INDEX_RAM_CFG` (`0x0c`), and `FB_INFO_INDEX_FB_TAX_SIZE_KB`
/// (`0x10`) are allowed in the cache.
pub const fn is_dynamic_fb_index(index: u32) -> bool {
    matches!(
        index,
        FB_INFO_INDEX_TILE_REGION_FREE_COUNT
            | FB_INFO_INDEX_HEAP_SIZE
            | FB_INFO_INDEX_LARGEST_FREE_REGION_SIZE_KB
            | FB_INFO_INDEX_LARGEST_FREE_REGION_BASE_KB
            | FB_INFO_INDEX_HEAP_FREE
            | FB_INFO_INDEX_BAR1_AVAIL_SIZE
            | FB_INFO_INDEX_BAR1_MAX_CONTIGUOUS_AVAIL_SIZE
            | FB_INFO_INDEX_HEAP_OFFLINE_SIZE
            | FB_INFO_INDEX_PROTECTED_MEM_SIZE_FREE_KB
            | FB_INFO_INDEX_HEAP_RECLAIMABLE
    )
}

/// Returns `false` when `index` is out of range for `profile` and must be
/// forwarded to GSP-RM untouched:
/// - [`RmProfile::R535`]: `index <= 0x35`
/// - [`RmProfile::R580`]: `index <= 0x3b`
/// - [`RmProfile::R615Plus`]: `index <= 0x44`
pub const fn is_profile_supported_fb_index(profile: RmProfile, index: u32) -> bool {
    match profile {
        RmProfile::R535 => index <= MAX_FB_INFO_INDEX_R535,
        RmProfile::R580 => index <= MAX_FB_INFO_INDEX_R580,
        RmProfile::R615Plus => index <= MAX_FB_INFO_INDEX_R615_PLUS,
    }
}

/// Convert a byte count to KiB using saturating floor division (`bytes >> 10`).
///
/// Rounding down guarantees we never over-report available/free/reclaimable
/// memory; saturating at `u32::MAX` avoids wraparound above ~4 TiB.
pub const fn bytes_to_kib_sat(bytes: u64) -> u32 {
    let kib = bytes >> 10;
    if kib > u32::MAX as u64 {
        u32::MAX
    } else {
        kib as u32
    }
}

/// Live host-side memory accounting snapshot used to answer hot FB info
/// queries without issuing a GSP-RM RPC.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FbInfoSnapshot {
    pub heap_size_bytes: u64,
    pub heap_free_bytes: u64,
    pub heap_reclaimable_bytes: u64,
    pub bar1_total_bytes: u64,
    pub bar1_avail_bytes: u64,
}

impl FbInfoSnapshot {
    /// Returns the host-answered KiB value for `index` under `profile`, or
    /// `None` if `index` is not host-answered for that profile.
    pub const fn value_for(&self, profile: RmProfile, index: u32) -> Option<u32> {
        if !is_host_answered_fb_index(profile, index) {
            return None;
        }
        match index {
            FB_INFO_INDEX_BAR1_SIZE => Some(bytes_to_kib_sat(self.bar1_total_bytes)),
            FB_INFO_INDEX_HEAP_SIZE => Some(bytes_to_kib_sat(self.heap_size_bytes)),
            FB_INFO_INDEX_HEAP_FREE => Some(bytes_to_kib_sat(self.heap_free_bytes)),
            FB_INFO_INDEX_BAR1_AVAIL_SIZE => Some(bytes_to_kib_sat(self.bar1_avail_bytes)),
            FB_INFO_INDEX_HEAP_RECLAIMABLE => {
                Some(bytes_to_kib_sat(self.heap_reclaimable_bytes))
            }
            _ => None,
        }
    }
}

/// Outcome of [`resolve_fb_info`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FbInfoRoute {
    /// Every requested index was answered locally (0 GSP-RM RPCs).
    AnsweredOnCpu {
        written: usize,
        host_hits: usize,
        cache_hits: usize,
    },
    /// At least one index could not be answered locally; forward the full
    /// request to GSP-RM. `out` is guaranteed unmodified.
    ForwardToGsp {
        first_miss_index: u32,
    },
    /// `indices.len() != out.len()`; neither `out` nor cache stats were touched.
    LengthMismatch {
        indices: usize,
        out: usize,
    },
}

/// Outcome of [`RmCtrlCache::insert`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CacheInsert {
    /// Stored in a previously empty slot.
    Inserted,
    /// Replaced the value for an existing key in place (no eviction; preserves
    /// original FIFO insertion sequence).
    Updated,
    /// Cache was full; evicted the oldest entry (minimum insertion `seq`) to
    /// store the new one.
    Evicted { key: u32, value: u32 },
    /// Refused because `key` is a dynamic FB info index.
    RejectedDynamic,
    /// Refused because cache capacity `N` is 0.
    ZeroCapacity,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct CacheEntry {
    key: u32,
    value: u32,
    seq: u64,
    valid: bool,
}

/// Fixed-capacity, zero-heap, true-FIFO cache for static RM control entries
/// (for example `FB_INFO_INDEX_FB_TAX_SIZE_KB`, `FB_INFO_INDEX_BUS_WIDTH`,
/// `FB_INFO_INDEX_RAM_CFG`).
///
/// Each valid entry carries a monotonic insertion `seq: u64`; when full, the
/// entry with the lowest `seq` is evicted regardless of prior invalidations or
/// slot reuse. Dynamic FB info indices ([`is_dynamic_fb_index`]) are rejected
/// by [`RmCtrlCache::insert`] so stale values can never poison the cache.
#[derive(Clone, Copy, Debug)]
pub struct RmCtrlCache<const N: usize> {
    entries: [CacheEntry; N],
    len: usize,
    next_seq: u64,
    hits: u64,
    misses: u64,
}

impl<const N: usize> Default for RmCtrlCache<N> {
    fn default() -> Self {
        Self::new()
    }
}

impl<const N: usize> RmCtrlCache<N> {
    /// Creates an empty cache with zeroed counters.
    pub const fn new() -> Self {
        Self {
            entries: [CacheEntry {
                key: 0,
                value: 0,
                seq: 0,
                valid: false,
            }; N],
            len: 0,
            next_seq: 0,
            hits: 0,
            misses: 0,
        }
    }

    pub const fn capacity(&self) -> usize {
        N
    }

    pub const fn len(&self) -> usize {
        self.len
    }

    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub const fn hits(&self) -> u64 {
        self.hits
    }

    pub const fn misses(&self) -> u64 {
        self.misses
    }

    /// Zeroes hit and miss counters without dropping cached entries.
    pub fn reset_stats(&mut self) {
        self.hits = 0;
        self.misses = 0;
    }

    fn alloc_seq(&mut self) -> u64 {
        let seq = self.next_seq;
        self.next_seq = self.next_seq.wrapping_add(1);
        seq
    }

    /// Inserts or updates a static `(key, value)` entry.
    ///
    /// Rejects any key matching [`is_dynamic_fb_index`] with
    /// [`CacheInsert::RejectedDynamic`].
    pub fn insert(&mut self, key: u32, value: u32) -> CacheInsert {
        if is_dynamic_fb_index(key) {
            return CacheInsert::RejectedDynamic;
        }
        if N == 0 {
            return CacheInsert::ZeroCapacity;
        }
        if let Some(slot) = self.entries.iter_mut().find(|e| e.valid && e.key == key) {
            slot.value = value;
            return CacheInsert::Updated;
        }
        let seq = self.alloc_seq();
        if let Some(slot) = self.entries.iter_mut().find(|e| !e.valid) {
            slot.key = key;
            slot.value = value;
            slot.seq = seq;
            slot.valid = true;
            self.len += 1;
            return CacheInsert::Inserted;
        }
        let mut victim_idx = 0usize;
        for i in 1..N {
            if self.entries[i].seq < self.entries[victim_idx].seq {
                victim_idx = i;
            }
        }
        let victim = &mut self.entries[victim_idx];
        let evicted = CacheInsert::Evicted {
            key: victim.key,
            value: victim.value,
        };
        victim.key = key;
        victim.value = value;
        victim.seq = seq;
        victim.valid = true;
        evicted
    }

    /// Looks up `key`, updating hit/miss counters.
    pub fn get(&mut self, key: u32) -> Option<u32> {
        match self.peek(key) {
            Some(value) => {
                self.hits = self.hits.saturating_add(1);
                Some(value)
            }
            None => {
                self.misses = self.misses.saturating_add(1);
                None
            }
        }
    }

    /// Looks up `key` without modifying hit/miss counters.
    pub fn peek(&self, key: u32) -> Option<u32> {
        self.entries
            .iter()
            .find(|e| e.valid && e.key == key)
            .map(|e| e.value)
    }

    /// Removes `key` if present, returning `true` when an entry was dropped.
    pub fn invalidate(&mut self, key: u32) -> bool {
        if let Some(slot) = self.entries.iter_mut().find(|e| e.valid && e.key == key) {
            slot.valid = false;
            slot.key = 0;
            slot.value = 0;
            slot.seq = 0;
            self.len -= 1;
            true
        } else {
            false
        }
    }

    /// Removes all entries without resetting lifetime hit/miss counters.
    pub fn clear(&mut self) {
        for slot in &mut self.entries {
            slot.valid = false;
            slot.key = 0;
            slot.value = 0;
            slot.seq = 0;
        }
        self.len = 0;
        self.next_seq = 0;
    }

    pub(crate) fn record_miss(&mut self) {
        self.misses = self.misses.saturating_add(1);
    }
}

/// Resolve an `FB_GET_INFO` / `FB_GET_INFO_V2` index batch on the CPU if and
/// only if every requested index is either host-answered for `profile` or
/// present in `cache` (and within `profile`'s supported index range).
///
/// Uses two passes so `out` is never partially overwritten when forwarding to
/// GSP-RM. Empty slices resolve locally with `written: 0`. Duplicate indices
/// are answered independently for each slot.
pub fn resolve_fb_info<const N: usize>(
    profile: RmProfile,
    snapshot: &FbInfoSnapshot,
    cache: &mut RmCtrlCache<N>,
    indices: &[u32],
    out: &mut [u32],
) -> FbInfoRoute {
    if indices.len() != out.len() {
        return FbInfoRoute::LengthMismatch {
            indices: indices.len(),
            out: out.len(),
        };
    }
    if indices.is_empty() {
        return FbInfoRoute::AnsweredOnCpu {
            written: 0,
            host_hits: 0,
            cache_hits: 0,
        };
    }

    // Pass 1: verify every index can be satisfied locally before mutating `out`.
    for &index in indices {
        if is_host_answered_fb_index(profile, index) {
            continue;
        }
        if !is_profile_supported_fb_index(profile, index) {
            return FbInfoRoute::ForwardToGsp {
                first_miss_index: index,
            };
        }
        if cache.peek(index).is_none() {
            cache.record_miss();
            return FbInfoRoute::ForwardToGsp {
                first_miss_index: index,
            };
        }
    }

    // Pass 2: fill every output slot locally.
    let mut host_hits = 0usize;
    let mut cache_hits = 0usize;
    for (&index, slot) in indices.iter().zip(out.iter_mut()) {
        if let Some(value) = snapshot.value_for(profile, index) {
            *slot = value;
            host_hits += 1;
        } else if let Some(value) = cache.get(index) {
            *slot = value;
            cache_hits += 1;
        } else {
            return FbInfoRoute::ForwardToGsp {
                first_miss_index: index,
            };
        }
    }

    FbInfoRoute::AnsweredOnCpu {
        written: indices.len(),
        host_hits,
        cache_hits,
    }
}

/// OpenRM `NV2080_CTRL_GPU_RECOVERY_ACTION_*` values ordered by their
/// **non-numeric** severity lattice (`nvdriver #2835`):
///
/// `SystemReboot (7) > OsReboot (2) > BusReset (6) > DrainP2p (3) > None (0)`.
///
/// Note: in OpenRM `ctrl2080gpu.h`, `4` is `DRAIN_AND_RESET` and `6` is
/// `BUS_RESET`. `#[repr(u32)]` stores the OpenRM wire value; [`Ord`] and
/// [`PartialOrd`] compare by [`RecoveryAction::severity`], not discriminant.
#[repr(u32)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RecoveryAction {
    #[default]
    None = 0,
    OsReboot = 2,
    DrainP2p = 3,
    /// OpenRM `NV2080_CTRL_GPU_RECOVERY_ACTION_BUS_RESET` (`6`).
    BusReset = 6,
    SystemReboot = 7,
}

impl RecoveryAction {
    /// Converts a raw OpenRM wire value to a [`RecoveryAction`].
    pub const fn from_raw(raw: u32) -> Option<Self> {
        match raw {
            0 => Some(Self::None),
            2 => Some(Self::OsReboot),
            3 => Some(Self::DrainP2p),
            6 => Some(Self::BusReset),
            7 => Some(Self::SystemReboot),
            _ => None,
        }
    }

    /// Returns the OpenRM wire discriminant (`0`, `2`, `3`, `6`, or `7`).
    pub const fn as_u32(self) -> u32 {
        self as u32
    }

    /// Monotonic severity rank in the `nvdriver #2835` lattice:
    /// `None (0) < DrainP2p (1) < BusReset (2) < OsReboot (3) < SystemReboot (4)`.
    pub const fn severity(self) -> u8 {
        match self {
            Self::None => 0,
            Self::DrainP2p => 1,
            Self::BusReset => 2,
            Self::OsReboot => 3,
            Self::SystemReboot => 4,
        }
    }

    /// Returns whichever action has higher severity in the lattice.
    pub const fn escalate(self, other: Self) -> Self {
        if other.severity() > self.severity() {
            other
        } else {
            self
        }
    }

    /// Encodes the 4-byte little-endian reply payload for
    /// [`CMD_GPU_GET_RECOVERY_ACTION`].
    pub const fn encode_le(self) -> [u8; 4] {
        self.as_u32().to_le_bytes()
    }
}

impl PartialOrd for RecoveryAction {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for RecoveryAction {
    fn cmp(&self, other: &Self) -> Ordering {
        self.severity().cmp(&other.severity())
    }
}

/// Monotonically escalating GPU recovery state served locally for
/// `CMD_GPU_GET_RECOVERY_ACTION` (`0x2080_01b2`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RecoveryState {
    current: RecoveryAction,
    events_observed: u64,
}

impl RecoveryState {
    pub const fn new() -> Self {
        Self {
            current: RecoveryAction::None,
            events_observed: 0,
        }
    }

    pub const fn current_action(&self) -> RecoveryAction {
        self.current
    }

    pub const fn events_observed(&self) -> u64 {
        self.events_observed
    }

    /// Records a recovery event and escalates monotonically; lower-severity
    /// events never downgrade the current action.
    pub fn observe_event(&mut self, action: RecoveryAction) -> RecoveryAction {
        self.events_observed = self.events_observed.saturating_add(1);
        self.current = self.current.escalate(action);
        self.current
    }

    /// Clears the latched action back to [`RecoveryAction::None`] after a full
    /// GPU reset cycle completes. Lifetime `events_observed` is preserved.
    pub fn clear_after_full_reset(&mut self) {
        self.current = RecoveryAction::None;
    }

    /// Encodes the 4-byte little-endian reply for
    /// [`CMD_GPU_GET_RECOVERY_ACTION`].
    pub const fn encode_reply(&self) -> [u8; 4] {
        self.current.encode_le()
    }

    /// Writes the 4-byte little-endian reply into `out`, returning `Some(4)` if
    /// `out` is large enough or `None` otherwise.
    pub fn write_reply(&self, out: &mut [u8]) -> Option<usize> {
        if out.len() < 4 {
            return None;
        }
        out[..4].copy_from_slice(&self.encode_reply());
        Some(4)
    }
}
