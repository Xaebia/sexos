// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! App-cooperating cold-page hint helpers for Denim.
//!
//! Pure `no_std` (no allocation, no syscalls) building blocks shared by:
//! - `crates/sex-app` (userspace API invoking `sex_pdx::denim::hint_cold`),
//! - `servers/denim` (clamping and validating incoming `OP_HINT_COLD` ranges),
//! - high-RAM app libraries (`apps/moan`, `crates/quil-core`) and host tests.
//!
//! # Safety invariant: strictly interior pages
//! Arbitrary heap allocations (e.g. `Vec<T>`) can share their leading and trailing
//! partial 4 KiB pages with adjacent hot allocations or allocator metadata.
//! [`interior_pages`] therefore rounds the start **up** and the end **down** to
//! 4 KiB boundaries, ensuring only pages wholly owned by the hinted buffer are
//! handed to Denim.

use crate::{pack, Packed, MAX_PACKED, PAGE};

/// Maximum number of 4 KiB pages submitted in a single cold-hint IPC call.
/// Matches `sex_pdx::program_memory::MAX_PAGES_PER_CALL` so one hint cannot starve
/// page-fault handling in Denim.
pub const MAX_HINT_PAGES: usize = 256;

/// A validated, non-empty, 4 KiB-aligned range of virtual pages.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PageRange {
    /// Page-aligned starting virtual address (`start % PAGE == 0`, `start != 0`).
    pub start: usize,
    /// Number of contiguous 4 KiB pages (`pages >= 1`).
    pub pages: usize,
}

impl PageRange {
    /// Exclusive ending virtual address (`start + pages * PAGE`).
    #[inline]
    pub const fn end(&self) -> usize {
        self.start + self.pages * PAGE
    }

    /// Total byte length covered by this page range.
    #[inline]
    pub const fn byte_len(&self) -> usize {
        self.pages * PAGE
    }

    /// Iterate over chunks of at most [`MAX_HINT_PAGES`] pages as `(va, page_count)`.
    #[inline]
    pub const fn chunks(&self) -> PageChunks {
        PageChunks {
            next_va: self.start,
            remaining: self.pages,
        }
    }
}

/// Iterator yielding `(page_aligned_va, page_count)` chunks of at most [`MAX_HINT_PAGES`].
#[derive(Clone, Copy, Debug)]
pub struct PageChunks {
    next_va: usize,
    remaining: usize,
}

impl Iterator for PageChunks {
    type Item = (u64, u64);

    fn next(&mut self) -> Option<Self::Item> {
        if self.remaining == 0 {
            return None;
        }
        let n = if self.remaining > MAX_HINT_PAGES {
            MAX_HINT_PAGES
        } else {
            self.remaining
        };
        let va = self.next_va as u64;
        self.next_va += n * PAGE;
        self.remaining -= n;
        Some((va, n as u64))
    }
}

/// Compute the strictly interior 4 KiB pages contained within `[ptr, ptr + len)`.
///
/// Rounds `ptr` **up** to the next 4 KiB boundary and `ptr + len` **down** to the
/// previous 4 KiB boundary so adjacent heap metadata or hot allocations sharing
/// boundary pages are never hinted cold.
///
/// Returns `None` if `ptr == 0`, `len < PAGE`, arithmetic overflows, or the range
/// contains no complete 4 KiB page.
#[inline]
pub const fn interior_pages(ptr: usize, len: usize) -> Option<PageRange> {
    if ptr == 0 || len < PAGE {
        return None;
    }
    let Some(end) = ptr.checked_add(len) else {
        return None;
    };
    let mask = PAGE - 1;
    let Some(rounded_up) = ptr.checked_add(mask) else {
        return None;
    };
    let aligned_start = rounded_up & !mask;
    let aligned_end = end & !mask;
    if aligned_end <= aligned_start {
        return None;
    }
    let pages = (aligned_end - aligned_start) / PAGE;
    Some(PageRange {
        start: aligned_start,
        pages,
    })
}

/// Validate an already page-aligned byte range `[ptr, ptr + len)`.
///
/// Use this only when the caller owns the entire page-aligned span (e.g. a dedicated
/// page-aligned slab or arena). Returns `None` if `ptr == 0`, `len == 0`, either
/// `ptr` or `len` is not a multiple of [`PAGE`], or `ptr + len` overflows.
#[inline]
pub const fn aligned_pages(ptr: usize, len: usize) -> Option<PageRange> {
    let mask = PAGE - 1;
    if ptr == 0 || len == 0 || (ptr & mask) != 0 || (len & mask) != 0 {
        return None;
    }
    if ptr.checked_add(len).is_none() {
        return None;
    }
    Some(PageRange {
        start: ptr,
        pages: len / PAGE,
    })
}

/// Validate and clamp an incoming `(va, pages)` cold hint to a program run's live heap
/// `[heap_base, heap_base + heap_pages * PAGE)`.
///
/// Used by `servers/denim` when handling `OP_HINT_COLD`. Returns `Some((start_idx, end_idx))`
/// (half-open heap page index range, capped at [`MAX_HINT_PAGES`]) or `None` if invalid
/// or completely outside the run's heap.
#[inline]
pub fn clamp_to_heap(va: u64, pages: u64, heap_base: u64, heap_pages: usize) -> Option<(usize, usize)> {
    let page = PAGE as u64;
    if (va & (page - 1)) != 0 || pages == 0 || heap_pages == 0 || va < heap_base {
        return None;
    }
    let offset_bytes = va.checked_sub(heap_base)?;
    let first_idx = usize::try_from(offset_bytes / page).ok()?;
    if first_idx >= heap_pages {
        return None;
    }
    let requested = usize::try_from(pages).unwrap_or(MAX_HINT_PAGES).min(MAX_HINT_PAGES);
    let avail = heap_pages - first_idx;
    let count = requested.min(avail);
    if count == 0 {
        return None;
    }
    Some((first_idx, first_idx + count))
}

/// Outcome of submitting a single `(va, page_count)` chunk to Denim.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HintOutcome {
    /// Accepted by Denim (syscall returned `OK`).
    Dispatched,
    /// Running on a non-SexOS host (graceful no-op fallback).
    HostFallback,
    /// Denim's inbox was temporarily full (`RETRY`).
    Retry,
    /// Denim is unavailable or refused the hint (`DENIED`).
    Denied,
    /// Malformed arguments (`INVALID`).
    Invalid,
}

/// Per-call result of hinting a byte range cold.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HintReport {
    /// Number of complete interior 4 KiB pages accepted or covered by host fallback.
    pub pages_hinted: u64,
    /// Number of IPC chunks submitted.
    pub chunks_sent: u64,
    /// Number of chunks handled via host no-op fallback.
    pub host_fallbacks: u64,
    /// Number of chunks where Denim returned `RETRY`.
    pub retries: u64,
    /// Number of chunks refused (`DENIED` or `INVALID`).
    pub denied: u64,
    /// Number of ranges skipped because they contained no full interior 4 KiB page.
    pub skipped_too_small: u64,
}

impl HintReport {
    /// A report representing a range too small (or unaligned) to contain a full interior page.
    #[inline]
    pub const fn skipped() -> Self {
        Self {
            pages_hinted: 0,
            chunks_sent: 0,
            host_fallbacks: 0,
            retries: 0,
            denied: 0,
            skipped_too_small: 1,
        }
    }

    /// Total bytes covered by [`Self::pages_hinted`].
    #[inline]
    pub const fn bytes_hinted(&self) -> u64 {
        self.pages_hinted * PAGE as u64
    }

    /// Accumulate another [`HintReport`] into `self`.
    #[inline]
    pub fn merge(&mut self, other: Self) {
        self.pages_hinted = self.pages_hinted.saturating_add(other.pages_hinted);
        self.chunks_sent = self.chunks_sent.saturating_add(other.chunks_sent);
        self.host_fallbacks = self.host_fallbacks.saturating_add(other.host_fallbacks);
        self.retries = self.retries.saturating_add(other.retries);
        self.denied = self.denied.saturating_add(other.denied);
        self.skipped_too_small = self.skipped_too_small.saturating_add(other.skipped_too_small);
    }
}

/// Cumulative cold-page hint telemetry across a pool, cache, or process.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HintStats {
    /// Total number of hint calls made.
    pub hints_submitted: u64,
    /// Total interior 4 KiB pages hinted.
    pub pages_hinted: u64,
    /// Total chunks dispatched.
    pub chunks_sent: u64,
    /// Total chunks handled by host no-op fallback.
    pub host_fallbacks: u64,
    /// Total chunks that saw `RETRY`.
    pub retries: u64,
    /// Total chunks refused (`DENIED` / `INVALID`).
    pub denied: u64,
    /// Total hint calls skipped because no full interior 4 KiB page existed.
    pub skipped_too_small: u64,
}

impl HintStats {
    /// Total bytes hinted (`pages_hinted * PAGE`).
    #[inline]
    pub const fn bytes_hinted(&self) -> u64 {
        self.pages_hinted * PAGE as u64
    }

    /// Record a [`HintReport`] into these cumulative stats.
    #[inline]
    pub fn record(&mut self, report: HintReport) {
        self.hints_submitted = self.hints_submitted.saturating_add(1);
        self.pages_hinted = self.pages_hinted.saturating_add(report.pages_hinted);
        self.chunks_sent = self.chunks_sent.saturating_add(report.chunks_sent);
        self.host_fallbacks = self.host_fallbacks.saturating_add(report.host_fallbacks);
        self.retries = self.retries.saturating_add(report.retries);
        self.denied = self.denied.saturating_add(report.denied);
        self.skipped_too_small = self.skipped_too_small.saturating_add(report.skipped_too_small);
    }
}

/// Dispatch all strictly interior 4 KiB pages of `[ptr, ptr + len)` in chunks of at most
/// [`MAX_HINT_PAGES`] using `submit_chunk`.
pub fn dispatch_range<F>(ptr: *const u8, len: usize, mut submit_chunk: F) -> HintReport
where
    F: FnMut(u64, u64) -> HintOutcome,
{
    let Some(range) = interior_pages(ptr as usize, len) else {
        return HintReport::skipped();
    };
    let mut report = HintReport::default();
    for (va, pages) in range.chunks() {
        report.chunks_sent += 1;
        match submit_chunk(va, pages) {
            HintOutcome::Dispatched => {
                report.pages_hinted += pages;
            }
            HintOutcome::HostFallback => {
                report.pages_hinted += pages;
                report.host_fallbacks += 1;
            }
            HintOutcome::Retry => {
                report.retries += 1;
            }
            HintOutcome::Denied | HintOutcome::Invalid => {
                report.denied += 1;
                break;
            }
        }
    }
    report
}

/// Host fallback dispatcher: validates page alignment/bounds and accounts for the
/// interior pages without issuing any OS syscall.
#[inline]
pub fn hint_host_noop(ptr: *const u8, len: usize) -> HintReport {
    dispatch_range(ptr, len, |_, _| HintOutcome::HostFallback)
}

/// Safe slice wrapper over [`hint_host_noop`].
#[inline]
pub fn hint_slice_host<T>(slice: &[T]) -> HintReport {
    hint_host_noop(slice.as_ptr().cast::<u8>(), core::mem::size_of_val(slice))
}

/// Tracks cold-hint policy (minimum byte threshold) and cumulative [`HintStats`].
#[derive(Clone, Copy, Debug)]
pub struct ColdMemoryPool {
    min_bytes: usize,
    stats: HintStats,
}

impl Default for ColdMemoryPool {
    fn default() -> Self {
        Self::new()
    }
}

impl ColdMemoryPool {
    /// Create a pool with the default minimum threshold of one 4 KiB page.
    #[inline]
    pub const fn new() -> Self {
        Self {
            min_bytes: PAGE,
            stats: HintStats {
                hints_submitted: 0,
                pages_hinted: 0,
                chunks_sent: 0,
                host_fallbacks: 0,
                retries: 0,
                denied: 0,
                skipped_too_small: 0,
            },
        }
    }

    /// Create a pool that ignores buffers smaller than `min_bytes` (clamped to at least [`PAGE`]).
    #[inline]
    pub const fn with_min_bytes(min_bytes: usize) -> Self {
        let floor = if min_bytes < PAGE { PAGE } else { min_bytes };
        Self {
            min_bytes: floor,
            stats: Self::new().stats,
        }
    }

    /// Minimum buffer size in bytes before a range is eligible for hinting.
    #[inline]
    pub const fn min_bytes(&self) -> usize {
        self.min_bytes
    }

    /// Cumulative telemetry for all hints processed through this pool.
    #[inline]
    pub const fn stats(&self) -> HintStats {
        self.stats
    }

    /// Reset cumulative telemetry.
    #[inline]
    pub fn reset_stats(&mut self) {
        self.stats = HintStats::default();
    }

    /// Hint `[ptr, ptr + len)` using an explicit chunk backend `submit_chunk`.
    pub fn hint_range_with<F>(&mut self, ptr: *const u8, len: usize, submit_chunk: F) -> HintReport
    where
        F: FnMut(u64, u64) -> HintOutcome,
    {
        let report = if len < self.min_bytes {
            HintReport::skipped()
        } else {
            dispatch_range(ptr, len, submit_chunk)
        };
        self.stats.record(report);
        report
    }

    /// Hint a typed slice using an explicit chunk backend `submit_chunk`.
    #[inline]
    pub fn hint_slice_with<T, F>(&mut self, slice: &[T], submit_chunk: F) -> HintReport
    where
        F: FnMut(u64, u64) -> HintOutcome,
    {
        self.hint_range_with(
            slice.as_ptr().cast::<u8>(),
            core::mem::size_of_val(slice),
            submit_chunk,
        )
    }
}

/// RAII guard that hints a borrowed slice cold when it leaves scope.
///
/// Construct with [`ColdRegionGuard::on_drop`] while actively using a buffer; when
/// the guard drops, it automatically invokes the supplied hint closure on the
/// slice's interior 4 KiB pages. Call [`ColdRegionGuard::disarm`] to cancel the
/// hint on drop.
pub struct ColdRegionGuard<'a, T, F: FnMut(*const u8, usize)> {
    slice: &'a [T],
    on_drop: F,
    armed: bool,
}

impl<'a, T, F: FnMut(*const u8, usize)> ColdRegionGuard<'a, T, F> {
    /// Arm a guard that will call `on_drop(ptr, byte_len)` when dropped.
    #[inline]
    pub fn on_drop(slice: &'a [T], on_drop: F) -> Self {
        Self {
            slice,
            on_drop,
            armed: true,
        }
    }

    /// Borrow the guarded slice while it is active.
    #[inline]
    pub fn as_slice(&self) -> &'a [T] {
        self.slice
    }

    /// Disarm the guard so dropping it will NOT emit a cold hint.
    #[inline]
    pub fn disarm(&mut self) {
        self.armed = false;
    }

    /// Returns `true` if the guard will emit a cold hint on drop.
    #[inline]
    pub fn is_armed(&self) -> bool {
        self.armed
    }
}

impl<T, F: FnMut(*const u8, usize)> Drop for ColdRegionGuard<'_, T, F> {
    fn drop(&mut self) {
        if self.armed {
            (self.on_drop)(
                self.slice.as_ptr().cast::<u8>(),
                core::mem::size_of_val(self.slice),
            );
        }
    }
}

/// Denim compression threshold: a page must save at least 1/8th (512 B) to be kept packed,
/// matching `servers/denim/src/main.rs`.
pub const MAX_KEPT_LZ: usize = PAGE - PAGE / 8;

/// Offline Denim pack accounting for verifying real compression savings on hinted buffers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PackAccounting {
    /// Total 4 KiB interior pages evaluated.
    pub pages_scanned: u64,
    /// Pages packed as `Packed::Zero` (0 bytes stored).
    pub pages_zero: u64,
    /// Pages packed as `Packed::Fill(_)` (8 bytes metadata, 0 slab bytes).
    pub pages_fill: u64,
    /// Pages packed as `Packed::Lz(n)` with `n <= MAX_KEPT_LZ`.
    pub pages_lz: u64,
    /// Pages left uncompressed because `Lz(n) > MAX_KEPT_LZ`.
    pub pages_incompressible: u64,
    /// Total uncompressed bytes across all scanned pages (`pages_scanned * PAGE`).
    pub raw_bytes: u64,
    /// Total compressed bytes stored (0 for Zero/Fill, `n` for kept Lz, `PAGE` for incompressible).
    pub packed_bytes: u64,
}

impl PackAccounting {
    /// Evaluate Denim's `pack()` codec over all strictly interior 4 KiB pages of `bytes`.
    pub fn account_slice(&mut self, bytes: &[u8]) -> u64 {
        let ptr = bytes.as_ptr() as usize;
        let Some(range) = interior_pages(ptr, bytes.len()) else {
            return 0;
        };
        let start_off = range.start - ptr;
        let mut scratch = [0u8; MAX_PACKED];
        let mut packed_count = 0u64;
        for p in 0..range.pages {
            let off = start_off + p * PAGE;
            let page: &[u8; PAGE] = bytes[off..off + PAGE].try_into().unwrap();
            self.pages_scanned += 1;
            self.raw_bytes += PAGE as u64;
            match pack(page, &mut scratch) {
                Packed::Zero => {
                    self.pages_zero += 1;
                    packed_count += 1;
                }
                Packed::Fill(_) => {
                    self.pages_fill += 1;
                    packed_count += 1;
                }
                Packed::Lz(n) if n <= MAX_KEPT_LZ => {
                    self.pages_lz += 1;
                    self.packed_bytes += n as u64;
                    packed_count += 1;
                }
                Packed::Lz(_) => {
                    self.pages_incompressible += 1;
                    self.packed_bytes += PAGE as u64;
                }
            }
        }
        packed_count
    }

    /// Bytes saved by Denim compression (`raw_bytes - packed_bytes`).
    #[inline]
    pub const fn saved_bytes(&self) -> u64 {
        self.raw_bytes.saturating_sub(self.packed_bytes)
    }

    /// Total pages that compressed (Zero + Fill + kept Lz).
    #[inline]
    pub const fn pages_packed(&self) -> u64 {
        self.pages_zero + self.pages_fill + self.pages_lz
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    extern crate std;
    use std::vec;
    use std::vec::Vec;

    #[test]
    fn interior_pages_alignment_and_bounds() {
        // Null and too-small ranges return None.
        assert_eq!(interior_pages(0, PAGE * 4), None);
        assert_eq!(interior_pages(PAGE, 0), None);
        assert_eq!(interior_pages(PAGE, PAGE - 1), None);

        // Exact single page.
        assert_eq!(
            interior_pages(0x10_0000, PAGE),
            Some(PageRange {
                start: 0x10_0000,
                pages: 1
            })
        );

        // Unaligned 4 KiB slice straddling two pages has NO strictly interior page.
        assert_eq!(interior_pages(0x10_0001, PAGE), None);
        assert_eq!(interior_pages(0x10_0001, 2 * PAGE - 2), None);

        // Unaligned slice reaching the end of the second page yields that 1 interior page.
        assert_eq!(
            interior_pages(0x10_0001, 2 * PAGE - 1),
            Some(PageRange {
                start: 0x10_1000,
                pages: 1
            })
        );

        // Unaligned start and end spanning 3 interior pages.
        let r = interior_pages(0x10_0500, 4 * PAGE + 0x200).unwrap();
        assert_eq!(r.start, 0x10_1000);
        assert_eq!(r.pages, 3);
        assert_eq!(r.end(), 0x10_4000);
        assert_eq!(r.byte_len(), 3 * PAGE);

        // Arithmetic overflow safely returns None.
        assert_eq!(interior_pages(usize::MAX - 16, PAGE * 2), None);
        assert_eq!(interior_pages(0x10_0000, usize::MAX), None);
    }

    #[test]
    fn aligned_pages_rejects_unaligned_and_overflow() {
        assert_eq!(aligned_pages(0, PAGE), None);
        assert_eq!(aligned_pages(0x10_0000, 0), None);
        assert_eq!(aligned_pages(0x10_0001, PAGE), None);
        assert_eq!(aligned_pages(0x10_0000, PAGE + 1), None);
        assert_eq!(aligned_pages(usize::MAX & !(PAGE - 1), PAGE * 2), None);
        assert_eq!(
            aligned_pages(0x20_0000, 4 * PAGE),
            Some(PageRange {
                start: 0x20_0000,
                pages: 4
            })
        );
    }

    #[test]
    fn clamp_to_heap_validates_bounds_and_caps_chunk() {
        let base = 0x4000_0000u64;
        // Unaligned, zero pages, or below heap base.
        assert_eq!(clamp_to_heap(base + 1, 1, base, 100), None);
        assert_eq!(clamp_to_heap(base, 0, base, 100), None);
        assert_eq!(clamp_to_heap(base - PAGE as u64, 4, base, 100), None);
        assert_eq!(clamp_to_heap(base, 4, base, 0), None);
        // Past end of heap.
        assert_eq!(clamp_to_heap(base + 100 * PAGE as u64, 1, base, 100), None);
        // Clamped to remaining heap pages.
        assert_eq!(
            clamp_to_heap(base + 95 * PAGE as u64, 20, base, 100),
            Some((95, 100))
        );
        // Capped to MAX_HINT_PAGES even if heap is larger.
        assert_eq!(
            clamp_to_heap(base + 10 * PAGE as u64, 1000, base, 2000),
            Some((10, 10 + MAX_HINT_PAGES))
        );
    }

    #[test]
    fn dispatch_range_chunks_large_spans_and_handles_outcomes() {
        let mut seen = Vec::new();
        let report = dispatch_range(0x100_0000 as *const u8, 600 * PAGE, |va, n| {
            seen.push((va, n));
            HintOutcome::Dispatched
        });
        assert_eq!(
            seen,
            vec![
                (0x100_0000, 256),
                (0x100_0000 + 256 * PAGE as u64, 256),
                (0x100_0000 + 512 * PAGE as u64, 88),
            ]
        );
        assert_eq!(report.pages_hinted, 600);
        assert_eq!(report.chunks_sent, 3);
        assert_eq!(report.bytes_hinted(), 600 * PAGE as u64);

        // Denied stops immediately after the failing chunk.
        let mut calls = 0;
        let denied = dispatch_range(0x100_0000 as *const u8, 600 * PAGE, |_, _| {
            calls += 1;
            if calls == 2 {
                HintOutcome::Denied
            } else {
                HintOutcome::Dispatched
            }
        });
        assert_eq!(calls, 2);
        assert_eq!(denied.pages_hinted, 256);
        assert_eq!(denied.denied, 1);

        // Retry counts retries without aborting remaining chunks.
        let mut step = 0;
        let retried = dispatch_range(0x100_0000 as *const u8, 600 * PAGE, |_, _| {
            step += 1;
            if step == 2 {
                HintOutcome::Retry
            } else {
                HintOutcome::Dispatched
            }
        });
        assert_eq!(retried.chunks_sent, 3);
        assert_eq!(retried.retries, 1);
        assert_eq!(retried.pages_hinted, 256 + 88);
    }

    #[test]
    fn host_fallback_and_pool_threshold() {
        let buf = vec![0u8; 8 * PAGE];
        let mut pool = ColdMemoryPool::with_min_bytes(4 * PAGE);

        // Below pool threshold -> skipped.
        let small = pool.hint_slice_with(&buf[..2 * PAGE], |_, _| HintOutcome::HostFallback);
        assert_eq!(small.skipped_too_small, 1);
        assert_eq!(small.pages_hinted, 0);

        // Above pool threshold -> host fallback accounts for interior pages.
        let big = pool.hint_slice_with(&buf, |_, _| HintOutcome::HostFallback);
        assert!(big.pages_hinted >= 7);
        assert_eq!(big.host_fallbacks, 1);
        assert_eq!(pool.stats().hints_submitted, 2);
        assert_eq!(pool.stats().skipped_too_small, 1);
        assert_eq!(pool.stats().pages_hinted, big.pages_hinted);
    }

    #[test]
    fn raii_cold_region_guard_hints_on_drop_unless_disarmed() {
        let buf = vec![42u8; 4 * PAGE];
        let mut hinted_bytes = 0usize;
        {
            let guard = ColdRegionGuard::on_drop(&buf, |ptr, len| {
                assert_eq!(ptr, buf.as_ptr());
                hinted_bytes = len;
            });
            assert!(guard.is_armed());
            assert_eq!(guard.as_slice().len(), 4 * PAGE);
        }
        assert_eq!(hinted_bytes, 4 * PAGE);

        // Disarmed guard does not hint on drop.
        let mut called = false;
        {
            let mut guard = ColdRegionGuard::on_drop(&buf, |_, _| {
                called = true;
            });
            guard.disarm();
            assert!(!guard.is_armed());
        }
        assert!(!called);
    }

    #[test]
    fn pack_accounting_measures_zero_fill_lz_and_incompressible() {
        // Zero buffer.
        let zeros = vec![0u8; 6 * PAGE];
        let mut acct = PackAccounting::default();
        let n_zero = acct.account_slice(&zeros);
        assert!(n_zero >= 5);
        assert_eq!(acct.pages_zero, n_zero);
        assert_eq!(acct.packed_bytes, 0);
        assert_eq!(acct.saved_bytes(), n_zero * PAGE as u64);

        // Repeated 8-byte pattern buffer.
        let mut filled = vec![0u8; 6 * PAGE];
        for chunk in filled.chunks_exact_mut(8) {
            chunk.copy_from_slice(&0xCAFE_BABE_DEAD_BEEFu64.to_le_bytes());
        }
        let mut acct_fill = PackAccounting::default();
        let n_fill = acct_fill.account_slice(&filled);
        assert!(n_fill >= 5);
        assert_eq!(acct_fill.pages_fill, n_fill);
        assert_eq!(acct_fill.saved_bytes(), n_fill * PAGE as u64);

        // Text-like compressible buffer.
        let phrase = b"SexOS Denim cold-page compression hint test pattern! ";
        let mut text = vec![0u8; 6 * PAGE];
        for (i, b) in text.iter_mut().enumerate() {
            *b = phrase[i % phrase.len()];
        }
        let mut acct_lz = PackAccounting::default();
        let n_lz = acct_lz.account_slice(&text);
        assert!(n_lz >= 5);
        assert_eq!(acct_lz.pages_lz, n_lz);
        assert!(acct_lz.saved_bytes() > (n_lz * PAGE as u64) * 3 / 4);
    }
}
