// SPDX-License-Identifier: GPL-3.0-only
//! App-cooperating cold-page compression hints for `Denim`.
//!
//! Programs can proactively advise `Denim` that large inactive heap buffers (frozen audio
//! stems, aged undo snapshots, background tab backing stores, cold caches) are cold and
//! eligible for immediate in-RAM compression.
//!
//! - **Self-only & capability-checked**: invokes `sex_pdx::denim::hint_cold` (SYS 88,
//!   `HINT_COLD`), where the kernel authenticates the caller's own domain ID and forwards
//!   `OP_HINT_COLD` to Denim. A program can never hint another domain's memory.
//! - **Interior-page safe**: only strictly interior 4 KiB pages are hinted, never partial
//!   boundary pages that may share a page with allocator metadata or hot objects.
//! - **Transparent page-in**: touching a hinted page later traps to the kernel and Denim
//!   unpacks it back into RAM automatically.
//! - **Host-test friendly**: on non-SexOS hosts, `hint_cold_pages` gracefully no-ops while
//!   still validating page alignment, bounds, and accounting.

use core::sync::atomic::{AtomicU64, Ordering};
use sex_pdx::denim as d;

pub use denim::hint::{
    aligned_pages, interior_pages, ColdRegionGuard, HintOutcome, HintReport, HintStats,
    PackAccounting, PageRange, MAX_HINT_PAGES,
};

static HINTS_SUBMITTED: AtomicU64 = AtomicU64::new(0);
static PAGES_HINTED: AtomicU64 = AtomicU64::new(0);
static CHUNKS_SENT: AtomicU64 = AtomicU64::new(0);
static HOST_FALLBACKS: AtomicU64 = AtomicU64::new(0);
static RETRIES: AtomicU64 = AtomicU64::new(0);
static DENIED: AtomicU64 = AtomicU64::new(0);
static SKIPPED_TOO_SMALL: AtomicU64 = AtomicU64::new(0);

#[inline]
fn record_global(report: HintReport) {
    HINTS_SUBMITTED.fetch_add(1, Ordering::Relaxed);
    PAGES_HINTED.fetch_add(report.pages_hinted, Ordering::Relaxed);
    CHUNKS_SENT.fetch_add(report.chunks_sent, Ordering::Relaxed);
    HOST_FALLBACKS.fetch_add(report.host_fallbacks, Ordering::Relaxed);
    RETRIES.fetch_add(report.retries, Ordering::Relaxed);
    DENIED.fetch_add(report.denied, Ordering::Relaxed);
    SKIPPED_TOO_SMALL.fetch_add(report.skipped_too_small, Ordering::Relaxed);
}

/// Process-wide cumulative cold-page hint telemetry.
pub fn global_stats() -> HintStats {
    HintStats {
        hints_submitted: HINTS_SUBMITTED.load(Ordering::Relaxed),
        pages_hinted: PAGES_HINTED.load(Ordering::Relaxed),
        chunks_sent: CHUNKS_SENT.load(Ordering::Relaxed),
        host_fallbacks: HOST_FALLBACKS.load(Ordering::Relaxed),
        retries: RETRIES.load(Ordering::Relaxed),
        denied: DENIED.load(Ordering::Relaxed),
        skipped_too_small: SKIPPED_TOO_SMALL.load(Ordering::Relaxed),
    }
}

#[inline]
fn submit_sexos_chunk(va: u64, pages: u64) -> HintOutcome {
    match d::hint_cold(va, pages) {
        d::OK => HintOutcome::Dispatched,
        u64::MAX => HintOutcome::HostFallback,
        d::RETRY => HintOutcome::Retry,
        d::INVALID => HintOutcome::Invalid,
        _ => HintOutcome::Denied,
    }
}

/// Advise Denim that the strictly interior 4 KiB pages of `[ptr, ptr + len)` are cold.
///
/// Safe to call with any pointer/length pair (null, unaligned, or `< 4096` bytes simply
/// returns a skipped [`HintReport`]). Gracefully no-ops on non-SexOS hosts.
pub fn hint_cold_pages(ptr: *const u8, len: usize) -> HintReport {
    let report = denim::hint::dispatch_range(ptr, len, submit_sexos_chunk);
    record_global(report);
    report
}

/// Safe wrapper over [`hint_cold_pages`] for any typed slice.
#[inline]
pub fn hint_cold_slice<T>(slice: &[T]) -> HintReport {
    hint_cold_pages(slice.as_ptr().cast::<u8>(), core::mem::size_of_val(slice))
}

/// RAII guard that automatically hints a borrowed slice cold to Denim when dropped.
///
/// While the guard is held, the caller can read the slice via [`ColdGuard::as_slice`];
/// when the guard leaves scope, all strictly interior 4 KiB pages of the slice are hinted
/// to Denim (unless [`ColdGuard::disarm`] was called).
pub struct ColdGuard<'a, T> {
    inner: ColdRegionGuard<'a, T, fn(*const u8, usize)>,
}

fn drop_hint_trampoline(ptr: *const u8, len: usize) {
    let _ = hint_cold_pages(ptr, len);
}

impl<'a, T> ColdGuard<'a, T> {
    /// Arm a guard that will hint `slice` cold to Denim when it leaves scope.
    #[inline]
    pub fn on_drop(slice: &'a [T]) -> Self {
        Self {
            inner: ColdRegionGuard::on_drop(slice, drop_hint_trampoline),
        }
    }

    /// Borrow the guarded slice while active.
    #[inline]
    pub fn as_slice(&self) -> &'a [T] {
        self.inner.as_slice()
    }

    /// Cancel the cold hint on drop.
    #[inline]
    pub fn disarm(&mut self) {
        self.inner.disarm();
    }

    /// Returns `true` if the guard is still armed to hint on drop.
    #[inline]
    pub fn is_armed(&self) -> bool {
        self.inner.is_armed()
    }
}

/// Per-subsystem cold-memory hint pool with configurable minimum size and telemetry.
#[derive(Clone, Copy, Debug, Default)]
pub struct ColdMemoryPool {
    inner: denim::hint::ColdMemoryPool,
}

impl ColdMemoryPool {
    /// Create a pool with the default 4 KiB minimum threshold.
    #[inline]
    pub const fn new() -> Self {
        Self {
            inner: denim::hint::ColdMemoryPool::new(),
        }
    }

    /// Create a pool that ignores ranges smaller than `min_bytes` (at least 4 KiB).
    #[inline]
    pub const fn with_min_bytes(min_bytes: usize) -> Self {
        Self {
            inner: denim::hint::ColdMemoryPool::with_min_bytes(min_bytes),
        }
    }

    /// Minimum buffer size in bytes before a range is hinted.
    #[inline]
    pub const fn min_bytes(&self) -> usize {
        self.inner.min_bytes()
    }

    /// Cumulative hint telemetry for this pool.
    #[inline]
    pub const fn stats(&self) -> HintStats {
        self.inner.stats()
    }

    /// Reset this pool's telemetry counters.
    #[inline]
    pub fn reset_stats(&mut self) {
        self.inner.reset_stats();
    }

    /// Hint `[ptr, ptr + len)` cold to Denim (or host no-op fallback).
    pub fn hint_range(&mut self, ptr: *const u8, len: usize) -> HintReport {
        let report = self.inner.hint_range_with(ptr, len, submit_sexos_chunk);
        record_global(report);
        report
    }

    /// Hint a typed slice cold to Denim (or host no-op fallback).
    #[inline]
    pub fn hint_slice<T>(&mut self, slice: &[T]) -> HintReport {
        self.hint_range(slice.as_ptr().cast::<u8>(), core::mem::size_of_val(slice))
    }

    /// Hint `[ptr, ptr + len)` using an explicit backend (for testing and accounting).
    #[inline]
    pub fn hint_range_with<F>(&mut self, ptr: *const u8, len: usize, backend: F) -> HintReport
    where
        F: FnMut(u64, u64) -> HintOutcome,
    {
        self.inner.hint_range_with(ptr, len, backend)
    }

    /// Hint a typed slice using an explicit backend (for testing and accounting).
    #[inline]
    pub fn hint_slice_with<T, F>(&mut self, slice: &[T], backend: F) -> HintReport
    where
        F: FnMut(u64, u64) -> HintOutcome,
    {
        self.inner.hint_slice_with(slice, backend)
    }
}
