// SPDX-License-Identifier: GPL-3.0-only
//! Elastic RAM-aware cache ceiling policy and telemetry for `sexfiles`.
//!
//! Replaces hard-coded 4 MiB page-cache and 16 MiB / 8-slot program-cache caps
//! with a self-contained, overflow-safe policy that:
//! - Clamps tiny QEMU VMs (`total_ram_bytes < 2 GiB`) to 32 MiB page cache and
//!   `(8, 32 MiB)` program cache so CI QEMU gates keep their small footprint while
//!   still fitting `assuit` (26 MiB).
//! - Scales large hosts (e.g. 32 GiB x17) elastically up to
//!   `min(free_ram_bytes / 4, 2 GiB)` for file pages and
//!   `(64, min(free_ram_bytes / 8, 512 MiB))` for ELF program images.
//! - Shrinks both caches immediately to safe floors (`1,024` blocks / 4 MiB page
//!   cache and `(8, 16 MiB)` program cache) on any memory pressure (`pressure > 0`).

use core::sync::atomic::{AtomicU64, Ordering};

#[allow(dead_code)]
pub const KIB: u64 = 1024;
#[allow(dead_code)]
pub const MIB: u64 = 1024 * 1024;
pub const GIB: u64 = 1024 * 1024 * 1024;
pub const TWO_GIB: u64 = 2 * GIB;

/// Filesystem block size (4 KiB).
pub const PAGE_CACHE_BLOCK_SIZE: usize = 4096;

/// Safe floor under memory pressure (`1,024` blocks = 4 MiB).
pub const PAGE_CACHE_PRESSURE_FLOOR_BLOCKS: usize = 1024;

/// Maximum page cache on tiny QEMU VMs (`< 2 GiB` RAM): 32 MiB = `8,192` blocks.
pub const PAGE_CACHE_QEMU_MAX_BLOCKS: usize = 8192;

/// Maximum page cache on large hosts (`>= 2 GiB` RAM): 2 GiB = `524,288` blocks.
pub const PAGE_CACHE_LARGE_MAX_BLOCKS: usize = 524_288;

/// Initial demand-growth step for elastic `PageCache` (4 MiB = `1,024` blocks) so boot
/// latency stays minimal and memory grows only as file reads demand it.
pub const PAGE_CACHE_INITIAL_ELASTIC_BLOCKS: usize = 1024;

/// Safe floor for `ProgramCache` under memory pressure (`8` slots, 16 MiB).
#[allow(dead_code)]
pub const PROGRAM_CACHE_FLOOR_SLOTS: usize = 8;
#[allow(dead_code)]
pub const PROGRAM_CACHE_FLOOR_BYTES: usize = 16 * 1024 * 1024;

/// Ceiling for `ProgramCache` on tiny QEMU VMs (`< 2 GiB` RAM): `(8, 32 MiB)` so
/// 26 MiB `assuit` still caches cleanly on mid/small VMs.
#[allow(dead_code)]
pub const PROGRAM_CACHE_QEMU_SLOTS: usize = 8;
#[allow(dead_code)]
pub const PROGRAM_CACHE_QEMU_MAX_BYTES: usize = 32 * 1024 * 1024;

/// Ceiling for `ProgramCache` on large hosts (`>= 2 GiB` RAM): `(64, 512 MiB)`.
#[allow(dead_code)]
pub const PROGRAM_CACHE_LARGE_SLOTS: usize = 64;
#[allow(dead_code)]
pub const PROGRAM_CACHE_LARGE_MAX_BYTES: usize = 512 * 1024 * 1024;

/// Machine RAM and pressure snapshot used to compute elastic cache ceilings.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RamSnapshot {
    pub total_ram_bytes: u64,
    pub free_ram_bytes: u64,
    pub pressure: u8,
}

/// Real runtime telemetry for an elastic cache instance.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ElasticTelemetry {
    /// Current target ceiling (blocks for `PageCache`, bytes for `ProgramCache`).
    pub current_ceiling: usize,
    /// Current slot ceiling (same as `current_ceiling` for `PageCache`, max slots for `ProgramCache`).
    pub current_slots_ceiling: usize,
    /// Active allocated/configured capacity (blocks for `PageCache`, bytes for `ProgramCache`).
    pub active_capacity: usize,
    /// Active resident usage (blocks for `PageCache`, bytes for `ProgramCache`).
    pub active_used: usize,
    /// Number of shrink events triggered by pressure or lowered ceilings.
    pub shrinks: u64,
    /// Number of elastic expansion steps performed.
    pub grows: u64,
    /// Number of `try_reserve*` OOM fallbacks where growth was safely aborted without panic.
    pub oom_fallbacks: u64,
    /// Dirty/in-flight blocks preserved across shrink passes without dropping data.
    pub dirty_retained_on_shrink: u64,
    /// High-water mark of `active_capacity`.
    pub peak_capacity: usize,
    /// High-water mark of `active_used`.
    pub peak_used: usize,
    /// Most recent pressure level observed (`0` = normal, `> 0` = pressure).
    pub last_pressure: u8,
}

#[inline]
const fn floor_power_of_two(n: usize) -> usize {
    if n == 0 {
        0
    } else {
        1usize << n.ilog2()
    }
}

/// Computes the elastic `PageCache` ceiling (in 4 KiB blocks).
///
/// - Under pressure (`pressure > 0`): immediately clamps down to safe floor
///   (`1,024` blocks = 4 MiB, or `total_ram_bytes / 4` if total RAM is < 16 MiB).
/// - On tiny QEMU VMs (`total_ram_bytes < 2 GiB`): caps at 32 MiB (`8,192` blocks).
/// - On larger hosts (`total_ram_bytes >= 2 GiB`): scales elastically up to
///   `min(free_ram_bytes / 4, 2 GiB)` (`524,288` blocks), floored to a power of two.
/// - Handles `free_ram_bytes > total_ram_bytes` and `u64::MAX` without overflow.
pub const fn page_cache_ceiling(
    total_ram_bytes: u64,
    free_ram_bytes: u64,
    pressure: u8,
) -> usize {
    if total_ram_bytes == 0 {
        return 0;
    }
    let safe_max_blocks = match (usize::MAX / PAGE_CACHE_BLOCK_SIZE) / 2 {
        n if n < PAGE_CACHE_LARGE_MAX_BLOCKS => n,
        _ => PAGE_CACHE_LARGE_MAX_BLOCKS,
    };

    if pressure > 0 {
        let quarter_total_blocks = (total_ram_bytes / 4) / (PAGE_CACHE_BLOCK_SIZE as u64);
        let floor_blocks = if quarter_total_blocks < PAGE_CACHE_PRESSURE_FLOOR_BLOCKS as u64 {
            quarter_total_blocks as usize
        } else {
            PAGE_CACHE_PRESSURE_FLOOR_BLOCKS
        };
        let bounded = if floor_blocks > safe_max_blocks {
            safe_max_blocks
        } else {
            floor_blocks
        };
        return floor_power_of_two(bounded);
    }

    let effective_free = if free_ram_bytes < total_ram_bytes {
        free_ram_bytes
    } else {
        total_ram_bytes
    };
    let tier_cap_bytes = if total_ram_bytes < TWO_GIB {
        (PAGE_CACHE_QEMU_MAX_BLOCKS as u64) * (PAGE_CACHE_BLOCK_SIZE as u64)
    } else {
        (PAGE_CACHE_LARGE_MAX_BLOCKS as u64) * (PAGE_CACHE_BLOCK_SIZE as u64)
    };
    let quarter_free = effective_free / 4;
    let target_bytes = if quarter_free < tier_cap_bytes {
        quarter_free
    } else {
        tier_cap_bytes
    };
    let raw_blocks = (target_bytes / (PAGE_CACHE_BLOCK_SIZE as u64)) as usize;
    let bounded = if raw_blocks > safe_max_blocks {
        safe_max_blocks
    } else {
        raw_blocks
    };
    floor_power_of_two(bounded)
}

/// Computes the elastic `ProgramCache` ceiling as `(max_slots, max_bytes)`.
///
/// - Under pressure (`pressure > 0`): shrinks back to `(8, 16 MiB)` (or `total_ram_bytes / 4`
///   if total RAM is < 64 MiB).
/// - On tiny QEMU VMs (`total_ram_bytes < 2 GiB`): caps at `(8, 32 MiB)` (fits 26 MiB `assuit`).
/// - On larger hosts (`total_ram_bytes >= 2 GiB`): scales up to
///   `(64, min(free_ram_bytes / 8, 512 MiB))`.
/// - Handles `free_ram_bytes > total_ram_bytes` and `u64::MAX` without overflow.
#[allow(dead_code)]
pub const fn program_cache_ceiling(
    total_ram_bytes: u64,
    free_ram_bytes: u64,
    pressure: u8,
) -> (usize, usize) {
    if total_ram_bytes == 0 {
        return (0, 0);
    }
    let safe_max_bytes = if usize::MAX < PROGRAM_CACHE_LARGE_MAX_BYTES {
        usize::MAX
    } else {
        PROGRAM_CACHE_LARGE_MAX_BYTES
    };

    if pressure > 0 {
        let quarter_total = total_ram_bytes / 4;
        let floor_bytes = if quarter_total < PROGRAM_CACHE_FLOOR_BYTES as u64 {
            (quarter_total as usize) & !(PAGE_CACHE_BLOCK_SIZE - 1)
        } else {
            PROGRAM_CACHE_FLOOR_BYTES
        };
        let bytes = if floor_bytes > safe_max_bytes {
            safe_max_bytes
        } else {
            floor_bytes
        };
        if bytes == 0 {
            return (0, 0);
        }
        return (PROGRAM_CACHE_FLOOR_SLOTS, bytes);
    }

    let effective_free = if free_ram_bytes < total_ram_bytes {
        free_ram_bytes
    } else {
        total_ram_bytes
    };
    let (slots, cap_bytes, divisor) = if total_ram_bytes < TWO_GIB {
        (
            PROGRAM_CACHE_QEMU_SLOTS,
            PROGRAM_CACHE_QEMU_MAX_BYTES as u64,
            4u64,
        )
    } else {
        (
            PROGRAM_CACHE_LARGE_SLOTS,
            PROGRAM_CACHE_LARGE_MAX_BYTES as u64,
            8u64,
        )
    };
    let share = effective_free / divisor;
    let bounded = if share < cap_bytes { share } else { cap_bytes };
    let bytes = if bounded > safe_max_bytes as u64 {
        safe_max_bytes
    } else {
        bounded as usize
    };
    if bytes == 0 {
        (0, 0)
    } else {
        (slots, bytes)
    }
}

static PEAK_TOTAL_RAM_BYTES: AtomicU64 = AtomicU64::new(0);

/// Queries live SexOS system RAM and memory pressure via `sex_pdx::system_stats` and
/// `sex_pdx::program_memory`. Returns `None` on host builds where no kernel exists.
#[allow(dead_code)]
pub fn probe_system_ram(self_heap_total_bytes: u64) -> Option<RamSnapshot> {
    #[cfg(target_os = "none")]
    {
        let pressure = sex_pdx::program_memory::pressure().min(u8::MAX as u64) as u8;
        let free_ram_bytes = sex_pdx::system_stats::overview()
            .map(|o| o.free_pages.saturating_mul(PAGE_CACHE_BLOCK_SIZE as u64))
            .or_else(|| {
                sex_pdx::system_stats::kernel()
                    .map(|k| k.free_frames.saturating_mul(PAGE_CACHE_BLOCK_SIZE as u64))
            })?;
        let observed_total = free_ram_bytes.saturating_add(self_heap_total_bytes);
        let total_ram_bytes = PEAK_TOTAL_RAM_BYTES
            .fetch_max(observed_total, Ordering::Relaxed)
            .max(observed_total);
        Some(RamSnapshot {
            total_ram_bytes,
            free_ram_bytes,
            pressure,
        })
    }
    #[cfg(not(target_os = "none"))]
    {
        let _ = (&PEAK_TOTAL_RAM_BYTES, self_heap_total_bytes, Ordering::Relaxed);
        None
    }
}
