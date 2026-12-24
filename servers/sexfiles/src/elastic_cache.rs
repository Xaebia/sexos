// SPDX-License-Identifier: GPL-3.0-only
//! Elastic RAM-aware cache ceiling policy and telemetry for `sexfiles`.
//!
//! Replaces hard-coded 4 MiB page-cache and 16 MiB / 8-slot program-cache caps
//! with a self-contained, overflow-safe policy tuned for SexOS's non-decommitting
//! `sex-rt::BoundedAllocator`:
//!
//! - **QEMU / small VMs (`total_ram_bytes < 3 GiB`)**: keeps CI QEMU gates safe
//!   (including `2G` VMs reporting ~1.8 GiB free). `PageCache` stays at 4 MiB
//!   (`1,024` blocks, matching the CI baseline) or 8 MiB (`2,048` blocks) when
//!   `reclaimable_free >= 256 MiB`; `ProgramCache` uses `(8, 16 MiB)` or
//!   `(8, 32 MiB)` when `reclaimable_free >= 192 MiB` (fitting 26 MiB `assuit`).
//! - **Desktop / server hosts (`total_ram_bytes >= 3 GiB`, e.g. 32 GiB x17)**:
//!   `PageCache` scales up to `64 MiB` (`16,384` blocks) and `ProgramCache` scales
//!   to `(64, min(reclaimable_free / 16, 128 MiB))`.
//!   NOTE: `sex-rt::BoundedAllocator::dealloc()` does not decommit frames back to
//!   `program_frames`, and `service_memory::hole()` is currently `DENIM_PD`-only.
//!   Once Seam 8 Slice 2 enables `service_memory::hole()` for `FILES_PD`, the
//!   large-host `PageCache` ceiling can safely unlock 2 GiB without trapping RAM.
//! - **Monotonic pressure policy**:
//!   - `pressure == 0`: normal elastic ceiling.
//!   - `pressure == 1` (`LOW`): `min(pressure_floor, normal_ceiling)` (never raises).
//!   - `pressure >= 2` (`CRITICAL`): `0` (evict all clean entries; retain dirty).

use core::sync::atomic::{AtomicU64, Ordering};

#[allow(dead_code)]
pub const KIB: u64 = 1024;
pub const MIB: u64 = 1024 * 1024;
pub const GIB: u64 = 1024 * 1024 * 1024;

/// Host RAM classification threshold: VMs `<= 2 GiB` (which report ~1.8 GiB
/// usable) stay safely in the QEMU tier; `>= 3 GiB` hosts enter the large tier.
pub const LARGE_HOST_MIN_RAM_BYTES: u64 = 3 * GIB;

/// Filesystem block size (4 KiB).
pub const PAGE_CACHE_BLOCK_SIZE: usize = 4096;

/// Safe `LOW` pressure floor for `PageCache` (`1,024` blocks = 4 MiB).
pub const PAGE_CACHE_PRESSURE_FLOOR_BLOCKS: usize = 1024;

/// QEMU tier `PageCache` caps: 4 MiB baseline, 8 MiB when `reclaimable_free >= 256 MiB`.
pub const PAGE_CACHE_QEMU_BASE_BLOCKS: usize = 1024;
pub const PAGE_CACHE_QEMU_HIGH_BLOCKS: usize = 2048;
pub const PAGE_CACHE_QEMU_HIGH_FREE_MIN: u64 = 256 * MIB;

/// Large-host (`>= 3 GiB`) `PageCache` cap on non-decommitting `BoundedAllocator`:
/// 64 MiB (`16,384` blocks). Seam 8 Slice 2 (`service_memory::hole()` for `FILES_PD`)
/// will unlock up to 2 GiB safely.
pub const PAGE_CACHE_LARGE_MAX_BLOCKS: usize = 16_384;

/// Initial demand-growth step for elastic `PageCache` (4 MiB = `1,024` blocks).
pub const PAGE_CACHE_INITIAL_ELASTIC_BLOCKS: usize = 1024;

/// Safe `LOW` pressure floor for `ProgramCache` (`8` slots, 16 MiB).
pub const PROGRAM_CACHE_FLOOR_SLOTS: usize = 8;
pub const PROGRAM_CACHE_FLOOR_BYTES: usize = 16 * 1024 * 1024;

/// QEMU tier `ProgramCache` caps: `(8, 16 MiB)` or `(8, 32 MiB)` when
/// `reclaimable_free >= 192 MiB` (fits 26 MiB `assuit`).
pub const PROGRAM_CACHE_QEMU_SLOTS: usize = 8;
pub const PROGRAM_CACHE_QEMU_BASE_BYTES: usize = 16 * 1024 * 1024;
pub const PROGRAM_CACHE_QEMU_HIGH_BYTES: usize = 32 * 1024 * 1024;
pub const PROGRAM_CACHE_QEMU_HIGH_FREE_MIN: u64 = 192 * MIB;

/// Large-host (`>= 3 GiB`) `ProgramCache` cap: `(64, min(reclaimable_free / 16, 128 MiB))`.
pub const PROGRAM_CACHE_LARGE_SLOTS: usize = 64;
pub const PROGRAM_CACHE_LARGE_MAX_BYTES: usize = 128 * 1024 * 1024;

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
    /// Most recent pressure level observed (`0` = normal, `1` = low, `>= 2` = critical).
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

/// Computes the normal (`pressure == 0`) elastic `PageCache` ceiling (in 4 KiB blocks),
/// counting `self_cache_bytes` as reclaimable free RAM to prevent self-eviction.
const fn page_cache_normal_ceiling(
    total_ram_bytes: u64,
    free_ram_bytes: u64,
    self_cache_bytes: u64,
) -> usize {
    if total_ram_bytes == 0 {
        return 0;
    }
    let safe_max_blocks = match (usize::MAX / PAGE_CACHE_BLOCK_SIZE) / 2 {
        n if n < PAGE_CACHE_LARGE_MAX_BLOCKS => n,
        _ => PAGE_CACHE_LARGE_MAX_BLOCKS,
    };
    let reclaimable_free = free_ram_bytes.saturating_add(self_cache_bytes);
    let effective_free = if reclaimable_free < total_ram_bytes {
        reclaimable_free
    } else {
        total_ram_bytes
    };

    let target_blocks = if total_ram_bytes < LARGE_HOST_MIN_RAM_BYTES {
        let qemu_cap = if effective_free >= PAGE_CACHE_QEMU_HIGH_FREE_MIN {
            PAGE_CACHE_QEMU_HIGH_BLOCKS
        } else {
            PAGE_CACHE_QEMU_BASE_BLOCKS
        };
        let quarter_blocks = ((effective_free / 4) / (PAGE_CACHE_BLOCK_SIZE as u64)) as usize;
        if quarter_blocks < qemu_cap {
            quarter_blocks
        } else {
            qemu_cap
        }
    } else {
        // Share RAM cleanly with ProgramCache (`1/8` PageCache + `1/16` ProgramCache <= `3/16` free).
        let share_bytes = effective_free / 8;
        let large_cap_bytes = (safe_max_blocks as u64) * (PAGE_CACHE_BLOCK_SIZE as u64);
        let bounded_bytes = if share_bytes < large_cap_bytes {
            share_bytes
        } else {
            large_cap_bytes
        };
        (bounded_bytes / (PAGE_CACHE_BLOCK_SIZE as u64)) as usize
    };

    floor_power_of_two(if target_blocks > safe_max_blocks {
        safe_max_blocks
    } else {
        target_blocks
    })
}

/// Computes the elastic `PageCache` ceiling (in 4 KiB blocks), accounting for
/// `self_cache_bytes` already held by this cache.
pub const fn page_cache_ceiling_with_self(
    total_ram_bytes: u64,
    free_ram_bytes: u64,
    self_cache_bytes: u64,
    pressure: u8,
) -> usize {
    if total_ram_bytes == 0 || pressure >= 2 {
        return 0;
    }
    let normal = page_cache_normal_ceiling(total_ram_bytes, free_ram_bytes, self_cache_bytes);
    if pressure == 1 {
        let floor = if PAGE_CACHE_PRESSURE_FLOOR_BLOCKS < normal {
            PAGE_CACHE_PRESSURE_FLOOR_BLOCKS
        } else {
            normal
        };
        return floor_power_of_two(floor);
    }
    normal
}

/// Computes the elastic `PageCache` ceiling (in 4 KiB blocks).
///
/// - `pressure >= 2` (`CRITICAL`): `0` blocks (evict all clean blocks; retain dirty).
/// - `pressure == 1` (`LOW`): `min(1,024 blocks, normal_ceiling)` (monotonic clamp).
/// - `total_ram_bytes < 3 GiB` (QEMU): `4 MiB` (`1,024` blocks) or `8 MiB` (`2,048` blocks).
/// - `total_ram_bytes >= 3 GiB` (x17): up to `64 MiB` (`16,384` blocks).
pub const fn page_cache_ceiling(
    total_ram_bytes: u64,
    free_ram_bytes: u64,
    pressure: u8,
) -> usize {
    page_cache_ceiling_with_self(total_ram_bytes, free_ram_bytes, 0, pressure)
}

/// Computes the normal (`pressure == 0`) elastic `ProgramCache` `(max_slots, max_bytes)`,
/// counting `self_cache_bytes` as reclaimable free RAM.
const fn program_cache_normal_ceiling(
    total_ram_bytes: u64,
    free_ram_bytes: u64,
    self_cache_bytes: u64,
) -> (usize, usize) {
    if total_ram_bytes == 0 {
        return (0, 0);
    }
    let safe_max_bytes = if usize::MAX < PROGRAM_CACHE_LARGE_MAX_BYTES {
        usize::MAX
    } else {
        PROGRAM_CACHE_LARGE_MAX_BYTES
    };
    let reclaimable_free = free_ram_bytes.saturating_add(self_cache_bytes);
    let effective_free = if reclaimable_free < total_ram_bytes {
        reclaimable_free
    } else {
        total_ram_bytes
    };

    let (slots, cap_bytes) = if total_ram_bytes < LARGE_HOST_MIN_RAM_BYTES {
        let qemu_bytes = if effective_free >= PROGRAM_CACHE_QEMU_HIGH_FREE_MIN {
            PROGRAM_CACHE_QEMU_HIGH_BYTES as u64
        } else {
            PROGRAM_CACHE_QEMU_BASE_BYTES as u64
        };
        let quarter = effective_free / 4;
        let bounded = if quarter < qemu_bytes {
            quarter
        } else {
            qemu_bytes
        };
        (PROGRAM_CACHE_QEMU_SLOTS, bounded as usize)
    } else {
        let share = effective_free / 16;
        let max_u64 = safe_max_bytes as u64;
        let bounded = if share < max_u64 { share } else { max_u64 };
        (PROGRAM_CACHE_LARGE_SLOTS, bounded as usize)
    };

    let aligned = cap_bytes & !(PAGE_CACHE_BLOCK_SIZE - 1);
    if aligned == 0 {
        (0, 0)
    } else {
        (slots, aligned)
    }
}

/// Computes the elastic `ProgramCache` ceiling `(max_slots, max_bytes)`, accounting
/// for `self_cache_bytes` already held by this cache.
pub const fn program_cache_ceiling_with_self(
    total_ram_bytes: u64,
    free_ram_bytes: u64,
    self_cache_bytes: u64,
    pressure: u8,
) -> (usize, usize) {
    if total_ram_bytes == 0 || pressure >= 2 {
        return (0, 0);
    }
    let (normal_slots, normal_bytes) =
        program_cache_normal_ceiling(total_ram_bytes, free_ram_bytes, self_cache_bytes);
    if normal_bytes == 0 {
        return (0, 0);
    }
    if pressure == 1 {
        let slots = if PROGRAM_CACHE_FLOOR_SLOTS < normal_slots {
            PROGRAM_CACHE_FLOOR_SLOTS
        } else {
            normal_slots
        };
        let bytes = if PROGRAM_CACHE_FLOOR_BYTES < normal_bytes {
            PROGRAM_CACHE_FLOOR_BYTES
        } else {
            normal_bytes
        };
        return (slots, bytes);
    }
    (normal_slots, normal_bytes)
}

/// Computes the elastic `ProgramCache` ceiling as `(max_slots, max_bytes)`.
///
/// - `pressure >= 2` (`CRITICAL`): `(0, 0)` (clear all cached images).
/// - `pressure == 1` (`LOW`): `min((8, 16 MiB), normal_ceiling)` (monotonic clamp).
/// - `total_ram_bytes < 3 GiB` (QEMU): `(8, 16 MiB)` or `(8, 32 MiB)` when free >= 192 MiB.
/// - `total_ram_bytes >= 3 GiB` (x17): `(64, min(free / 16, 128 MiB))`.
#[allow(dead_code)]
pub const fn program_cache_ceiling(
    total_ram_bytes: u64,
    free_ram_bytes: u64,
    pressure: u8,
) -> (usize, usize) {
    program_cache_ceiling_with_self(total_ram_bytes, free_ram_bytes, 0, pressure)
}

/// Computes joint `(page_blocks, (prog_slots, prog_bytes))` ceilings so both caches
/// explicitly share the combined budget (`<= 1/4` of reclaimable free RAM) without
/// overlapping claims.
#[allow(dead_code)]
pub const fn shared_cache_ceilings(
    total_ram_bytes: u64,
    free_ram_bytes: u64,
    page_self_bytes: u64,
    prog_self_bytes: u64,
    pressure: u8,
) -> (usize, (usize, usize)) {
    let total_self = page_self_bytes.saturating_add(prog_self_bytes);
    let reclaimable = free_ram_bytes.saturating_add(total_self);
    let effective_free = if reclaimable < total_ram_bytes {
        reclaimable
    } else {
        total_ram_bytes
    };
    let page_blocks =
        page_cache_ceiling_with_self(total_ram_bytes, free_ram_bytes, page_self_bytes, pressure);
    let (mut prog_slots, mut prog_bytes) =
        program_cache_ceiling_with_self(total_ram_bytes, free_ram_bytes, prog_self_bytes, pressure);
    let page_bytes = (page_blocks as u64).saturating_mul(PAGE_CACHE_BLOCK_SIZE as u64);
    let combined_budget = effective_free / 4;
    if page_bytes.saturating_add(prog_bytes as u64) > combined_budget {
        let remaining = combined_budget.saturating_sub(page_bytes) as usize;
        let aligned = remaining & !(PAGE_CACHE_BLOCK_SIZE - 1);
        if aligned < prog_bytes {
            prog_bytes = aligned;
            if prog_bytes == 0 {
                prog_slots = 0;
            }
        }
    }
    (page_blocks, (prog_slots, prog_bytes))
}

/// Returns true only when `current_bytes` exceeds `ceiling_bytes + ceiling_bytes / 4`,
/// avoiding grow-then-shrink thrash when `pressure == 0`.
#[inline]
pub const fn exceeds_shrink_hysteresis(
    current_bytes: usize,
    ceiling_bytes: usize,
    pressure: u8,
) -> bool {
    if pressure > 0 {
        return current_bytes > ceiling_bytes;
    }
    let threshold = ceiling_bytes.saturating_add(ceiling_bytes / 4);
    current_bytes > threshold
}

static PEAK_TOTAL_RAM_BYTES: AtomicU64 = AtomicU64::new(0);

/// Queries live SexOS system RAM and memory pressure via `sex_pdx::system_stats` and
/// `sex_pdx::program_memory`. Returns `None` on host builds where no kernel exists.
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
