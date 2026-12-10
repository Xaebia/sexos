// SPDX-License-Identifier: GPL-3.0-only
//! Denim `AggressiveIdle` cold-page hinting for `sex-acquire`.
//!
//! In SexOS Server Edition (`/system/server.toml`), `sex-acquire` runs with:
//! `denim_policy = "aggressive-idle"` (sweep cold pages after 2 idle poll passes).
//! Between Torznab/RSS poll cycles when no torrents are actively transferring, cold
//! metadata slabs (indexer result caches, seen RSS feed keys, completed library index,
//! blocklist archive) can be compressed 3:1–5:1 in RAM by `servers/denim` with
//! sub-2ms fault-in wakeup.

use alloc::vec::Vec;
use sex_torrent::Millis;

/// 4 KiB page size used by `servers/denim`.
pub const PAGE_SIZE: usize = 4096;

/// Declarative Denim memory compression profile (matches `/system/server.toml`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DenimPolicy {
    Pinned,
    Standard,
    AggressiveIdle,
    DeepFreeze,
}

/// Logical cold-data slab inside `sex-acquire` that can be packed by `servers/denim`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ColdRegionKind {
    IndexerCache,
    SeenFeedKeys,
    CompletedLibraryIndex,
    ReleaseHistory,
    BlocklistArchive,
}

/// Accounting for one cold-page region exposed to `servers/denim`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ColdRegion {
    pub kind: ColdRegionKind,
    pub bytes: usize,
    pub pages_4k: usize,
    pub last_touched_ms: Millis,
}

impl ColdRegion {
    pub const fn new(kind: ColdRegionKind, bytes: usize, last_touched_ms: Millis) -> Self {
        let pages_4k = if bytes == 0 {
            0
        } else {
            (bytes + PAGE_SIZE - 1) / PAGE_SIZE
        };
        Self {
            kind,
            bytes,
            pages_4k,
            last_touched_ms,
        }
    }
}

/// Hint emitted on each poll cycle to `servers/denim` / `sex-ops` telemetry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DenimHint {
    /// Engine is actively transferring or searching; keep working set hot.
    StayHot,
    /// Engine has been idle for `idle_cycles` passes; suggest packing cold slabs.
    SweepColdPages {
        policy: DenimPolicy,
        idle_cycles: u32,
        total_reclaimable_pages: usize,
        cold_regions: Vec<ColdRegion>,
    },
}

/// Telemetry counters for `sex-ops` Dashboard Workspace.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DenimIdleStats {
    pub idle_cycles: u32,
    pub sweeps_suggested: u64,
    pub total_pages_hinted: u64,
    pub wakeups_from_idle: u64,
    pub last_activity_ms: Millis,
    pub last_sweep_ms: Option<Millis>,
}

/// Tracks engine idle cycles and identifies cold metadata regions for Denim compression.
#[derive(Clone, Debug)]
pub struct DenimIdleTracker {
    policy: DenimPolicy,
    /// Number of consecutive idle poll passes before emitting `SweepColdPages` (default 2).
    sweep_threshold_cycles: u32,
    /// Minimum age (ms) since a region was last touched to consider it cold.
    cold_age_ms: u64,
    currently_idle: bool,
    regions: Vec<ColdRegion>,
    stats: DenimIdleStats,
}

impl DenimIdleTracker {
    /// Creates an `AggressiveIdle` tracker configured to sweep after 2 idle poll passes.
    pub fn aggressive_idle() -> Self {
        Self {
            policy: DenimPolicy::AggressiveIdle,
            sweep_threshold_cycles: 2,
            cold_age_ms: 60_000,
            currently_idle: false,
            regions: Vec::new(),
            stats: DenimIdleStats::default(),
        }
    }

    pub fn with_policy(policy: DenimPolicy, sweep_threshold_cycles: u32, cold_age_ms: u64) -> Self {
        Self {
            policy,
            sweep_threshold_cycles: sweep_threshold_cycles.max(1),
            cold_age_ms,
            currently_idle: false,
            regions: Vec::new(),
            stats: DenimIdleStats::default(),
        }
    }

    pub fn policy(&self) -> DenimPolicy {
        self.policy
    }

    pub fn stats(&self) -> DenimIdleStats {
        self.stats
    }

    /// Updates or registers a cold region's byte footprint and last-touched timestamp.
    pub fn record_region(&mut self, kind: ColdRegionKind, bytes: usize, now: Millis) {
        let updated = ColdRegion::new(kind, bytes, now);
        if let Some(existing) = self.regions.iter_mut().find(|r| r.kind == kind) {
            *existing = updated;
        } else {
            self.regions.push(updated);
        }
    }

    /// Updates a region's byte footprint without marking it freshly hot.
    pub fn update_region_size(&mut self, kind: ColdRegionKind, bytes: usize) {
        if let Some(existing) = self.regions.iter_mut().find(|r| r.kind == kind) {
            let touched = existing.last_touched_ms;
            *existing = ColdRegion::new(kind, bytes, touched);
        }
    }

    /// Evaluates one engine poll cycle and returns the [`DenimHint`] for `servers/denim`.
    pub fn on_poll_cycle(
        &mut self,
        now: Millis,
        active_torrents: usize,
        pending_jobs: usize,
    ) -> DenimHint {
        if self.policy == DenimPolicy::Pinned {
            self.stats.idle_cycles = 0;
            return DenimHint::StayHot;
        }

        let busy = active_torrents > 0 || pending_jobs > 0;
        if busy {
            if self.currently_idle {
                self.stats.wakeups_from_idle = self.stats.wakeups_from_idle.saturating_add(1);
                self.currently_idle = false;
            }
            self.stats.idle_cycles = 0;
            self.stats.last_activity_ms = now;
            return DenimHint::StayHot;
        }

        self.stats.idle_cycles = self.stats.idle_cycles.saturating_add(1);
        if self.stats.idle_cycles < self.sweep_threshold_cycles {
            return DenimHint::StayHot;
        }

        let cold_regions: Vec<ColdRegion> = self
            .regions
            .iter()
            .copied()
            .filter(|r| r.pages_4k > 0 && now.saturating_sub(r.last_touched_ms) >= self.cold_age_ms)
            .collect();
        let total_reclaimable_pages: usize = cold_regions.iter().map(|r| r.pages_4k).sum();

        self.currently_idle = true;
        self.stats.sweeps_suggested = self.stats.sweeps_suggested.saturating_add(1);
        self.stats.total_pages_hinted = self
            .stats
            .total_pages_hinted
            .saturating_add(total_reclaimable_pages as u64);
        self.stats.last_sweep_ms = Some(now);

        DenimHint::SweepColdPages {
            policy: self.policy,
            idle_cycles: self.stats.idle_cycles,
            total_reclaimable_pages,
            cold_regions,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aggressive_idle_sweeps_after_two_idle_passes() {
        let mut tracker = DenimIdleTracker::aggressive_idle();
        tracker.record_region(ColdRegionKind::IndexerCache, 64 * 1024, 1_000);
        tracker.record_region(ColdRegionKind::SeenFeedKeys, 16 * 1024, 1_000);

        // Busy cycle stays hot.
        assert_eq!(tracker.on_poll_cycle(10_000, 2, 0), DenimHint::StayHot);
        assert_eq!(tracker.stats().idle_cycles, 0);

        // First idle cycle stays hot (threshold = 2).
        assert_eq!(tracker.on_poll_cycle(70_000, 0, 0), DenimHint::StayHot);
        assert_eq!(tracker.stats().idle_cycles, 1);

        // Second idle cycle emits SweepColdPages with 16 + 4 = 20 4KiB pages.
        match tracker.on_poll_cycle(130_000, 0, 0) {
            DenimHint::SweepColdPages {
                policy,
                idle_cycles,
                total_reclaimable_pages,
                cold_regions,
            } => {
                assert_eq!(policy, DenimPolicy::AggressiveIdle);
                assert_eq!(idle_cycles, 2);
                assert_eq!(total_reclaimable_pages, 20);
                assert_eq!(cold_regions.len(), 2);
            }
            DenimHint::StayHot => panic!("expected SweepColdPages"),
        }

        // Next busy cycle counts as a wakeup from idle.
        assert_eq!(tracker.on_poll_cycle(140_000, 1, 0), DenimHint::StayHot);
        assert_eq!(tracker.stats().wakeups_from_idle, 1);
    }
}
