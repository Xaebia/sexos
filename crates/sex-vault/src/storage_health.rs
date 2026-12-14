// SPDX-License-Identifier: GPL-3.0-only
//! NVMe/SATA SMART Disk Health Evaluator & `SEXFS2` CoW Snapshot Scheduler.
//!
//! Replaces `smartmontools` + `udisks2` + `thermald` + cron snapshot scripts with a
//! deterministic `#![no_std]` evaluator feeding alerts directly into the `sex-ops`
//! Server Dashboard Workspace.

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

// ---------------------------------------------------------------------------
// NVMe / SATA SMART Health Evaluator
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DriveBus {
    Nvme,
    Sata,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum HealthSeverity {
    Healthy = 0,
    Warning = 1,
    Critical = 2,
}

/// Raw SMART telemetry sample collected from `apps/sexdrive` (`nvme` / `ahci`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SmartSample {
    pub device_id: String,
    pub model: String,
    pub serial: String,
    pub bus: DriveBus,
    /// Composite drive temperature in Celsius.
    pub temperature_c: i16,
    /// NVMe `Percentage Used` or SATA SSD wear indicator (0 = new, 100 = end-of-life).
    pub percentage_used: u8,
    /// NVMe `Available Spare` percentage (100 = full spare pool, 0 = exhausted).
    pub available_spare_pct: u8,
    /// Unrecovered media / data integrity errors.
    pub media_errors: u64,
    /// SATA reallocated sector count (0 on healthy drives).
    pub reallocated_sectors: u64,
    /// Current pending (unstable) sectors waiting for remapping.
    pub pending_sectors: u64,
    /// Offline uncorrectable sector errors.
    pub uncorrectable_errors: u64,
    pub power_on_hours: u64,
    pub unsafe_shutdowns: u64,
    pub sampled_at_ms: u64,
}

/// Threshold policy for classifying SMART metrics into Healthy / Warning / Critical.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SmartThresholds {
    pub temp_warn_c: i16,
    pub temp_crit_c: i16,
    pub wear_warn_pct: u8,
    pub wear_crit_pct: u8,
    pub spare_warn_pct: u8,
    pub spare_crit_pct: u8,
    pub reallocated_warn: u64,
    pub reallocated_crit: u64,
    pub pending_warn: u64,
    pub pending_crit: u64,
}

impl Default for SmartThresholds {
    fn default() -> Self {
        Self {
            temp_warn_c: 55,
            temp_crit_c: 70,
            wear_warn_pct: 80,
            wear_crit_pct: 95,
            spare_warn_pct: 20,
            spare_crit_pct: 10,
            reallocated_warn: 1,
            reallocated_crit: 32,
            pending_warn: 1,
            pending_crit: 16,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HealthAlert {
    pub device_id: String,
    pub severity: HealthSeverity,
    pub metric: &'static str,
    pub message: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DriveHealthReport {
    pub device_id: String,
    pub model: String,
    pub bus: DriveBus,
    pub severity: HealthSeverity,
    pub alerts: Vec<HealthAlert>,
    pub wear_remaining_pct: u8,
    pub power_on_hours: u64,
    pub temperature_c: i16,
}

/// Evaluate a single [`SmartSample`] against [`SmartThresholds`].
pub fn evaluate_smart(sample: &SmartSample, t: &SmartThresholds) -> DriveHealthReport {
    let mut alerts = Vec::new();
    let mut severity = HealthSeverity::Healthy;

    let mut push = |sev: HealthSeverity, metric: &'static str, message: String| {
        if sev > severity {
            severity = sev;
        }
        alerts.push(HealthAlert {
            device_id: sample.device_id.clone(),
            severity: sev,
            metric,
            message,
        });
    };

    if sample.temperature_c >= t.temp_crit_c {
        push(
            HealthSeverity::Critical,
            "temperature_c",
            format!("Drive temperature {}C exceeds critical threshold {}C", sample.temperature_c, t.temp_crit_c),
        );
    } else if sample.temperature_c >= t.temp_warn_c {
        push(
            HealthSeverity::Warning,
            "temperature_c",
            format!("Drive temperature {}C exceeds warning threshold {}C", sample.temperature_c, t.temp_warn_c),
        );
    }

    if sample.percentage_used >= t.wear_crit_pct {
        push(
            HealthSeverity::Critical,
            "percentage_used",
            format!("Drive wear {}% exceeds critical threshold {}%", sample.percentage_used, t.wear_crit_pct),
        );
    } else if sample.percentage_used >= t.wear_warn_pct {
        push(
            HealthSeverity::Warning,
            "percentage_used",
            format!("Drive wear {}% exceeds warning threshold {}%", sample.percentage_used, t.wear_warn_pct),
        );
    }

    if sample.available_spare_pct <= t.spare_crit_pct {
        push(
            HealthSeverity::Critical,
            "available_spare_pct",
            format!("Available spare {}% at/below critical threshold {}%", sample.available_spare_pct, t.spare_crit_pct),
        );
    } else if sample.available_spare_pct <= t.spare_warn_pct {
        push(
            HealthSeverity::Warning,
            "available_spare_pct",
            format!("Available spare {}% at/below warning threshold {}%", sample.available_spare_pct, t.spare_warn_pct),
        );
    }

    if sample.media_errors > 0 {
        push(
            HealthSeverity::Critical,
            "media_errors",
            format!("{} media/data integrity errors detected", sample.media_errors),
        );
    }

    if sample.uncorrectable_errors > 0 {
        push(
            HealthSeverity::Critical,
            "uncorrectable_errors",
            format!("{} uncorrectable sector errors detected", sample.uncorrectable_errors),
        );
    }

    if sample.reallocated_sectors >= t.reallocated_crit {
        push(
            HealthSeverity::Critical,
            "reallocated_sectors",
            format!("{} reallocated sectors (>= critical {})", sample.reallocated_sectors, t.reallocated_crit),
        );
    } else if sample.reallocated_sectors >= t.reallocated_warn {
        push(
            HealthSeverity::Warning,
            "reallocated_sectors",
            format!("{} reallocated sectors (>= warning {})", sample.reallocated_sectors, t.reallocated_warn),
        );
    }

    if sample.pending_sectors >= t.pending_crit {
        push(
            HealthSeverity::Critical,
            "pending_sectors",
            format!("{} pending sectors (>= critical {})", sample.pending_sectors, t.pending_crit),
        );
    } else if sample.pending_sectors >= t.pending_warn {
        push(
            HealthSeverity::Warning,
            "pending_sectors",
            format!("{} pending sectors (>= warning {})", sample.pending_sectors, t.pending_warn),
        );
    }

    DriveHealthReport {
        device_id: sample.device_id.clone(),
        model: sample.model.clone(),
        bus: sample.bus,
        severity,
        alerts,
        wear_remaining_pct: 100u8.saturating_sub(sample.percentage_used),
        power_on_hours: sample.power_on_hours,
        temperature_c: sample.temperature_c,
    }
}

/// Fleet-level SMART monitor tracking all NVMe/SATA drives on a SexOS server node.
#[derive(Default)]
pub struct SmartMonitor {
    pub thresholds: SmartThresholds,
    latest: BTreeMap<String, DriveHealthReport>,
}

impl SmartMonitor {
    pub fn new(thresholds: SmartThresholds) -> Self {
        Self {
            thresholds,
            latest: BTreeMap::new(),
        }
    }

    pub fn ingest_sample(&mut self, sample: &SmartSample) -> DriveHealthReport {
        let report = evaluate_smart(sample, &self.thresholds);
        self.latest.insert(sample.device_id.clone(), report.clone());
        report
    }

    pub fn fleet_severity(&self) -> HealthSeverity {
        self.latest
            .values()
            .map(|r| r.severity)
            .max()
            .unwrap_or(HealthSeverity::Healthy)
    }

    pub fn all_alerts(&self) -> Vec<&HealthAlert> {
        self.latest
            .values()
            .flat_map(|r| r.alerts.iter())
            .collect()
    }

    pub fn reports(&self) -> Vec<&DriveHealthReport> {
        self.latest.values().collect()
    }
}

// ---------------------------------------------------------------------------
// SEXFS2 CoW Snapshot Retention Scheduler
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SnapshotRecord {
    pub id: u64,
    pub volume: String,
    pub label: String,
    /// Snapshot creation timestamp in Unix seconds.
    pub created_at_secs: u64,
    /// `SEXFS2` B+tree superblock root generation number.
    pub root_gen: u64,
    /// Unique blocks estimated to be reclaimed if this snapshot is dropped.
    pub unique_blocks: u64,
    /// Pinned snapshots (e.g. pre-OTA upgrade checkpoints) are never pruned.
    pub pinned: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RetentionPolicy {
    pub keep_hourly: usize,
    pub keep_daily: usize,
    pub keep_weekly: usize,
    /// Interval between automatic snapshots in seconds (default 3600 = 1 hour).
    pub snapshot_interval_secs: u64,
}

impl Default for RetentionPolicy {
    fn default() -> Self {
        Self {
            keep_hourly: 24,
            keep_daily: 7,
            keep_weekly: 4,
            snapshot_interval_secs: 3_600,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PrunePlan {
    pub keep: Vec<u64>,
    pub prune: Vec<u64>,
    pub reclaimed_estimate_blocks: u64,
}

/// Retention-aware `SEXFS2` CoW snapshot scheduler (hourly / daily / weekly pruning).
pub struct SnapshotScheduler {
    pub policy: RetentionPolicy,
    snapshots: Vec<SnapshotRecord>,
    next_id: u64,
}

impl SnapshotScheduler {
    pub fn new(policy: RetentionPolicy) -> Self {
        Self {
            policy,
            snapshots: Vec::new(),
            next_id: 0,
        }
    }

    pub fn snapshots(&self) -> &[SnapshotRecord] {
        &self.snapshots
    }

    pub fn record_snapshot(
        &mut self,
        volume: &str,
        label: &str,
        created_at_secs: u64,
        root_gen: u64,
        unique_blocks: u64,
        pinned: bool,
    ) -> u64 {
        self.next_id += 1;
        let id = self.next_id;
        self.snapshots.push(SnapshotRecord {
            id,
            volume: String::from(volume),
            label: String::from(label),
            created_at_secs,
            root_gen,
            unique_blocks,
            pinned,
        });
        id
    }

    /// Returns `true` if `volume` has no snapshot yet or the newest is older than `snapshot_interval_secs`.
    pub fn should_take_snapshot(&self, volume: &str, now_secs: u64) -> bool {
        let newest = self
            .snapshots
            .iter()
            .filter(|s| s.volume == volume)
            .map(|s| s.created_at_secs)
            .max();
        match newest {
            None => true,
            Some(ts) => now_secs.saturating_sub(ts) >= self.policy.snapshot_interval_secs,
        }
    }

    /// Compute which snapshots to keep vs. prune for `volume` according to hourly/daily/weekly tiers.
    ///
    /// Within each bucket (hour = `ts / 3600`, day = `ts / 86400`, week = `ts / 604800`),
    /// the newest snapshot in that bucket is selected, up to `keep_hourly`, `keep_daily`,
    /// and `keep_weekly` distinct buckets. All `pinned` snapshots are always kept.
    pub fn plan_prune(&self, volume: &str) -> PrunePlan {
        let mut vol_snaps: Vec<&SnapshotRecord> = self
            .snapshots
            .iter()
            .filter(|s| s.volume == volume)
            .collect();
        // Sort newest-first so the first snapshot encountered in each time bucket is the newest.
        vol_snaps.sort_by(|a, b| {
            b.created_at_secs
                .cmp(&a.created_at_secs)
                .then_with(|| b.id.cmp(&a.id))
        });

        let mut kept_ids: Vec<u64> = Vec::new();
        let mut mark_keep = |id: u64| {
            if !kept_ids.contains(&id) {
                kept_ids.push(id);
            }
        };

        // Always keep pinned snapshots.
        for s in &vol_snaps {
            if s.pinned {
                mark_keep(s.id);
            }
        }

        // Helper: select newest snapshot per `bucket_secs` bucket, up to `limit` buckets.
        let select_tier = |bucket_secs: u64, limit: usize, kept: &mut Vec<u64>| {
            if limit == 0 {
                return;
            }
            let mut seen_buckets: Vec<u64> = Vec::new();
            for s in &vol_snaps {
                let b = s.created_at_secs / bucket_secs;
                if !seen_buckets.contains(&b) {
                    seen_buckets.push(b);
                    if !kept.contains(&s.id) {
                        kept.push(s.id);
                    }
                    if seen_buckets.len() >= limit {
                        break;
                    }
                }
            }
        };

        select_tier(3_600, self.policy.keep_hourly, &mut kept_ids);
        select_tier(86_400, self.policy.keep_daily, &mut kept_ids);
        select_tier(604_800, self.policy.keep_weekly, &mut kept_ids);

        kept_ids.sort_unstable();
        let mut prune = Vec::new();
        let mut reclaimed = 0u64;
        for s in &vol_snaps {
            if !kept_ids.contains(&s.id) {
                prune.push(s.id);
                reclaimed = reclaimed.saturating_add(s.unique_blocks);
            }
        }
        prune.sort_unstable();

        PrunePlan {
            keep: kept_ids,
            prune,
            reclaimed_estimate_blocks: reclaimed,
        }
    }

    /// Execute the prune plan for `volume`, removing pruned snapshot records from the scheduler.
    pub fn apply_prune(&mut self, volume: &str) -> PrunePlan {
        let plan = self.plan_prune(volume);
        self.snapshots
            .retain(|s| s.volume != volume || !plan.prune.contains(&s.id));
        plan
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smart_pending_and_uncorrectable_sectors() {
        let sample = SmartSample {
            device_id: String::from("sdb"),
            model: String::from("WD Red Plus 12TB"),
            serial: String::from("WD-999"),
            bus: DriveBus::Sata,
            temperature_c: 40,
            percentage_used: 0,
            available_spare_pct: 100,
            media_errors: 0,
            reallocated_sectors: 0,
            pending_sectors: 3,
            uncorrectable_errors: 1,
            power_on_hours: 5_000,
            unsafe_shutdowns: 0,
            sampled_at_ms: 1,
        };
        let rep = evaluate_smart(&sample, &SmartThresholds::default());
        assert_eq!(rep.severity, HealthSeverity::Critical);
        assert_eq!(rep.alerts.len(), 2);
        assert!(rep.alerts.iter().any(|a| a.metric == "pending_sectors" && a.severity == HealthSeverity::Warning));
        assert!(rep.alerts.iter().any(|a| a.metric == "uncorrectable_errors" && a.severity == HealthSeverity::Critical));
    }

    #[test]
    fn snapshot_prune_isolates_volumes() {
        let mut sched = SnapshotScheduler::new(RetentionPolicy {
            keep_hourly: 1,
            keep_daily: 0,
            keep_weekly: 0,
            snapshot_interval_secs: 3600,
        });
        sched.record_snapshot("vol_a", "a1", 10_000, 1, 10, false);
        sched.record_snapshot("vol_a", "a2", 20_000, 2, 20, false);
        sched.record_snapshot("vol_b", "b1", 10_000, 1, 50, false);

        let plan = sched.apply_prune("vol_a");
        assert_eq!(plan.prune.len(), 1);
        assert_eq!(plan.keep.len(), 1);
        // vol_b is untouched.
        assert_eq!(sched.snapshots().iter().filter(|s| s.volume == "vol_b").count(), 1);
    }
}
