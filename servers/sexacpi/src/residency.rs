// SPDX-License-Identifier: GPL-3.0-only
//! Ring-3 C-State Residency, Idle-Length History, and Sensor Telemetry Tracker.
//!
//! Evicted from `kernel/src/hal/acpi.rs` (Kintsugi Seam 4 Slice 1) so the kernel
//! keeps only minimal ring-0 hardware mechanism (MWAIT entry, privileged RDMSR
//! readout, fixed FADT power/reset/SCI), while SMT physical-core deduplication,
//! multi-window residency deltas, per-core C7 delta banks, idle-length outlier
//! history, and rolling sensor history live and run in ring-3 `sexacpi`.
//!
//! Zero-heap, `#![no_std]`-compatible, and standalone host-testable:
//! `rustc --edition=2021 --test -C overflow-checks=on servers/sexacpi/src/residency.rs`.

/// Maximum logical cores tracked for per-core residency & C7 delta banks.
pub const MAX_CORES: usize = 64;
/// Maximum ACPI `_CST` MWAIT states tracked (mirrors `sex_idle::MAX`).
pub const MAX_CSTATES: usize = 6;
/// Number of recent idle-interval samples kept for outlier-filtered prediction.
pub const IDLE_HISTORY_SAMPLES: usize = 8;
/// Ring buffer depth for timestamped sensor history.
pub const SENSOR_HISTORY_CAP: usize = 32;
/// Minimum interval (ticks / ms) between periodic residency summary emissions.
pub const SUMMARY_INTERVAL_MS: u64 = 30_000;

/// One logical CPU's core-scoped C-state residency MSR reading (0x3FC/0x3FD/0x3FE).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CoreResidencySample {
    pub core_id: u32,
    pub phys_core_id: u32,
    pub c3: u64,
    pub c6: u64,
    pub c7: u64,
}

/// SMT-deduplicated physical-core C-state residency totals.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PhysicalAggregate {
    pub active_phys_cores: u32,
    pub core_c3: u64,
    pub core_c6: u64,
    pub core_c7: u64,
}

/// Deduplicates SMT siblings that share a `phys_core_id` by taking the per-state
/// maximum (core residency MSRs are shared across hyperthreads) and sums across
/// unique active physical cores using saturating arithmetic.
pub fn aggregate_physical_cores(samples: &[CoreResidencySample]) -> PhysicalAggregate {
    let mut phys_ids = [u32::MAX; MAX_CORES];
    let mut phys_vals = [[0u64; 3]; MAX_CORES];
    let mut n_phys = 0usize;

    for s in samples.iter().take(MAX_CORES) {
        if (s.c3 | s.c6 | s.c7) == 0 {
            continue;
        }
        let p = if s.phys_core_id == u32::MAX { s.core_id } else { s.phys_core_id };
        if let Some(idx) = phys_ids[..n_phys].iter().position(|&id| id == p) {
            phys_vals[idx][0] = phys_vals[idx][0].max(s.c3);
            phys_vals[idx][1] = phys_vals[idx][1].max(s.c6);
            phys_vals[idx][2] = phys_vals[idx][2].max(s.c7);
        } else if n_phys < MAX_CORES {
            phys_ids[n_phys] = p;
            phys_vals[n_phys] = [s.c3, s.c6, s.c7];
            n_phys += 1;
        }
    }

    let mut out = PhysicalAggregate {
        active_phys_cores: n_phys as u32,
        core_c3: 0,
        core_c6: 0,
        core_c7: 0,
    };
    for v in &phys_vals[..n_phys] {
        out.core_c3 = out.core_c3.saturating_add(v[0]);
        out.core_c6 = out.core_c6.saturating_add(v[1]);
        out.core_c7 = out.core_c7.saturating_add(v[2]);
    }
    out
}

/// Full core + package C-state residency snapshot at a monotonic timestamp (`tick_ms`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResidencySnapshot {
    pub tick_ms: u64,
    pub cores: u32,
    pub online_cores: usize,
    pub core_c3: u64,
    pub core_c6: u64,
    pub core_c7: u64,
    pub pkg_c2: u64,
    pub pkg_c3: u64,
    pub pkg_c6: u64,
    pub pkg_c8: u64,
    pub pkg_c10: u64,
    pub per_core_c7: [u64; MAX_CORES],
}

impl Default for ResidencySnapshot {
    fn default() -> Self {
        Self {
            tick_ms: 0,
            cores: 0,
            online_cores: 0,
            core_c3: 0,
            core_c6: 0,
            core_c7: 0,
            pkg_c2: 0,
            pkg_c3: 0,
            pkg_c6: 0,
            pkg_c8: 0,
            pkg_c10: 0,
            per_core_c7: [0; MAX_CORES],
        }
    }
}

impl ResidencySnapshot {
    /// Builds a snapshot from raw per-core samples plus package residency counters.
    pub fn from_samples(
        tick_ms: u64,
        samples: &[CoreResidencySample],
        pkg: [u64; 5],
    ) -> Self {
        let agg = aggregate_physical_cores(samples);
        let online = samples.len().min(MAX_CORES);
        let mut per_core_c7 = [0u64; MAX_CORES];
        for (i, s) in samples.iter().take(online).enumerate() {
            per_core_c7[i] = s.c7;
        }
        Self {
            tick_ms,
            cores: agg.active_phys_cores,
            online_cores: online,
            core_c3: agg.core_c3,
            core_c6: agg.core_c6,
            core_c7: agg.core_c7,
            pkg_c2: pkg[0],
            pkg_c3: pkg[1],
            pkg_c6: pkg[2],
            pkg_c8: pkg[3],
            pkg_c10: pkg[4],
            per_core_c7,
        }
    }
}

/// Saturating delta between two consecutive [`ResidencySnapshot`] readings.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResidencyDelta {
    pub dt_ms: u64,
    pub d_core_c3: u64,
    pub d_core_c6: u64,
    pub d_core_c7: u64,
    pub d_pkg_c2: u64,
    pub d_pkg_c3: u64,
    pub d_pkg_c6: u64,
    pub d_pkg_c8: u64,
    pub d_pkg_c10: u64,
    pub online_cores: usize,
    pub d_per_core_c7: [u64; MAX_CORES],
}

impl ResidencyDelta {
    /// Returns an 8-core bank of per-core C7 deltas (bank 0 = c0..c7, bank 1 = c8..c15).
    pub fn c7_bank(&self, bank: usize) -> [u64; 8] {
        let mut out = [0u64; 8];
        let base = bank.saturating_mul(8);
        for (i, slot) in out.iter_mut().enumerate() {
            if let Some(&v) = self.d_per_core_c7.get(base + i) {
                *slot = v;
            }
        }
        out
    }

    /// Deepest package C-state that accumulated non-zero residency during this window.
    pub fn deepest_pkg_state(&self) -> u8 {
        if self.d_pkg_c10 > 0 {
            10
        } else if self.d_pkg_c8 > 0 {
            8
        } else if self.d_pkg_c6 > 0 {
            6
        } else if self.d_pkg_c3 > 0 {
            3
        } else if self.d_pkg_c2 > 0 {
            2
        } else {
            0
        }
    }
}

/// Stateful ring-3 residency delta tracker (evicted from kernel `PREV_RESIDENCY` / `PREV_CORE_C7`).
pub struct ResidencyTracker {
    prev: Option<ResidencySnapshot>,
    samples_recorded: u64,
}

impl ResidencyTracker {
    pub const fn new() -> Self {
        Self {
            prev: None,
            samples_recorded: 0,
        }
    }

    pub fn record(&mut self, cur: ResidencySnapshot) -> Option<ResidencyDelta> {
        self.samples_recorded = self.samples_recorded.saturating_add(1);
        let prev = self.prev.replace(cur)?;
        let mut d_per_core_c7 = [0u64; MAX_CORES];
        let online = cur.online_cores.min(MAX_CORES);
        for i in 0..online {
            d_per_core_c7[i] = cur.per_core_c7[i].saturating_sub(prev.per_core_c7[i]);
        }
        Some(ResidencyDelta {
            dt_ms: cur.tick_ms.saturating_sub(prev.tick_ms),
            d_core_c3: cur.core_c3.saturating_sub(prev.core_c3),
            d_core_c6: cur.core_c6.saturating_sub(prev.core_c6),
            d_core_c7: cur.core_c7.saturating_sub(prev.core_c7),
            d_pkg_c2: cur.pkg_c2.saturating_sub(prev.pkg_c2),
            d_pkg_c3: cur.pkg_c3.saturating_sub(prev.pkg_c3),
            d_pkg_c6: cur.pkg_c6.saturating_sub(prev.pkg_c6),
            d_pkg_c8: cur.pkg_c8.saturating_sub(prev.pkg_c8),
            d_pkg_c10: cur.pkg_c10.saturating_sub(prev.pkg_c10),
            online_cores: online,
            d_per_core_c7,
        })
    }

    pub fn samples_recorded(&self) -> u64 {
        self.samples_recorded
    }
}

/// Recent idle-interval length history with outlier-dropping variance filter
/// (evicted from kernel 64-core `IDLE_HISTORY`).
#[derive(Clone, Copy, Debug)]
pub struct IdleHistory {
    us: [u32; IDLE_HISTORY_SAMPLES],
    at: usize,
    filled: usize,
}

impl IdleHistory {
    pub const fn new() -> Self {
        Self {
            us: [0; IDLE_HISTORY_SAMPLES],
            at: 0,
            filled: 0,
        }
    }

    pub fn record(&mut self, us: u32) {
        self.us[self.at] = us;
        self.at = (self.at + 1) % IDLE_HISTORY_SAMPLES;
        if self.filled < IDLE_HISTORY_SAMPLES {
            self.filled += 1;
        }
    }

    /// Typical recent interval in microseconds when samples cluster tightly;
    /// drops up to 3 longest outliers (menu-governor style).
    pub fn typical_us(&self) -> Option<u32> {
        if self.filled < IDLE_HISTORY_SAMPLES {
            return None;
        }
        let mut limit = u32::MAX;
        for _ in 0..3 {
            let (mut n, mut sum, mut max) = (0u64, 0u64, 0u32);
            for &v in self.us.iter().filter(|v| **v <= limit) {
                n += 1;
                sum += v as u64;
                if v > max {
                    max = v;
                }
            }
            if n < (IDLE_HISTORY_SAMPLES as u64 * 3) / 4 {
                return None;
            }
            let avg = sum / n;
            let var = self
                .us
                .iter()
                .filter(|v| **v <= limit)
                .map(|&v| {
                    let d = v as i64 - avg as i64;
                    (d * d) as u64
                })
                .sum::<u64>()
                / n;
            if var <= 400 || avg.saturating_mul(avg) > 36u64.saturating_mul(var) {
                return Some(avg as u32);
            }
            limit = max.saturating_sub(1);
        }
        None
    }
}

/// One registered firmware `_CST` (or Intel fallback) MWAIT idle state.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CStateDesc {
    pub kind: u8,
    pub latency_us: u16,
    pub hint: u32,
}

impl CStateDesc {
    pub const fn target_residency_us(&self) -> u32 {
        (self.latency_us as u32).saturating_mul(2)
    }
}

/// Ordered inventory of MWAIT C-states that `sexacpi` registered with the kernel.
#[derive(Clone, Copy, Debug)]
pub struct CStateInventory {
    states: [CStateDesc; MAX_CSTATES],
    len: usize,
}

impl CStateInventory {
    pub const fn new() -> Self {
        Self {
            states: [CStateDesc {
                kind: 0,
                latency_us: 0,
                hint: 0,
            }; MAX_CSTATES],
            len: 0,
        }
    }

    pub fn add(&mut self, desc: CStateDesc) -> bool {
        if desc.kind < 2
            || desc.hint > 0xFF
            || self.len >= MAX_CSTATES
            || self.states[..self.len].iter().any(|s| s.hint == desc.hint)
        {
            return false;
        }
        let pos = self.states[..self.len]
            .iter()
            .position(|s| s.latency_us > desc.latency_us)
            .unwrap_or(self.len);
        self.states.copy_within(pos..self.len, pos + 1);
        self.states[pos] = desc;
        self.len += 1;
        true
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn deepest(&self) -> Option<CStateDesc> {
        self.len.checked_sub(1).map(|i| self.states[i])
    }

    /// Recommends the deepest state whose target residency fits `until_us` (capped by
    /// `history.typical_us()`) and whose exit latency fits `latency_limit_us`.
    pub fn recommend(
        &self,
        history: &IdleHistory,
        until_us: u32,
        latency_limit_us: u32,
    ) -> Option<usize> {
        let predicted = history.typical_us().map_or(until_us, |t| t.min(until_us));
        self.states[..self.len]
            .iter()
            .rposition(|s| {
                s.target_residency_us() <= predicted && (s.latency_us as u32) <= latency_limit_us
            })
    }
}

/// One timestamped ring-3 power/thermal sensor reading.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SensorRecord {
    pub tick_ms: u64,
    pub battery_percent: Option<u8>,
    pub charging: bool,
    pub on_ac: Option<bool>,
    pub lid_open: Option<bool>,
    pub hottest_dk: Option<u32>,
    pub critical_dk: Option<u16>,
    pub brightness: Option<u8>,
}

/// Rolling summary computed by [`SensorHistory`] over its ring buffer.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SensorSummary {
    pub samples: u64,
    pub window_ms: u64,
    pub min_temp_dk: Option<u32>,
    pub avg_temp_dk: Option<u32>,
    pub max_temp_dk: Option<u32>,
    pub headroom_dk: Option<i32>,
    pub battery_delta_pct: i16,
    pub ac_transitions: u32,
    pub lid_transitions: u32,
    pub ac_changed: bool,
    pub lid_changed: bool,
}

/// Fixed-capacity ring-3 sensor history buffer (zero heap).
pub struct SensorHistory {
    ring: [SensorRecord; SENSOR_HISTORY_CAP],
    head: usize,
    len: usize,
    total_samples: u64,
    last_ac: Option<bool>,
    last_lid: Option<bool>,
    ac_transitions: u32,
    lid_transitions: u32,
}

impl SensorHistory {
    pub const fn new() -> Self {
        Self {
            ring: [SensorRecord {
                tick_ms: 0,
                battery_percent: None,
                charging: false,
                on_ac: None,
                lid_open: None,
                hottest_dk: None,
                critical_dk: None,
                brightness: None,
            }; SENSOR_HISTORY_CAP],
            head: 0,
            len: 0,
            total_samples: 0,
            last_ac: None,
            last_lid: None,
            ac_transitions: 0,
            lid_transitions: 0,
        }
    }

    pub fn record(&mut self, rec: SensorRecord) -> SensorSummary {
        let ac_changed = match (self.last_ac, rec.on_ac) {
            (Some(a), Some(b)) if a != b => {
                self.ac_transitions = self.ac_transitions.saturating_add(1);
                true
            }
            _ => false,
        };
        let lid_changed = match (self.last_lid, rec.lid_open) {
            (Some(a), Some(b)) if a != b => {
                self.lid_transitions = self.lid_transitions.saturating_add(1);
                true
            }
            _ => false,
        };
        if rec.on_ac.is_some() {
            self.last_ac = rec.on_ac;
        }
        if rec.lid_open.is_some() {
            self.last_lid = rec.lid_open;
        }

        self.ring[self.head] = rec;
        self.head = (self.head + 1) % SENSOR_HISTORY_CAP;
        if self.len < SENSOR_HISTORY_CAP {
            self.len += 1;
        }
        self.total_samples = self.total_samples.saturating_add(1);
        self.summarize(rec, ac_changed, lid_changed)
    }

    fn oldest(&self) -> SensorRecord {
        if self.len < SENSOR_HISTORY_CAP {
            self.ring[0]
        } else {
            self.ring[self.head]
        }
    }

    fn summarize(
        &self,
        latest: SensorRecord,
        ac_changed: bool,
        lid_changed: bool,
    ) -> SensorSummary {
        let oldest = self.oldest();
        let window_ms = latest.tick_ms.saturating_sub(oldest.tick_ms);

        let (mut min_t, mut max_t, mut sum_t, mut n_t) = (u32::MAX, 0u32, 0u64, 0u64);
        let mut first_bat: Option<u8> = None;
        let mut last_bat: Option<u8> = None;

        for idx in 0..self.len {
            let slot = if self.len < SENSOR_HISTORY_CAP {
                idx
            } else {
                (self.head + idx) % SENSOR_HISTORY_CAP
            };
            let r = self.ring[slot];
            if let Some(t) = r.hottest_dk {
                if t < min_t {
                    min_t = t;
                }
                if t > max_t {
                    max_t = t;
                }
                sum_t += t as u64;
                n_t += 1;
            }
            if let Some(b) = r.battery_percent {
                if first_bat.is_none() {
                    first_bat = Some(b);
                }
                last_bat = Some(b);
            }
        }

        let headroom_dk = match (latest.critical_dk, latest.hottest_dk) {
            (Some(c), Some(h)) => Some(c as i32 - h as i32),
            _ => None,
        };
        let battery_delta_pct = match (first_bat, last_bat) {
            (Some(a), Some(b)) => b as i16 - a as i16,
            _ => 0,
        };

        SensorSummary {
            samples: self.total_samples,
            window_ms,
            min_temp_dk: (n_t > 0).then_some(min_t),
            avg_temp_dk: (n_t > 0).then_some((sum_t / n_t) as u32),
            max_temp_dk: (n_t > 0).then_some(max_t),
            headroom_dk,
            battery_delta_pct,
            ac_transitions: self.ac_transitions,
            lid_transitions: self.lid_transitions,
            ac_changed,
            lid_changed,
        }
    }
}

/// Combined ring-3 telemetry engine wired into `servers/sexacpi/src/main.rs`.
pub struct TelemetryEngine {
    pub cstates: CStateInventory,
    pub idle_history: IdleHistory,
    pub residency: ResidencyTracker,
    pub sensors: SensorHistory,
    last_tick_ms: u64,
    last_emit_ms: u64,
    cumulative_idle_us: u64,
}

/// Snapshot returned when [`TelemetryEngine::observe`] decides a summary should be logged.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TelemetryReport {
    pub cstate_count: usize,
    pub deepest_kind: u8,
    pub deepest_latency_us: u16,
    pub recommended_idx: Option<usize>,
    pub typical_interval_us: Option<u32>,
    pub deepest_pkg_state: u8,
    pub c7_bank0_sum: u64,
    pub summary: SensorSummary,
}

impl TelemetryEngine {
    pub const fn new() -> Self {
        Self {
            cstates: CStateInventory::new(),
            idle_history: IdleHistory::new(),
            residency: ResidencyTracker::new(),
            sensors: SensorHistory::new(),
            last_tick_ms: 0,
            last_emit_ms: 0,
            cumulative_idle_us: 0,
        }
    }

    pub fn register_cstate(&mut self, kind: u8, latency_us: u16, hint: u32) -> bool {
        self.cstates.add(CStateDesc {
            kind,
            latency_us,
            hint,
        })
    }

    /// Feeds one periodic ring-3 sensor & poll-interval observation. Returns a
    /// [`TelemetryReport`] on AC/lid transitions or every [`SUMMARY_INTERVAL_MS`].
    pub fn observe(
        &mut self,
        now_ms: u64,
        rec: SensorRecord,
        latency_limit_us: u32,
    ) -> Option<TelemetryReport> {
        let dt_ms = if self.last_tick_ms == 0 {
            0
        } else {
            now_ms.saturating_sub(self.last_tick_ms)
        };
        self.last_tick_ms = now_ms;

        if dt_ms > 0 {
            let dt_us = dt_ms.saturating_mul(1000).min(u32::MAX as u64) as u32;
            self.idle_history.record(dt_us);
            self.cumulative_idle_us = self.cumulative_idle_us.saturating_add(dt_us as u64);
        }

        let sample = [CoreResidencySample {
            core_id: 0,
            phys_core_id: 0,
            c3: 0,
            c6: self.cumulative_idle_us,
            c7: self.cumulative_idle_us,
        }];
        let snap = ResidencySnapshot::from_samples(
            now_ms,
            &sample,
            [0, 0, self.cumulative_idle_us, 0, 0],
        );
        let delta = self.residency.record(snap);
        let summary = self.sensors.record(rec);

        let due = summary.ac_changed
            || summary.lid_changed
            || self.last_emit_ms == 0
            || now_ms.saturating_sub(self.last_emit_ms) >= SUMMARY_INTERVAL_MS;
        if !due {
            return None;
        }
        self.last_emit_ms = now_ms;

        let deepest = self.cstates.deepest();
        let recommended_idx = self.cstates.recommend(
            &self.idle_history,
            dt_ms.saturating_mul(1000).min(u32::MAX as u64) as u32,
            latency_limit_us,
        );
        let (deepest_pkg_state, c7_bank0_sum) = match delta {
            Some(d) => (
                d.deepest_pkg_state(),
                d.c7_bank(0).iter().copied().fold(0u64, u64::saturating_add),
            ),
            None => (0, 0),
        };

        Some(TelemetryReport {
            cstate_count: self.cstates.len(),
            deepest_kind: deepest.map_or(1, |s| s.kind),
            deepest_latency_us: deepest.map_or(1, |s| s.latency_us),
            recommended_idx,
            typical_interval_us: self.idle_history.typical_us(),
            deepest_pkg_state,
            c7_bank0_sum,
            summary: SensorSummary {
                samples: self.residency.samples_recorded(),
                ..summary
            },
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smt_dedup_takes_max_per_physical_core_and_skips_zero_rows() {
        let samples = [
            // Physical core 0: two SMT siblings with slightly different timestamps.
            CoreResidencySample { core_id: 0, phys_core_id: 0, c3: 100, c6: 500, c7: 900 },
            CoreResidencySample { core_id: 1, phys_core_id: 0, c3: 120, c6: 480, c7: 950 },
            // Physical core 1: one active, one zero (never idled yet).
            CoreResidencySample { core_id: 2, phys_core_id: 1, c3: 50, c6: 300, c7: 400 },
            CoreResidencySample { core_id: 3, phys_core_id: 1, c3: 0, c6: 0, c7: 0 },
            // Unknown phys_core_id falls back to core_id.
            CoreResidencySample { core_id: 4, phys_core_id: u32::MAX, c3: 10, c6: 20, c7: 30 },
        ];
        let agg = aggregate_physical_cores(&samples);
        assert_eq!(agg.active_phys_cores, 3);
        assert_eq!(agg.core_c3, 120 + 50 + 10);
        assert_eq!(agg.core_c6, 500 + 300 + 20);
        assert_eq!(agg.core_c7, 950 + 400 + 30);
    }

    #[test]
    fn residency_tracker_computes_saturating_deltas_and_c7_banks() {
        let mut tracker = ResidencyTracker::new();
        let mut s1 = [CoreResidencySample::default(); 10];
        let mut s2 = [CoreResidencySample::default(); 10];
        for i in 0..10 {
            s1[i] = CoreResidencySample {
                core_id: i as u32,
                phys_core_id: (i / 2) as u32,
                c3: 10,
                c6: 100,
                c7: 1000 + i as u64 * 10,
            };
            s2[i] = CoreResidencySample {
                core_id: i as u32,
                phys_core_id: (i / 2) as u32,
                c3: 25,
                c6: 250,
                c7: 1000 + i as u64 * 10 + (i as u64 + 1) * 5,
            };
        }

        let snap1 = ResidencySnapshot::from_samples(1000, &s1, [10, 20, 30, 40, 50]);
        assert!(tracker.record(snap1).is_none());

        let snap2 = ResidencySnapshot::from_samples(1500, &s2, [15, 20, 60, 40, 150]);
        let delta = tracker.record(snap2).expect("second sample yields delta");
        assert_eq!(delta.dt_ms, 500);
        assert_eq!(delta.d_core_c3, 5 * 15);
        assert_eq!(delta.d_core_c6, 5 * 150);
        assert_eq!(delta.d_pkg_c2, 5);
        assert_eq!(delta.d_pkg_c3, 0);
        assert_eq!(delta.d_pkg_c6, 30);
        assert_eq!(delta.d_pkg_c8, 0);
        assert_eq!(delta.d_pkg_c10, 100);
        assert_eq!(delta.deepest_pkg_state(), 10);
        assert_eq!(delta.c7_bank(0), [5, 10, 15, 20, 25, 30, 35, 40]);
        assert_eq!(delta.c7_bank(1), [45, 50, 0, 0, 0, 0, 0, 0]);
        assert_eq!(tracker.samples_recorded(), 2);
    }

    #[test]
    fn residency_tracker_saturates_on_counter_reset() {
        let mut tracker = ResidencyTracker::new();
        let a = ResidencySnapshot {
            tick_ms: 2000,
            core_c6: 500,
            pkg_c8: 900,
            ..Default::default()
        };
        let b = ResidencySnapshot {
            tick_ms: 1500,
            core_c6: 100,
            pkg_c8: 200,
            ..Default::default()
        };
        assert!(tracker.record(a).is_none());
        let d = tracker.record(b).unwrap();
        assert_eq!(d.dt_ms, 0);
        assert_eq!(d.d_core_c6, 0);
        assert_eq!(d.d_pkg_c8, 0);
        assert_eq!(d.deepest_pkg_state(), 0);
    }

    #[test]
    fn idle_history_drops_outliers_and_cstate_inventory_recommends_correctly() {
        let mut inv = CStateInventory::new();
        assert!(inv.add(CStateDesc { kind: 3, latency_us: 230, hint: 0x60 }));
        assert!(inv.add(CStateDesc { kind: 2, latency_us: 85, hint: 0x20 }));
        assert!(inv.add(CStateDesc { kind: 3, latency_us: 200, hint: 0x40 }));
        assert!(!inv.add(CStateDesc { kind: 1, latency_us: 1, hint: 0x00 }));
        assert!(!inv.add(CStateDesc { kind: 2, latency_us: 85, hint: 0x20 }));
        assert_eq!(inv.len(), 3);
        assert_eq!(inv.deepest().unwrap().hint, 0x60);

        let mut h = IdleHistory::new();
        // Seven short ~100 us idles + one long outlier -> typical ~100 us -> HLT (None).
        for v in [100, 102, 98, 101, 950, 99, 100, 103] {
            h.record(v);
        }
        assert_eq!(h.typical_us(), Some(100));
        assert_eq!(inv.recommend(&h, 1000, u32::MAX), None);

        // Steady ~420 us idles -> C8 (latency 200, residency 400) fits; C10 (460) does not.
        for v in [420, 418, 422, 419, 421, 420, 423, 417] {
            h.record(v);
        }
        assert_eq!(inv.recommend(&h, 1000, 500), Some(1));
        // Performance latency cap (100 us) limits recommendation to C6 (index 0).
        assert_eq!(inv.recommend(&h, 1000, 100), Some(0));
    }

    #[test]
    fn sensor_history_tracks_rolling_stats_headroom_and_transitions() {
        let mut hist = SensorHistory::new();
        let s1 = hist.record(SensorRecord {
            tick_ms: 1000,
            battery_percent: Some(80),
            charging: false,
            on_ac: Some(false),
            lid_open: Some(true),
            hottest_dk: Some(3182),
            critical_dk: Some(3732),
            brightness: Some(60),
        });
        assert_eq!(s1.samples, 1);
        assert_eq!(s1.min_temp_dk, Some(3182));
        assert_eq!(s1.max_temp_dk, Some(3182));
        assert_eq!(s1.headroom_dk, Some(550));
        assert!(!s1.ac_changed);
        assert!(!s1.lid_changed);

        let s2 = hist.record(SensorRecord {
            tick_ms: 2000,
            battery_percent: Some(78),
            charging: true,
            on_ac: Some(true),
            lid_open: Some(false),
            hottest_dk: Some(3282),
            critical_dk: Some(3732),
            brightness: Some(60),
        });
        assert_eq!(s2.window_ms, 1000);
        assert_eq!(s2.min_temp_dk, Some(3182));
        assert_eq!(s2.avg_temp_dk, Some(3232));
        assert_eq!(s2.max_temp_dk, Some(3282));
        assert_eq!(s2.headroom_dk, Some(450));
        assert_eq!(s2.battery_delta_pct, -2);
        assert!(s2.ac_changed);
        assert!(s2.lid_changed);
        assert_eq!(s2.ac_transitions, 1);
        assert_eq!(s2.lid_transitions, 1);
    }

    #[test]
    fn telemetry_engine_rate_limits_and_fires_on_transitions() {
        let mut eng = TelemetryEngine::new();
        assert!(eng.register_cstate(2, 85, 0x20));
        assert!(eng.register_cstate(3, 230, 0x60));

        let base = SensorRecord {
            tick_ms: 1000,
            battery_percent: Some(50),
            on_ac: Some(false),
            lid_open: Some(true),
            hottest_dk: Some(3182),
            critical_dk: Some(3732),
            ..Default::default()
        };
        // First observation always emits.
        let r0 = eng.observe(1000, base, 1500).expect("initial report");
        assert_eq!(r0.cstate_count, 2);
        assert_eq!(r0.deepest_kind, 3);

        // Next observation 1s later without transition is rate-limited.
        let mut steady = base;
        steady.tick_ms = 2000;
        assert!(eng.observe(2000, steady, 1500).is_none());

        // AC transition emits immediately even inside SUMMARY_INTERVAL_MS.
        let mut plugged = steady;
        plugged.tick_ms = 3000;
        plugged.on_ac = Some(true);
        let r1 = eng.observe(3000, plugged, 1500).expect("ac transition report");
        assert!(r1.summary.ac_changed);
        assert_eq!(r1.deepest_pkg_state, 6);
        assert!(r1.c7_bank0_sum > 0);

        // Periodic emission after SUMMARY_INTERVAL_MS.
        let mut later = plugged;
        later.tick_ms = 33_000;
        assert!(eng.observe(33_000, later, 1500).is_some());
    }
}
