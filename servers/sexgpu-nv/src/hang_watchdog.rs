// SPDX-License-Identifier: GPL-3.0-only
//! Non-blocking GPU hang watchdog for PD 53 (`sexgpu-nv`).
//!
//! Tracks active NVK v3 submission `(epoch, sequence)` deadlines without
//! blocking the `serve_until_release` loop:
//! - A **completed submission** (`completed_seq` strictly advances) resets both
//!   the stall timer and the hard-ceiling timer (`submitted_ms = now_ms`), so a
//!   healthy pipelined 60 FPS app that always keeps a next frame queued runs
//!   indefinitely without ever hitting `hard_ceiling_ms`.
//! - Forward **progress without completion** (`progress_token` moves while
//!   `completed_seq` stays flat) extends only the stall deadline; a livelocked
//!   trickle that never retires a fence is still caught by `hard_ceiling_ms`.
//! - Any true stall (`stall_timeout_ms` with zero progress, `hard_ceiling_ms`
//!   with zero completed submissions, or an explicit `ChannelStall` /
//!   `EngineStall` / `RmEventError` / `Bar0Lost` fault) invalidates the active
//!   epoch, enqueues a bounded `RebindNotice`, and hands off to `#1673`'s real
//!   reset recovery path:
//!   - When `broker_managed == true` (dormant/hybrid entry): emits
//!     `TriggerReset` so `sexgpu-nv` clears `CTL_DGPU_USE` client holds and
//!     exits dirty (`task_finish(9)`) for the power broker's power cycle.
//!   - When `broker_managed == false` (`driver_held` entry): emits
//!     `QuarantineDriverHeld` so the service refuses unsafe unbrokered dirty
//!     restart, invalidates the epoch, and answers subsequent calls `v3::LOST`.
//!
//! **Storm-guard scope:** The `MAX_RESETS_PER_WINDOW` / `RESET_WINDOW_MS`
//! guard is strictly **in-process** (within one `sexgpu-nv` incarnation).
//! Cross-restart reset rate limiting is enforced by kernel/power-broker policy
//! (e.g., `sex_laptop::dgpu_policy::RETRY_MS`).
//!
//! Pure `no_std`, zero heap allocation, fixed-capacity re-bind queue so an
//! 8-hour desktop soak keeps strictly O(1) memory.

/// Stall threshold with zero GPU fetch/completion progress.
/// Strictly larger than `nvk_v3_fixture::ROOM_MS` (10 s) and `STALL_MS` (5 s)
/// so diagnostic ring waits fire first and slow frames are never misclassified.
pub const DEFAULT_STALL_TIMEOUT_MS: u64 = 15_000;
/// Hard ceiling for zero completed submissions even if progress trickles.
pub const DEFAULT_HARD_CEILING_MS: u64 = 60_000;
/// Cadence for non-fatal stall warnings (matches `nvk_v3_fixture::PROBE_MS`).
pub const DEFAULT_WARN_INTERVAL_MS: u64 = 1_000;
/// Maximum in-process resets permitted inside `RESET_WINDOW_MS` before storm suppression.
pub const MAX_RESETS_PER_WINDOW: u32 = 3;
/// Sliding window for in-process reset-storm accounting.
pub const RESET_WINDOW_MS: u64 = 60_000;
/// Bounded client re-bind notification ring capacity.
pub const REBIND_RING_CAP: usize = 8;

/// Half-space monotonic elapsed time safe against `u64` wraparound and backward jitter.
#[inline]
fn elapsed_ms(now: u64, since: u64) -> u64 {
    let d = now.wrapping_sub(since);
    if d > u64::MAX / 2 {
        0
    } else {
        d
    }
}

/// Classified reason the watchdog invalidated an epoch or triggered recovery.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WatchdogReason {
    NoProgress,
    HardCeiling,
    ChannelStall,
    EngineStall,
    RmEventError,
    Bar0Lost,
}

impl WatchdogReason {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::NoProgress => "no_progress",
            Self::HardCeiling => "hard_ceiling",
            Self::ChannelStall => "channel_stall",
            Self::EngineStall => "engine_stall",
            Self::RmEventError => "rm_event_error",
            Self::Bar0Lost => "bar0_lost",
        }
    }
}

/// Action returned by `HangWatchdog::poll` or `HangWatchdog::note_fault`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WatchdogAction {
    Healthy,
    Warn {
        epoch: u64,
        seq: u64,
        stalled_ms: u64,
    },
    TriggerReset {
        epoch: u64,
        invalidated_epoch: u64,
        seq: u64,
        stalled_ms: u64,
        reason: WatchdogReason,
        broker_managed: bool,
    },
    QuarantineDriverHeld {
        epoch: u64,
        invalidated_epoch: u64,
        reason: WatchdogReason,
    },
    StormSuppressed {
        epoch: u64,
        resets_in_window: u32,
    },
}

/// Fixed-size client re-bind notification for an invalidated GPU epoch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RebindNotice {
    pub invalidated_epoch: u64,
    pub reason: WatchdogReason,
    pub at_ms: u64,
}

/// Lightweight telemetry snapshot for `[nvidia.watchdog]` logs and soak checks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WatchdogTelemetry {
    pub epoch: u64,
    pub invalidated: bool,
    pub active_seq: Option<u64>,
    pub stall_timeout_ms: u64,
    pub hard_ceiling_ms: u64,
    pub total_warnings: u64,
    pub total_resets: u64,
    pub total_quarantines: u64,
    pub rebind_len: u8,
}

/// Non-blocking epoch/deadline watchdog state machine.
pub struct HangWatchdog {
    epoch: u64,
    invalidated: bool,
    pending_reset: Option<WatchdogReason>,
    active_seq: Option<u64>,
    last_completed_seq: u64,
    submitted_ms: u64,
    last_progress_ms: u64,
    last_progress_token: u64,
    last_warn_ms: u64,
    stall_timeout_ms: u64,
    hard_ceiling_ms: u64,
    window_start_ms: u64,
    resets_in_window: u32,
    total_warnings: u64,
    total_resets: u64,
    total_quarantines: u64,
    rebind_ring: [Option<RebindNotice>; REBIND_RING_CAP],
    rebind_head: usize,
    rebind_len: usize,
}

impl HangWatchdog {
    pub const fn new(epoch: u64) -> Self {
        Self::with_timeouts(epoch, DEFAULT_STALL_TIMEOUT_MS, DEFAULT_HARD_CEILING_MS)
    }

    pub const fn with_timeouts(epoch: u64, stall_timeout_ms: u64, hard_ceiling_ms: u64) -> Self {
        let stall = if stall_timeout_ms == 0 {
            DEFAULT_STALL_TIMEOUT_MS
        } else {
            stall_timeout_ms
        };
        let ceiling = if hard_ceiling_ms < stall {
            stall
        } else {
            hard_ceiling_ms
        };
        Self {
            epoch,
            invalidated: false,
            pending_reset: None,
            active_seq: None,
            last_completed_seq: 0,
            submitted_ms: 0,
            last_progress_ms: 0,
            last_progress_token: 0,
            last_warn_ms: 0,
            stall_timeout_ms: stall,
            hard_ceiling_ms: ceiling,
            window_start_ms: 0,
            resets_in_window: 0,
            total_warnings: 0,
            total_resets: 0,
            total_quarantines: 0,
            rebind_ring: [None; REBIND_RING_CAP],
            rebind_head: 0,
            rebind_len: 0,
        }
    }

    pub const fn is_invalidated(&self) -> bool {
        self.invalidated
    }

    #[cfg(test)]
    pub const fn pending_reset(&self) -> Option<WatchdogReason> {
        self.pending_reset
    }

    /// Consume a pending reset recorded by `note_fault` so `serve_until_release`
    /// hands off to `#1673`'s dirty-exit power-cycle path immediately.
    pub fn take_pending_reset(&mut self) -> Option<(u64, WatchdogReason)> {
        let reason = self.pending_reset.take()?;
        Some((self.epoch, reason))
    }

    /// Record a new live GPU submission on `epoch` with monotonic sequence `seq`.
    pub fn note_submission(&mut self, epoch: u64, seq: u64, now_ms: u64) {
        if self.invalidated || epoch != self.epoch || seq <= self.last_completed_seq {
            return;
        }
        match self.active_seq {
            None => {
                self.active_seq = Some(seq);
                self.submitted_ms = now_ms;
                self.last_progress_ms = now_ms;
                self.last_warn_ms = now_ms;
            }
            Some(cur) if seq > cur => {
                // Keep original submitted_ms until a submission completes, so
                // pipelined frames advance submitted_ms via note_progress while
                // livelocks remain bounded by hard_ceiling_ms.
                self.active_seq = Some(seq);
            }
            Some(_) => {}
        }
    }

    /// Observe completion (`completed_seq` in the same domain as `seq`) or
    /// forward GPU progress (`progress_token`: e.g. GPFIFO `get` / release word).
    pub fn note_progress(&mut self, now_ms: u64, completed_seq: u64, progress_token: u64) {
        if completed_seq > self.last_completed_seq {
            self.last_completed_seq = completed_seq;
            self.last_progress_token = progress_token;
            if let Some(active) = self.active_seq {
                if completed_seq >= active {
                    self.active_seq = None;
                    return;
                }
            }
            // Real submission retirement: reset BOTH stall and hard-ceiling
            // timers even when newer pipelined work is still queued.
            self.submitted_ms = now_ms;
            self.last_progress_ms = now_ms;
            self.last_warn_ms = now_ms;
            return;
        }
        if let Some(active) = self.active_seq {
            if completed_seq >= active {
                self.active_seq = None;
                self.last_progress_token = progress_token;
                return;
            }
        }
        if progress_token != self.last_progress_token {
            // Non-completing progress extends stall timeout only; hard ceiling holds.
            self.last_progress_token = progress_token;
            self.last_progress_ms = now_ms;
            self.last_warn_ms = now_ms;
        }
    }

    /// Mark work complete through `completed_seq`; clears active deadline when caught up.
    pub fn note_complete(&mut self, completed_seq: u64) {
        if completed_seq > self.last_completed_seq {
            self.last_completed_seq = completed_seq;
        }
        if let Some(active) = self.active_seq {
            if completed_seq >= active {
                self.active_seq = None;
            }
        }
    }

    /// Trigger immediate fault accounting from `probe()` / `kick()` / RM event errors.
    pub fn note_fault(
        &mut self,
        now_ms: u64,
        reason: WatchdogReason,
        broker_managed: bool,
    ) -> WatchdogAction {
        let seq = self.active_seq.unwrap_or(0);
        let stalled_ms = if self.active_seq.is_some() {
            elapsed_ms(now_ms, self.last_progress_ms)
        } else {
            0
        };
        self.trip(now_ms, seq, stalled_ms, reason, broker_managed)
    }

    /// Non-blocking tick called from `serve_until_release`.
    pub fn poll(&mut self, now_ms: u64, broker_managed: bool) -> WatchdogAction {
        if self.invalidated {
            return WatchdogAction::Healthy;
        }
        let Some(seq) = self.active_seq else {
            return WatchdogAction::Healthy;
        };
        let stalled_ms = elapsed_ms(now_ms, self.last_progress_ms);
        let total_ms = elapsed_ms(now_ms, self.submitted_ms);

        if total_ms >= self.hard_ceiling_ms {
            return self.trip(
                now_ms,
                seq,
                total_ms,
                WatchdogReason::HardCeiling,
                broker_managed,
            );
        }
        if stalled_ms >= self.stall_timeout_ms {
            return self.trip(
                now_ms,
                seq,
                stalled_ms,
                WatchdogReason::NoProgress,
                broker_managed,
            );
        }
        if stalled_ms >= DEFAULT_WARN_INTERVAL_MS
            && elapsed_ms(now_ms, self.last_warn_ms) >= DEFAULT_WARN_INTERVAL_MS
        {
            self.last_warn_ms = now_ms;
            self.total_warnings = self.total_warnings.wrapping_add(1);
            return WatchdogAction::Warn {
                epoch: self.epoch,
                seq,
                stalled_ms,
            };
        }
        WatchdogAction::Healthy
    }

    fn trip(
        &mut self,
        now_ms: u64,
        seq: u64,
        stalled_ms: u64,
        reason: WatchdogReason,
        broker_managed: bool,
    ) -> WatchdogAction {
        if self.invalidated {
            return WatchdogAction::Healthy;
        }
        if self.resets_in_window == 0
            || elapsed_ms(now_ms, self.window_start_ms) >= RESET_WINDOW_MS
        {
            self.window_start_ms = now_ms;
            self.resets_in_window = 0;
        }
        let invalidated_epoch = self.epoch;
        self.invalidated = true;
        self.active_seq = None;
        self.push_rebind(RebindNotice {
            invalidated_epoch,
            reason,
            at_ms: now_ms,
        });

        if !broker_managed {
            self.total_quarantines = self.total_quarantines.wrapping_add(1);
            self.pending_reset = None;
            return WatchdogAction::QuarantineDriverHeld {
                epoch: self.epoch,
                invalidated_epoch,
                reason,
            };
        }

        if self.resets_in_window >= MAX_RESETS_PER_WINDOW {
            self.pending_reset = None;
            return WatchdogAction::StormSuppressed {
                epoch: self.epoch,
                resets_in_window: self.resets_in_window,
            };
        }
        self.resets_in_window = self.resets_in_window.saturating_add(1);
        self.total_resets = self.total_resets.wrapping_add(1);
        self.pending_reset = Some(reason);
        WatchdogAction::TriggerReset {
            epoch: self.epoch,
            invalidated_epoch,
            seq,
            stalled_ms,
            reason,
            broker_managed: true,
        }
    }

    fn push_rebind(&mut self, notice: RebindNotice) {
        let idx = (self.rebind_head + self.rebind_len) % REBIND_RING_CAP;
        if self.rebind_len == REBIND_RING_CAP {
            self.rebind_ring[self.rebind_head] = Some(notice);
            self.rebind_head = (self.rebind_head + 1) % REBIND_RING_CAP;
        } else {
            self.rebind_ring[idx] = Some(notice);
            self.rebind_len += 1;
        }
    }

    pub fn telemetry(&self) -> WatchdogTelemetry {
        WatchdogTelemetry {
            epoch: self.epoch,
            invalidated: self.invalidated,
            active_seq: self.active_seq,
            stall_timeout_ms: self.stall_timeout_ms,
            hard_ceiling_ms: self.hard_ceiling_ms,
            total_warnings: self.total_warnings,
            total_resets: self.total_resets,
            total_quarantines: self.total_quarantines,
            rebind_len: self.rebind_len as u8,
        }
    }

    #[cfg(test)]
    pub fn reset_for_epoch(&mut self, new_epoch: u64) {
        self.epoch = new_epoch;
        self.invalidated = false;
        self.pending_reset = None;
        self.active_seq = None;
        self.last_completed_seq = 0;
    }

    #[cfg(test)]
    pub fn pop_rebind_notice(&mut self) -> Option<RebindNotice> {
        if self.rebind_len == 0 {
            return None;
        }
        let notice = self.rebind_ring[self.rebind_head].take();
        self.rebind_head = (self.rebind_head + 1) % REBIND_RING_CAP;
        self.rebind_len -= 1;
        notice
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn healthy_idle_and_slow_progressing_frames_never_reset() {
        let mut wd = HangWatchdog::new(7);
        assert_eq!(wd.poll(0, true), WatchdogAction::Healthy);
        assert_eq!(wd.poll(100_000, true), WatchdogAction::Healthy);

        wd.note_submission(7, 1, 10_000);
        // Progress token moves every 5 seconds for 50 seconds (< 60 s hard ceiling).
        for step in 1..=10u64 {
            let now = 10_000 + step * 5_000;
            wd.note_progress(now, 0, step);
            assert!(matches!(
                wd.poll(now, true),
                WatchdogAction::Healthy | WatchdogAction::Warn { .. }
            ));
            assert!(!wd.is_invalidated());
        }
        wd.note_complete(1);
        assert_eq!(wd.poll(120_000, true), WatchdogAction::Healthy);
        assert_eq!(wd.telemetry().total_resets, 0);
    }

    #[test]
    fn stall_triggers_brokered_reset_and_rebind_notice() {
        let mut wd = HangWatchdog::new(11);
        wd.note_submission(11, 42, 1_000);
        assert_eq!(wd.poll(1_500, true), WatchdogAction::Healthy);
        assert!(matches!(wd.poll(2_500, true), WatchdogAction::Warn { .. }));
        let action = wd.poll(1_000 + DEFAULT_STALL_TIMEOUT_MS, true);
        assert_eq!(
            action,
            WatchdogAction::TriggerReset {
                epoch: 11,
                invalidated_epoch: 11,
                seq: 42,
                stalled_ms: DEFAULT_STALL_TIMEOUT_MS,
                reason: WatchdogReason::NoProgress,
                broker_managed: true,
            }
        );
        assert!(wd.is_invalidated());
        assert_eq!(wd.pending_reset(), Some(WatchdogReason::NoProgress));
        let notice = wd.pop_rebind_notice().unwrap();
        assert_eq!(notice.invalidated_epoch, 11);
        assert_eq!(notice.reason, WatchdogReason::NoProgress);
    }

    #[test]
    fn driver_held_quarantines_without_dirty_restart() {
        let mut wd = HangWatchdog::new(3);
        wd.note_submission(3, 9, 500);
        let action = wd.note_fault(1_200, WatchdogReason::ChannelStall, false);
        assert_eq!(
            action,
            WatchdogAction::QuarantineDriverHeld {
                epoch: 3,
                invalidated_epoch: 3,
                reason: WatchdogReason::ChannelStall,
            }
        );
        assert!(wd.is_invalidated());
        assert_eq!(wd.pending_reset(), None);
        assert_eq!(wd.telemetry().total_quarantines, 1);
    }

    #[test]
    fn hard_ceiling_catches_livelocked_trickle() {
        let mut wd = HangWatchdog::new(5);
        wd.note_submission(5, 1, 0);
        for t in (1_000..DEFAULT_HARD_CEILING_MS).step_by(2_000) {
            wd.note_progress(t, 0, t);
            assert!(!wd.is_invalidated());
        }
        let action = wd.poll(DEFAULT_HARD_CEILING_MS, true);
        assert_eq!(
            action,
            WatchdogAction::TriggerReset {
                epoch: 5,
                invalidated_epoch: 5,
                seq: 1,
                stalled_ms: DEFAULT_HARD_CEILING_MS,
                reason: WatchdogReason::HardCeiling,
                broker_managed: true,
            }
        );
    }

    #[test]
    fn storm_guard_bounds_resets_and_anchors_first_reset_window() {
        let mut wd = HangWatchdog::new(1);
        // First reset at t=55_000 anchors window_start_ms=55_000.
        // Second at 65_000, third at 75_000, fourth at 85_000 -> StormSuppressed!
        let times = [55_000u64, 65_000, 75_000, 85_000];
        for (i, &now) in times.iter().enumerate() {
            wd.reset_for_epoch(i as u64 + 1);
            let action = wd.note_fault(now, WatchdogReason::EngineStall, true);
            if i < MAX_RESETS_PER_WINDOW as usize {
                assert!(matches!(action, WatchdogAction::TriggerReset { .. }));
            } else {
                assert!(matches!(action, WatchdogAction::StormSuppressed { .. }));
            }
        }
        // Rebind ring never overflows capacity across 100 events.
        for i in 0..100u64 {
            wd.reset_for_epoch(100 + i);
            let _ = wd.note_fault(RESET_WINDOW_MS * (i + 2), WatchdogReason::RmEventError, true);
        }
        assert_eq!(wd.telemetry().rebind_len as usize, REBIND_RING_CAP);
    }

    #[test]
    fn backward_timestamps_and_u64_wraparound_are_safe() {
        let mut wd = HangWatchdog::new(30);
        let start = u64::MAX - 5_000;
        wd.note_submission(30, 1, start);
        // Backward jitter must not trip stall or hard ceiling.
        assert_eq!(wd.poll(start - 1_000, true), WatchdogAction::Healthy);
        // Across u64::MAX wrap by +5_000 ms (< stall_timeout_ms).
        let after_wrap = start.wrapping_add(10_000);
        assert!(matches!(
            wd.poll(after_wrap, true),
            WatchdogAction::Healthy | WatchdogAction::Warn { .. }
        ));
        assert!(!wd.is_invalidated());
        // Full stall across wrap triggers cleanly.
        let stalled = start.wrapping_add(DEFAULT_STALL_TIMEOUT_MS);
        assert!(matches!(
            wd.poll(stalled, true),
            WatchdogAction::TriggerReset {
                reason: WatchdogReason::NoProgress,
                ..
            }
        ));
    }

    #[test]
    fn pipelined_double_buffered_eight_hour_soak_never_drains_or_kills() {
        // Double-buffered 60 FPS workload that ALWAYS has frame N+1 queued when N retires.
        const EIGHT_HOURS_MS: u64 = 28_800 * 1_000;
        let mut wd = HangWatchdog::new(40);
        let mut now = 0u64;
        let mut seq = 1u64;
        wd.note_submission(40, seq, now);

        while now < EIGHT_HOURS_MS {
            now += 16;
            let next_seq = seq + 1;
            wd.note_submission(40, next_seq, now);
            // Retire previous frame while next_seq stays queued (never drains to idle!).
            wd.note_progress(now, seq, seq);
            assert_eq!(wd.poll(now, true), WatchdogAction::Healthy);
            assert_eq!(wd.telemetry().active_seq, Some(next_seq));
            seq = next_seq;
        }
        let tel = wd.telemetry();
        assert!(!tel.invalidated);
        assert_eq!(tel.total_warnings, 0);
        assert_eq!(tel.total_resets, 0);
        assert_eq!(tel.total_quarantines, 0);
        assert_eq!(tel.rebind_len, 0);
    }

    #[test]
    fn submit_and_poll_completion_without_waitpoint_and_close_cleanup() {
        let mut wd = HangWatchdog::new(50);
        wd.note_submission(50, 1, 1_000);
        // Simulate poll_watchdog sampling completion directly without WaitPoint.
        wd.note_progress(1_050, 1, 1);
        assert_eq!(wd.telemetry().active_seq, None);
        assert_eq!(wd.poll(120_000, true), WatchdogAction::Healthy);

        // Simulate client submitting work then closing/exiting.
        wd.note_submission(50, 2, 121_000);
        wd.note_complete(2);
        assert_eq!(wd.poll(240_000, true), WatchdogAction::Healthy);
        assert_eq!(wd.telemetry().total_resets, 0);
    }

    #[test]
    fn fault_pending_reset_consumed_once_and_eight_hour_soak_clean() {
        let mut wd = HangWatchdog::new(21);
        wd.note_submission(21, 1, 100);
        let action = wd.note_fault(200, WatchdogReason::ChannelStall, true);
        assert!(matches!(action, WatchdogAction::TriggerReset { .. }));
        assert_eq!(
            wd.take_pending_reset(),
            Some((21, WatchdogReason::ChannelStall))
        );
        assert_eq!(wd.take_pending_reset(), None);

        // Accelerated 8-hour (28,800 s) healthy desktop submission soak:
        let mut soak = HangWatchdog::new(22);
        const EIGHT_HOURS_MS: u64 = 28_800 * 1_000;
        let mut seq = 0u64;
        let mut now = 0u64;
        while now < EIGHT_HOURS_MS {
            seq += 1;
            soak.note_submission(22, seq, now);
            soak.note_progress(now + 8, seq, seq);
            assert_eq!(soak.poll(now + 16, true), WatchdogAction::Healthy);
            now += 1_000;
        }
        let tel = soak.telemetry();
        assert!(!tel.invalidated);
        assert_eq!(tel.active_seq, None);
        assert_eq!(tel.total_warnings, 0);
        assert_eq!(tel.total_resets, 0);
        assert_eq!(tel.total_quarantines, 0);
        assert_eq!(tel.rebind_len, 0);
    }
}
