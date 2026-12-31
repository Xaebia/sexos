// SPDX-License-Identifier: GPL-3.0-only
//! Adaptive VSync frame pacer and automatic glass-blur quality governor
//! (`#![no_std]`, zero heap).
//!
//! Tracks a 64-sample ring buffer of frame durations in microseconds (`us`),
//! computes exact nearest-rank `p50`, `p95`, and `p99` percentiles plus dropped
//! frame counts across `60 / 120 / 165 / 240 / 360 Hz` refresh targets, and
//! governs frosted-glass blur quality (`GlassQuality::Full | Reduced | FastFlat`)
//! so SexOS stays fluid on software-composited desktops:
//! - Steps down one quality tier when `p95 > 85%` of the frame budget for
//!   3 consecutive evaluation windows.
//! - Smoothly recovers one quality tier after 30 consecutive calm frames
//!   under `55%` of the frame budget.

// Share the exact zero-dep advisory implementation while keeping `frame_pace.rs`
// directly host-testable via `rustc --edition=2021 --test`.
#[cfg(not(test))]
use crate::soma_pace;

#[cfg(test)]
#[allow(dead_code)]
#[path = "soma_pace.rs"]
mod soma_pace;

/// Number of frame-duration samples retained in the ring buffer.
pub const SAMPLE_WINDOW: usize = 64;

/// Number of frames per governor evaluation window.
pub const GOVERNOR_WINDOW_FRAMES: u32 = 16;

/// Consecutive hot windows (`p95 > 85%` of budget) required to step down glass quality.
pub const STEP_DOWN_WINDOWS: u8 = 3;

/// Consecutive calm frames (`duration < 55%` of budget) required to step up glass quality.
pub const RECOVER_CALM_FRAMES: u32 = 30;

/// Step-down `p95` budget threshold numerator (85%).
pub const STEP_DOWN_BUDGET_PCT: u32 = 85;

/// Recovery frame-duration budget threshold numerator (55%).
pub const RECOVER_BUDGET_PCT: u32 = 55;

/// Supported display refresh rate targets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u16)]
pub enum RefreshTarget {
    Hz60 = 60,
    Hz120 = 120,
    Hz144 = 144,
    Hz165 = 165,
    Hz240 = 240,
    Hz360 = 360,
}

impl RefreshTarget {
    /// All supported refresh targets in ascending order.
    pub const ALL: [RefreshTarget; 6] = [
        RefreshTarget::Hz60,
        RefreshTarget::Hz120,
        RefreshTarget::Hz144,
        RefreshTarget::Hz165,
        RefreshTarget::Hz240,
        RefreshTarget::Hz360,
    ];

    /// Refresh rate in Hz.
    #[inline]
    pub const fn hz(self) -> u32 {
        self as u32
    }

    /// Exact rounded frame budget in microseconds (`round(1_000_000 / hz)`).
    #[inline]
    pub const fn budget_us(self) -> u32 {
        let hz = self.hz();
        (1_000_000 + hz / 2) / hz
    }

    /// `85%` of frame budget in microseconds (step-down threshold for `p95`).
    #[inline]
    pub const fn step_down_threshold_us(self) -> u32 {
        (self.budget_us() * STEP_DOWN_BUDGET_PCT) / 100
    }

    /// `55%` of frame budget in microseconds (calm-frame recovery threshold).
    #[inline]
    pub const fn recover_threshold_us(self) -> u32 {
        (self.budget_us() * RECOVER_BUDGET_PCT) / 100
    }

    /// Exact match from Hz, if supported.
    #[inline]
    pub const fn from_hz(hz: u32) -> Option<Self> {
        match hz {
            60 => Some(Self::Hz60),
            120 => Some(Self::Hz120),
            144 => Some(Self::Hz144),
            165 => Some(Self::Hz165),
            240 => Some(Self::Hz240),
            360 => Some(Self::Hz360),
            _ => None,
        }
    }

    /// Maps an arbitrary refresh rate (Hz) to the nearest supported target.
    #[inline]
    pub const fn from_hz_nearest(hz: u32) -> Self {
        if hz < 90 {
            Self::Hz60
        } else if hz < 132 {
            Self::Hz120
        } else if hz < 155 {
            Self::Hz144
        } else if hz < 203 {
            Self::Hz165
        } else if hz < 300 {
            Self::Hz240
        } else {
            Self::Hz360
        }
    }
}

/// Frosted-glass blur quality level governed by [`FramePacer`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum GlassQuality {
    /// Full frosted-glass dual-pass blur (`100%` of base radius).
    Full = 2,
    /// Reduced-radius frosted-glass blur (`50%` of base radius, minimum `2` px).
    Reduced = 1,
    /// Fast flat translucent fill (`0` px blur radius, skips blur passes).
    FastFlat = 0,
}

impl GlassQuality {
    /// Effective blur radius for a nominal `base_radius` under this quality tier.
    #[inline]
    pub const fn blur_radius(self, base_radius: usize) -> usize {
        match self {
            GlassQuality::Full => base_radius,
            GlassQuality::Reduced => {
                if base_radius == 0 {
                    0
                } else {
                    let half = base_radius / 2;
                    if half < 2 {
                        if base_radius < 2 { base_radius } else { 2 }
                    } else {
                        half
                    }
                }
            }
            GlassQuality::FastFlat => 0,
        }
    }

    /// Steps down one tier (`Full -> Reduced -> FastFlat`).
    #[inline]
    pub const fn step_down(self) -> Self {
        match self {
            GlassQuality::Full => GlassQuality::Reduced,
            GlassQuality::Reduced | GlassQuality::FastFlat => GlassQuality::FastFlat,
        }
    }

    /// Steps up one tier (`FastFlat -> Reduced -> Full`).
    #[inline]
    pub const fn step_up(self) -> Self {
        match self {
            GlassQuality::FastFlat => GlassQuality::Reduced,
            GlassQuality::Reduced | GlassQuality::Full => GlassQuality::Full,
        }
    }

    /// Short static label for telemetry and HUD diagnostics.
    #[inline]
    pub const fn label(self) -> &'static str {
        match self {
            GlassQuality::Full => "full",
            GlassQuality::Reduced => "reduced",
            GlassQuality::FastFlat => "fast_flat",
        }
    }
}

/// Snapshot of frame pacing telemetry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FramePaceStats {
    pub target_hz: u32,
    pub budget_us: u32,
    pub p50_us: u32,
    pub p95_us: u32,
    pub p99_us: u32,
    pub last_us: u32,
    pub max_us: u32,
    pub total_frames: u64,
    pub dropped_frames: u64,
    pub quality: GlassQuality,
    pub step_downs: u32,
    pub recoveries: u32,
}

/// Zero-heap adaptive VSync frame pacer and automatic glass-blur quality governor.
pub struct FramePacer {
    target: RefreshTarget,
    /// 64-sample ring buffer of frame durations in microseconds.
    samples: [u32; SAMPLE_WINDOW],
    /// Total samples recorded into the ring buffer (monotonic, saturating not needed for indexing).
    sample_write: usize,
    /// Total frames recorded.
    total_frames: u64,
    /// Frames whose duration strictly exceeded `target.budget_us()`.
    dropped_frames: u64,
    /// Most recent frame duration in microseconds.
    last_us: u32,
    /// Peak frame duration observed since creation/reset.
    max_us: u32,
    /// Current governed glass-blur quality tier.
    quality: GlassQuality,
    /// Frames accumulated in the current governor evaluation window.
    window_frames: u32,
    /// Peak frame duration observed in the current evaluation window.
    window_max_us: u32,
    /// Consecutive evaluation windows where `p95 > 85%` of budget.
    hot_windows: u8,
    /// Consecutive calm frames where `duration_us < 55%` of budget.
    calm_frames: u32,
    /// Telemetry counters for quality transitions.
    step_downs: u32,
    recoveries: u32,
    /// VSync presentation grid state (microseconds).
    running: bool,
    last_present_us: u64,
    next_deadline_us: u64,
    /// Fail-closed advisory hook state (default `Off = 0`; zero behavioral change).
    soma_hook: soma_pace::SomaPaceHook,
}

impl FramePacer {
    /// Creates a new `FramePacer` targeting `target` at full glass quality.
    pub const fn new(target: RefreshTarget) -> Self {
        Self {
            target,
            samples: [0; SAMPLE_WINDOW],
            sample_write: 0,
            total_frames: 0,
            dropped_frames: 0,
            last_us: 0,
            max_us: 0,
            quality: GlassQuality::Full,
            window_frames: 0,
            window_max_us: 0,
            hot_windows: 0,
            calm_frames: 0,
            step_downs: 0,
            recoveries: 0,
            running: false,
            last_present_us: 0,
            next_deadline_us: 0,
            soma_hook: soma_pace::SomaPaceHook::new(),
        }
    }

    /// Current refresh rate target.
    #[inline]
    pub const fn target(&self) -> RefreshTarget {
        self.target
    }

    /// Frame budget in microseconds for the active refresh target.
    #[inline]
    pub const fn budget_us(&self) -> u32 {
        self.target.budget_us()
    }

    /// Switches the refresh rate target, resetting governor hysteresis windows
    /// while preserving the current quality tier.
    pub fn set_target(&mut self, target: RefreshTarget) {
        if self.target != target {
            self.target = target;
            self.window_frames = 0;
            self.window_max_us = 0;
            self.hot_windows = 0;
            self.calm_frames = 0;
            self.running = false;
            self.soma_hook.reset_predictor();
        }
    }

    /// Sets the fail-closed Soma advisory mode byte (`0 = Off, 1 = Shadow, 2 = On`;
    /// any invalid byte maps to `Off`, and a latched auto-kill forces `Off`).
    /// Returns the resulting active mode byte.
    #[inline]
    pub fn set_soma_mode(&mut self, mode: u8) -> u8 {
        self.soma_hook.set_mode_byte(mode)
    }

    /// Active Soma advisory mode byte (`0 = Off, 1 = Shadow, 2 = On`).
    #[inline]
    pub const fn soma_mode(&self) -> u8 {
        self.soma_hook.mode_byte()
    }

    /// Records a paired `stock` vs `soma` frame outcome in the O2 shadow gate
    /// and enforces auto-kill reversion. Returns `true` if reverted to `Off`.
    #[inline]
    pub fn soma_record_paired(
        &mut self,
        stock_us: u32,
        soma_us: u32,
        stock_dropped: bool,
        soma_dropped: bool,
    ) -> bool {
        self.soma_hook
            .record_paired(stock_us, soma_us, stock_dropped, soma_dropped)
    }

    /// Enforces auto-kill reversion on the embedded advisory switch.
    /// Returns `true` if the switch reverted to `Off`.
    #[inline]
    pub fn soma_enforce_switch(&mut self) -> bool {
        self.soma_hook.enforce_switch()
    }

    /// Resets the O2 shadow gate (clears auto-kill) and counterfactual counters.
    #[inline]
    pub fn soma_reset_gate(&mut self) {
        self.soma_hook.reset_gate();
    }

    /// Returns `true` if consecutive regressions latched auto-kill.
    #[inline]
    pub const fn soma_auto_killed(&self) -> bool {
        self.soma_hook.gate().auto_killed()
    }

    /// Counterfactual prediction evaluations recorded in `Shadow` or `On` mode.
    #[inline]
    pub const fn soma_shadow_evaluations(&self) -> u64 {
        self.soma_hook.shadow_evaluations()
    }

    /// Most recent predicted next-frame duration (microseconds).
    #[inline]
    pub const fn soma_predicted_us(&self) -> u32 {
        self.soma_hook.pending_predicted_us()
    }

    /// Whether the most recent prediction recommended a proactive step-down.
    #[inline]
    pub const fn soma_last_would_step_down(&self) -> bool {
        self.soma_hook.pending_step_down()
    }

    /// Counterfactual confusion counts `(tp, fp, tn, fn)`.
    #[inline]
    pub const fn soma_confusion_counts(&self) -> (u64, u64, u64, u64) {
        self.soma_hook.confusion_counts()
    }

    /// Current governed glass-blur quality tier.
    #[inline]
    pub const fn quality(&self) -> GlassQuality {
        self.quality
    }

    /// Effective blur radius for `base_radius` under the current governed quality.
    #[inline]
    pub const fn effective_blur_radius(&self, base_radius: usize) -> usize {
        self.quality.blur_radius(base_radius)
    }

    /// Total frames recorded.
    #[inline]
    pub const fn total_frames(&self) -> u64 {
        self.total_frames
    }

    /// Number of frames that exceeded the target frame budget.
    #[inline]
    pub const fn dropped_frames(&self) -> u64 {
        self.dropped_frames
    }

    /// Number of valid samples currently held in the ring buffer (`0..=64`).
    #[inline]
    pub const fn sample_count(&self) -> usize {
        if self.sample_write < SAMPLE_WINDOW {
            self.sample_write
        } else {
            SAMPLE_WINDOW
        }
    }

    /// Most recent recorded frame duration in microseconds.
    #[inline]
    pub const fn last_frame_us(&self) -> u32 {
        self.last_us
    }

    /// Peak frame duration observed in microseconds.
    #[inline]
    pub const fn max_frame_us(&self) -> u32 {
        self.max_us
    }

    /// Current consecutive hot-window count (`0..STEP_DOWN_WINDOWS`).
    #[inline]
    pub const fn hot_windows(&self) -> u8 {
        self.hot_windows
    }

    /// Current consecutive calm-frame count (`0..RECOVER_CALM_FRAMES`).
    #[inline]
    pub const fn calm_frames(&self) -> u32 {
        self.calm_frames
    }

    /// Number of times the governor stepped down glass quality.
    #[inline]
    pub const fn step_down_count(&self) -> u32 {
        self.step_downs
    }

    /// Number of times the governor recovered glass quality.
    #[inline]
    pub const fn recovery_count(&self) -> u32 {
        self.recoveries
    }

    /// Records one completed frame duration in microseconds (`us`), updates
    /// dropped-frame telemetry and the automatic glass-blur quality governor,
    /// and returns the active [`GlassQuality`].
    pub fn record_frame(&mut self, duration_us: u32) -> GlassQuality {
        let quality_before = self.quality;
        let idx = self.sample_write % SAMPLE_WINDOW;
        self.samples[idx] = duration_us;
        self.sample_write = self.sample_write.wrapping_add(1);
        self.total_frames = self.total_frames.wrapping_add(1);
        self.last_us = duration_us;
        if duration_us > self.max_us {
            self.max_us = duration_us;
        }
        let budget = self.target.budget_us();
        if duration_us > budget {
            self.dropped_frames = self.dropped_frames.wrapping_add(1);
        }

        let step_down_us = self.target.step_down_threshold_us();
        let recover_us = self.target.recover_threshold_us();

        // Track calm-frame streak for smooth upward recovery.
        if duration_us < recover_us {
            if self.quality != GlassQuality::Full {
                self.calm_frames = self.calm_frames.saturating_add(1);
                if self.calm_frames >= RECOVER_CALM_FRAMES {
                    let next = self.quality.step_up();
                    if next != self.quality {
                        self.quality = next;
                        self.recoveries = self.recoveries.saturating_add(1);
                    }
                    self.calm_frames = 0;
                    self.hot_windows = 0;
                }
            }
        } else {
            self.calm_frames = 0;
        }

        // Accumulate evaluation window for p95 > 85% step-down hysteresis.
        self.window_frames = self.window_frames.saturating_add(1);
        if duration_us > self.window_max_us {
            self.window_max_us = duration_us;
        }
        if self.window_frames >= GOVERNOR_WINDOW_FRAMES {
            let p95 = self.p95_us();
            let window_was_hot = p95 > step_down_us && self.window_max_us > step_down_us;
            self.window_frames = 0;
            self.window_max_us = 0;

            if window_was_hot {
                self.hot_windows = self.hot_windows.saturating_add(1);
                if self.hot_windows >= STEP_DOWN_WINDOWS {
                    let next = self.quality.step_down();
                    if next != self.quality {
                        self.quality = next;
                        self.step_downs = self.step_downs.saturating_add(1);
                    }
                    self.hot_windows = 0;
                    self.calm_frames = 0;
                }
            } else {
                self.hot_windows = 0;
            }
        }

        // Fail-closed fast path: when Off (default), zero behavioral or state change.
        if self.soma_hook.mode_byte() == 0 {
            return self.quality;
        }
        let want_proactive = self.soma_hook.observe_frame(duration_us, budget);
        if want_proactive
            && self.quality == quality_before
            && !self.soma_hook.gate().auto_killed()
            && self.quality != GlassQuality::FastFlat
        {
            // Proactive step-down strictly within GlassQuality bounds and never
            // stacked on top of a reactive transition in the same frame.
            let next = self.quality.step_down();
            if next != self.quality {
                self.quality = next;
                self.step_downs = self.step_downs.saturating_add(1);
                self.hot_windows = 0;
                self.calm_frames = 0;
            }
        }

        self.quality
    }

    /// Computes the exact nearest-rank `pct` percentile (`0..=100`) of the
    /// active samples in the 64-sample ring buffer (microseconds).
    /// Returns `0` when no samples have been recorded.
    pub fn percentile_us(&self, pct: u8) -> u32 {
        let n = self.sample_count();
        if n == 0 {
            return 0;
        }
        let mut buf = self.samples;
        let slice = &mut buf[..n];
        slice.sort_unstable();
        let p = (pct as usize).min(100);
        if p == 0 {
            return slice[0];
        }
        // Nearest-rank: ceil(p / 100 * n) - 1
        let rank = (n * p + 99) / 100;
        let idx = rank.saturating_sub(1).min(n - 1);
        slice[idx]
    }

    /// Exact median (`p50`) frame duration in microseconds.
    #[inline]
    pub fn p50_us(&self) -> u32 {
        self.percentile_us(50)
    }

    /// Exact 95th-percentile (`p95`) frame duration in microseconds.
    #[inline]
    pub fn p95_us(&self) -> u32 {
        self.percentile_us(95)
    }

    /// Exact 99th-percentile (`p99`) frame duration in microseconds.
    #[inline]
    pub fn p99_us(&self) -> u32 {
        self.percentile_us(99)
    }

    /// Copies up to `out.len()` most-recent frame durations in chronological order.
    pub fn recent_us(&self, out: &mut [u32]) -> usize {
        let n = self.sample_count().min(out.len());
        let start = self.sample_write.wrapping_sub(n);
        for i in 0..n {
            out[i] = self.samples[start.wrapping_add(i) % SAMPLE_WINDOW];
        }
        n
    }

    /// Returns a snapshot of current pacing statistics and quality state.
    pub fn stats(&self) -> FramePaceStats {
        FramePaceStats {
            target_hz: self.target.hz(),
            budget_us: self.target.budget_us(),
            p50_us: self.p50_us(),
            p95_us: self.p95_us(),
            p99_us: self.p99_us(),
            last_us: self.last_us,
            max_us: self.max_us,
            total_frames: self.total_frames,
            dropped_frames: self.dropped_frames,
            quality: self.quality,
            step_downs: self.step_downs,
            recoveries: self.recoveries,
        }
    }

    /// Returns `true` when the next paced frame is due at `now_us`.
    #[inline]
    pub const fn is_due(&self, now_us: u64) -> bool {
        !self.running || now_us >= self.next_deadline_us
    }

    /// Microseconds remaining until the next frame deadline (`0` if due or idle).
    #[inline]
    pub const fn wait_us(&self, now_us: u64) -> u64 {
        if !self.running || now_us >= self.next_deadline_us {
            0
        } else {
            self.next_deadline_us - now_us
        }
    }

    /// Next scheduled VSync deadline in microseconds (or `now_us` if idle/due).
    #[inline]
    pub const fn next_deadline_us(&self, now_us: u64) -> u64 {
        if !self.running || now_us >= self.next_deadline_us {
            now_us
        } else {
            self.next_deadline_us
        }
    }

    /// Marks a frame as presented at timestamp `now_us`, advances the VSync
    /// deadline grid, and records the frame interval into the ring buffer +
    /// quality governor. Returns `None` on the first frame after idle/stop.
    pub fn presented(&mut self, now_us: u64) -> Option<u32> {
        let step = self.target.budget_us() as u64;
        let interval = if self.running {
            let dt = now_us.saturating_sub(self.last_present_us).min(u32::MAX as u64) as u32;
            Some(dt)
        } else {
            None
        };
        // Stay locked to the VSync grid when on time; resync to `now_us + step`
        // after a dropped/late frame so we never burst-catchup.
        self.next_deadline_us = if self.running && self.next_deadline_us.saturating_add(step) > now_us {
            self.next_deadline_us.saturating_add(step)
        } else {
            now_us.saturating_add(step)
        };
        self.last_present_us = now_us;
        self.running = true;
        if let Some(dt) = interval {
            self.record_frame(dt);
        }
        interval
    }

    /// Stops the active VSync presentation grid (next `presented` starts fresh).
    #[inline]
    pub fn stop(&mut self) {
        self.running = false;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn refresh_target_budgets_and_thresholds() {
        assert_eq!(RefreshTarget::Hz60.budget_us(), 16_667);
        assert_eq!(RefreshTarget::Hz120.budget_us(), 8_333);
        assert_eq!(RefreshTarget::Hz144.budget_us(), 6_944);
        assert_eq!(RefreshTarget::Hz165.budget_us(), 6_061);
        assert_eq!(RefreshTarget::Hz240.budget_us(), 4_167);
        assert_eq!(RefreshTarget::Hz360.budget_us(), 2_778);

        for target in RefreshTarget::ALL {
            assert_eq!(RefreshTarget::from_hz(target.hz()), Some(target));
            let b = target.budget_us();
            assert!(target.recover_threshold_us() < target.step_down_threshold_us());
            assert!(target.step_down_threshold_us() < b);
            assert_eq!(target.step_down_threshold_us(), (b * 85) / 100);
            assert_eq!(target.recover_threshold_us(), (b * 55) / 100);
        }

        assert_eq!(RefreshTarget::from_hz(75), None);
        assert_eq!(RefreshTarget::from_hz(144), Some(RefreshTarget::Hz144));
        assert_eq!(RefreshTarget::from_hz_nearest(59), RefreshTarget::Hz60);
        assert_eq!(RefreshTarget::from_hz_nearest(144), RefreshTarget::Hz144);
        assert_eq!(RefreshTarget::from_hz_nearest(360), RefreshTarget::Hz360);
    }

    #[test]
    fn exact_percentiles_and_ring_wraparound() {
        let mut p = FramePacer::new(RefreshTarget::Hz60);
        assert_eq!(p.p50_us(), 0);
        assert_eq!(p.p95_us(), 0);
        assert_eq!(p.p99_us(), 0);

        // Push 64 samples: 1_000, 2_000, ..., 64_000 us.
        for i in 1..=64u32 {
            p.record_frame(i * 1_000);
        }
        assert_eq!(p.sample_count(), 64);
        assert_eq!(p.total_frames(), 64);
        // 17_000..=64_000 exceed 16_667 us => 48 dropped frames.
        assert_eq!(p.dropped_frames(), 48);
        // Nearest-rank on 64 sorted values:
        // p50 -> ceil(32.0) = 32nd => 32_000
        // p95 -> ceil(60.8) = 61st => 61_000
        // p99 -> ceil(63.36) = 64th => 64_000
        assert_eq!(p.p50_us(), 32_000);
        assert_eq!(p.p95_us(), 61_000);
        assert_eq!(p.p99_us(), 64_000);

        // Overwrite entire ring buffer with 64 fast frames (5_000 us).
        for _ in 0..64 {
            p.record_frame(5_000);
        }
        assert_eq!(p.sample_count(), 64);
        assert_eq!(p.total_frames(), 128);
        assert_eq!(p.dropped_frames(), 48);
        assert_eq!(p.p50_us(), 5_000);
        assert_eq!(p.p95_us(), 5_000);
        assert_eq!(p.p99_us(), 5_000);

        // Verify chronological recent_us ordering after wraparound.
        p.record_frame(6_100);
        p.record_frame(6_200);
        p.record_frame(6_300);
        let mut recent = [0u32; 4];
        assert_eq!(p.recent_us(&mut recent), 4);
        assert_eq!(recent, [5_000, 6_100, 6_200, 6_300]);
    }

    #[test]
    fn governor_steps_down_after_three_hot_windows_and_recovers_after_thirty_calm_frames() {
        let mut p = FramePacer::new(RefreshTarget::Hz60);
        assert_eq!(p.quality(), GlassQuality::Full);
        assert_eq!(p.effective_blur_radius(12), 12);

        // 85% of 16_667 = 14_166 us; feed 15_000 us (> 85%).
        // Window 1 & 2 should NOT step down yet.
        for _ in 0..(GOVERNOR_WINDOW_FRAMES * 2) {
            p.record_frame(15_000);
        }
        assert_eq!(p.quality(), GlassQuality::Full);
        assert_eq!(p.hot_windows(), 2);

        // Window 3 triggers step-down: Full -> Reduced.
        for _ in 0..GOVERNOR_WINDOW_FRAMES {
            p.record_frame(15_000);
        }
        assert_eq!(p.quality(), GlassQuality::Reduced);
        assert_eq!(p.effective_blur_radius(12), 6);
        assert_eq!(p.step_down_count(), 1);
        assert_eq!(p.hot_windows(), 0);

        // 3 more hot windows trigger step-down: Reduced -> FastFlat.
        for _ in 0..(GOVERNOR_WINDOW_FRAMES * 3) {
            p.record_frame(15_500);
        }
        assert_eq!(p.quality(), GlassQuality::FastFlat);
        assert_eq!(p.effective_blur_radius(12), 0);
        assert_eq!(p.step_down_count(), 2);

        // 29 calm frames (< 55% = 9_166 us) must NOT recover yet.
        for _ in 0..(RECOVER_CALM_FRAMES - 1) {
            p.record_frame(6_000);
        }
        assert_eq!(p.quality(), GlassQuality::FastFlat);
        assert_eq!(p.calm_frames(), RECOVER_CALM_FRAMES - 1);

        // 30th calm frame recovers smoothly: FastFlat -> Reduced.
        p.record_frame(6_000);
        assert_eq!(p.quality(), GlassQuality::Reduced);
        assert_eq!(p.recovery_count(), 1);
        assert_eq!(p.calm_frames(), 0);

        // Another 30 calm frames recovers smoothly: Reduced -> Full.
        for _ in 0..RECOVER_CALM_FRAMES {
            p.record_frame(6_000);
        }
        assert_eq!(p.quality(), GlassQuality::Full);
        assert_eq!(p.recovery_count(), 2);
    }

    #[test]
    fn governor_hysteresis_resets_on_interrupted_streaks() {
        let mut p = FramePacer::new(RefreshTarget::Hz120);
        // 120 Hz budget = 8_333 us, 85% = 7_083 us, 55% = 4_583 us.
        // 2 hot windows, then 1 cool window => hot_windows resets to 0, stays Full.
        for _ in 0..(GOVERNOR_WINDOW_FRAMES * 2) {
            p.record_frame(7_500);
        }
        assert_eq!(p.hot_windows(), 2);
        for _ in 0..GOVERNOR_WINDOW_FRAMES {
            p.record_frame(5_000);
        }
        assert_eq!(p.hot_windows(), 0);
        assert_eq!(p.quality(), GlassQuality::Full);

        // Force step-down to Reduced (3 consecutive hot windows).
        for _ in 0..(GOVERNOR_WINDOW_FRAMES * 3) {
            p.record_frame(7_500);
        }
        assert_eq!(p.quality(), GlassQuality::Reduced);

        // 20 calm frames, then 1 moderate frame (>= 55%) resets calm streak.
        for _ in 0..20 {
            p.record_frame(3_000);
        }
        assert_eq!(p.calm_frames(), 20);
        p.record_frame(5_000); // >= 4_583 us
        assert_eq!(p.calm_frames(), 0);
        assert_eq!(p.quality(), GlassQuality::Reduced);
    }

    #[test]
    fn vsync_grid_pacing_and_high_refresh_targets() {
        let mut p = FramePacer::new(RefreshTarget::Hz240);
        let step = RefreshTarget::Hz240.budget_us() as u64; // 4_167 us
        assert!(p.is_due(10_000));
        assert_eq!(p.wait_us(10_000), 0);
        assert_eq!(p.presented(10_000), None);
        assert!(!p.is_due(10_000 + 2_000));
        assert_eq!(p.wait_us(10_000 + 2_000), step - 2_000);
        assert!(p.is_due(10_000 + step));

        // Present 10 on-time frames at 240 Hz.
        let mut t = 10_000;
        for _ in 0..10 {
            t += step;
            assert_eq!(p.presented(t), Some(step as u32));
        }
        assert_eq!(p.dropped_frames(), 0);
        assert_eq!(p.p95_us(), step as u32);

        // Late frame resyncs grid without burst catch-up.
        let late = t + 20_000;
        assert_eq!(p.presented(late), Some(20_000));
        assert_eq!(p.dropped_frames(), 1);
        assert_eq!(p.wait_us(late + 1_000), step - 1_000);

        p.stop();
        assert!(p.is_due(late + 1));
        assert_eq!(p.presented(late + 1), None);
    }

    #[test]
    fn glass_quality_blur_radius_mapping() {
        assert_eq!(GlassQuality::Full.blur_radius(10), 10);
        assert_eq!(GlassQuality::Reduced.blur_radius(10), 5);
        assert_eq!(GlassQuality::Reduced.blur_radius(3), 2);
        assert_eq!(GlassQuality::Reduced.blur_radius(1), 1);
        assert_eq!(GlassQuality::Reduced.blur_radius(0), 0);
        assert_eq!(GlassQuality::FastFlat.blur_radius(10), 0);
    }

    #[test]
    fn soma_hook_default_off_exact_parity_with_stock_sequence() {
        let mut p = FramePacer::new(RefreshTarget::Hz60);
        assert_eq!(p.soma_mode(), 0);
        // Invalid bytes fail closed to Off (0).
        assert_eq!(p.set_soma_mode(3), 0);
        assert_eq!(p.set_soma_mode(u8::MAX), 0);

        // Rising bursts + sustained heat + calm recovery must match stock behavior identically.
        let mut trace = [0u32; 128];
        for (i, slot) in trace.iter_mut().enumerate() {
            *slot = match i {
                0..=2 => 8_000 + (i as u32) * 4_000, // 8k, 12k, 16k burst
                3..=50 => 15_000,                    // 3 hot windows -> Reduced
                51..=80 => 6_000,                    // 30 calm frames -> Full
                _ => 10_000,                         // 47 frames of 10k push 15k out of 64-sample ring
            };
        }
        for (i, &d) in trace.iter().enumerate() {
            p.record_frame(d);
            if i == 50 {
                assert_eq!(p.quality(), GlassQuality::Reduced);
                assert_eq!(p.p95_us(), 15_000);
            }
        }
        assert_eq!(p.soma_shadow_evaluations(), 0);
        assert_eq!(p.quality(), GlassQuality::Full);
        assert_eq!(p.step_down_count(), 1);
        assert_eq!(p.recovery_count(), 1);
        assert_eq!(p.dropped_frames(), 0);
        assert_eq!(p.p95_us(), 10_000);
    }

    #[test]
    fn soma_hook_shadow_tracks_counterfactual_without_mutating_quality() {
        let mut p = FramePacer::new(RefreshTarget::Hz60);
        assert_eq!(p.set_soma_mode(1), 1);

        // Feed rising burst that would trigger proactive step-down in On mode.
        assert_eq!(p.record_frame(8_000), GlassQuality::Full);
        assert_eq!(p.record_frame(12_000), GlassQuality::Full);
        assert_eq!(p.record_frame(16_000), GlassQuality::Full);
        assert!(p.soma_last_would_step_down());
        assert_eq!(p.step_down_count(), 0); // Shadow NEVER alters GlassQuality.

        // Next frame realizes overrun (> 16_667 us) -> counted as TP.
        assert_eq!(p.record_frame(18_500), GlassQuality::Full);
        assert_eq!(p.dropped_frames(), 1);
        let (tp, fp, tn, fn_cnt) = p.soma_confusion_counts();
        assert_eq!((tp, fp, tn, fn_cnt), (1, 0, 2, 0));
        assert_eq!(p.soma_shadow_evaluations(), 3);
        assert_eq!(p.step_down_count(), 0);
    }

    #[test]
    fn soma_hook_on_proactively_steps_down_and_auto_kills_on_regressions() {
        let mut p = FramePacer::new(RefreshTarget::Hz60);
        assert_eq!(p.set_soma_mode(2), 2);

        // Rising burst approaching 60 Hz deadline triggers proactive step-down
        // BEFORE the missed deadline and before 3 governor windows.
        assert_eq!(p.record_frame(8_000), GlassQuality::Full);
        assert_eq!(p.record_frame(12_000), GlassQuality::Full);
        assert_eq!(p.record_frame(16_000), GlassQuality::Reduced);
        assert_eq!(p.step_down_count(), 1);
        assert_eq!(p.dropped_frames(), 0);

        // Additional bursts cannot step past GlassQuality::FastFlat bound.
        assert_eq!(p.record_frame(8_000), GlassQuality::Reduced);
        assert_eq!(p.record_frame(12_000), GlassQuality::Reduced);
        assert_eq!(p.record_frame(16_000), GlassQuality::FastFlat);
        assert_eq!(p.record_frame(8_000), GlassQuality::FastFlat);
        assert_eq!(p.record_frame(12_000), GlassQuality::FastFlat);
        assert_eq!(p.record_frame(16_000), GlassQuality::FastFlat);
        assert_eq!(p.step_down_count(), 2);

        // 8 consecutive regressions latch auto-kill and revert switch to Off.
        for i in 0..7 {
            assert!(!p.soma_record_paired(10_000, 11_000, false, false), "step {i}");
            assert_eq!(p.soma_mode(), 2);
        }
        assert!(p.soma_record_paired(16_000, 17_500, false, true));
        assert!(p.soma_auto_killed());
        assert_eq!(p.soma_mode(), 0);

        // Cannot re-enable On while auto-kill is latched.
        assert_eq!(p.set_soma_mode(2), 0);
        assert!(!p.soma_enforce_switch());

        // Explicit gate reset unlocks switching again.
        p.soma_reset_gate();
        assert!(!p.soma_auto_killed());
        assert_eq!(p.set_soma_mode(2), 2);
    }

    #[test]
    fn soma_hook_shadow_off_shadow_and_reset_gate_clear_stale_state() {
        let mut p = FramePacer::new(RefreshTarget::Hz60);
        assert_eq!(p.set_soma_mode(1), 1);
        p.record_frame(4_000);
        p.record_frame(6_000);
        assert_eq!(p.soma_shadow_evaluations(), 1);
        assert!(p.soma_predicted_us() > 0);

        // Shadow -> Off -> Shadow clears pending prediction & predictor baseline.
        assert_eq!(p.set_soma_mode(0), 0);
        assert_eq!(p.soma_predicted_us(), 0);
        assert!(!p.soma_last_would_step_down());
        assert_eq!(p.set_soma_mode(1), 1);
        p.record_frame(16_000);
        assert_eq!(p.soma_predicted_us(), 16_000);
        assert!(!p.soma_last_would_step_down());
        assert_eq!(p.soma_shadow_evaluations(), 1);

        // soma_reset_gate clears pending prediction, predictor, and counters.
        p.soma_reset_gate();
        assert_eq!(p.soma_predicted_us(), 0);
        assert!(!p.soma_last_would_step_down());
        assert_eq!(p.soma_shadow_evaluations(), 0);
        p.record_frame(16_000);
        assert_eq!(p.soma_predicted_us(), 16_000);
        assert_eq!(p.soma_shadow_evaluations(), 0);
    }

    #[test]
    fn soma_hook_reactive_and_proactive_same_frame_drop_at_most_one_tier() {
        let mut p = FramePacer::new(RefreshTarget::Hz60);
        assert_eq!(p.set_soma_mode(2), 2);
        assert_eq!(p.quality(), GlassQuality::Full);

        // 46 hot frames (> 85% = 14_166 us, <= 16_667 us) fill 2 hot windows
        // and 14 frames of window 3 with flat slope (zero proactive step-down).
        for _ in 0..46 {
            assert_eq!(p.record_frame(14_200), GlassQuality::Full);
        }
        assert_eq!(p.hot_windows(), 2);

        // Frame 46 (rising_streak == 1): still Full, no proactive step-down yet.
        assert_eq!(p.record_frame(15_300), GlassQuality::Full);
        assert!(!p.soma_last_would_step_down());

        // Frame 47 completes hot window 3 (reactive: Full -> Reduced) AND
        // triggers proactive predictor advice (recommend_step_down == true).
        // Must NOT stack both step-downs on the same frame!
        let q = p.record_frame(16_400);
        assert!(p.soma_last_would_step_down());
        assert_eq!(q, GlassQuality::Reduced);
        assert_eq!(p.step_down_count(), 1);
    }

    #[test]
    fn soma_hook_micro_bench_record_frame_off_path() {
        use std::hint::black_box;
        use std::time::Instant;

        let mut p = FramePacer::new(RefreshTarget::Hz120);
        let start = Instant::now();
        let mut last = GlassQuality::Full;
        for i in 0..200_000u32 {
            last = black_box(p.record_frame(black_box(4_000 + (i & 1023))));
        }
        let elapsed = start.elapsed();
        assert_eq!(last, GlassQuality::Full);
        assert_eq!(p.total_frames(), 200_000);
        assert!(
            elapsed.as_millis() < 1_000,
            "FramePacer::record_frame Off path too slow: {elapsed:?}"
        );
    }
}
