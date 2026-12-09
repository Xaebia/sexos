// SPDX-License-Identifier: GPL-3.0-only
//! Refresh-aware animation frame pacing (30–360 Hz, default 60 Hz).
//!
//! While a window animates, Display draws one frame per `1 / target_hz` s using
//! exact rational sub-millisecond accumulation (`1000` sub-ticks per frame in
//! `1 / target_hz`-ms units) instead of spinning as fast as its loop runs, and
//! sleeps in between. This keeps 60, 120, 144, 165, 240 (4.167 ms) and 360 Hz
//! (2.778 ms) free of cumulative drift on a 1 ms tick clock. With no vblank
//! interrupt from virtio-gpu, the timer is the clock; a display engine that
//! reports vblank can call `presented` from its flip instead. Each paced
//! frame's interval is kept for the frame-time gate (`[display.frame.time]`).

/// Default animation pacing rate when the display refresh rate is unknown.
pub const DEFAULT_HZ: u32 = 60;
/// Minimum supported pacing rate (Hz).
pub const MIN_HZ: u32 = 30;
/// Maximum supported pacing rate (Hz).
pub const MAX_HZ: u32 = 360;
/// Sub-ticks per frame in `1 / target_hz`-ms units (`1000 / target_hz` ms).
const SUB_PER_FRAME: u64 = 1000;
/// Intervals kept for percentiles.
const KEEP: usize = 128;

#[inline]
const fn clamp_hz(hz: u32) -> u32 {
    if hz < MIN_HZ {
        MIN_HZ
    } else if hz > MAX_HZ {
        MAX_HZ
    } else {
        hz
    }
}

pub struct Pacer {
    /// Target refresh rate in Hz (clamped to `MIN_HZ..=MAX_HZ`).
    target_hz: u32,
    /// Next frame due, in `1 / target_hz`-ms sub-ticks (exact `1000 / target_hz` ms steps).
    next_sub: u64,
    last: u64,
    running: bool,
    intervals: [u16; KEEP],
    count: usize,
}

impl Pacer {
    pub const fn new() -> Self {
        Self::with_hz(DEFAULT_HZ)
    }

    pub const fn with_hz(hz: u32) -> Self {
        Self {
            target_hz: clamp_hz(hz),
            next_sub: 0,
            last: 0,
            running: false,
            intervals: [0; KEEP],
            count: 0,
        }
    }

    /// Current target refresh rate in Hz.
    pub const fn target_hz(&self) -> u32 {
        self.target_hz
    }

    /// Update the target refresh rate (clamped to `MIN_HZ..=MAX_HZ`).
    /// If pacing is active, rebases the next deadline from the last presented tick.
    pub fn set_hz(&mut self, hz: u32) {
        let clamped = clamp_hz(hz);
        if self.target_hz == clamped {
            return;
        }
        self.target_hz = clamped;
        if self.running {
            self.next_sub = self.last.saturating_mul(clamped as u64).saturating_add(SUB_PER_FRAME);
        }
    }

    /// True when the next animation frame may be drawn at `now` (ms).
    pub fn due(&self, now: u64) -> bool {
        !self.running || now.saturating_mul(self.target_hz as u64) >= self.next_sub
    }

    /// Ms until the next frame is due (0 when due or not animating).
    pub fn wait(&self, now: u64) -> u64 {
        let hz = self.target_hz as u64;
        let now_sub = now.saturating_mul(hz);
        if !self.running || now_sub >= self.next_sub {
            0
        } else {
            (self.next_sub - now_sub + hz - 1) / hz
        }
    }

    /// An animation frame was presented at `now`. Returns the interval since
    /// the previous one (None for the first frame of an animation).
    pub fn presented(&mut self, now: u64) -> Option<u64> {
        let interval = if self.running { Some(now.saturating_sub(self.last)) } else { None };
        let now_sub = now.saturating_mul(self.target_hz as u64);
        // Stay on the target_hz grid; after a slow frame start again from now.
        self.next_sub = if self.running && self.next_sub.saturating_add(SUB_PER_FRAME) > now_sub {
            self.next_sub.saturating_add(SUB_PER_FRAME)
        } else {
            now_sub.saturating_add(SUB_PER_FRAME)
        };
        self.last = now;
        self.running = true;
        if let Some(i) = interval {
            self.intervals[self.count % KEEP] = i.min(u16::MAX as u64) as u16;
            self.count += 1;
        }
        interval
    }

    /// The animation ended: the next one starts a fresh grid.
    pub fn stop(&mut self) { self.running = false; }

    /// The `pct` percentile of kept intervals (ms), if any.
    pub fn percentile(&self, pct: usize) -> Option<u16> {
        let n = self.count.min(KEEP);
        if n == 0 { return None; }
        let mut v = self.intervals;
        let v = &mut v[..n];
        v.sort_unstable();
        Some(v[((n - 1) * pct.min(100)) / 100])
    }
}

/// Lightweight ring-buffered frame-time meter for telemetry and optional HUD.
const METER_KEEP: usize = 64;
/// Frames taking longer than a 60 Hz budget (17 ms) count as slow.
pub const SLOW_THRESHOLD_MS: u16 = 17;

pub struct FrameMeter {
    samples: [u16; METER_KEEP],
    count: usize,
    total_frames: u64,
    slow_frames: u64,
    last_ms: u16,
    max_ms: u16,
    hud: bool,
}

impl FrameMeter {
    pub const fn new() -> Self {
        Self { samples: [0; METER_KEEP], count: 0, total_frames: 0, slow_frames: 0, last_ms: 0, max_ms: 0, hud: false }
    }
    pub fn set_hud(&mut self, on: bool) -> bool {
        let changed = self.hud != on;
        self.hud = on;
        changed
    }
    pub fn hud_enabled(&self) -> bool { self.hud }
    pub fn record(&mut self, render_ms: u64) {
        let ms = render_ms.min(u16::MAX as u64) as u16;
        self.samples[self.count % METER_KEEP] = ms;
        self.count = self.count.wrapping_add(1);
        self.total_frames = self.total_frames.wrapping_add(1);
        if ms >= SLOW_THRESHOLD_MS { self.slow_frames = self.slow_frames.wrapping_add(1); }
        self.last_ms = ms;
        if ms > self.max_ms { self.max_ms = ms; }
    }
    pub fn last_ms(&self) -> u16 { self.last_ms }
    pub fn total_frames(&self) -> u64 { self.total_frames }
    pub fn slow_frames(&self) -> u64 { self.slow_frames }
    pub fn max_ms(&self) -> u16 { self.max_ms }
    pub fn percentile(&self, pct: usize) -> u16 {
        let n = self.count.min(METER_KEEP);
        if n == 0 { return 0; }
        let mut v = self.samples;
        let v = &mut v[..n];
        v.sort_unstable();
        v[((n - 1) * pct.min(100)) / 100]
    }
    /// Copies up to `out.len()` most-recent frame times in chronological order.
    pub fn recent(&self, out: &mut [u16]) -> usize {
        let n = self.count.min(METER_KEEP).min(out.len());
        let start = self.count.saturating_sub(n);
        for i in 0..n {
            out[i] = self.samples[(start + i) % METER_KEEP];
        }
        n
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn paces_at_sixty_hertz() {
        let mut p = Pacer::new();
        assert!(p.due(1000) && p.wait(1000) == 0);
        assert_eq!(p.presented(1000), None);
        assert!(!p.due(1010));
        assert_eq!(p.wait(1010), 7);
        assert!(p.due(1017));
        let mut t = 1017;
        let mut frames = 0;
        while t < 1050 { if p.due(t) { p.presented(t); frames += 1; } t += 1; }
        assert_eq!(frames, 2, "three frames per 50 ms");
        assert!(p.percentile(99).unwrap() <= 17);
    }
    #[test]
    fn slow_frame_restarts_the_grid() {
        let mut p = Pacer::new();
        p.presented(0);
        assert_eq!(p.presented(100), Some(100));
        assert!(!p.due(110) && p.due(117));
        p.stop();
        assert!(p.due(118));
        assert_eq!(p.presented(118), None);
    }
    #[test]
    fn frame_meter_percentiles_and_slow_count() {
        let mut m = FrameMeter::new();
        assert!(!m.hud_enabled());
        assert!(m.set_hud(true));
        assert!(!m.set_hud(true));
        for ms in [4u64, 5, 6, 8, 10, 12, 14, 16, 18, 25] { m.record(ms); }
        assert_eq!(m.total_frames(), 10);
        assert_eq!(m.slow_frames(), 2);
        assert_eq!(m.last_ms(), 25);
        assert_eq!(m.max_ms(), 25);
        assert_eq!(m.percentile(50), 10);
        assert_eq!(m.percentile(95), 18);
        assert_eq!(m.percentile(99), 18);
        let mut buf = [0u16; 4];
        assert_eq!(m.recent(&mut buf), 4);
        assert_eq!(buf, [14, 16, 18, 25]);
    }

    #[test]
    fn paces_accurately_across_high_refresh_rates_without_drift() {
        for hz in [60u32, 120, 144, 165, 240, 360] {
            let mut p = Pacer::with_hz(hz);
            assert_eq!(p.target_hz(), hz);
            let mut frames = 0u32;
            // Run for exactly 1000 ms on a 1 ms tick clock: must emit exactly `hz` frames.
            for t in 0..1000u64 {
                if p.due(t) {
                    p.presented(t);
                    frames += 1;
                }
            }
            assert_eq!(frames, hz, "expected exact {} frames in 1000 ms, got {}", hz, frames);
            // Max interval between consecutive frames is ceil(1000 / hz).
            let max_step = (1000 + hz - 1) / hz;
            assert!(
                p.percentile(99).unwrap() as u32 <= max_step,
                "hz={} p99={} exceeded max_step={}",
                hz,
                p.percentile(99).unwrap(),
                max_step
            );
        }
    }

    #[test]
    fn clamps_hz_and_updates_live_via_set_hz() {
        assert_eq!(Pacer::new().target_hz(), 60);
        assert_eq!(Pacer::with_hz(0).target_hz(), MIN_HZ);
        assert_eq!(Pacer::with_hz(15).target_hz(), MIN_HZ);
        assert_eq!(Pacer::with_hz(30).target_hz(), 30);
        assert_eq!(Pacer::with_hz(360).target_hz(), 360);
        assert_eq!(Pacer::with_hz(1000).target_hz(), MAX_HZ);

        let mut p = Pacer::new();
        p.presented(1000);
        // At 60 Hz, next frame is ~1017 ms.
        assert!(!p.due(1003));
        // Switch live to 360 Hz (~2.778 ms): next frame from last=1000 is due at 1003 ms.
        p.set_hz(360);
        assert_eq!(p.target_hz(), 360);
        assert!(!p.due(1002));
        assert_eq!(p.wait(1001), 2);
        assert!(p.due(1003));

        // Switch to 240 Hz (~4.167 ms) and verify wait from 1003.
        p.presented(1003);
        p.set_hz(240);
        assert_eq!(p.target_hz(), 240);
        assert!(!p.due(1007));
        assert_eq!(p.wait(1004), 4);
        assert!(p.due(1008));
    }
}
