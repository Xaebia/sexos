// SPDX-License-Identifier: GPL-3.0-only
//! Animation frame pacing at 60 Hz.
//!
//! While a window animates, Display draws one frame per 1/60 s (16, 17, 17
//! ms, so three frames take exactly 50 ms) instead of as fast as its loop
//! spins, and sleeps in between. With no vblank interrupt from virtio-gpu,
//! the timer is the clock; a display engine that reports vblank can call
//! `presented` from its flip instead. Each paced frame's interval is kept
//! for the frame-time gate (`[display.frame.time]`).

/// 60 Hz default frame period in microseconds (rounded up: 16,667 us).
const STEP_US_60HZ: u64 = 16_667;
/// Intervals kept for percentiles.
const KEEP: usize = 128;

pub struct Pacer {
    /// Step per frame in microseconds, rounded up so pacing never runs faster than the panel
    /// (60 Hz = 16,667 us, 144 Hz = 6,945 us, 240 Hz = 4,167 us, 360 Hz = 2,778 us).
    step_us: u64,
    /// Active panel refresh rate in Hz (for telemetry).
    refresh_hz: u32,
    /// Next frame due, in microseconds.
    next_us: u64,
    last: u64,
    running: bool,
    intervals: [u16; KEEP],
    count: usize,
}

impl Pacer {
    pub const fn new() -> Self {
        Self { step_us: STEP_US_60HZ, refresh_hz: 60, next_us: 0, last: 0, running: false, intervals: [0; KEEP], count: 0 }
    }
    /// Configure pacing from the active display engine's refresh rate in millihertz (e.g. `360_000` = 360 Hz).
    /// Rounds the frame period up in microseconds so pacing never exceeds the panel refresh rate.
    pub fn set_refresh_mhz(&mut self, mhz: u32) {
        let clamped = mhz.clamp(30_000, 360_000) as u64;
        self.step_us = (1_000_000_000 + clamped - 1) / clamped;
        self.refresh_hz = ((clamped + 500) / 1000) as u32;
        self.running = false;
    }
    pub const fn refresh_hz(&self) -> u32 { self.refresh_hz }
    #[cfg(test)]
    pub const fn step_us(&self) -> u64 { self.step_us }
    /// True when the next animation frame may be drawn at `now` (ms).
    pub fn due(&self, now: u64) -> bool { !self.running || now.saturating_mul(1_000) >= self.next_us }
    /// Ms until the next frame is due (0 when due or not animating), rounded up.
    pub fn wait(&self, now: u64) -> u64 {
        let now_us = now.saturating_mul(1_000);
        if !self.running || now_us >= self.next_us { 0 } else { (self.next_us - now_us + 999) / 1_000 }
    }
    /// An animation frame was presented at `now`. Returns the interval since
    /// the previous one (None for the first frame of an animation).
    pub fn presented(&mut self, now: u64) -> Option<u64> {
        let interval = if self.running { Some(now.saturating_sub(self.last)) } else { None };
        // Stay on the active panel refresh grid; after a slow frame start again from now.
        let now_us = now.saturating_mul(1_000);
        let step = self.step_us;
        self.next_us = if self.running && self.next_us + step > now_us { self.next_us + step } else { now_us + step };
        self.last = now;
        self.running = true;
        if let Some(i) = interval { self.intervals[self.count % KEEP] = i.min(u16::MAX as u64) as u16; self.count += 1; }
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
    slow_threshold_ms: u16,
    refresh_hz: u32,
    last_ms: u16,
    max_ms: u16,
    hud: bool,
}

impl FrameMeter {
    pub const fn new() -> Self {
        Self {
            samples: [0; METER_KEEP],
            count: 0,
            total_frames: 0,
            slow_frames: 0,
            slow_threshold_ms: SLOW_THRESHOLD_MS,
            refresh_hz: 60,
            last_ms: 0,
            max_ms: 0,
            hud: false,
        }
    }
    pub fn set_refresh_mhz(&mut self, mhz: u32) {
        let clamped = mhz.clamp(30_000, 360_000);
        self.refresh_hz = (clamped + 500) / 1000;
        self.slow_threshold_ms = ((1_000_000 / clamped) + 1).max(3) as u16;
    }
    pub const fn refresh_hz(&self) -> u32 { self.refresh_hz }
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
        if ms >= self.slow_threshold_ms { self.slow_frames = self.slow_frames.wrapping_add(1); }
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

pub const MAX_PACED_OUTPUTS: usize = 4;

#[derive(Clone, Copy)]
struct OutputSlot {
    active: bool,
    monitor_id: u32,
    pacer: Pacer,
}

impl OutputSlot {
    const EMPTY: Self = Self {
        active: false,
        monitor_id: 0,
        pacer: Pacer::new(),
    };
}

impl Copy for Pacer {}
impl Clone for Pacer {
    fn clone(&self) -> Self { *self }
}

/// Independent per-monitor vblank pacer (`360 Hz` eDP + `60 Hz` 4K + `144 Hz` QHD).
pub struct MultiOutputPacer {
    slots: [OutputSlot; MAX_PACED_OUTPUTS],
}

impl MultiOutputPacer {
    pub const fn new() -> Self {
        Self { slots: [OutputSlot::EMPTY; MAX_PACED_OUTPUTS] }
    }

    pub fn configure(&mut self, monitor_id: u32, mhz: u32) -> bool {
        if let Some(slot) = self.slots.iter_mut().find(|s| s.active && s.monitor_id == monitor_id) {
            slot.pacer.set_refresh_mhz(mhz);
            return true;
        }
        if let Some(slot) = self.slots.iter_mut().find(|s| !s.active) {
            slot.active = true;
            slot.monitor_id = monitor_id;
            slot.pacer = Pacer::new();
            slot.pacer.set_refresh_mhz(mhz);
            return true;
        }
        false
    }

    pub fn remove(&mut self, monitor_id: u32) -> bool {
        if let Some(slot) = self.slots.iter_mut().find(|s| s.active && s.monitor_id == monitor_id) {
            *slot = OutputSlot::EMPTY;
            return true;
        }
        false
    }

    #[cfg(test)]
    pub fn active_count(&self) -> usize {
        self.slots.iter().filter(|s| s.active).count()
    }

    pub fn refresh_hz(&self, monitor_id: u32) -> Option<u32> {
        self.slots
            .iter()
            .find(|s| s.active && s.monitor_id == monitor_id)
            .map(|s| s.pacer.refresh_hz())
    }

    pub fn due(&self, monitor_id: u32, now_ms: u64) -> bool {
        self.slots
            .iter()
            .find(|s| s.active && s.monitor_id == monitor_id)
            .is_some_and(|s| s.pacer.due(now_ms))
    }

    pub fn presented(&mut self, monitor_id: u32, now_ms: u64) -> Option<u64> {
        let slot = self.slots.iter_mut().find(|s| s.active && s.monitor_id == monitor_id)?;
        slot.pacer.presented(now_ms)
    }

    #[cfg(test)]
    pub fn stop(&mut self, monitor_id: u32) {
        if let Some(slot) = self.slots.iter_mut().find(|s| s.active && s.monitor_id == monitor_id) {
            slot.pacer.stop();
        }
    }

    pub fn next_wake_ms(&self, now_ms: u64) -> Option<u64> {
        self.slots
            .iter()
            .filter(|s| s.active)
            .map(|s| s.pacer.wait(now_ms))
            .min()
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
    fn multi_output_pacer_mixed_360_60_and_144_and_25_cycle_soak() {
        let mut mp = MultiOutputPacer::new();
        assert!(mp.configure(0, 360_000));
        assert!(mp.configure(0x103, 60_000));
        assert!(mp.configure(0x104, 144_000));
        assert_eq!(mp.refresh_hz(0), Some(360));
        assert_eq!(mp.refresh_hz(0x103), Some(60));
        assert_eq!(mp.refresh_hz(0x104), Some(144));

        // Present all 3 at t=0ms:
        assert_eq!(mp.presented(0, 0), None);
        assert_eq!(mp.presented(0x103, 0), None);
        assert_eq!(mp.presented(0x104, 0), None);

        // At t=3ms: 360Hz (2.778ms) is due, 144Hz (6.945ms) & 60Hz (16.667ms) are NOT due.
        assert!(mp.due(0, 3));
        assert!(!mp.due(0x104, 3));
        assert!(!mp.due(0x103, 3));

        // At t=7ms: 144Hz is due, 60Hz is still NOT due.
        assert!(mp.due(0x104, 7));
        assert!(!mp.due(0x103, 7));

        // At t=17ms: 60Hz is due.
        assert!(mp.due(0x103, 17));

        // 25x hotplug configure/remove soak: zero leaked slots.
        for i in 0..25u32 {
            let id = 0x200 + (i % 3);
            assert!(mp.configure(id, 144_000));
            assert_eq!(mp.active_count(), 4);
            assert!(mp.remove(id));
            assert_eq!(mp.active_count(), 3);
        }
    }
}
