// SPDX-License-Identifier: GPL-3.0-only
//! Pure `#![no_std]` refresh-aware scanout pacing, frame telemetry, and bounded
//! dirty-rect coalescing shared by `sexdisplay` and Kintsugi.
//!
//! Zero heap allocation, zero external dependencies, `#![forbid(unsafe_code)]`.

#![no_std]
#![forbid(unsafe_code)]

/// Minimum supported display panel refresh rate in millihertz (30 Hz).
pub const MIN_REFRESH_MHZ: u32 = 30_000;
/// Maximum supported display panel refresh rate in millihertz (360 Hz).
pub const MAX_REFRESH_MHZ: u32 = 360_000;
/// 60 Hz default frame period in microseconds (rounded up: 16,667 us).
const STEP_US_60HZ: u64 = 16_667;
/// Intervals kept for pacer percentiles.
const KEEP: usize = 128;

/// Refresh-aware scanout frame pacer (`30..=360 Hz`).
///
/// Rounds frame periods up in microseconds so pacing never exceeds the panel
/// refresh rate (e.g. 60 Hz = 16,667 us, 144 Hz = 6,945 us, 240 Hz = 4,167 us,
/// 360 Hz = 2,778 us).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScanoutPacer {
    step_us: u64,
    refresh_hz: u32,
    next_us: u64,
    last: u64,
    running: bool,
    intervals: [u16; KEEP],
    count: usize,
}

impl Default for ScanoutPacer {
    fn default() -> Self {
        Self::new()
    }
}

impl ScanoutPacer {
    pub const fn new() -> Self {
        Self {
            step_us: STEP_US_60HZ,
            refresh_hz: 60,
            next_us: 0,
            last: 0,
            running: false,
            intervals: [0; KEEP],
            count: 0,
        }
    }

    /// Configure pacing from the active display engine's refresh rate in millihertz
    /// (clamped to `30_000..=360_000`, e.g. `360_000` = 360 Hz).
    /// Rounds the frame period up in microseconds so pacing never exceeds the panel refresh rate.
    pub fn set_refresh_mhz(&mut self, mhz: u32) {
        let clamped = mhz.clamp(MIN_REFRESH_MHZ, MAX_REFRESH_MHZ) as u64;
        self.step_us = (1_000_000_000 + clamped - 1) / clamped;
        self.refresh_hz = ((clamped + 500) / 1000) as u32;
        self.running = false;
    }

    pub const fn refresh_hz(&self) -> u32 {
        self.refresh_hz
    }

    pub const fn step_us(&self) -> u64 {
        self.step_us
    }

    /// True when the next animation frame may be drawn at `now` (ms).
    pub fn due(&self, now: u64) -> bool {
        !self.running || now.saturating_mul(1_000) >= self.next_us
    }

    /// Ms until the next frame is due (0 when due or not animating), rounded up.
    pub fn wait(&self, now: u64) -> u64 {
        let now_us = now.saturating_mul(1_000);
        if !self.running || now_us >= self.next_us {
            0
        } else {
            (self.next_us - now_us + 999) / 1_000
        }
    }

    /// An animation frame was presented at `now` (ms). Returns the interval since
    /// the previous one (`None` for the first frame of an animation).
    pub fn presented(&mut self, now: u64) -> Option<u64> {
        let interval = if self.running {
            Some(now.saturating_sub(self.last))
        } else {
            None
        };
        let now_us = now.saturating_mul(1_000);
        let step = self.step_us;
        self.next_us = if self.running && self.next_us + step > now_us {
            self.next_us + step
        } else {
            now_us + step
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
    pub fn stop(&mut self) {
        self.running = false;
    }

    /// The `pct` percentile of kept intervals (ms), if any.
    pub fn percentile(&self, pct: usize) -> Option<u16> {
        let n = self.count.min(KEEP);
        if n == 0 {
            return None;
        }
        let mut v = self.intervals;
        let v = &mut v[..n];
        v.sort_unstable();
        Some(v[((n - 1) * pct.min(100)) / 100])
    }
}

/// Lightweight ring-buffered frame-time meter for telemetry and optional HUD.
const METER_KEEP: usize = 64;
/// Frames taking longer than a 60 Hz budget (17 ms) count as slow by default.
pub const SLOW_THRESHOLD_MS: u16 = 17;

#[derive(Clone, Debug, PartialEq, Eq)]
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

impl Default for FrameMeter {
    fn default() -> Self {
        Self::new()
    }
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
        let clamped = mhz.clamp(MIN_REFRESH_MHZ, MAX_REFRESH_MHZ);
        self.refresh_hz = (clamped + 500) / 1000;
        self.slow_threshold_ms = ((1_000_000 / clamped) + 1).max(3) as u16;
    }

    pub const fn refresh_hz(&self) -> u32 {
        self.refresh_hz
    }

    pub const fn slow_threshold_ms(&self) -> u16 {
        self.slow_threshold_ms
    }

    pub fn set_hud(&mut self, on: bool) -> bool {
        let changed = self.hud != on;
        self.hud = on;
        changed
    }

    pub fn hud_enabled(&self) -> bool {
        self.hud
    }

    pub fn record(&mut self, render_ms: u64) {
        let ms = render_ms.min(u16::MAX as u64) as u16;
        self.samples[self.count % METER_KEEP] = ms;
        self.count = self.count.wrapping_add(1);
        self.total_frames = self.total_frames.wrapping_add(1);
        if ms >= self.slow_threshold_ms {
            self.slow_frames = self.slow_frames.wrapping_add(1);
        }
        self.last_ms = ms;
        if ms > self.max_ms {
            self.max_ms = ms;
        }
    }

    pub fn last_ms(&self) -> u16 {
        self.last_ms
    }

    pub fn total_frames(&self) -> u64 {
        self.total_frames
    }

    pub fn slow_frames(&self) -> u64 {
        self.slow_frames
    }

    pub fn max_ms(&self) -> u16 {
        self.max_ms
    }

    pub fn percentile(&self, pct: usize) -> u16 {
        let n = self.count.min(METER_KEEP);
        if n == 0 {
            return 0;
        }
        let mut v = self.samples;
        let v = &mut v[..n];
        v.sort_unstable();
        v[((n - 1) * pct.min(100)) / 100]
    }

    /// Copies up to `out.len()` most-recent frame times in chronological order.
    pub fn recent(&self, out: &mut [u16]) -> usize {
        let n = self.count.min(METER_KEEP).min(out.len());
        let start = self.count.saturating_sub(n);
        for (i, dst) in out.iter_mut().take(n).enumerate() {
            *dst = self.samples[(start + i) % METER_KEEP];
        }
        n
    }
}

/// Maximum number of retained dirty rectangles before bounded coalescing.
pub const MAX_DIRTY_RECTS: usize = 16;

/// Axis-aligned damage rectangle in screen pixel coordinates.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DirtyRect {
    pub x: i32,
    pub y: i32,
    pub w: i32,
    pub h: i32,
}

impl DirtyRect {
    pub const EMPTY: Self = Self { x: 0, y: 0, w: 0, h: 0 };

    #[inline]
    pub const fn new(x: i32, y: i32, w: i32, h: i32) -> Self {
        Self { x, y, w, h }
    }

    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.w <= 0 || self.h <= 0
    }

    #[inline]
    pub const fn right(&self) -> i64 {
        (self.x as i64) + (self.w as i64)
    }

    #[inline]
    pub const fn bottom(&self) -> i64 {
        (self.y as i64) + (self.h as i64)
    }

    #[inline]
    pub const fn area(&self) -> u64 {
        if self.is_empty() {
            0
        } else {
            (self.w as u64) * (self.h as u64)
        }
    }

    #[inline]
    pub const fn intersects(&self, other: &Self) -> bool {
        !self.is_empty()
            && !other.is_empty()
            && (self.x as i64) < other.right()
            && self.right() > (other.x as i64)
            && (self.y as i64) < other.bottom()
            && self.bottom() > (other.y as i64)
    }

    #[inline]
    pub const fn contains(&self, other: &Self) -> bool {
        !self.is_empty()
            && !other.is_empty()
            && (self.x as i64) <= (other.x as i64)
            && (self.y as i64) <= (other.y as i64)
            && self.right() >= other.right()
            && self.bottom() >= other.bottom()
    }

    /// Bounding union of two non-empty rectangles, clamped to `i32` bounds.
    pub fn union(&self, other: &Self) -> Self {
        if self.is_empty() {
            return *other;
        }
        if other.is_empty() {
            return *self;
        }
        let x0 = (self.x as i64).min(other.x as i64);
        let y0 = (self.y as i64).min(other.y as i64);
        let x1 = self.right().max(other.right());
        let y1 = self.bottom().max(other.bottom());
        let w = (x1 - x0).clamp(0, i32::MAX as i64) as i32;
        let h = (y1 - y0).clamp(0, i32::MAX as i64) as i32;
        Self {
            x: x0.clamp(i32::MIN as i64, i32::MAX as i64) as i32,
            y: y0.clamp(i32::MIN as i64, i32::MAX as i64) as i32,
            w,
            h,
        }
    }

    /// Clips this rectangle to `(0, 0, vw, vh)`, returning `None` if empty after clipping.
    pub fn clamp_to_viewport(&self, vw: i32, vh: i32) -> Option<Self> {
        if self.is_empty() || vw <= 0 || vh <= 0 {
            return None;
        }
        let x0 = (self.x as i64).max(0);
        let y0 = (self.y as i64).max(0);
        let x1 = self.right().min(vw as i64);
        let y1 = self.bottom().min(vh as i64);
        if x1 <= x0 || y1 <= y0 {
            return None;
        }
        Some(Self {
            x: x0 as i32,
            y: y0 as i32,
            w: (x1 - x0) as i32,
            h: (y1 - y0) as i32,
        })
    }
}

/// Fixed-capacity (`MAX_DIRTY_RECTS = 16`) damage accumulator with overlap coalescing.
///
/// Zero heap allocations; when more than `MAX_DIRTY_RECTS` disjoint rectangles are
/// pushed, the pair yielding the smallest bounding-box area increase is merged so
/// all damaged pixels remain covered within the fixed `16`-rect budget.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DirtyRectAccumulator {
    rects: [DirtyRect; MAX_DIRTY_RECTS],
    count: usize,
}

impl Default for DirtyRectAccumulator {
    fn default() -> Self {
        Self::new()
    }
}

impl DirtyRectAccumulator {
    pub const fn new() -> Self {
        Self {
            rects: [DirtyRect::EMPTY; MAX_DIRTY_RECTS],
            count: 0,
        }
    }

    #[inline]
    pub const fn is_clean(&self) -> bool {
        self.count == 0
    }

    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.count == 0
    }

    #[inline]
    pub const fn len(&self) -> usize {
        self.count
    }

    #[inline]
    pub fn clear(&mut self) {
        self.count = 0;
    }

    #[inline]
    pub fn rects(&self) -> &[DirtyRect] {
        &self.rects[..self.count]
    }

    /// Accumulates a dirty rectangle, coalescing overlaps and bounding to `MAX_DIRTY_RECTS`.
    pub fn push(&mut self, mut rect: DirtyRect) {
        if rect.is_empty() {
            return;
        }

        // Fast-path: already covered by an existing rect.
        for i in 0..self.count {
            if self.rects[i].contains(&rect) {
                return;
            }
        }

        // Merge any intersecting or contained existing rects into `rect`, cascading
        // until a fixed point so transitive overlaps are fully coalesced.
        loop {
            let mut merged_any = false;
            let mut i = 0;
            while i < self.count {
                if rect.contains(&self.rects[i]) || rect.intersects(&self.rects[i]) {
                    rect = rect.union(&self.rects[i]);
                    self.count -= 1;
                    self.rects[i] = self.rects[self.count];
                    self.rects[self.count] = DirtyRect::EMPTY;
                    merged_any = true;
                } else {
                    i += 1;
                }
            }
            if !merged_any {
                break;
            }
        }

        if self.count < MAX_DIRTY_RECTS {
            self.rects[self.count] = rect;
            self.count += 1;
            return;
        }

        // All MAX_DIRTY_RECTS slots are disjoint and full: merge the candidate pair
        // (existing[i], existing[j]) or (existing[i], rect) with minimal wasted area.
        let mut best_waste = u64::MAX;
        let mut best_pair: Option<(usize, Option<usize>)> = None;

        for i in 0..self.count {
            let u = self.rects[i].union(&rect);
            let waste = u.area().saturating_sub(self.rects[i].area() + rect.area());
            if waste < best_waste {
                best_waste = waste;
                best_pair = Some((i, None));
            }
            for j in (i + 1)..self.count {
                let u_ij = self.rects[i].union(&self.rects[j]);
                let waste_ij = u_ij
                    .area()
                    .saturating_sub(self.rects[i].area() + self.rects[j].area());
                if waste_ij < best_waste {
                    best_waste = waste_ij;
                    best_pair = Some((i, Some(j)));
                }
            }
        }

        match best_pair {
            Some((i, None)) => {
                self.rects[i] = self.rects[i].union(&rect);
            }
            Some((i, Some(j))) => {
                self.rects[i] = self.rects[i].union(&self.rects[j]);
                self.rects[j] = rect;
            }
            None => {}
        }
    }

    /// Returns the minimal bounding rectangle covering all accumulated damage, if any.
    pub fn union_bounds(&self) -> Option<DirtyRect> {
        if self.count == 0 {
            return None;
        }
        let mut acc = self.rects[0];
        for i in 1..self.count {
            acc = acc.union(&self.rects[i]);
        }
        Some(acc)
    }

    /// Copies up to `out.len()` rects into `out` and removes them from the accumulator.
    pub fn drain(&mut self, out: &mut [DirtyRect]) -> usize {
        let n = self.count.min(out.len());
        out[..n].copy_from_slice(&self.rects[..n]);
        if n == self.count {
            self.count = 0;
        } else if n > 0 {
            let remaining = self.count - n;
            self.rects.copy_within(n..self.count, 0);
            self.count = remaining;
        }
        n
    }

    /// Returns all accumulated rects and resets the accumulator to clean.
    pub fn take_all(&mut self) -> ([DirtyRect; MAX_DIRTY_RECTS], usize) {
        let count = self.count;
        let out = self.rects;
        self.clear();
        (out, count)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn paces_at_sixty_hertz() {
        let mut p = ScanoutPacer::new();
        assert_eq!(p.refresh_hz(), 60);
        assert_eq!(p.step_us(), 16_667);
        assert!(p.due(1000) && p.wait(1000) == 0);
        assert_eq!(p.presented(1000), None);
        assert!(!p.due(1010));
        assert_eq!(p.wait(1010), 7);
        assert!(p.due(1017));
        let mut t = 1017;
        let mut frames = 0;
        while t < 1050 {
            if p.due(t) {
                p.presented(t);
                frames += 1;
            }
            t += 1;
        }
        assert_eq!(frames, 2, "three frames per 50 ms");
        assert!(p.percentile(99).unwrap() <= 17);
    }

    #[test]
    fn supports_30_to_360_hz_refresh_rates() {
        let mut p = ScanoutPacer::new();
        p.set_refresh_mhz(240_000);
        assert_eq!(p.refresh_hz(), 240);
        assert_eq!(p.step_us(), 4_167);
        assert_eq!(p.presented(0), None);
        assert!(!p.due(4));
        assert_eq!(p.wait(4), 1);
        assert!(p.due(5));

        p.set_refresh_mhz(360_000);
        assert_eq!(p.refresh_hz(), 360);
        assert_eq!(p.step_us(), 2_778);

        // Clamps below 30 Hz and above 360 Hz.
        p.set_refresh_mhz(10_000);
        assert_eq!(p.refresh_hz(), 30);
        p.set_refresh_mhz(500_000);
        assert_eq!(p.refresh_hz(), 360);
    }

    #[test]
    fn slow_frame_restarts_the_grid() {
        let mut p = ScanoutPacer::new();
        p.presented(0);
        assert_eq!(p.presented(100), Some(100));
        assert!(!p.due(110) && p.due(117));
        p.stop();
        assert!(p.due(118));
        assert_eq!(p.presented(118), None);
    }

    #[test]
    fn frame_meter_percentiles_and_refresh_thresholds() {
        let mut m = FrameMeter::new();
        assert!(!m.hud_enabled());
        assert!(m.set_hud(true));
        assert!(!m.set_hud(true));
        for ms in [4u64, 5, 6, 8, 10, 12, 14, 16, 18, 25] {
            m.record(ms);
        }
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

        m.set_refresh_mhz(240_000);
        assert_eq!(m.refresh_hz(), 240);
        assert_eq!(m.slow_threshold_ms(), 5);
    }

    #[test]
    fn dirty_rect_accumulator_coalesces_and_bounds_to_16() {
        let mut acc = DirtyRectAccumulator::new();
        assert!(acc.is_clean());
        acc.push(DirtyRect::EMPTY);
        assert!(acc.is_clean());

        // Overlapping rects coalesce into one.
        acc.push(DirtyRect::new(10, 10, 20, 20));
        acc.push(DirtyRect::new(20, 20, 20, 20));
        assert_eq!(acc.len(), 1);
        assert_eq!(acc.rects()[0], DirtyRect::new(10, 10, 30, 30));

        // Disjoint rects stay separate up to MAX_DIRTY_RECTS (16), then coalesce cleanly.
        acc.clear();
        for i in 0..24 {
            acc.push(DirtyRect::new(i * 100, 0, 20, 20));
        }
        assert_eq!(acc.len(), MAX_DIRTY_RECTS);
        let bounds = acc.union_bounds().unwrap();
        assert_eq!(bounds, DirtyRect::new(0, 0, 2320, 20));

        let (_taken, n) = acc.take_all();
        assert_eq!(n, MAX_DIRTY_RECTS);
        assert!(acc.is_clean());
    }
}
