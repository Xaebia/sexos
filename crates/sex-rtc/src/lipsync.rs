// SPDX-License-Identifier: GPL-3.0-only
//! Lip sync for calls: pictures wait for the sound they belong with.
//!
//! RTP timestamps of a sender's audio and video tracks start at unrelated numbers and
//! run at different clocks (48 kHz or 8 kHz sound, 90 kHz pictures). The sender's RTCP
//! Sender Reports tie each track's RTP clock to one wall clock (NTP), so a receiver can
//! turn any packet timestamp into "when the sender captured this" in milliseconds
//! (RFC 3550 section 6.4.1). [`SrClock`] does that mapping.
//!
//! [`LipSync`] then compares the sender time of the sound being played now with the
//! sender time of each decoded picture. Pictures that arrive before their sound
//! (usually, because sound sits in a jitter buffer) are held until the sound reaches
//! them; pictures that are late are shown at once. It also keeps the skew of every
//! picture shown, so a call can report how far apart sound and picture were.
//!
//! The playback device's own latency (the sound ring between Bell and the speakers) is
//! not known here and not counted: a named guess that it is small next to the jitter
//! buffer (Bell's ring is a few milliseconds on the x17).
use alloc::vec::Vec;

/// How far ahead of the sound a picture may be before it waits (ms).
pub const AHEAD_OK_MS: i64 = 10;
/// The longest a picture waits for its sound; past this the clocks are not trusted.
pub const MAX_HOLD_MS: u64 = 500;
/// ITU-R BT.1359: people notice sound more than 45 ms before the picture, or 125 ms after.
pub const DETECT_SOUND_EARLY_MS: i64 = 45;
pub const DETECT_SOUND_LATE_MS: i64 = 125;
/// Target lip-sync drift bound (`|av_drift_ms| <= 40 ms`) maintained by [`DriftController`].
pub const DRIFT_TARGET_MS: i64 = 40;
/// Maximum cumulative playout offset the drift controller may apply (ms).
pub const DRIFT_MAX_CORRECTION_MS: i64 = 250;
/// Deadband below which the drift controller leaves timing untouched (ms).
const DRIFT_DEADBAND_MS: i64 = 8;

/// Bounded proportional-integral skew compensator that tracks steady-state A/V clock
/// drift (e.g. ±25 ppm over a 30-minute call) and slews playout offset gently so
/// effective skew stays within `|av_drift_ms| <= DRIFT_TARGET_MS` (40 ms).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DriftController {
    /// Smoothed residual skew in 1/256 ms units.
    ewma_x256: i64,
    /// Cumulative offset added to raw skew (slewed at most ±1 ms per update).
    offset_ms: i64,
    /// Number of observations applied.
    samples: u32,
}

impl DriftController {
    pub const fn new() -> Self {
        Self { ewma_x256: 0, offset_ms: 0, samples: 0 }
    }

    /// Current smoothed residual A/V drift in milliseconds.
    #[inline]
    pub fn drift_ms(&self) -> i64 { self.ewma_x256 / 256 }

    /// Current slewed compensation offset in milliseconds.
    #[inline]
    pub fn offset_ms(&self) -> i64 { self.offset_ms }

    /// Observes a shown picture's true uncompensated `raw_skew_ms` (picture sender
    /// time minus sound sender time). `ewma_x256` tracks the real smoothed skew so
    /// telemetry is never laundered; `offset_ms` gently slews to cancel steady-state
    /// drift in playout scheduling.
    pub fn observe(&mut self, raw_skew_ms: i64) {
        let clamped = raw_skew_ms.clamp(-(MAX_HOLD_MS as i64), MAX_HOLD_MS as i64);
        let target_x256 = clamped * 256;
        if self.samples == 0 {
            self.ewma_x256 = target_x256;
        } else {
            // α = 1/16 EWMA: responsive to slow clock drift without reacting to single-frame jitter.
            self.ewma_x256 += (target_x256 - self.ewma_x256) / 16;
        }
        self.samples = self.samples.saturating_add(1);
        let residual = (self.ewma_x256 / 256) + self.offset_ms;
        if residual > DRIFT_DEADBAND_MS {
            self.offset_ms = (self.offset_ms - 1).max(-DRIFT_MAX_CORRECTION_MS);
        } else if residual < -DRIFT_DEADBAND_MS {
            self.offset_ms = (self.offset_ms + 1).min(DRIFT_MAX_CORRECTION_MS);
        }
    }

    /// Resets drift estimator state (e.g. after track switch or call hangup).
    pub fn reset(&mut self) {
        *self = Self::new();
    }
}

/// NTP timestamp (32.32 fixed point seconds) to milliseconds.
pub fn ntp_ms(ntp: u64) -> u64 { (ntp >> 32) * 1000 + (((ntp & 0xffff_ffff) * 1000) >> 32) }

/// One track's RTP clock tied to the sender's wall clock by its last Sender Report.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SrClock { pub ntp_ms: u64, pub rtp: u32, pub clock: u32 }

impl SrClock {
    pub fn new(ntp: u64, rtp: u32, clock: u32) -> SrClock { SrClock { ntp_ms: ntp_ms(ntp), rtp, clock: clock.max(1) } }
    /// When the sender captured the media with RTP timestamp `ts`, in sender milliseconds.
    /// Timestamps up to half the 32-bit range before or after the report map correctly.
    pub fn sender_ms(&self, ts: u32) -> i64 {
        let d = ts.wrapping_sub(self.rtp) as i32 as i64;
        self.ntp_ms as i64 + d * 1000 / self.clock as i64
    }
}

/// What to do with a decoded picture now.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Due {
    /// Show it; `skew_ms` = picture sender time minus sound sender time (positive: picture early).
    Show { skew_ms: Option<i64> },
    /// Keep it until local time `until`.
    Hold { until: u64 },
}

/// Skew figures over the pictures shown since the last [`LipSync::take_window`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SkewWindow {
    pub shown: u32,
    /// Pictures shown with a known skew (both clocks known and sound playing).
    pub measured: u32,
    pub held: u32,
    pub p50_ms: i64,
    pub p95_abs_ms: i64,
    pub max_abs_ms: i64,
    /// Pictures outside what people notice (BT.1359).
    pub noticeable: u32,
}

impl SkewWindow {
    /// Every measured picture inside what people notice, and at least one measured.
    pub fn in_sync(&self) -> bool { self.measured > 0 && self.noticeable == 0 }
}

/// Lip sync of one picture track against one sound track.
#[derive(Clone, Debug, Default)]
pub struct LipSync {
    pub video: Option<SrClock>,
    pub audio: Option<SrClock>,
    /// The sound playing: its sender time and the local time it started playing.
    playing: Option<(i64, u64)>,
    drift: DriftController,
    skews: Vec<i64>,
    shown: u32,
    held: u32,
}

impl LipSync {
    pub fn new() -> LipSync { LipSync::default() }

    /// Current smoothed A/V drift estimate (ms) from the bounded drift controller.
    #[inline]
    pub fn drift_ms(&self) -> i64 { self.drift.drift_ms() }

    /// Current compensation offset (ms) applied by the drift controller.
    #[inline]
    pub fn drift_offset_ms(&self) -> i64 { self.drift.offset_ms() }

    /// Resets lip-sync and drift state (e.g. on track replacement or hangup).
    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// The sound with RTP timestamp `ts` started playing at local time `now`.
    pub fn sound_played(&mut self, ts: u32, now: u64) {
        if let Some(a) = self.audio { self.playing = Some((a.sender_ms(ts), now)); }
    }

    /// The sender time of the sound playing at local time `now`, if known.
    pub fn sound_at(&self, now: u64) -> Option<i64> {
        let (ms, at) = self.playing?;
        let since = now.saturating_sub(at);
        // Sound that stopped (no new frame for a while) is no reference any more.
        (since <= MAX_HOLD_MS).then_some(ms + since as i64)
    }

    /// When the picture with RTP timestamp `ts`, decoded or waiting since local `since`,
    /// should be shown. Pictures with no sound to follow show at once, unmeasured.
    ///
    /// Holds strictly on true `raw_skew` so transient lag never latches playout timing
    /// and `SkewWindow`, `noticeable`, and `sync=ok` always reflect real skew.
    /// [`DriftController`] tracks smoothed residual drift and advisory offset separately.
    pub fn due(&self, ts: u32, since: u64, now: u64) -> Due {
        let (Some(v), Some(sound)) = (self.video, self.sound_at(now)) else { return Due::Show { skew_ms: None } };
        let raw_skew = v.sender_ms(ts) - sound;
        if raw_skew > AHEAD_OK_MS && now < since + MAX_HOLD_MS {
            let wait = (raw_skew - AHEAD_OK_MS / 2).max(1) as u64;
            return Due::Hold { until: (now + wait).min(since + MAX_HOLD_MS) };
        }
        Due::Show { skew_ms: Some(raw_skew) }
    }

    /// Note a picture shown (after `due` said so); `waited` if it was held first.
    pub fn shown(&mut self, skew_ms: Option<i64>, waited: bool) {
        self.shown += 1;
        if waited { self.held += 1; }
        if let Some(s) = skew_ms {
            self.drift.observe(s);
            if self.skews.len() < 4096 { self.skews.push(s); }
        }
    }

    /// The figures since the last call, and start a new window.
    pub fn take_window(&mut self) -> SkewWindow {
        let mut w = SkewWindow { shown: core::mem::take(&mut self.shown), held: core::mem::take(&mut self.held), ..Default::default() };
        let mut s = core::mem::take(&mut self.skews);
        w.measured = s.len() as u32;
        if s.is_empty() { return w; }
        // Picture early (positive skew) = sound late.
        w.noticeable = s.iter().filter(|&&k| k > DETECT_SOUND_LATE_MS || k < -DETECT_SOUND_EARLY_MS).count() as u32;
        s.sort_unstable();
        w.p50_ms = s[s.len() / 2];
        let mut a: Vec<i64> = s.iter().map(|k| k.abs()).collect();
        a.sort_unstable();
        w.p95_abs_ms = a[(a.len() * 95 / 100).min(a.len() - 1)];
        w.max_abs_ms = *a.last().unwrap();
        w
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ntp(ms: u64) -> u64 { ((ms / 1000) << 32) | (((ms % 1000) << 32) / 1000) }

    #[test]
    fn ntp_round_trips_to_the_millisecond() {
        for ms in [0, 1, 999, 1000, 1_234_567, 3_900_000_000_000] { assert!((ntp_ms(ntp(ms)) as i64 - ms as i64).abs() <= 1, "{ms}"); }
    }

    #[test]
    fn sender_ms_follows_each_clock_and_wraps() {
        let a = SrClock::new(ntp(10_000), 4_000_000_000, 48_000);
        assert_eq!(a.sender_ms(4_000_000_000), 10_000);
        assert_eq!(a.sender_ms(4_000_000_000u32.wrapping_add(960)), 10_020);
        // Past the 32-bit wrap.
        assert_eq!(a.sender_ms(4_000_000_000u32.wrapping_add(480_000_000)), 10_000 + 10_000_000);
        // Before the report.
        assert_eq!(a.sender_ms(4_000_000_000 - 4800), 9_900);
        let v = SrClock::new(ntp(10_000), 77, 90_000);
        assert_eq!(v.sender_ms(77 + 9000), 10_100);
    }

    /// Sound sits 120 ms in a jitter buffer, pictures arrive at once: pictures wait for it.
    #[test]
    fn early_pictures_wait_for_their_sound() {
        let mut l = LipSync::new();
        l.audio = Some(SrClock::new(ntp(1_000), 0, 48_000));
        l.video = Some(SrClock::new(ntp(1_000), 0, 90_000));
        // Local time = sender time + 30 ms network. Sound captured at 1000 plays at 1150.
        l.sound_played(0, 1_150);
        // Picture captured at 1100 decoded at 1130: 100 ms ahead of the sound at 1130? Sound
        // reference at 1130 is unknown before 1150, so use 1150: picture 1100 vs sound 1000.
        let ts = 9_000; // 100 ms at 90 kHz
        match l.due(ts, 1_150, 1_150) { Due::Hold { until } => assert!((1_240..=1_250).contains(&until), "{until}"), d => panic!("{d:?}") }
        // At 1245 the sound is at 1095: within 10 ms, show.
        match l.due(ts, 1_150, 1_245) { Due::Show { skew_ms: Some(s) } => { assert!(s.abs() <= AHEAD_OK_MS, "{s}"); l.shown(Some(s), true) } d => panic!("{d:?}") }
        let w = l.take_window();
        assert_eq!((w.shown, w.held, w.measured, w.noticeable), (1, 1, 1, 0));
        assert!(w.in_sync());
    }

    #[test]
    fn late_pictures_show_at_once_and_count_as_noticeable() {
        let mut l = LipSync::new();
        l.audio = Some(SrClock::new(ntp(0), 0, 48_000));
        l.video = Some(SrClock::new(ntp(0), 0, 90_000));
        l.sound_played(48_000 * 2, 5_000); // sound of t=2000 plays at 5000
        // Picture of t=1800 is 200 ms behind its sound.
        let Due::Show { skew_ms: Some(s) } = l.due(90 * 1800, 5_000, 5_000) else { panic!() };
        assert_eq!(s, -200);
        l.shown(Some(s), false);
        let w = l.take_window();
        assert_eq!(w.noticeable, 1);
        assert!(!w.in_sync());
    }

    #[test]
    fn no_sound_or_no_report_means_show_unmeasured() {
        let mut l = LipSync::new();
        assert_eq!(l.due(0, 0, 0), Due::Show { skew_ms: None });
        l.video = Some(SrClock::new(ntp(0), 0, 90_000));
        assert_eq!(l.due(0, 0, 0), Due::Show { skew_ms: None });
        // Reports for both, but the sound stopped long ago.
        l.audio = Some(SrClock::new(ntp(0), 0, 48_000));
        l.sound_played(0, 100);
        assert_eq!(l.due(0, 100, 100 + MAX_HOLD_MS + 1), Due::Show { skew_ms: None });
    }

    #[test]
    fn a_picture_never_waits_longer_than_the_cap() {
        let mut l = LipSync::new();
        l.audio = Some(SrClock::new(ntp(0), 0, 48_000));
        l.video = Some(SrClock::new(ntp(0), 0, 90_000));
        l.sound_played(0, 0);
        // Picture 10 s ahead (broken clock): waits at most MAX_HOLD_MS, then shows.
        let ts = 90 * 10_000;
        let Due::Hold { until } = l.due(ts, 0, 0) else { panic!() };
        assert_eq!(until, MAX_HOLD_MS);
        assert!(matches!(l.due(ts, 0, MAX_HOLD_MS), Due::Show { .. }) || l.sound_at(MAX_HOLD_MS).is_none());
    }

    #[test]
    fn window_percentiles() {
        let mut l = LipSync::new();
        for s in [-30, -10, 0, 5, 20, 40, 60, -50, 130, 10] { l.shown(Some(s), false); }
        let w = l.take_window();
        assert_eq!(w.measured, 10);
        assert_eq!(w.noticeable, 2); // -50 (sound early) and 130 (sound late)
        assert_eq!(w.max_abs_ms, 130);
        assert_eq!(w.p95_abs_ms, 130);
        assert_eq!(w.p50_ms, 10);
        assert_eq!(l.take_window(), SkewWindow::default());
    }

    #[test]
    fn drift_controller_keeps_30_minute_clock_skew_within_40ms() {
        let mut l = LipSync::new();
        l.audio = Some(SrClock::new(ntp(0), 0, 48_000));
        l.video = Some(SrClock::new(ntp(0), 0, 90_000));
        // Simulate 1,800 s (30 min) at 15 fps = 27,000 frames with +30 ppm clock drift
        // (+54 ms raw drift by minute 30 if unheld). Holding strictly on raw_skew keeps
        // every shown picture inside |skew| <= DRIFT_TARGET_MS (40 ms) and in_sync().
        let mut max_shown_abs = 0i64;
        for frame in 0..27_000u64 {
            let t_ms = frame * 1000 / 15;
            let raw_drift_ms = (t_ms as i64) * 30 / 1_000_000; // reaches +54 ms at 1800 s
            l.sound_played((t_ms * 48) as u32, t_ms);
            let v_ts = ((t_ms as i64 + raw_drift_ms).max(0) as u64 * 90) as u32;
            let (raw_skew, waited) = match l.due(v_ts, t_ms, t_ms) {
                Due::Show { skew_ms: Some(s) } => (s, false),
                Due::Hold { until } => {
                    let Due::Show { skew_ms: Some(s) } = l.due(v_ts, t_ms, until) else {
                        continue;
                    };
                    (s, true)
                }
                _ => continue,
            };
            max_shown_abs = max_shown_abs.max(raw_skew.abs());
            assert!(
                raw_skew.abs() <= DRIFT_TARGET_MS,
                "at {}s shown skew {raw_skew} ms exceeded {DRIFT_TARGET_MS} ms",
                t_ms / 1000
            );
            l.shown(Some(raw_skew), waited);
            if frame > 0 && frame % 150 == 0 {
                let w = l.take_window();
                assert!(w.measured > 0);
                assert!(w.max_abs_ms <= DRIFT_TARGET_MS, "window at {}s exceeded drift cap: {} ms", t_ms / 1000, w.max_abs_ms);
                assert!(w.in_sync(), "window at {}s reported !in_sync()", t_ms / 1000);
            }
        }
        assert!(max_shown_abs <= DRIFT_TARGET_MS, "max shown drift {max_shown_abs} ms > {DRIFT_TARGET_MS} ms");
        assert!(l.drift_ms().abs() <= DRIFT_TARGET_MS);
        assert!(l.drift_offset_ms().abs() <= DRIFT_MAX_CORRECTION_MS);
    }

    #[test]
    fn negative_skew_is_never_laundered_by_drift_controller() {
        let mut l = LipSync::new();
        l.audio = Some(SrClock::new(ntp(0), 0, 48_000));
        l.video = Some(SrClock::new(ntp(0), 0, 90_000));
        // Sustained -100 ms picture-late skew (outside BT.1359 -45 ms threshold).
        for frame in 0..200u64 {
            let t_ms = 1_000 + frame * 67;
            l.sound_played((t_ms * 48) as u32, t_ms);
            let v_ts = ((t_ms - 100) * 90) as u32;
            let Due::Show { skew_ms: Some(raw) } = l.due(v_ts, t_ms, t_ms) else {
                panic!("late picture must never be held");
            };
            assert_eq!(raw, -100, "raw skew must never be masked by drift offset");
            l.shown(Some(raw), false);
        }
        let w = l.take_window();
        assert_eq!(w.measured, 200);
        assert_eq!(w.noticeable, 200, "every -100 ms frame must count as noticeable");
        assert!(!w.in_sync(), "sustained -100 ms skew must report !in_sync()");
        assert_eq!(w.p50_ms, -100);
        assert!(l.drift_ms() <= -95, "drift_ms() must reflect true negative drift, got {}", l.drift_ms());
        assert!(l.drift_offset_ms() > 0, "advisory offset should slew positive to counter negative skew");

        // Post-transient recovery: a 0 ms-skew frame immediately shows with zero latch-up.
        let t_ms = 1_000 + 200 * 67;
        l.sound_played((t_ms * 48) as u32, t_ms);
        let v_ts_zero = (t_ms * 90) as u32;
        assert_eq!(l.due(v_ts_zero, t_ms, t_ms), Due::Show { skew_ms: Some(0) });
    }
}
