// SPDX-License-Identifier: GPL-3.0-only
//! Headphones (W3 / Megawave 6 P3): Bell's mix, from the `sex_pdx::bt_audio` region,
//! through `sex_bt::a2dp::A2dpSoakRing` to the headset's A2DP stream.
//!
//! - When a stream is ready (`Note::AudioReady` / `Note::AudioReadyAac`) Cufflinks turns
//!   the region's sink on, and Bell sends its mix there instead of to the speakers; when
//!   the stream or the link goes, the sink goes off and the speakers come back.
//! - Soak ring & pacing: `A2dpSoakRing` absorbs clock jitter between Bell and the
//!   Bluetooth controller, trims excess oldest frames smoothly if Bell runs past the high
//!   watermark, retains any unaccepted tail when `Host::play` hits `MEDIA_WINDOW`, and
//!   emits a click-free fade-out concealment tail + fade-in recovery on underrun.
//! - With nothing to play for `IDLE_SUSPEND` the stream is suspended (the headset may
//!   sleep its radio); sound in the region starts it again.
//! - A short chime plays when a headset's stream first starts: the receipt that the
//!   whole path (SBC/AAC, AVDTP, the radio) works, even before any program plays sound.

use alloc::vec::Vec;
use sex_bt::a2dp::{A2dpSoakRing, SoakPacer};
use sex_bt::aac;
use sex_bt::avdtp::{MediaCodec, State};
use sex_bt::host::Host;
use sex_pdx::bt_audio::{self, Shared};
use sex_pdx::memory_region::{QUERY_VIEW, READ, WRITE};
use sex_pdx::serial_record as log;

/// Frames sent ahead of real time when a stream (re)starts: 100 ms.
const LEAD: u64 = 4_800;
/// Frames per millisecond.
const PER_MS: u64 = bt_audio::RATE as u64 / 1000;
/// Bell may be this far ahead of the headset before the oldest frames are trimmed.
const MAX_BACKLOG: u32 = 36_000;
/// Silence long enough to suspend the stream, in ms.
const IDLE_SUSPEND: u64 = 3_000;
/// Interval between periodic soak telemetry lines while streaming, in ms (60 s).
const SOAK_REPORT_MS: u64 = 60_000;
/// Frames looked at per pass.
const CHUNK: usize = 2_048;

pub struct Audio {
    ring: Option<Shared>,
    handle: Option<u16>,
    /// Pacing: when this run of sound started, and frames sent since.
    t0: u64,
    sent: u64,
    last_sound: u64,
    last_report: u64,
    chime: Vec<[i16; 2]>,
    chimed: bool,
    soak: A2dpSoakRing,
    pending: Vec<[i16; 2]>,
    buf: Vec<[i16; 2]>,
    pub total: u64,
    pub dropped: u64,
}

/// Bhaskara's sine for a phase in degrees (0..360), times 32767.
fn sine(deg: u32) -> i32 {
    let (x, neg) = if deg >= 180 { (deg - 180, true) } else { (deg, false) };
    let p = (x * (180 - x)) as i64;
    let v = (4 * p * 32767 / (40_500 - p)) as i32;
    if neg { -v } else { v }
}

/// Two short rising notes, quiet.
fn chime() -> Vec<[i16; 2]> {
    let mut out = Vec::with_capacity(48 * 360);
    for (hz, ms) in [(880u32, 150u32), (1320, 210)] {
        let n = 48 * ms;
        for i in 0..n {
            let deg = ((i as u64 * hz as u64 * 360 / 48_000) % 360) as u32;
            // 5 ms ramps at both ends.
            let edge = i.min(n - 1 - i).min(240);
            let s = (sine(deg) as i64 * 6 * edge as i64 / (100 * 240)) as i16;
            out.push([s, s]);
        }
    }
    out
}

fn codec_name(h: &Host, handle: u16) -> &'static str {
    match h.audio_codec(handle) {
        Some(MediaCodec::Aac(_)) => "aac",
        _ => "sbc",
    }
}

fn codec_quantum(h: &Host, handle: u16) -> usize {
    match h.audio_codec(handle) {
        Some(MediaCodec::Aac(_)) => aac::SAMPLES_PER_FRAME,
        Some(MediaCodec::Sbc(c)) => c.samples(),
        None => 128,
    }
}

impl Audio {
    /// The region BOOT shares with Bell, checked (Bell's peer view, our length).
    fn region() -> Option<Shared> {
        let info = sex_pdx::memory_region_info(bt_audio::SLOT).ok()?;
        if info.region_id != bt_audio::REGION_ID || info.length != bt_audio::BYTES || info.peer_pd.is_none() { return None; }
        let v = sex_pdx::memory_region_full_view(bt_audio::SLOT, QUERY_VIEW | READ | WRITE).ok()?;
        (v.length >= bt_audio::BYTES && v.virtual_address != 0).then(|| unsafe { Shared::at(v.virtual_address as *mut u8) })
    }
    /// At start: log whether Bell's region is there.
    pub fn probe() { log!("[cufflinks.audio.route] ok={} slot={}", Self::region().is_some() as u8, bt_audio::SLOT); }

    pub fn new() -> Audio {
        let ring = Self::region();
        if let Some(r) = ring { r.set_sink(false); r.set_headset_volume(false); }
        Audio {
            ring,
            handle: None,
            t0: 0,
            sent: 0,
            last_sound: 0,
            last_report: 0,
            chime: Vec::new(),
            chimed: false,
            soak: A2dpSoakRing::default_48k(),
            pending: Vec::new(),
            buf: alloc::vec![[0; 2]; CHUNK],
            total: 0,
            dropped: 0,
        }
    }

    pub fn handle(&self) -> Option<u16> { self.handle }
    pub fn shared(&self) -> Option<Shared> { self.ring }
    /// True while an A2DP stream is actively streaming or playing the start chime (needs 1 ms pacing).
    pub fn is_streaming(&self, h: &Host) -> bool {
        self.handle.is_some_and(|handle| {
            h.audio_state(handle) == Some(State::Streaming) || !self.chime.is_empty()
        })
    }
    /// Bell's master volume (0..=100), once Bell has written it.
    pub fn master(&self) -> Option<u8> { self.ring?.master().map(|m| m.0) }
    /// Tell Bell the headset applies the master volume itself (AVRCP absolute volume).
    pub fn headset_volume(&self, on: bool) {
        if let Some(r) = self.ring { r.set_headset_volume(on); }
        log!("[cufflinks.audio.volume] headset={}", on as u8);
    }

    /// A stream is ready on `handle` (the first one wins while it lasts).
    pub fn ready(&mut self, handle: u16) {
        if self.handle.is_some_and(|h| h != handle) { return; }
        self.handle = Some(handle);
        self.t0 = 0;
        self.sent = 0;
        self.last_report = 0;
        self.chimed = false;
        self.soak.reset();
        self.pending.clear();
        if let Some(r) = self.ring { r.set_sink(true); }
    }
    /// It streams: the first time, queue the chime.
    pub fn streaming(&mut self, handle: u16) {
        if self.handle == Some(handle) && !self.chimed { self.chimed = true; self.chime = chime(); }
    }
    /// The stream or its link is gone.
    pub fn gone(&mut self, handle: u16) {
        if self.handle != Some(handle) { return; }
        let st = self.soak.stats();
        self.handle = None;
        self.chime.clear();
        self.pending.clear();
        self.soak.reset();
        if let Some(r) = self.ring { r.set_sink(false); }
        log!(
            "[cufflinks.audio.stopped] handle={:#06x} frames={} dropped={} underruns={} concealed={} recoveries={} trims={}",
            handle,
            self.total,
            self.dropped + st.dropped_frames,
            st.underrun_events,
            st.concealed_frames,
            st.recovery_events,
            st.backlog_trims
        );
    }

    /// Drain Bell's shared ring into the local soak ring only up to `target_watermark`,
    /// and never while the startup chime is still draining.
    fn ingest_from_bell(&mut self) {
        let Some(r) = self.ring else { return };
        let q = r.queued();
        if q > MAX_BACKLOG {
            let skip = (q - MAX_BACKLOG / 2) as usize;
            r.consume(skip);
            self.dropped += skip as u64;
        }
        let want = SoakPacer::ingest_budget(&self.soak, r.queued() as usize, self.chime.len(), CHUNK);
        if want == 0 { return; }
        let n = r.peek(&mut self.buf[..want]);
        if n > 0 {
            self.soak.push(&self.buf[..n]);
            r.consume(n);
        }
    }

    /// Send what the pace allows. True when something moved.
    pub fn pump(&mut self, h: &mut Host, now: u64) -> bool {
        let Some(handle) = self.handle else { return false };
        let quantum = codec_quantum(h, handle);
        let state = h.audio_state(handle);
        if state == Some(State::Streaming) {
            self.ingest_from_bell();
        }
        let ring_waiting = self.ring.map(|r| r.queued()).unwrap_or(0) as usize;
        let waiting = ring_waiting + self.soak.queued() + self.pending.len() + self.chime.len();
        let flush_sub_quantum = state == Some(State::Streaming)
            && self.pending.is_empty()
            && SoakPacer::should_flush_short_tail(&self.soak, ring_waiting, self.chime.len());
        if waiting < quantum && !flush_sub_quantum {
            if state == Some(State::Streaming) && now.saturating_sub(self.last_sound) > IDLE_SUSPEND {
                log!("[cufflinks.audio.idle] handle={:#06x} suspend=1", handle);
                self.soak.reset();
                self.pending.clear();
                h.suspend_audio(handle);
                return true;
            }
            return false;
        }
        if SoakPacer::should_refresh_sound_clock(&self.soak, ring_waiting, self.chime.len(), self.pending.len(), quantum) {
            self.last_sound = now;
        }
        match state {
            Some(State::Streaming) => {}
            Some(State::Open) => {
                self.soak.reset();
                self.pending.clear();
                h.resume_audio(handle);
                self.t0 = 0;
                return true;
            }
            _ => return false,
        }
        // Start the clock on a new or resumed stream; after an underrun, send at most the
        // lead again rather than everything the gap would allow.
        if self.t0 == 0 || self.t0 > now { self.t0 = now; self.sent = 0; self.last_report = now; }
        let allowed = (now - self.t0) * PER_MS + LEAD;
        if allowed > self.sent + 2 * LEAD { self.sent = allowed - LEAD; }
        if allowed <= self.sent { return false; }
        let want = ((allowed - self.sent) as usize).min(CHUNK);
        let mut moved = false;
        if !self.chime.is_empty() {
            let n = want.min(self.chime.len());
            let used = h.play(handle, &self.chime[..n]);
            self.chime.drain(..used);
            // A chime shorter than one frame at its end: drop it.
            if self.chime.len() < quantum { self.chime.clear(); }
            self.sent += used as u64;
            return used > 0;
        }
        if !self.pending.is_empty() {
            let n = want.min(self.pending.len());
            let used = h.play(handle, &self.pending[..n]);
            self.pending.drain(..used);
            self.sent += used as u64;
            self.total += used as u64;
            moved = used > 0;
        }
        if self.pending.is_empty() && allowed > self.sent {
            let rem = ((allowed - self.sent) as usize).min(CHUNK);
            let got = if SoakPacer::should_flush_short_tail(&self.soak, ring_waiting, self.chime.len()) {
                self.soak.flush_tail(&mut self.buf[..rem], quantum)
            } else {
                self.soak.pop_quantum(&mut self.buf[..rem], quantum)
            };
            if got > 0 {
                let used = h.play(handle, &self.buf[..got]);
                if used < got {
                    self.pending.extend_from_slice(&self.buf[used..got]);
                }
                self.sent += used as u64;
                self.total += used as u64;
                moved = used > 0;
            }
        }
        if !moved && ring_waiting == 0 && self.pending.is_empty() && self.soak.queued() == 0
            && now.saturating_sub(self.last_sound) > IDLE_SUSPEND
        {
            log!("[cufflinks.audio.idle] handle={:#06x} suspend=1", handle);
            self.soak.reset();
            h.suspend_audio(handle);
            return true;
        }
        if now.saturating_sub(self.last_report) >= SOAK_REPORT_MS {
            let st = self.soak.stats();
            self.last_report = now;
            log!(
                "[cufflinks.audio.soak] handle={:#06x} codec={} frames={} dropouts={} underruns={} concealed={} recoveries={} trims={} queued={}",
                handle,
                codec_name(h, handle),
                self.total,
                self.dropped + st.dropped_frames,
                st.underrun_events,
                st.concealed_frames,
                st.recovery_events,
                st.backlog_trims,
                self.soak.queued()
            );
        }
        moved
    }
}
