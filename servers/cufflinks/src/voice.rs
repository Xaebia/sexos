// SPDX-License-Identifier: GPL-3.0-only
//! The headset's microphone (Hands-Free): which link has its Service Level Connection
//! up, the audio link SexUSB has to carry, the microphone samples pushed to Bell via
//! `sex_pdx::bt_audio::CaptureRing`, and far-end call audio pulled from Bell into `Host::speak()`.
//!
//! When an audio link comes up (`Note::VoiceOpen`) Cufflinks asks SexUSB for the
//! isochronous alternate setting that carries it (setting 2: one 16-bit CVSD channel),
//! and for setting 0 once it goes.
//!
//! The receipt: the first time a headset's Service Level Connection comes up in a run,
//! its microphone opens for `RECEIPT` ms and the level is logged, so a boot log shows
//! the whole path (HFP, eSCO, the isochronous endpoints) works before Bell listens.

use alloc::vec::Vec;
use sex_bt::host::Host;
use sex_pdx::bt_audio;
use sex_pdx::bt_hci::Shared;
use sex_pdx::serial_record as log;

/// USB alternate setting for one 16-bit voice channel.
const ALT_CVSD: u8 = 2;
/// Ticks (ms) between microphone level lines.
const REPORT: u64 = 1_000;
/// How long the receipt keeps the microphone open (ms).
const RECEIPT: u64 = 3_000;

pub struct Voice {
    /// Links whose Service Level Connection is up.
    ready: Vec<u16>,
    /// The link whose audio link is up, and its synchronous handle.
    open: Option<(u16, u16)>,
    samples: u64,
    speak_samples: u64,
    peak: i32,
    since: u64,
    buf: [i16; 240],
    speak_buf: [i16; 240],
    speak_pending: Vec<i16>,
    /// Whether Bell is currently asking to capture from the BT mic.
    bell_listening: bool,
    /// The receipt's link and when it ends; whether it ran this run.
    receipt: Option<(u16, u64)>,
    receipted: bool,
}

impl Voice {
    pub fn new() -> Voice {
        Voice {
            ready: Vec::new(),
            open: None,
            samples: 0,
            speak_samples: 0,
            peak: 0,
            since: 0,
            buf: [0; 240],
            speak_buf: [0; 240],
            speak_pending: Vec::new(),
            bell_listening: false,
            receipt: None,
            receipted: false,
        }
    }

    /// True while an HFP synchronous audio link is open (needs 1 ms sample draining).
    pub fn is_open(&self) -> bool { self.open.is_some() }

    /// Deadline (ticks) when the boot-receipt mic capture ends, if armed.
    pub fn next_deadline(&self) -> Option<u64> { self.receipt.map(|r| r.1) }

    /// A Service Level Connection is up. True: open the microphone now for the receipt.
    pub fn ready(&mut self, handle: u16, now: u64, audio: Option<bt_audio::Shared>) -> bool {
        if !self.ready.contains(&handle) { self.ready.push(handle); }
        if let Some(a) = audio {
            a.capture().set_ready(true);
        }
        if self.receipted { return false; }
        self.receipted = true;
        self.receipt = Some((handle, now + RECEIPT));
        log!("[cufflinks.voice.receipt] handle={:#06x} ms={}", handle, RECEIPT);
        true
    }

    pub fn open(&mut self, ring: &Shared, audio: Option<bt_audio::Shared>, handle: u16, sco: u16, now: u64) {
        self.open = Some((handle, sco));
        (self.samples, self.speak_samples, self.peak, self.since) = (0, 0, 0, now);
        self.speak_pending.clear();
        ring.set_sco_wanted(ALT_CVSD);
        if let Some(a) = audio {
            a.capture().set_voice_open(true);
        }
    }

    /// The audio link (or the whole link) went.
    pub fn closed(&mut self, ring: &Shared, audio: Option<bt_audio::Shared>, handle: u16) {
        if self.open.is_some_and(|o| o.0 == handle) {
            self.open = None;
            self.speak_pending.clear();
            ring.set_sco_wanted(0);
            if let Some(a) = audio {
                a.capture().set_voice_open(false);
            }
            log!("[cufflinks.voice.mic] handle={:#06x} samples={} speak={} closed=1", handle, self.samples, self.speak_samples);
        }
    }

    pub fn gone(&mut self, ring: &Shared, audio: Option<bt_audio::Shared>, handle: u16) {
        self.closed(ring, audio, handle);
        if self.receipt.is_some_and(|r| r.0 == handle) { self.receipt = None; }
        self.ready.retain(|h| *h != handle);
        if self.ready.is_empty() {
            self.bell_listening = false;
            if let Some(a) = audio {
                a.capture().set_ready(false);
            }
        }
    }

    /// Take the microphone's samples into Bell's `CaptureRing` and feed far-end call audio into `Host::speak()`.
    pub fn pump(&mut self, ring: &Shared, audio: Option<bt_audio::Shared>, h: &mut Host, now: u64) -> bool {
        if let Some((handle, _)) = self.receipt.filter(|r| now >= r.1) {
            self.receipt = None;
            log!("[cufflinks.voice.receipt] handle={:#06x} samples={} peak={} done=1", handle, self.samples, self.peak);
            if !self.bell_listening {
                h.stop_voice(handle);
            }
        }

        // Follow Bell's live mic capture demand across any ready HFP headset.
        let want_listen = audio.is_some_and(|a| a.capture().listen_wanted());
        if want_listen != self.bell_listening {
            self.bell_listening = want_listen;
            if let Some(&handle) = self.ready.first() {
                if want_listen {
                    log!("[cufflinks.voice.listen] handle={:#06x} on=1", handle);
                    h.start_voice(handle);
                } else if self.receipt.is_none() {
                    log!("[cufflinks.voice.listen] handle={:#06x} on=0", handle);
                    h.stop_voice(handle);
                }
            }
        }

        let Some((handle, sco)) = self.open else { return false };
        let mut moved = false;
        loop {
            let n = h.mic(handle, &mut self.buf);
            if n == 0 { break; }
            moved = true;
            self.samples += n as u64;
            for s in &self.buf[..n] { self.peak = self.peak.max((*s as i32).abs()); }
            if let Some(a) = audio {
                let _ = a.capture().push_mic_8k_mono(&self.buf[..n]);
            }
        }

        // Drain far-end call audio from Bell's speak ring and send it to the headset's speaker via Host::speak().
        if let Some(a) = audio {
            let n = a.capture().pop_speak_8k_mono(&mut self.speak_buf);
            if n > 0 {
                self.speak_pending.extend_from_slice(&self.speak_buf[..n]);
                let used = h.speak(handle, &self.speak_pending);
                if used > 0 {
                    self.speak_pending.drain(..used);
                    self.speak_samples += used as u64;
                    moved = true;
                }
                if self.speak_pending.len() > 2400 {
                    let drop_n = self.speak_pending.len() - 2400;
                    self.speak_pending.drain(..drop_n);
                }
            }
        }

        if now.saturating_sub(self.since) >= REPORT {
            log!(
                "[cufflinks.voice.mic] handle={:#06x} sco={:#06x} usb_alt={} samples={} speak={} peak={}",
                handle, sco, ring.sco_alt(), self.samples, self.speak_samples, self.peak
            );
            (self.peak, self.since) = (0, now);
        }
        moved
    }
}
