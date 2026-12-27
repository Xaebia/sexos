// SPDX-License-Identifier: GPL-3.0-only
//! Web Audio for pages: the graphs pages build (sex-js `op::AUDIO`) run here, in
//! `sex_webaudio`, a render quantum at a time, and what reaches their destinations
//! plays through the program's sound ring.
//!
//! A program has one ring. A playing `<video>`/`<audio>` keeps it (Web Audio is
//! silent meanwhile and its clock runs on ticks); once none plays, Web Audio takes
//! the ring when it has something to say and gives it back after two quiet seconds
//! or when an element starts playing (`release`, from `hush_media`).
//!
//! The microphone reaches the graphs through tap 0, which capture.rs fills; a
//! `MediaStreamAudioDestinationNode` writes a tap of its own (`Hub::read_tap`).
use alloc::boxed::Box;
use alloc::collections::{BTreeMap, VecDeque};
use alloc::rc::Rc;
use alloc::vec::Vec;
use core::cell::RefCell;
use sex_app::sound::Sound;
use sex_webaudio::{Decoded, Hub, QUANTUM};

/// Sound queued ahead of the card: 120 ms.
const LEAD: u64 = 5760;
/// Without the ring, time owed is capped at this (a stalled browser skips ahead).
const CREDIT_MAX: u64 = 4800;
/// Quiet quanta before the ring goes back: two seconds.
const QUIET_MAX: u32 = 750;

pub struct MediaMixStream {
    pub pcm: VecDeque<[i16; 2]>,
    pub volume: u8,
    pub muted: bool,
    pub playing: bool,
}

pub struct WebAudio {
    pub hub: Rc<RefCell<Hub>>,
    sound: Option<Sound>,
    last: u64,
    credit: u64,
    quiet: u32,
    /// Frames rendered, and of those heard (not silent), since the start.
    rendered: u64,
    heard: u64,
    peak: i32,
    logged: u64,
    playing: bool,
    /// Software-mixed PCM streams from `<video>`/`<audio>` elements sharing the ring.
    pub media_streams: BTreeMap<usize, MediaMixStream>,
}

impl WebAudio {
    pub fn new() -> WebAudio {
        let mut hub = Hub::new();
        hub.decoder = Some(decode);
        WebAudio { hub: Rc::new(RefCell::new(hub)), sound: None, last: 0, credit: 0, quiet: 0, rendered: 0, heard: 0, peak: 0, logged: 0, playing: false, media_streams: BTreeMap::new() }
    }

    pub fn running_graphs(&self) -> bool { self.hub.borrow().running() }

    pub fn active_media_mix(&self) -> bool {
        self.media_streams.values().any(|s| s.playing || !s.pcm.is_empty())
    }

    pub fn push_media_pcm(&mut self, node: usize, pcm: &[[i16; 2]], volume: u8, muted: bool, playing: bool) {
        let entry = self.media_streams.entry(node).or_insert_with(|| MediaMixStream {
            pcm: VecDeque::new(),
            volume,
            muted,
            playing,
        });
        entry.volume = volume;
        entry.muted = muted;
        entry.playing = playing;
        if !pcm.is_empty() && entry.pcm.len() < 48_000 * 2 {
            entry.pcm.extend(pcm.iter().copied());
        }
    }

    pub fn remove_media(&mut self, node: usize) {
        self.media_streams.remove(&node);
    }

    /// A media element is about to take the program's ring.
    pub fn release(&mut self) {
        if let Some(s) = self.sound.take() {
            // The ring is the element's now: closing it would close theirs.
            core::mem::forget(s);
            sex_pdx::serial_record!("[web.audio.ring] held=0 why=media");
        }
    }

    /// Takes the ring (the browser hushed its media elements first).
    pub fn take_ring(&mut self) {
        if self.sound.is_some() { return; }
        self.sound = Sound::open();
        self.quiet = 0;
        sex_pdx::serial_record!("[web.audio.ring] held={}", self.sound.is_some() as u8);
    }

    /// Renders what is due, software-mixing Web Audio graphs with any active `<video>`/`<audio>`
    /// streams so neither cuts off the other. `direct_media` is true only when a single media
    /// element directly holds the ring without Web Audio active.
    pub fn tick(&mut self, now: u64, direct_media: bool) -> (Option<u64>, bool) {
        let has_media_mix = self.active_media_mix();
        let mut hub = self.hub.borrow_mut();
        hub.prune();
        let graph_running = hub.running();
        if !graph_running && !has_media_mix {
            self.last = now;
            self.credit = 0;
            if self.playing { self.playing = false; sex_pdx::serial_record!("[web.audio.stopped] frames={} heard={}", self.rendered, self.heard); }
            if let Some(mut s) = self.sound.take() { s.close(); }
            return (None, false);
        }
        if direct_media && !has_media_mix { drop(hub); self.release(); hub = self.hub.borrow_mut(); }
        let elapsed = now.saturating_sub(self.last).min(1000);
        if !self.playing { self.playing = true; self.credit = LEAD / 2; self.logged = now; sex_pdx::serial_record!("[web.audio.running] contexts={} media_mix={}", hub.contexts.len(), has_media_mix as u8); }
        self.last = now;
        let mut due = match self.sound.as_ref() {
            Some(s) => LEAD.saturating_sub(s.pending()),
            None => { self.credit = (self.credit + elapsed * 48).min(CREDIT_MAX); self.credit }
        };
        let mut want = false;
        let mut q = [[0i32; 2]; QUANTUM];
        let mut frames: Vec<[i16; 2]> = Vec::new();
        while due >= QUANTUM as u64 {
            due -= QUANTUM as u64;
            if self.sound.is_none() { self.credit -= QUANTUM as u64; }
            let heard_graph = if graph_running { hub.render(&mut q) } else { q = [[0; 2]; QUANTUM]; false };
            // Mix active software media PCM streams into the same quantum buffer.
            let mut heard_media = false;
            for stream in self.media_streams.values_mut() {
                let vol = if stream.muted { 0 } else { stream.volume as i32 };
                for f in q.iter_mut() {
                    if let Some([l, r]) = stream.pcm.pop_front() {
                        if vol > 0 {
                            let l32 = (l as i32 * vol) / 100;
                            let r32 = (r as i32 * vol) / 100;
                            f[0] = f[0].saturating_add(l32);
                            f[1] = f[1].saturating_add(r32);
                            heard_media = true;
                        }
                    } else {
                        break;
                    }
                }
            }
            let heard = heard_graph || heard_media;
            self.rendered += QUANTUM as u64;
            if heard {
                self.heard += QUANTUM as u64;
                self.quiet = 0;
                for f in &q { self.peak = self.peak.max(f[0].abs()).max(f[1].abs()); }
                if self.sound.is_none() && (!direct_media || has_media_mix) { want = true; }
            } else {
                self.quiet = self.quiet.saturating_add(1);
            }
            if self.sound.is_some() { frames.extend(q.iter().map(|f| [sex_webaudio::clip(f[0]), sex_webaudio::clip(f[1])])); }
        }
        drop(hub);
        if let Some(s) = self.sound.as_mut() {
            if !frames.is_empty() { s.write(&frames); }
            if self.quiet > QUIET_MAX && !has_media_mix { if let Some(mut s) = self.sound.take() { s.close(); } sex_pdx::serial_record!("[web.audio.ring] held=0 why=quiet"); }
        }
        if now >= self.logged + 1000 {
            self.logged = now;
            sex_pdx::serial_record!("[web.audio.out] frames={} heard={} peak={} ring={}", self.rendered, self.heard, self.peak, self.sound.is_some() as u8);
            self.peak = 0;
        }
        (Some(20), want)
    }

    /// Dispatches for page `owner` (sources that ended).
    pub fn events(&mut self, owner: u64) -> Vec<alloc::string::String> {
        let mut hub = self.hub.borrow_mut();
        if !hub.events.iter().any(|(o, _)| *o == owner) { return Vec::new(); }
        let mut out = Vec::new();
        hub.events.retain(|(o, e)| if *o == owner { out.push(e.clone()); false } else { true });
        out
    }
}

/// `decodeAudioData` through sex-media's decoders: 48 kHz stereo.
fn decode(bytes: &[u8]) -> Option<Decoded> {
    let mut dec = sex_media::Decoder::open(Box::new(bytes.to_vec())).ok()?;
    if dec.info.sample_rate == 0 { return None; }
    let channels = dec.info.channels.max(1);
    let mut pix = [0u32; 1];
    let mut pcm = alloc::vec![[0i16; 2]; 4096];
    let mut frames = Vec::new();
    loop {
        match dec.next(&mut pix, 1, 1, &mut pcm) {
            Ok(sex_media::Next::Sound { frames: n, .. }) => frames.extend_from_slice(&pcm[..n.min(pcm.len())]),
            Ok(sex_media::Next::Picture { .. }) => {}
            _ => break,
        }
        // Ten minutes at most.
        if frames.len() > 48_000 * 600 { break; }
    }
    sex_pdx::serial_record!("[web.audio.decode] bytes={} frames={} channels={} codec={}", bytes.len(), frames.len(), channels, dec.info.audio_codec);
    if frames.is_empty() { return None; }
    Some(Decoded { rate: sex_webaudio::RATE, channels, frames })
}
