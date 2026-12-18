// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Bluetooth audio between Bell (the sound server) and Cufflinks (the Bluetooth host):
//! - Playback ring (`Shared`): while an A2DP headset is connected, Bell puts its mix
//!   here instead of on the speakers, and Cufflinks encodes (SBC/AAC) and sends it.
//! - Capture & HFP Voice ring (`CaptureRing`): while an HFP headset is connected,
//!   Cufflinks pushes 8 kHz mono mic samples from `Host::mic()` (upsampled 6x to 48 kHz
//!   stereo) into the mic ring for Bell, and reads far-end call audio from Bell's
//!   speak ring (downsampled 6:1 to 8 kHz mono) into `Host::speak()`.
//!
//! One 256 KiB region, paired by BOOT between Bell and Cufflinks (kernel
//! `boot_memory::init_bluetooth`), no routes and no new operations.

use core::sync::atomic::{AtomicU32, Ordering};

/// The region, in Bell and in Cufflinks.
pub const SLOT: u64 = 1006;
pub const REGION_ID: u32 = 0x4404;
pub const BYTES: u64 = 256 * 1024;
pub const HEADER_BYTES: usize = 4096;
/// Playback frames the A2DP ring holds: 32768 (~0.68 s at 48 kHz stereo).
pub const FRAMES: u32 = 32_768;
/// Capture frames the HFP mic ring holds: 16384 (~0.34 s at 48 kHz stereo).
pub const CAPTURE_FRAMES: u32 = 16_384;
/// Far-end speaker frames the HFP call ring holds: 15360 (~0.32 s at 48 kHz stereo).
pub const SPEAK_FRAMES: u32 = 15_360;
pub const RATE: u32 = 48_000;
/// Resampling ratio between 48 kHz (Bell) and 8 kHz (HFP CVSD SCO).
pub const HFP_RATIO: usize = 6;

const PLAYBACK_OFFSET: usize = HEADER_BYTES;
const CAPTURE_OFFSET: usize = PLAYBACK_OFFSET + FRAMES as usize * 4;
const SPEAK_OFFSET: usize = CAPTURE_OFFSET + CAPTURE_FRAMES as usize * 4;
const _: () = assert!(SPEAK_OFFSET + SPEAK_FRAMES as usize * 4 == BYTES as usize);

const MAGIC: u32 = 0x4F44_5542; // "BUDO"
const W_MAGIC: usize = 0;
const W_SINK: usize = 4;
const W_WRITTEN: usize = 8;
const W_TAKEN: usize = 12;
const W_DROPPED: usize = 16;
const W_SINKS: usize = 20;
const W_MASTER: usize = 24;
const W_HEADSET_VOLUME: usize = 28;

// CaptureRing header words (within HEADER_BYTES = 4096).
const W_CAP_MAGIC: usize = 32;
const W_CAP_READY: usize = 36;
const W_CAP_VOICE_OPEN: usize = 40;
const W_CAP_LISTEN: usize = 44;
const W_CAP_MIC_WRITTEN: usize = 48;
const W_CAP_MIC_TAKEN: usize = 52;
const W_CAP_MIC_DROPPED: usize = 56;
const W_CAP_SPEAK_WRITTEN: usize = 60;
const W_CAP_SPEAK_TAKEN: usize = 64;

/// Set in `MASTER` once Bell has written it (a zeroed region says nothing).
pub const MASTER_VALID: u32 = 1 << 31;

/// The region, seen from either side. `base` must be [`BYTES`] long and 4-byte aligned.
#[derive(Clone, Copy)]
pub struct Shared { base: *mut u8 }

/// HFP headset microphone capture + far-end call speaker ring view inside [`Shared`].
#[derive(Clone, Copy)]
pub struct CaptureRing { base: *mut u8 }

impl Shared {
    /// # Safety
    /// `base` points at a live mapping of at least [`BYTES`] bytes for as long as this is used.
    pub unsafe fn at(base: *mut u8) -> Shared { Shared { base } }
    fn word(&self, at: usize) -> &AtomicU32 { unsafe { &*(self.base.add(at) as *const AtomicU32) } }
    fn load(&self, at: usize) -> u32 { self.word(at).load(Ordering::Acquire) }
    fn store(&self, at: usize, v: u32) { self.word(at).store(v, Ordering::Release) }
    fn frame(&self, index: u32) -> *mut [i16; 2] {
        unsafe { (self.base.add(PLAYBACK_OFFSET) as *mut [i16; 2]).add((index % FRAMES) as usize) }
    }

    /// Return the HFP [`CaptureRing`] view sharing this memory region.
    pub fn capture(&self) -> CaptureRing {
        CaptureRing { base: self.base }
    }

    /// Cufflinks: a headset is ready for audio (true) or gone (false). Turning the sink
    /// on starts an empty ring.
    pub fn set_sink(&self, on: bool) {
        if on {
            self.store(W_TAKEN, self.load(W_WRITTEN));
            self.store(W_SINKS, self.load(W_SINKS).wrapping_add(1));
            self.store(W_MAGIC, MAGIC);
        }
        self.store(W_SINK, on as u32);
    }
    /// Bell: whether its mix should go to a headset now.
    pub fn sink(&self) -> bool { self.load(W_MAGIC) == MAGIC && self.load(W_SINK) != 0 }
    pub fn sinks(&self) -> u32 { self.load(W_SINKS) }

    /// Bell: the master volume (0..=100) and mute, as the person set them.
    pub fn set_master(&self, volume: u8, muted: bool) { self.store(W_MASTER, MASTER_VALID | (muted as u32) << 8 | volume.min(100) as u32); }
    /// Cufflinks: the master volume and mute, once Bell has written them.
    pub fn master(&self) -> Option<(u8, bool)> {
        let w = self.load(W_MASTER);
        (w & MASTER_VALID != 0).then(|| (((w & 0xFF) as u8).min(100), w & 1 << 8 != 0))
    }
    /// Cufflinks: the headset applies the master volume itself (true) or not.
    pub fn set_headset_volume(&self, on: bool) { self.store(W_HEADSET_VOLUME, on as u32); }
    /// Bell: whether the mix going here should leave the master volume out (only while
    /// the sink is on).
    pub fn headset_volume(&self) -> bool { self.sink() && self.load(W_HEADSET_VOLUME) != 0 }
    pub fn dropped(&self) -> u32 { self.load(W_DROPPED) }

    /// Frames waiting for Cufflinks. A `TAKEN` ahead of `WRITTEN` or more than a ring
    /// behind (a side that went wrong) counts as empty or full, never more.
    pub fn queued(&self) -> u32 { self.load(W_WRITTEN).wrapping_sub(self.load(W_TAKEN)).min(FRAMES) }

    /// Bell: put frames in the ring; returns how many fit (the rest are dropped and counted).
    pub fn push(&self, frames: &[[i16; 2]]) -> usize {
        let w = self.load(W_WRITTEN);
        let used = w.wrapping_sub(self.load(W_TAKEN));
        let room = if used > FRAMES { 0 } else { (FRAMES - used) as usize };
        let n = frames.len().min(room);
        for (i, f) in frames[..n].iter().enumerate() { unsafe { self.frame(w.wrapping_add(i as u32)).write_volatile(*f) } }
        self.store(W_WRITTEN, w.wrapping_add(n as u32));
        if n < frames.len() { self.store(W_DROPPED, self.load(W_DROPPED).wrapping_add((frames.len() - n) as u32)); }
        n
    }
    /// Bell: put a period of little-endian i16 stereo bytes in the ring (as `push`).
    pub fn push_bytes(&self, bytes: &[u8]) -> usize {
        let mut pairs = [[0i16; 2]; 256];
        let mut done = 0;
        for chunk in bytes.chunks(256 * 4) {
            let n = chunk.len() / 4;
            for (i, f) in chunk.chunks_exact(4).enumerate() {
                pairs[i] = [i16::from_le_bytes([f[0], f[1]]), i16::from_le_bytes([f[2], f[3]])];
            }
            let took = self.push(&pairs[..n]);
            done += took;
            if took < n {
                // The rest of the period is dropped too.
                let rest = (bytes.len() / 4).saturating_sub(done + (n - took));
                self.store(W_DROPPED, self.load(W_DROPPED).wrapping_add(rest as u32));
                break;
            }
        }
        done
    }
    /// Cufflinks: copy up to `out.len()` waiting frames without taking them.
    pub fn peek(&self, out: &mut [[i16; 2]]) -> usize {
        let t = self.load(W_TAKEN);
        let n = (self.queued() as usize).min(out.len());
        for (i, o) in out[..n].iter_mut().enumerate() { *o = unsafe { self.frame(t.wrapping_add(i as u32)).read_volatile() }; }
        n
    }
    /// Cufflinks: take `n` frames (at most what is waiting).
    pub fn consume(&self, n: usize) {
        let n = (n as u32).min(self.queued());
        self.store(W_TAKEN, self.load(W_TAKEN).wrapping_add(n));
    }
}

impl CaptureRing {
    fn word(&self, at: usize) -> &AtomicU32 { unsafe { &*(self.base.add(at) as *const AtomicU32) } }
    fn load(&self, at: usize) -> u32 { self.word(at).load(Ordering::Acquire) }
    fn store(&self, at: usize, v: u32) { self.word(at).store(v, Ordering::Release) }

    fn mic_frame(&self, index: u32) -> *mut [i16; 2] {
        unsafe { (self.base.add(CAPTURE_OFFSET) as *mut [i16; 2]).add((index % CAPTURE_FRAMES) as usize) }
    }

    fn speak_frame(&self, index: u32) -> *mut [i16; 2] {
        unsafe { (self.base.add(SPEAK_OFFSET) as *mut [i16; 2]).add((index % SPEAK_FRAMES) as usize) }
    }

    /// Cufflinks: announce an HFP headset mic is available (`true`) or gone (`false`).
    pub fn set_ready(&self, on: bool) {
        if on {
            self.store(W_CAP_MIC_TAKEN, self.load(W_CAP_MIC_WRITTEN));
            self.store(W_CAP_SPEAK_TAKEN, self.load(W_CAP_SPEAK_WRITTEN));
            self.store(W_CAP_MAGIC, MAGIC);
        } else {
            self.store(W_CAP_VOICE_OPEN, 0);
        }
        self.store(W_CAP_READY, on as u32);
    }

    /// Bell: true while an HFP headset mic is paired and SLC-ready.
    pub fn is_ready(&self) -> bool {
        self.load(W_CAP_MAGIC) == MAGIC && self.load(W_CAP_READY) != 0
    }

    /// Cufflinks: mark whether the HFP SCO voice channel is open.
    pub fn set_voice_open(&self, on: bool) {
        if on {
            self.store(W_CAP_MIC_TAKEN, self.load(W_CAP_MIC_WRITTEN));
            self.store(W_CAP_SPEAK_TAKEN, self.load(W_CAP_SPEAK_WRITTEN));
            self.store(W_CAP_MAGIC, MAGIC);
        }
        self.store(W_CAP_VOICE_OPEN, on as u32);
    }

    /// Bell: true while the HFP SCO voice link is open.
    pub fn is_voice_open(&self) -> bool {
        self.is_ready() && self.load(W_CAP_VOICE_OPEN) != 0
    }

    /// Bell: request Cufflinks to open (`true`) or close (`false`) the HFP voice channel.
    pub fn set_listen(&self, on: bool) {
        self.store(W_CAP_LISTEN, on as u32);
    }

    /// Cufflinks: true when Bell (an app / Kaleidoscope) is actively listening to the BT mic.
    pub fn listen_wanted(&self) -> bool {
        self.load(W_CAP_LISTEN) != 0
    }

    /// Mic capture frames waiting for Bell (48 kHz stereo).
    pub fn mic_queued(&self) -> u32 {
        self.load(W_CAP_MIC_WRITTEN).wrapping_sub(self.load(W_CAP_MIC_TAKEN)).min(CAPTURE_FRAMES)
    }

    pub fn mic_dropped(&self) -> u32 {
        self.load(W_CAP_MIC_DROPPED)
    }

    /// Push 48 kHz stereo capture frames into the mic ring.
    pub fn push_mic(&self, frames: &[[i16; 2]]) -> usize {
        let w = self.load(W_CAP_MIC_WRITTEN);
        let used = w.wrapping_sub(self.load(W_CAP_MIC_TAKEN));
        let room = if used > CAPTURE_FRAMES { 0 } else { (CAPTURE_FRAMES - used) as usize };
        let n = frames.len().min(room);
        for (i, f) in frames[..n].iter().enumerate() {
            unsafe { self.mic_frame(w.wrapping_add(i as u32)).write_volatile(*f) };
        }
        self.store(W_CAP_MIC_WRITTEN, w.wrapping_add(n as u32));
        if n < frames.len() {
            self.store(
                W_CAP_MIC_DROPPED,
                self.load(W_CAP_MIC_DROPPED).wrapping_add((frames.len() - n) as u32),
            );
        }
        n
    }

    /// Cufflinks: push 8 kHz mono HFP mic samples (`Host::mic`), upsampled 6x to 48 kHz stereo.
    /// Returns the number of 8 kHz input samples accepted.
    pub fn push_mic_8k_mono(&self, samples: &[i16]) -> usize {
        let mut upsampled = [[0i16; 2]; 48 * HFP_RATIO];
        let mut done = 0usize;
        for chunk in samples.chunks(48) {
            let mut n = 0usize;
            for (idx, &s) in chunk.iter().enumerate() {
                let next = chunk.get(idx + 1).copied().unwrap_or(s);
                for k in 0..HFP_RATIO {
                    let v = (s as i32 * (HFP_RATIO - k) as i32 + next as i32 * k as i32) / HFP_RATIO as i32;
                    let v16 = v.clamp(i16::MIN as i32, i16::MAX as i32) as i16;
                    upsampled[n] = [v16, v16];
                    n += 1;
                }
            }
            let took = self.push_mic(&upsampled[..n]);
            done += took / HFP_RATIO;
            if took < n {
                break;
            }
        }
        done
    }

    /// Bell: pop up to `out.len()` 48 kHz stereo mic capture frames.
    pub fn pop_mic(&self, out: &mut [[i16; 2]]) -> usize {
        let t = self.load(W_CAP_MIC_TAKEN);
        let n = (self.mic_queued() as usize).min(out.len());
        for (i, o) in out[..n].iter_mut().enumerate() {
            *o = unsafe { self.mic_frame(t.wrapping_add(i as u32)).read_volatile() };
        }
        self.store(W_CAP_MIC_TAKEN, t.wrapping_add(n as u32));
        n
    }

    /// Far-end speaker frames waiting for Cufflinks (`Host::speak`).
    pub fn speak_queued(&self) -> u32 {
        self.load(W_CAP_SPEAK_WRITTEN).wrapping_sub(self.load(W_CAP_SPEAK_TAKEN)).min(SPEAK_FRAMES)
    }

    /// Bell: push 48 kHz stereo frames for the HFP headset speaker (`Host::speak`).
    pub fn push_speak(&self, frames: &[[i16; 2]]) -> usize {
        let w = self.load(W_CAP_SPEAK_WRITTEN);
        let used = w.wrapping_sub(self.load(W_CAP_SPEAK_TAKEN));
        let room = if used > SPEAK_FRAMES { 0 } else { (SPEAK_FRAMES - used) as usize };
        let n = frames.len().min(room);
        for (i, f) in frames[..n].iter().enumerate() {
            unsafe { self.speak_frame(w.wrapping_add(i as u32)).write_volatile(*f) };
        }
        self.store(W_CAP_SPEAK_WRITTEN, w.wrapping_add(n as u32));
        n
    }

    /// Bell: push little-endian i16 stereo bytes for the HFP headset speaker.
    pub fn push_speak_bytes(&self, bytes: &[u8]) -> usize {
        let mut pairs = [[0i16; 2]; 256];
        let mut done = 0;
        for chunk in bytes.chunks(256 * 4) {
            let n = chunk.len() / 4;
            for (i, f) in chunk.chunks_exact(4).enumerate() {
                pairs[i] = [i16::from_le_bytes([f[0], f[1]]), i16::from_le_bytes([f[2], f[3]])];
            }
            let took = self.push_speak(&pairs[..n]);
            done += took;
            if took < n {
                break;
            }
        }
        done
    }

    /// Cufflinks: pop 8 kHz mono samples (downsampled 6:1 from 48 kHz stereo) for `Host::speak`.
    pub fn pop_speak_8k_mono(&self, out: &mut [i16]) -> usize {
        let t = self.load(W_CAP_SPEAK_TAKEN);
        let avail_groups = (self.speak_queued() as usize) / HFP_RATIO;
        let groups = avail_groups.min(out.len());
        for g in 0..groups {
            let mut sum = 0i32;
            for k in 0..HFP_RATIO {
                let pair = unsafe { self.speak_frame(t.wrapping_add((g * HFP_RATIO + k) as u32)).read_volatile() };
                sum += (pair[0] as i32 + pair[1] as i32) / 2;
            }
            out[g] = (sum / HFP_RATIO as i32).clamp(i16::MIN as i32, i16::MAX as i32) as i16;
        }
        self.store(W_CAP_SPEAK_TAKEN, t.wrapping_add((groups * HFP_RATIO) as u32));
        groups
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn ring() {
        let mut mem = vec![0u32; BYTES as usize / 4];
        let s = unsafe { Shared::at(mem.as_mut_ptr() as *mut u8) };
        assert!(!s.sink());
        s.set_sink(true);
        assert!(s.sink() && s.sinks() == 1);
        let frames: Vec<[i16; 2]> = (0..1000).map(|i| [i as i16, -(i as i16)]).collect();
        assert_eq!(s.push(&frames), 1000);
        let mut out = [[0i16; 2]; 600];
        assert_eq!(s.peek(&mut out), 600);
        assert_eq!(out[599], [599, -599]);
        s.consume(600);
        assert_eq!(s.peek(&mut out), 400);
        assert_eq!(out[0], [600, -600]);
        s.consume(9999);
        assert_eq!(s.queued(), 0);
        // Full: the rest is dropped, never written over what waits.
        let big = vec![[7i16, 7]; FRAMES as usize + 10];
        assert_eq!(s.push(&big), FRAMES as usize);
        assert_eq!(s.dropped(), 10);
        assert_eq!(s.push(&frames), 0);
        // Wrapping counters and a re-armed sink start empty.
        s.consume(FRAMES as usize);
        assert_eq!(s.push(&frames), 1000);
        s.set_sink(false);
        assert!(!s.sink());
        s.set_sink(true);
        assert_eq!((s.queued(), s.sinks()), (0, 2));
        // Bell's period bytes.
        let bytes: Vec<u8> = [[1i16, -2], [300, -400]].iter().flat_map(|f| [f[0].to_le_bytes(), f[1].to_le_bytes()].concat()).collect();
        assert_eq!(s.push_bytes(&bytes), 2);
        let mut two = [[0i16; 2]; 2];
        assert_eq!(s.peek(&mut two), 2);
        assert_eq!(two, [[1, -2], [300, -400]]);
        // The master volume, and the headset applying it, only while the sink is on.
        assert_eq!(s.master(), None);
        s.set_master(250, true);
        assert_eq!(s.master(), Some((100, true)));
        s.set_master(35, false);
        assert_eq!(s.master(), Some((35, false)));
        s.set_headset_volume(true);
        assert!(s.headset_volume());
        s.set_sink(false);
        assert!(!s.headset_volume());
    }

    #[test]
    fn capture_ring_8k_to_48k_and_speak_roundtrip() {
        let mut mem = vec![0u32; BYTES as usize / 4];
        let s = unsafe { Shared::at(mem.as_mut_ptr() as *mut u8) };
        let cap = s.capture();
        assert!(!cap.is_ready());
        cap.set_ready(true);
        assert!(cap.is_ready());
        cap.set_voice_open(true);
        assert!(cap.is_voice_open());
        cap.set_listen(true);
        assert!(cap.listen_wanted());

        let mic_8k = [100i16, 200, -300, 400, 500, -600];
        assert_eq!(cap.push_mic_8k_mono(&mic_8k), 6);
        assert_eq!(cap.mic_queued(), (6 * HFP_RATIO) as u32);
        let mut bell_out = [[0i16; 2]; 64];
        assert_eq!(cap.pop_mic(&mut bell_out), 36);
        assert_eq!(bell_out[0], [100, 100]);
        assert_eq!(bell_out[6], [200, 200]);

        let far_48k = vec![[1200i16, 1200]; 24 * HFP_RATIO];
        assert_eq!(cap.push_speak(&far_48k), 24 * HFP_RATIO);
        let mut sco_8k = [0i16; 24];
        assert_eq!(cap.pop_speak_8k_mono(&mut sco_8k), 24);
        assert_eq!(sco_8k, [1200i16; 24]);

        cap.set_ready(false);
        assert!(!cap.is_ready());
        assert!(!cap.is_voice_open());
    }
}
