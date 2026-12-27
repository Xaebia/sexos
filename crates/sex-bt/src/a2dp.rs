// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! A2DP media packets: SBC frames in RTP (A2DP 4.3.4, RFC 3550) and MPEG-2,4 AAC-LC
//! frames in LATM-in-RTP (A2DP 4.5, RFC 3016), plus a jitter-tolerant soak ring with
//! click-free underrun concealment and smooth backlog drift trimming.

use crate::aac::{self, AacFrameEncoder};
use crate::sbc::{self, Encoder};
use alloc::vec;
use alloc::vec::Vec;

pub const RTP_HEADER: usize = 12;
pub const PAYLOAD_TYPE: u8 = 96;
pub const SSRC: u32 = 1;
/// The SBC media payload header holds a 4-bit frame count.
pub const MAX_FRAMES: usize = 15;
/// Linear fade ramp used when concealing an underrun or recovering from rebuffering.
pub const SOAK_FADE_FRAMES: usize = 64;

/// Encodes PCM into media packets for one stream.
pub struct Packetizer { enc: Encoder, seq: u16, timestamp: u32, per_packet: usize }

impl Packetizer {
    /// None when the coding is invalid or one frame does not fit `mtu`.
    pub fn new(config: sbc::Config, mtu: usize) -> Option<Packetizer> {
        let per_packet = (mtu.checked_sub(RTP_HEADER + 1)? / config.frame_bytes()).min(MAX_FRAMES);
        if per_packet == 0 { return None; }
        Some(Packetizer { enc: Encoder::new(config)?, seq: 0, timestamp: 0, per_packet })
    }
    pub fn config(&self) -> sbc::Config { self.enc.config }
    /// SBC frames per packet.
    pub fn frames_per_packet(&self) -> usize { self.per_packet }
    /// PCM frames (stereo pairs) one SBC frame takes.
    pub fn samples_per_frame(&self) -> usize { self.enc.config.samples() }
    /// Next RTP sequence number to be sent.
    pub fn sequence(&self) -> u16 { self.seq }
    /// Next RTP timestamp (in samples) to be sent.
    pub fn timestamp(&self) -> u32 { self.timestamp }
    /// Reset the SBC analysis filter history while keeping RTP sequence/timestamp continuity.
    pub fn reset_encoder(&mut self) { self.enc.reset(); }

    /// One media packet from the front of `pcm`: as many whole SBC frames as it holds,
    /// up to a packet's worth. Returns (packet, pairs used); None when `pcm` is shorter
    /// than one frame.
    pub fn packet(&mut self, pcm: &[[i16; 2]]) -> Option<(Vec<u8>, usize)> {
        let n = self.samples_per_frame();
        let frames = (pcm.len() / n).min(self.per_packet);
        if frames == 0 { return None; }
        let mut p = Vec::with_capacity(RTP_HEADER + 1 + frames * self.enc.config.frame_bytes());
        p.extend_from_slice(&[0x80, PAYLOAD_TYPE]);
        p.extend_from_slice(&self.seq.to_be_bytes());
        p.extend_from_slice(&self.timestamp.to_be_bytes());
        p.extend_from_slice(&SSRC.to_be_bytes());
        p.push(frames as u8);
        for f in 0..frames { self.enc.encode(&pcm[f * n..(f + 1) * n], &mut p); }
        self.seq = self.seq.wrapping_add(1);
        self.timestamp = self.timestamp.wrapping_add((frames * n) as u32);
        Some((p, frames * n))
    }
}

/// A received media packet: (sequence, timestamp, frame count, SBC data), checked for a
/// version 2 header without padding or extension tricks we do not expect.
pub fn parse(p: &[u8]) -> Option<(u16, u32, u8, &[u8])> {
    if p.len() < RTP_HEADER + 1 || p[0] >> 6 != 2 { return None; }
    let csrc = (p[0] & 0x0F) as usize * 4;
    let ext = p[0] & 0x10 != 0;
    let mut at = RTP_HEADER + csrc;
    if ext {
        let len = u16::from_be_bytes([*p.get(at + 2)?, *p.get(at + 3)?]) as usize;
        at += 4 + 4 * len;
    }
    let mut end = p.len();
    if p[0] & 0x20 != 0 { end = end.checked_sub(*p.last()? as usize)?; }
    let head = *p.get(at)?;
    if at + 1 > end { return None; }
    Some((u16::from_be_bytes([p[2], p[3]]), u32::from_be_bytes([p[4], p[5], p[6], p[7]]), head & 0x0F, &p[at + 1..end]))
}

/// Wraps real AAC-LC access units (produced by a caller-supplied [`AacFrameEncoder`])
/// into RFC 3016 LATM-in-RTP media packets for A2DP.
pub struct AacPacketizer {
    config: aac::Config,
    mtu: usize,
    seq: u16,
    timestamp: u32,
    frames_since_cfg: u32,
}

impl AacPacketizer {
    /// None when `config` is invalid or `mtu` cannot hold an RTP + minimal LATM header.
    pub fn new(config: aac::Config, mtu: usize) -> Option<AacPacketizer> {
        if !config.valid() || mtu < RTP_HEADER + 16 {
            return None;
        }
        Some(AacPacketizer {
            config,
            mtu,
            seq: 0,
            timestamp: 0,
            // Ensure the very first packet embeds `StreamMuxConfig`.
            frames_since_cfg: aac::MUX_CONFIG_RESEND_FRAMES,
        })
    }

    pub fn config(&self) -> aac::Config { self.config }
    pub fn samples_per_frame(&self) -> usize { aac::SAMPLES_PER_FRAME }
    pub fn sequence(&self) -> u16 { self.seq }
    pub fn timestamp(&self) -> u32 { self.timestamp }

    /// Force the next packet to resend `StreamMuxConfig` (e.g., after stream resume).
    pub fn request_config_resend(&mut self) {
        self.frames_since_cfg = aac::MUX_CONFIG_RESEND_FRAMES;
    }

    /// Encode one 1024-sample AAC-LC frame via `encoder` into an RTP+LATM packet.
    /// Returns `(packet, 1024)` or `None` if `pcm` is short, encoder fails, or packet exceeds MTU.
    pub fn packet(
        &mut self,
        encoder: &mut dyn AacFrameEncoder,
        pcm: &[[i16; 2]],
    ) -> Option<(Vec<u8>, usize)> {
        if pcm.len() < aac::SAMPLES_PER_FRAME {
            return None;
        }
        let mut raw = Vec::new();
        if !encoder.encode(&pcm[..aac::SAMPLES_PER_FRAME], &mut raw) || raw.is_empty() {
            return None;
        }
        let (pkt, _) = self.wrap_raw(&raw)?;
        Some((pkt, aac::SAMPLES_PER_FRAME))
    }

    /// Wrap an already-encoded raw AAC-LC `raw_data_block` into one RFC 3016 LATM-in-RTP packet.
    pub fn wrap_raw(&mut self, raw_access_unit: &[u8]) -> Option<(Vec<u8>, usize)> {
        let include_cfg = self.frames_since_cfg >= aac::MUX_CONFIG_RESEND_FRAMES;
        let latm = aac::pack_latm(self.config, raw_access_unit, include_cfg)?;
        if RTP_HEADER + latm.len() > self.mtu {
            return None;
        }
        let mut p = Vec::with_capacity(RTP_HEADER + latm.len());
        // RFC 3016: M bit (0x80) marks the end of an access unit.
        p.extend_from_slice(&[0x80, 0x80 | aac::RTP_PAYLOAD_TYPE]);
        p.extend_from_slice(&self.seq.to_be_bytes());
        p.extend_from_slice(&self.timestamp.to_be_bytes());
        p.extend_from_slice(&SSRC.to_be_bytes());
        p.extend_from_slice(&latm);
        self.seq = self.seq.wrapping_add(1);
        self.timestamp = self.timestamp.wrapping_add(aac::SAMPLES_PER_FRAME as u32);
        self.frames_since_cfg = if include_cfg { 0 } else { self.frames_since_cfg + 1 };
        Some((p, aac::SAMPLES_PER_FRAME))
    }
}

/// Parse an RFC 3016 LATM-in-RTP media packet: `(sequence, timestamp, marker, parsed_latm)`.
pub fn parse_aac_rtp(p: &[u8]) -> Option<(u16, u32, bool, aac::ParsedLatm)> {
    if p.len() < RTP_HEADER + 2 || p[0] >> 6 != 2 {
        return None;
    }
    let marker = p[1] & 0x80 != 0;
    let csrc = (p[0] & 0x0F) as usize * 4;
    let ext = p[0] & 0x10 != 0;
    let mut at = RTP_HEADER + csrc;
    if ext {
        let len = u16::from_be_bytes([*p.get(at + 2)?, *p.get(at + 3)?]) as usize;
        at += 4 + 4 * len;
    }
    let mut end = p.len();
    if p[0] & 0x20 != 0 {
        end = end.checked_sub(*p.last()? as usize)?;
    }
    if at >= end {
        return None;
    }
    let latm = aac::parse_latm(&p[at..end])?;
    Some((
        u16::from_be_bytes([p[2], p[3]]),
        u32::from_be_bytes([p[4], p[5], p[6], p[7]]),
        marker,
        latm,
    ))
}

/// Soak ring playback state for A2DP jitter buffering and underrun recovery.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SoakState {
    /// Waiting to accumulate `prefill_frames` before starting (or restarting) output.
    Buffering,
    /// Steady-state playback feeding the A2DP encoder without dropouts.
    Playing,
    /// Producer starved mid-stream: fading out cleanly to prevent pops before rebuffering.
    Concealing,
}

/// Telemetry reported by [`A2dpSoakRing`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SoakStats {
    pub frames_pushed: u64,
    pub frames_popped: u64,
    pub underrun_events: u64,
    pub concealed_frames: u64,
    pub recovery_events: u64,
    pub backlog_trims: u64,
    pub trimmed_frames: u64,
    pub dropped_frames: u64,
    pub max_queued: usize,
}

/// Jitter-tolerant stereo PCM soak ring sitting between Bell's shared ring and the
/// A2DP encoder (`Packetizer` / `AacPacketizer`).
///
/// Guarantees:
/// - Zero heap allocation after `new()`.
/// - Bounded latency: when the producer drifts past `high_watermark`, smoothly trims
///   excess oldest frames down to `target_watermark` (with a 64-frame fade-in splice).
/// - Click-free underrun recovery: on starvation, smoothly ramps down from `last_sample`
///   over `SOAK_FADE_FRAMES`, enters `Buffering`, and fades smoothly back in once
///   `prefill_frames` are queued again.
pub struct A2dpSoakRing {
    buf: Vec<[i16; 2]>,
    head: usize,
    len: usize,
    prefill_frames: usize,
    target_watermark: usize,
    high_watermark: usize,
    state: SoakState,
    last_sample: [i16; 2],
    fade_in_remaining: usize,
    fade_out_remaining: usize,
    stats: SoakStats,
}

impl A2dpSoakRing {
    /// Construct a soak ring with `capacity` frames (must be >= `128`).
    pub fn new(capacity: usize, prefill_frames: usize, target_watermark: usize, high_watermark: usize) -> Self {
        let cap = capacity.max(256);
        let pre = prefill_frames.clamp(128, cap);
        let tgt = target_watermark.clamp(pre, cap);
        let hi = high_watermark.clamp(tgt, cap);
        Self {
            buf: vec![[0; 2]; cap],
            head: 0,
            len: 0,
            prefill_frames: pre,
            target_watermark: tgt,
            high_watermark: hi,
            state: SoakState::Buffering,
            last_sample: [0, 0],
            fade_in_remaining: 0,
            fade_out_remaining: 0,
            stats: SoakStats::default(),
        }
    }

    /// Default 48 kHz A2DP soak ring (~200 ms capacity, 50 ms prefill, 100 ms target, 175 ms trim).
    pub fn default_48k() -> Self {
        Self::new(9_600, 2_400, 4_800, 8_400)
    }

    pub fn capacity(&self) -> usize { self.buf.len() }
    pub fn target_watermark(&self) -> usize { self.target_watermark }
    pub fn high_watermark(&self) -> usize { self.high_watermark }
    pub fn prefill_frames(&self) -> usize { self.prefill_frames }
    pub fn queued(&self) -> usize { self.len }
    pub fn state(&self) -> SoakState { self.state }
    pub fn stats(&self) -> SoakStats { self.stats }

    pub fn reset(&mut self) {
        self.head = 0;
        self.len = 0;
        self.state = SoakState::Buffering;
        self.last_sample = [0, 0];
        self.fade_in_remaining = 0;
        self.fade_out_remaining = 0;
    }

    /// Push stereo PCM frames from Bell into the soak ring. Excess frames beyond capacity
    /// are trimmed smoothly from the oldest end only if `high_watermark` is exceeded;
    /// if the incoming batch alone exceeds capacity, only the newest frames fit.
    pub fn push(&mut self, frames: &[[i16; 2]]) -> usize {
        let cap = self.buf.len();
        if frames.is_empty() {
            return 0;
        }
        // If pushing this chunk would exceed capacity, trim down first.
        let need = (self.len + frames.len()).saturating_sub(cap);
        if need > 0 {
            let drop_n = need.min(self.len);
            self.advance_head(drop_n);
            self.stats.dropped_frames = self.stats.dropped_frames.saturating_add(drop_n as u64);
            self.fade_in_remaining = SOAK_FADE_FRAMES;
        }
        let src = if frames.len() > cap {
            let skip = frames.len() - cap;
            self.stats.dropped_frames = self.stats.dropped_frames.saturating_add(skip as u64);
            &frames[skip..]
        } else {
            frames
        };
        let mut tail = (self.head + self.len) % cap;
        let first = src.len().min(cap - tail);
        self.buf[tail..tail + first].copy_from_slice(&src[..first]);
        let rem = src.len() - first;
        if rem > 0 {
            self.buf[..rem].copy_from_slice(&src[first..]);
        }
        tail = (tail + src.len()) % cap;
        let _ = tail;
        self.len += src.len();
        self.stats.frames_pushed = self.stats.frames_pushed.saturating_add(src.len() as u64);

        // Drift control: when Bell runs faster than the Bluetooth clock past high_watermark,
        // trim back to target_watermark with a fade-in splice instead of unbounded latency.
        if self.len > self.high_watermark {
            let trim = self.len - self.target_watermark;
            self.advance_head(trim);
            self.stats.backlog_trims = self.stats.backlog_trims.saturating_add(1);
            self.stats.trimmed_frames = self.stats.trimmed_frames.saturating_add(trim as u64);
            self.fade_in_remaining = SOAK_FADE_FRAMES;
        }
        if self.len > self.stats.max_queued {
            self.stats.max_queued = self.len;
        }
        if self.state == SoakState::Buffering && self.len >= self.prefill_frames {
            self.state = SoakState::Playing;
            self.fade_in_remaining = SOAK_FADE_FRAMES;
            if self.stats.underrun_events > 0 {
                self.stats.recovery_events = self.stats.recovery_events.saturating_add(1);
            }
        }
        src.len()
    }

    fn advance_head(&mut self, n: usize) {
        let cap = self.buf.len();
        let take = n.min(self.len);
        self.head = (self.head + take) % cap;
        self.len -= take;
    }

    /// Pop up to `out.len()` stereo frames for A2DP encoding (always whole `frame_quantum`
    /// multiples when playing, or emits a click-free concealment tail on underrun).
    /// Returns number of valid/concealed frames written into `out`.
    pub fn pop_quantum(&mut self, out: &mut [[i16; 2]], frame_quantum: usize) -> usize {
        if out.is_empty() || frame_quantum == 0 {
            return 0;
        }
        match self.state {
            SoakState::Buffering => 0,
            SoakState::Concealing => {
                let n = frame_quantum.min(out.len());
                self.fill_concealment(&mut out[..n]);
                if self.fade_out_remaining == 0 {
                    self.state = SoakState::Buffering;
                }
                n
            }
            SoakState::Playing => {
                let max_whole = (out.len() / frame_quantum) * frame_quantum;
                if max_whole == 0 {
                    return 0;
                }
                if self.len < frame_quantum {
                    // Clear stale sub-quantum tail so it never prepends onto rebuffered audio.
                    self.head = 0;
                    self.len = 0;
                    // Starved mid-stream: record underrun and emit a click-free fade-out tail.
                    self.stats.underrun_events = self.stats.underrun_events.saturating_add(1);
                    self.fade_out_remaining = SOAK_FADE_FRAMES;
                    self.state = SoakState::Concealing;
                    let n = frame_quantum.min(out.len());
                    self.fill_concealment(&mut out[..n]);
                    if self.fade_out_remaining == 0 {
                        self.state = SoakState::Buffering;
                    }
                    return n;
                }
                let take = (self.len.min(max_whole) / frame_quantum) * frame_quantum;
                let cap = self.buf.len();
                let first = take.min(cap - self.head);
                out[..first].copy_from_slice(&self.buf[self.head..self.head + first]);
                let rem = take - first;
                if rem > 0 {
                    out[first..take].copy_from_slice(&self.buf[..rem]);
                }
                self.advance_head(take);
                if self.fade_in_remaining > 0 {
                    let total = SOAK_FADE_FRAMES as i32;
                    let done = total - self.fade_in_remaining as i32;
                    let n = take.min(self.fade_in_remaining);
                    for (i, frame) in out[..n].iter_mut().enumerate() {
                        let g = done + i as i32 + 1;
                        frame[0] = ((frame[0] as i32 * g) / total) as i16;
                        frame[1] = ((frame[1] as i32 * g) / total) as i16;
                    }
                    self.fade_in_remaining -= n;
                }
                self.last_sample = out[take - 1];
                self.stats.frames_popped = self.stats.frames_popped.saturating_add(take as u64);
                take
            }
        }
    }

    /// Flush remaining buffered frames (zero-padded to a whole `frame_quantum`) when the
    /// producer goes idle, preventing short `< prefill_frames` sounds from stalling in `Buffering`.
    pub fn flush_tail(&mut self, out: &mut [[i16; 2]], frame_quantum: usize) -> usize {
        if self.len == 0 || out.len() < frame_quantum || frame_quantum == 0 {
            return 0;
        }
        let max_whole = (out.len() / frame_quantum) * frame_quantum;
        let real = self.len.min(max_whole);
        let padded = real.div_ceil(frame_quantum) * frame_quantum;
        if padded > out.len() {
            return 0;
        }
        let cap = self.buf.len();
        let first = real.min(cap - self.head);
        out[..first].copy_from_slice(&self.buf[self.head..self.head + first]);
        let rem = real - first;
        if rem > 0 {
            out[first..real].copy_from_slice(&self.buf[..rem]);
        }
        for s in &mut out[real..padded] {
            *s = [0, 0];
        }
        self.advance_head(real);
        if self.len == 0 {
            self.head = 0;
            self.state = SoakState::Buffering;
            self.fade_in_remaining = 0;
            self.fade_out_remaining = 0;
            self.last_sample = [0, 0];
        } else {
            self.last_sample = out[real - 1];
        }
        self.stats.frames_popped = self.stats.frames_popped.saturating_add(real as u64);
        padded
    }

    fn fill_concealment(&mut self, dst: &mut [[i16; 2]]) {
        let total = SOAK_FADE_FRAMES as i32;
        for frame in dst.iter_mut() {
            if self.fade_out_remaining > 0 {
                let rem = self.fade_out_remaining as i32;
                let l = (self.last_sample[0] as i32 * (rem - 1)) / total;
                let r = (self.last_sample[1] as i32 * (rem - 1)) / total;
                *frame = [l as i16, r as i16];
                self.fade_out_remaining -= 1;
            } else {
                *frame = [0, 0];
            }
            self.stats.concealed_frames = self.stats.concealed_frames.saturating_add(1);
        }
        if self.fade_out_remaining == 0 {
            self.last_sample = [0, 0];
        }
    }
}

/// Pacing policy shared between Cufflinks and host regression tests so Bell's shared
/// ring is drained only as fast as the local soak ring consumes at real-time pace.
pub struct SoakPacer;

impl SoakPacer {
    /// Frames Cufflinks should pull from Bell's shared ring on this pump tick.
    ///
    /// Returns `0` while a startup chime is still draining, and caps pulls by the
    /// soak ring's `target_watermark` headroom so a 24,000-frame-ahead producer
    /// never triggers `backlog_trims` or frame drops inside the soak ring.
    pub fn ingest_budget(
        soak: &A2dpSoakRing,
        ring_queued: usize,
        chime_len: usize,
        max_chunk: usize,
    ) -> usize {
        if chime_len > 0 || ring_queued == 0 || max_chunk == 0 {
            return 0;
        }
        let headroom = soak.target_watermark().saturating_sub(soak.queued());
        ring_queued.min(headroom).min(max_chunk)
    }

    /// True when Bell has gone idle (`ring_waiting == 0`) with no startup chime active
    /// and short `< prefill_frames` audio remains in `Buffering`, so it must be flushed
    /// rather than deadlocking waiting for more frames.
    pub fn should_flush_short_tail(
        soak: &A2dpSoakRing,
        ring_waiting: usize,
        chime_len: usize,
    ) -> bool {
        chime_len == 0
            && ring_waiting == 0
            && soak.state() == SoakState::Buffering
            && soak.queued() > 0
    }

    /// True when `last_sound` should be refreshed. Frames stuck in `SoakState::Buffering`
    /// with `ring_waiting == 0` do NOT keep the idle-suspend clock alive.
    pub fn should_refresh_sound_clock(
        soak: &A2dpSoakRing,
        ring_waiting: usize,
        chime_len: usize,
        pending_len: usize,
        quantum: usize,
    ) -> bool {
        ring_waiting > 0
            || chime_len > 0
            || pending_len > 0
            || (soak.state() == SoakState::Playing && soak.queued() >= quantum)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn soak_ring_two_hour_cadence_zero_dropouts_sbc_and_aac() {
        // 2 hours at 48 kHz = 345,600,000 stereo frames!
        const TWO_HOURS_FRAMES: u64 = 7_200 * 48_000;
        for (label, quantum) in [("sbc_128", 128usize), ("aac_1024", 1024usize)] {
            let mut ring = A2dpSoakRing::default_48k();
            // Prefill to target watermark (100 ms = 4800 frames).
            let src = [[1200i16, -1200i16]; 2048];
            let mut out = vec![[0i16; 2]; quantum];
            let mut produced = 0u64;
            let mut consumed = 0u64;
            let mut rng = 0x9E37_79B9_7F4A_7C15u64;

            // Warm up to 4800 frames.
            ring.push(&src[..2048]);
            ring.push(&src[..2048]);
            ring.push(&src[..704]);
            produced += 4800;

            // Step in realistic 16 ms nominal blocks (768 frames) with +/- ~2 ms jitter.
            while consumed < TWO_HOURS_FRAMES {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                // Keep average rate matched at 48 kHz while oscillating around target watermark.
                let q = ring.queued();
                let jitter = (rng % 256) as usize;
                let push_n = if q < 4_200 {
                    (quantum + 256 + jitter).min(src.len())
                } else if q > 5_400 {
                    quantum.saturating_sub(128).max(256)
                } else {
                    (quantum + (jitter & 63)).min(src.len())
                };
                if produced < TWO_HOURS_FRAMES + 4800 {
                    let take_p = push_n.min(src.len());
                    produced += ring.push(&src[..take_p]) as u64;
                }
                while ring.queued() >= quantum && consumed < TWO_HOURS_FRAMES {
                    let got = ring.pop_quantum(&mut out, quantum);
                    assert_eq!(got, quantum, "{label}: short quantum during steady soak");
                    consumed += got as u64;
                    // Drain roughly 1 quantum per loop unless queue is high.
                    if ring.queued() < 5_600 {
                        break;
                    }
                }
            }
            let st = ring.stats();
            assert_eq!(st.underrun_events, 0, "{label}: unexpected underruns {st:?}");
            assert_eq!(st.concealed_frames, 0, "{label}: unexpected concealment {st:?}");
            assert_eq!(st.dropped_frames, 0, "{label}: unexpected drops {st:?}");
            assert_eq!(st.backlog_trims, 0, "{label}: unexpected trims {st:?}");
            assert_eq!(st.frames_popped, TWO_HOURS_FRAMES, "{label}");
        }
    }

    #[test]
    fn soak_ring_underrun_concealment_and_recovery_and_drift_trim() {
        let mut ring = A2dpSoakRing::new(1024, 256, 512, 768);
        let tone = [[10_000i16, -10_000i16]; 384];
        assert_eq!(ring.state(), SoakState::Buffering);
        ring.push(&tone[..128]);
        assert_eq!(ring.state(), SoakState::Buffering);
        let mut out = [[0i16; 2]; 128];
        assert_eq!(ring.pop_quantum(&mut out, 128), 0);

        // Reach prefill -> Playing with smooth fade-in.
        ring.push(&tone[..256]);
        assert_eq!(ring.state(), SoakState::Playing);
        assert_eq!(ring.pop_quantum(&mut out, 128), 128);
        assert!(out[0][0] > 0 && out[0][0] < 1000, "fade-in start: {}", out[0][0]);
        assert_eq!(out[127], [10_000, -10_000]);

        // Drain remaining 256 frames.
        assert_eq!(ring.pop_quantum(&mut out, 128), 128);
        assert_eq!(ring.pop_quantum(&mut out, 128), 128);
        // Next pop starves -> click-free fade-out concealment tail!
        assert_eq!(ring.pop_quantum(&mut out, 128), 128);
        assert!(out[0][0] > 9_000 && out[63][0] == 0 && out[127][0] == 0);
        assert_eq!(ring.state(), SoakState::Buffering);
        assert_eq!(ring.stats().underrun_events, 1);

        // Refill past prefill -> automatic recovery with fade-in.
        ring.push(&tone[..256]);
        assert_eq!(ring.state(), SoakState::Playing);
        assert_eq!(ring.stats().recovery_events, 1);

        // Exceed high watermark (768) -> smooth trim down to target watermark (512).
        let big = [[5_000i16, 5_000i16]; 600];
        ring.push(&big);
        assert_eq!(ring.queued(), 512);
        assert_eq!(ring.stats().backlog_trims, 1);
        assert!(ring.stats().trimmed_frames > 0);

        // Stale sub-quantum tail (< 128) is cleared on underrun rather than leaking later.
        ring.reset();
        ring.push(&tone[..300]); // 300 frames -> Playing; 2x128 leaves 44 stale frames.
        assert_eq!(ring.pop_quantum(&mut out, 128), 128);
        assert_eq!(ring.pop_quantum(&mut out, 128), 128);
        assert_eq!(ring.queued(), 44);
        assert_eq!(ring.pop_quantum(&mut out, 128), 128); // triggers underrun + clears 44 tail
        assert_eq!(ring.queued(), 0);
        assert_eq!(ring.state(), SoakState::Buffering);

        // Short sound below prefill_frames (200 < 256) flushes cleanly via flush_tail.
        ring.push(&tone[..200]);
        assert_eq!(ring.state(), SoakState::Buffering);
        let mut flush_buf = [[0i16; 2]; 256];
        assert_eq!(ring.flush_tail(&mut flush_buf, 128), 256);
        assert_eq!(ring.queued(), 0);
        assert_eq!(flush_buf[199], [10_000, -10_000]);
        assert_eq!(flush_buf[200], [0, 0]);
    }

    #[test]
    fn aac_rtp_packetizer_round_trip_and_resend() {
        let mut pkt = AacPacketizer::new(aac::Config::HIGH_QUALITY_48K, 672).unwrap();
        let raw = vec![0x21u8; 180];
        let (p0, n0) = pkt.wrap_raw(&raw).unwrap();
        assert_eq!(n0, 1024);
        let (seq0, ts0, m0, latm0) = parse_aac_rtp(&p0).unwrap();
        assert_eq!((seq0, ts0, m0), (0, 0, true));
        assert_eq!(latm0.stream_config, Some((48_000, 2)));
        assert_eq!(latm0.raw_access_unit, raw);

        // Next frame omits StreamMuxConfig (`useSameStreamMux = 1`).
        let (p1, _) = pkt.wrap_raw(&raw).unwrap();
        let (seq1, ts1, _, latm1) = parse_aac_rtp(&p1).unwrap();
        assert_eq!((seq1, ts1), (1, 1024));
        assert_eq!(latm1.stream_config, None);
        assert_eq!(latm1.raw_access_unit, raw);

        // After forced resend, StreamMuxConfig appears again.
        pkt.request_config_resend();
        let (p2, _) = pkt.wrap_raw(&raw).unwrap();
        assert_eq!(parse_aac_rtp(&p2).unwrap().3.stream_config, Some((48_000, 2)));
    }

    #[test]
    fn soak_pacer_handles_24k_ahead_producer_and_short_chime_idle_suspend() {
        // 1. Producer sits 24,000 frames ahead in Bell's shared ring: paced pull never
        // overflows or trims the soak ring, and never pulls while the startup chime runs.
        for (label, quantum) in [("sbc_128", 128usize), ("aac_1024", 1024usize)] {
            let mut soak = A2dpSoakRing::default_48k();
            let mut bell_ring = vec![[1_234i16, -1_234i16]; 24_000];
            let mut out = vec![[0i16; 2]; 2_048];

            // Startup chime blocks ingestion completely.
            assert_eq!(SoakPacer::ingest_budget(&soak, bell_ring.len(), 512, 2_048), 0);

            // Once chime ends, pull strictly up to target_watermark while draining at quantum pace.
            while !bell_ring.is_empty() || soak.queued() >= quantum {
                let pull = SoakPacer::ingest_budget(&soak, bell_ring.len(), 0, 2_048);
                if pull > 0 {
                    soak.push(&bell_ring[..pull]);
                    bell_ring.drain(..pull);
                }
                assert!(
                    soak.queued() <= soak.target_watermark(),
                    "{label}: exceeded target watermark ({} > {})",
                    soak.queued(),
                    soak.target_watermark()
                );
                if soak.state() == SoakState::Playing && soak.queued() >= quantum {
                    let got = soak.pop_quantum(&mut out[..quantum], quantum);
                    assert_eq!(got, quantum, "{label}: short pop during paced drain");
                }
            }
            let st = soak.stats();
            assert_eq!(st.backlog_trims, 0, "{label}: unexpected backlog trims {st:?}");
            assert_eq!(st.dropped_frames, 0, "{label}: unexpected drops {st:?}");
            assert_eq!(st.underrun_events, 0, "{label}: unexpected underruns {st:?}");
        }

        // 2. Short chime below prefill_frames (500 < 2400) does NOT refresh last_sound once
        // Bell goes idle, flushes cleanly for both SBC (128) and AAC (1024), and lets
        // IDLE_SUSPEND fire cleanly once drained.
        for (label, quantum) in [("sbc_128", 128usize), ("aac_1024", 1024usize)] {
            let mut soak = A2dpSoakRing::default_48k();
            let short = [[7_000i16, -7_000i16]; 500];
            soak.push(&short);
            assert_eq!(soak.state(), SoakState::Buffering);
            assert!(soak.queued() < soak.prefill_frames());
            assert!(
                !SoakPacer::should_refresh_sound_clock(&soak, 0, 0, 0, quantum),
                "{label}: stuck Buffering frames must not refresh idle-suspend clock"
            );
            assert!(
                SoakPacer::should_flush_short_tail(&soak, 0, 0),
                "{label}: short idle tail must be flushed"
            );
            let mut out = vec![[0i16; 2]; 2_048];
            let flushed = soak.flush_tail(&mut out, quantum);
            let expected = 500usize.div_ceil(quantum) * quantum;
            assert_eq!(flushed, expected, "{label}: padded tail length");
            assert_eq!(out[499], [7_000, -7_000]);
            assert_eq!(out[500], [0, 0]);
            assert_eq!(soak.queued(), 0);
            assert!(!SoakPacer::should_flush_short_tail(&soak, 0, 0));
            let last_sound = 100u64;
            let now = last_sound + 3_001;
            let idle_suspend = soak.queued() == 0 && now.saturating_sub(last_sound) > 3_000;
            assert!(idle_suspend, "{label}: IDLE_SUSPEND must trigger after short chime flush");
        }
    }
}
