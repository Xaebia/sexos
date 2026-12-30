// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! HFP 1.7 / 1.8 Wideband Speech (mSBC) encoder, decoder, H2 packet framing, and
//! packet-loss concealment (PLC) in pure integer arithmetic (`#![no_std]`, soft-float safe).
//!
//! Specification sources:
//! - Bluetooth Hands-Free Profile (HFP) 1.7 / 1.8 §5.7.2 & Appendix A:
//!   mSBC is modified SBC with fixed parameters (16 kHz, mono, 8 subbands, 15 blocks,
//!   loudness allocation, bitpool 26, syncword `0xAD`, header bytes 1..=2 zero, 57-byte
//!   frame carrying 120 PCM samples = 7.5 ms). Over HCI transparent synchronous links
//!   each frame travels in a 60-byte packet: 2-byte H2 header `[0x01, seq]` with `seq`
//!   cycling `[0x08, 0x38, 0xC8, 0xF8]`, 57-byte mSBC frame, and 1 zero padding byte.
//! - Reuses `sbc::{WINDOW8, allocate, crc8_bytes, BitWriter, analyse8_window,
//!   matrix8_synthesise, scale_from_max}` (A2DP 1.3 Appendix B) directly so no duplicate
//!   filter tables or transform logic are stored.

use crate::sbc::{self, Allocation, BitWriter, Config, Mode, WINDOW8};

/// mSBC frame syncword (HFP 1.7 Appendix A).
pub const SYNCWORD: u8 = 0xAD;
/// Wideband speech sample rate in Hz.
pub const SAMPLE_RATE: u32 = 16_000;
/// Subbands per block.
pub const SUBBANDS: usize = 8;
/// Blocks per mSBC frame (15 x 8 = 120 mono samples = 7.5 ms at 16 kHz).
pub const BLOCKS: usize = 15;
/// PCM samples per mSBC frame.
pub const FRAME_SAMPLES: usize = BLOCKS * SUBBANDS;
/// Bitpool value fixed by the HFP specification.
pub const BITPOOL: u8 = 26;
/// Raw encoded mSBC frame length in bytes (`4 + 4 + ceil(15 * 26 / 8) = 57`).
pub const FRAME_BYTES: usize = 57;
/// Total HCI/SCO transparent packet length (`2` H2 header + `57` mSBC + `1` pad).
pub const PACKET_BYTES: usize = 60;
/// First byte of the H2 synchronization header.
pub const H2_SYNC_BYTE: u8 = 0x01;
/// Cyclic second byte of the H2 synchronization header (HFP 1.7 §5.7.2).
pub const H2_SEQ_BYTES: [u8; 4] = [0x08, 0x38, 0xC8, 0xF8];

/// Equivalent SBC configuration used strictly to call `sbc::allocate` (the bit allocation
/// algorithm depends only on rate, subbands, mode, allocation method, and bitpool).
const ALLOC_CFG: Config = Config {
    rate: SAMPLE_RATE,
    blocks: 16,
    mode: Mode::Mono,
    allocation: Allocation::Loudness,
    subbands: SUBBANDS as u8,
    bitpool: BITPOOL,
};

const fn build_recip_levels() -> [u64; 17] {
    let mut tbl = [0u64; 17];
    let mut n = 2usize;
    while n <= 16 {
        let d = ((1u32 << n) - 1) as u128;
        let q = (1u128 << 64) / d;
        let r = (1u128 << 64) % d;
        tbl[n] = (q + if r != 0 { 1 } else { 0 }) as u64;
        n += 1;
    }
    tbl
}

/// Exact `ceil(2^64 / (2^n - 1))` reciprocals for `n in 2..=16`.
/// For any `num < 2^48` and `d = 2^n - 1 < 2^16`, `((num as u128 * RECIP_LEVELS[n]) >> 64)`
/// equals `num / d` exactly. mSBC reconstruction has `num <= (2 * 65535 + 1) << 24 < 2^42`.
const RECIP_LEVELS: [u64; 17] = build_recip_levels();

/// Compute the mSBC CRC-8 over header bytes 1..=2 (`0x00, 0x00`) and the 8 scale factors.
/// Returns `0` when `frame` is shorter than 8 bytes (never panics).
pub fn frame_crc(frame: &[u8]) -> u8 {
    if frame.len() < 8 {
        return 0;
    }
    let crc = sbc::crc8_bytes(0x0F, &frame[1..3]);
    sbc::crc8_bytes(crc, &frame[4..8])
}

/// Validate an mSBC frame's length, syncword, reserved header bytes, and CRC-8.
pub fn check_frame(frame: &[u8]) -> bool {
    frame.len() >= FRAME_BYTES
        && frame[0] == SYNCWORD
        && frame[1] == 0x00
        && frame[2] == 0x00
        && frame_crc(frame) == frame[3]
}

/// Buffered MSB-first bit reader loading 32-bit big-endian words on refill.
struct BitReader<'a> {
    src: &'a [u8],
    acc: u64,
    bits: u32,
    pos: usize,
}

impl<'a> BitReader<'a> {
    #[inline]
    fn new(src: &'a [u8]) -> Self {
        Self { src, acc: 0, bits: 0, pos: 0 }
    }

    #[inline]
    fn refill(&mut self) {
        if self.bits <= 31 && self.pos + 4 <= self.src.len() {
            let word = u32::from_be_bytes([
                self.src[self.pos],
                self.src[self.pos + 1],
                self.src[self.pos + 2],
                self.src[self.pos + 3],
            ]);
            self.acc = (self.acc << 32) | word as u64;
            self.pos += 4;
            self.bits += 32;
        } else {
            while self.bits <= 56 && self.pos < self.src.len() {
                self.acc = (self.acc << 8) | self.src[self.pos] as u64;
                self.pos += 1;
                self.bits += 8;
            }
        }
    }

    #[inline]
    fn get(&mut self, n: u32) -> Option<u32> {
        if n == 0 {
            return Some(0);
        }
        if n > 32 {
            return None;
        }
        if self.bits < n {
            self.refill();
            if self.bits < n {
                return None;
            }
        }
        self.bits -= n;
        let mask = if n == 32 { u32::MAX } else { (1u32 << n) - 1 };
        let v = ((self.acc >> self.bits) as u32) & mask;
        self.acc &= (1u64 << self.bits) - 1;
        Some(v)
    }
}

/// Pure-integer mSBC encoder (16 kHz mono, 120 samples -> 57-byte frame).
pub struct MsbcEncoder {
    /// Mirrored circular analysis history (`2 * 80`), newest sample at `x_pos`.
    x: [i32; 160],
    x_pos: usize,
    seq: usize,
}

impl Default for MsbcEncoder {
    fn default() -> Self {
        Self::new()
    }
}

impl MsbcEncoder {
    pub const fn new() -> Self {
        Self { x: [0; 160], x_pos: 0, seq: 0 }
    }

    pub fn reset(&mut self) {
        self.x = [0; 160];
        self.x_pos = 0;
        self.seq = 0;
    }

    /// Encode exactly 120 mono 16 kHz PCM samples into a 57-byte mSBC frame.
    pub fn encode_frame(&mut self, pcm: &[i16; FRAME_SAMPLES], frame: &mut [u8; FRAME_BYTES]) {
        let mut sb = [[0i32; SUBBANDS]; BLOCKS];
        for (blk, blk_sb) in sb.iter_mut().enumerate() {
            let pos = if self.x_pos == 0 { 72 } else { self.x_pos - 8 };
            self.x_pos = pos;
            let src = &pcm[blk * SUBBANDS..(blk + 1) * SUBBANDS];
            for (i, &s) in src.iter().enumerate() {
                let idx = pos + 7 - i;
                let v = s as i32;
                self.x[idx] = v;
                self.x[idx + 80] = v;
            }
            let win: &[i32; 80] = (&self.x[pos..pos + 80]).try_into().unwrap();
            *blk_sb = sbc::analyse8_window(win);
        }
        let mut scf = [[0u8; 8]; 2];
        for (s, scf_slot) in scf[0].iter_mut().enumerate() {
            let mut max = 0u32;
            for block in &sb {
                let a = block[s].unsigned_abs();
                if a > max {
                    max = a;
                }
            }
            *scf_slot = sbc::scale_from_max(max);
        }
        let bits = sbc::allocate(&ALLOC_CFG, &scf);
        let mut qparams = [(0i64, 0i64, 0u32); SUBBANDS];
        for s in 0..SUBBANDS {
            let n = bits[0][s] as u32;
            if n != 0 {
                let f = scf[0][s] as u32;
                qparams[s] = ((1i64 << n) - 1, 1i64 << (f + 9), f + 10);
            }
        }
        frame.fill(0);
        frame[0] = SYNCWORD;
        let mut w = BitWriter::new(&mut frame[4..]);
        for &v in &scf[0] {
            w.put(v as u32, 4);
        }
        for block in &sb {
            for s in 0..SUBBANDS {
                let n = bits[0][s] as u32;
                if n == 0 {
                    continue;
                }
                let (levels, bias, shift) = qparams[s];
                let q = ((block[s] as i64 + bias) * levels) >> shift;
                w.put(q.clamp(0, levels - 1) as u32, n);
            }
        }
        w.flush();
        frame[3] = frame_crc(frame);
    }

    /// Encode 120 mono 16 kHz PCM samples into a 60-byte transparent SCO packet with
    /// rotating H2 synchronization header (`[0x01, 0x08|0x38|0xC8|0xF8]`).
    pub fn encode_packet(&mut self, pcm: &[i16; FRAME_SAMPLES]) -> [u8; PACKET_BYTES] {
        let mut pkt = [0u8; PACKET_BYTES];
        pkt[0] = H2_SYNC_BYTE;
        pkt[1] = H2_SEQ_BYTES[self.seq & 3];
        self.seq = self.seq.wrapping_add(1);
        let frame: &mut [u8; FRAME_BYTES] = (&mut pkt[2..2 + FRAME_BYTES]).try_into().unwrap();
        self.encode_frame(pcm, frame);
        pkt
    }
}

/// Pure-integer mSBC decoder with packet-loss concealment (PLC) using smooth decay over
/// the previous decoded frame.
pub struct MsbcDecoder {
    /// Mirrored circular synthesis state (`2 * 160`), newest block at `v_pos`.
    v: [i32; 320],
    v_pos: usize,
    last_good: [i16; FRAME_SAMPLES],
    plc_streak: u32,
}

impl Default for MsbcDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl MsbcDecoder {
    pub const fn new() -> Self {
        Self {
            v: [0; 320],
            v_pos: 0,
            last_good: [0; FRAME_SAMPLES],
            plc_streak: 0,
        }
    }

    pub fn reset(&mut self) {
        self.v = [0; 320];
        self.v_pos = 0;
        self.last_good = [0; FRAME_SAMPLES];
        self.plc_streak = 0;
    }

    #[inline]
    fn synthesise(&mut self, s: &[i32; SUBBANDS], out: &mut [i16]) {
        let pos = if self.v_pos == 0 { 144 } else { self.v_pos - 16 };
        self.v_pos = pos;
        let row = sbc::matrix8_synthesise(s);
        self.v[pos..pos + 16].copy_from_slice(&row);
        self.v[pos + 160..pos + 176].copy_from_slice(&row);
        let v: &[i32; 160] = (&self.v[pos..pos + 160]).try_into().unwrap();

        // Fused polyphase windowing + sum (eliminates temporary `u[80]` and `w[80]` buffers).
        // window(i) = -8 * WINDOW8[i] / 2^24; u[i] is Q8 -> shift 8 + 24 - 3 = 29.
        for (j, sample) in out.iter_mut().enumerate().take(SUBBANDS) {
            let mut acc = 0i64;
            for i in 0..5 {
                let bv = i * 32 + j;
                let bw = i * 16 + j;
                acc -= v[bv] as i64 * WINDOW8[bw] as i64;
                acc -= v[bv + 24] as i64 * WINDOW8[bw + 8] as i64;
            }
            let rounded = if acc >= 0 {
                (acc + (1i64 << 28)) >> 29
            } else {
                -((-acc + (1i64 << 28)) >> 29)
            };
            *sample = rounded.clamp(i16::MIN as i64, i16::MAX as i64) as i16;
        }
    }

    /// Decode a validated 57-byte mSBC frame into 120 mono 16 kHz PCM samples.
    /// Returns `false` (leaving `out` untouched) when the syncword or CRC-8 fails.
    pub fn decode_frame(&mut self, frame: &[u8], out: &mut [i16; FRAME_SAMPLES]) -> bool {
        if !check_frame(frame) {
            return false;
        }
        let mut r = BitReader::new(&frame[4..FRAME_BYTES]);
        let mut scf = [[0u8; 8]; 2];
        for slot in &mut scf[0] {
            let Some(v) = r.get(4) else { return false };
            *slot = v as u8;
        }
        let bits = sbc::allocate(&ALLOC_CFG, &scf);
        let mut rparams = [(0u32, 0i64, 0u64); SUBBANDS];
        for s in 0..SUBBANDS {
            let n = bits[0][s] as usize;
            if n != 0 {
                let shift = scf[0][s] as u32 + 9;
                rparams[s] = (shift, 1i64 << shift, RECIP_LEVELS[n]);
            }
        }
        let mut sb = [[0i32; SUBBANDS]; BLOCKS];
        for block in &mut sb {
            for s in 0..SUBBANDS {
                let n = bits[0][s] as u32;
                if n == 0 {
                    continue;
                }
                let Some(q) = r.get(n) else { return false };
                let (shift, bias, recip) = rparams[s];
                let num = ((2 * q as u64 + 1) << shift) as u128;
                let div = if n == 1 {
                    num as i64
                } else {
                    ((num * recip as u128) >> 64) as i64
                };
                // `recon` is in Q8 over full-scale S16 (`2^(scf+1) * ((2q+1)/L - 1)`).
                let recon = div - bias;
                block[s] = recon.clamp(i32::MIN as i64, i32::MAX as i64) as i32;
            }
        }
        for (blk, block) in sb.iter().enumerate() {
            self.synthesise(block, &mut out[blk * SUBBANDS..(blk + 1) * SUBBANDS]);
        }
        self.last_good = *out;
        self.plc_streak = 0;
        true
    }

    /// Generate one 120-sample packet-loss concealment frame by exponentially attenuating
    /// the last good decoded frame (prevents harsh clicks/dropouts on bad eSCO frames).
    pub fn conceal_frame(&mut self, out: &mut [i16; FRAME_SAMPLES]) {
        self.plc_streak = self.plc_streak.saturating_add(1);
        let shift = self.plc_streak.min(8);
        if shift >= 8 {
            out.fill(0);
            return;
        }
        for (i, dst) in out.iter_mut().enumerate() {
            // Smooth per-sample ramp down across the concealment frame so consecutive
            // lost packets decay cleanly without step discontinuities.
            let prev = self.last_good[i] as i32;
            let base = prev >> (shift - 1);
            let next = prev >> shift;
            let frac = i as i32;
            let s = base + ((next - base) * frac) / FRAME_SAMPLES as i32;
            *dst = s.clamp(i16::MIN as i32, i16::MAX as i32) as i16;
        }
    }
}

/// Stateful H2 + mSBC stream reassembler/parser over arbitrary HCI SCO chunk boundaries
/// (e.g., 17-byte USB alt-2 chunks or 48/60-byte eSCO chunks).
pub struct H2StreamDecoder {
    buf: [u8; PACKET_BYTES * 2],
    len: usize,
    decoder: MsbcDecoder,
    expected_seq: Option<u8>,
    pub rx_frames: u64,
    pub plc_concealed: u64,
    pub h2_resyncs: u64,
}

impl Default for H2StreamDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl H2StreamDecoder {
    pub const fn new() -> Self {
        Self {
            buf: [0; PACKET_BYTES * 2],
            len: 0,
            decoder: MsbcDecoder::new(),
            expected_seq: None,
            rx_frames: 0,
            plc_concealed: 0,
            h2_resyncs: 0,
        }
    }

    pub fn reset(&mut self) {
        self.len = 0;
        self.decoder.reset();
        self.expected_seq = None;
        self.rx_frames = 0;
        self.plc_concealed = 0;
        self.h2_resyncs = 0;
    }

    /// Feed raw SCO bytes (or mark `lost == true` when HCI packet status flag == 2).
    /// Emits each decoded or PLC-concealed 120-sample 16 kHz frame via `emit`.
    pub fn push(&mut self, data: &[u8], lost: bool, mut emit: impl FnMut(&[i16; FRAME_SAMPLES])) {
        if lost {
            let mut out = [0i16; FRAME_SAMPLES];
            self.decoder.conceal_frame(&mut out);
            self.plc_concealed = self.plc_concealed.saturating_add(1);
            if let Some(s) = self.expected_seq.as_mut() {
                *s = (*s + 1) & 3;
            }
            emit(&out);
            return;
        }
        let mut at = 0;
        while at < data.len() {
            let space = self.buf.len() - self.len;
            if space == 0 {
                // Drop oldest byte to avoid deadlock if fed sustained garbage.
                self.buf.copy_within(1..self.len, 0);
                self.len -= 1;
                self.h2_resyncs = self.h2_resyncs.saturating_add(1);
                continue;
            }
            let take = space.min(data.len() - at);
            self.buf[self.len..self.len + take].copy_from_slice(&data[at..at + take]);
            self.len += take;
            at += take;
            self.drain(&mut emit);
        }
    }

    fn drain(&mut self, emit: &mut impl FnMut(&[i16; FRAME_SAMPLES])) {
        while self.len >= PACKET_BYTES {
            let seq_idx = H2_SEQ_BYTES.iter().position(|&b| b == self.buf[1]);
            let synced = self.buf[0] == H2_SYNC_BYTE
                && seq_idx.is_some()
                && self.buf[2] == SYNCWORD;
            if !synced {
                self.buf.copy_within(1..self.len, 0);
                self.len -= 1;
                self.h2_resyncs = self.h2_resyncs.saturating_add(1);
                continue;
            }
            let idx = seq_idx.unwrap() as u8;
            let mut out = [0i16; FRAME_SAMPLES];
            if !self.decoder.decode_frame(&self.buf[2..2 + FRAME_BYTES], &mut out) {
                // False syncword or corrupted header/CRC: advance by 1 byte without
                // emitting premature PLC or shifting `expected_seq`. If a real packet
                // was lost, the next valid frame's sequence `gap` emits exactly 1 PLC;
                // if this was just false sync bytes mid-stream, 0 spurious PLCs fire.
                self.h2_resyncs = self.h2_resyncs.saturating_add(1);
                self.buf.copy_within(1..self.len, 0);
                self.len -= 1;
                continue;
            }
            if let Some(exp) = self.expected_seq {
                let gap = idx.wrapping_sub(exp) & 3;
                if gap == 3 {
                    // Duplicate of the immediately preceding sequence number: drop without
                    // emitting 3 spurious PLC frames.
                    self.buf.copy_within(PACKET_BYTES..self.len, 0);
                    self.len -= PACKET_BYTES;
                    continue;
                }
                for _ in 0..gap {
                    let mut plc = [0i16; FRAME_SAMPLES];
                    self.decoder.conceal_frame(&mut plc);
                    self.plc_concealed = self.plc_concealed.saturating_add(1);
                    emit(&plc);
                }
            }
            self.rx_frames = self.rx_frames.saturating_add(1);
            self.expected_seq = Some((idx + 1) & 3);
            self.buf.copy_within(PACKET_BYTES..self.len, 0);
            self.len -= PACKET_BYTES;
            emit(&out);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec::Vec;

    fn sine_16k(hz: u32, samples: usize) -> Vec<i16> {
        // Pure-integer Bhaskara sine (matches cufflinks/audio.rs).
        (0..samples)
            .map(|i| {
                let deg = ((i as u64 * hz as u64 * 360 / SAMPLE_RATE as u64) % 360) as u32;
                let (x, neg) = if deg >= 180 { (deg - 180, true) } else { (deg, false) };
                let p = (x * (180 - x)) as i64;
                let v = (4 * p * 18_000 / (40_500 - p)) as i32;
                (if neg { -v } else { v }) as i16
            })
            .collect()
    }

    #[test]
    fn msbc_packet_round_trip_crc_and_snr() {
        let mut enc = MsbcEncoder::new();
        let mut dec = H2StreamDecoder::new();
        let input = sine_16k(1000, FRAME_SAMPLES * 40);
        let mut decoded = Vec::new();
        for (idx, chunk) in input.chunks_exact(FRAME_SAMPLES).enumerate() {
            let arr: &[i16; FRAME_SAMPLES] = chunk.try_into().unwrap();
            let pkt = enc.encode_packet(arr);
            assert_eq!(pkt[0], H2_SYNC_BYTE);
            assert_eq!(pkt[1], H2_SEQ_BYTES[idx & 3]);
            assert!(check_frame(&pkt[2..2 + FRAME_BYTES]));
            assert_eq!(pkt[59], 0);
            // Feed in 17-byte USB alt-2 chunks to verify cross-packet H2 reassembly.
            for sub in pkt.chunks(17) {
                dec.push(sub, false, |out| decoded.extend_from_slice(out));
            }
        }
        assert_eq!(dec.rx_frames, 40);
        assert_eq!(dec.plc_concealed, 0);
        assert_eq!(dec.h2_resyncs, 0);
        assert_eq!(decoded.len(), input.len());

        // Find best alignment lag (polyphase filterbank delay is ~73 samples).
        let mut best_corr = 0.0f64;
        let mut best_lag = 0usize;
        let start = FRAME_SAMPLES * 5;
        let len = FRAME_SAMPLES * 20;
        for lag in 0..160 {
            let mut dot = 0.0f64;
            for i in 0..len {
                dot += input[start + i] as f64 * decoded[start + i + lag] as f64;
            }
            if dot > best_corr {
                best_corr = dot;
                best_lag = lag;
            }
        }
        // Compute SNR at best gain-matched alignment.
        let mut sig = 0.0f64;
        let mut ref_e = 0.0f64;
        let mut dec_e = 0.0f64;
        for i in 0..len {
            let x = input[start + i] as f64;
            let y = decoded[start + i + best_lag] as f64;
            sig += x * y;
            ref_e += x * x;
            dec_e += y * y;
        }
        let gain = sig / dec_e.max(1.0);
        let mut err = 0.0f64;
        for i in 0..len {
            let d = input[start + i] as f64 - gain * decoded[start + i + best_lag] as f64;
            err += d * d;
        }
        let snr_db = 10.0 * (ref_e / err.max(1.0)).log10();
        assert!(snr_db > 20.0, "mSBC SNR too low: {snr_db:.2} dB (lag={best_lag}, gain={gain:.3})");
    }

    #[test]
    fn msbc_h2_resync_and_plc_recover_from_loss_and_garbage() {
        let mut enc = MsbcEncoder::new();
        let mut dec = H2StreamDecoder::new();
        let input = sine_16k(1000, FRAME_SAMPLES * 8);
        let mut pkts = Vec::new();
        for chunk in input.chunks_exact(FRAME_SAMPLES) {
            pkts.push(enc.encode_packet(chunk.try_into().unwrap()));
        }
        let mut emitted = Vec::new();
        // Packet 0 arrives cleanly.
        dec.push(&pkts[0], false, |f| emitted.push(*f));
        // Packet 1 is dropped on air (sequence jumps from 0x08 to 0xC8) -> 1 PLC frame emitted.
        dec.push(&pkts[2], false, |f| emitted.push(*f));
        assert_eq!(dec.plc_concealed, 1);
        assert_eq!(dec.rx_frames, 2);
        // Inject garbage bytes before packet 3 -> H2 resync recovers cleanly.
        dec.push(&[0xFF, 0x00, 0x01, 0x55, 0xAA], false, |f| emitted.push(*f));
        dec.push(&pkts[3], false, |f| emitted.push(*f));
        assert!(dec.h2_resyncs >= 5);
        assert_eq!(dec.rx_frames, 3);
        // Explicit HCI lost-packet flag -> PLC frame emitted, sequence advances cleanly.
        dec.push(&[], true, |f| emitted.push(*f));
        assert_eq!(dec.plc_concealed, 2);
        dec.push(&pkts[5], false, |f| emitted.push(*f));
        assert_eq!(dec.rx_frames, 4);
        assert_eq!(dec.plc_concealed, 2);
        assert_eq!(emitted.len(), 6);
        // Short slice passed to frame_crc never panics.
        assert_eq!(frame_crc(&[]), 0);
        assert_eq!(frame_crc(&[0xAD, 0x00, 0x00]), 0);

        // Corrupted CRC-covered byte (scale factor byte 5) is rejected; when pkts[7]
        // follows, the sequence gap emits exactly 1 PLC frame (not 0 and not 2).
        let mut bad = pkts[6];
        bad[5] ^= 0xFF;
        dec.push(&bad, false, |f| emitted.push(*f));
        // Duplicate of seq 5 (after expected seq 6): ignored with 0 spurious PLC frames.
        let plc_before_dup = dec.plc_concealed;
        dec.push(&pkts[5], false, |f| emitted.push(*f));
        assert_eq!(dec.plc_concealed, plc_before_dup);
        // Valid pkts[7] arrives after corrupted pkts[6] -> exactly 1 PLC frame emitted.
        dec.push(&pkts[7], false, |f| emitted.push(*f));
        assert_eq!(dec.plc_concealed, plc_before_dup + 1);
        // Mid-stream false 3-byte sync prefix before valid pkts[0] emits 0 spurious PLCs.
        let plc_before_false = dec.plc_concealed;
        let rx_before_false = dec.rx_frames;
        dec.push(&[0x01, 0x08, 0xAD], false, |f| emitted.push(*f));
        dec.push(&pkts[0], false, |f| emitted.push(*f));
        assert_eq!(dec.rx_frames, rx_before_false + 1);
        assert_eq!(dec.plc_concealed, plc_before_false);
        // Valid packet 0 after false 3-byte sync prefix at stream start recovers by 1 byte.
        let mut dec2 = H2StreamDecoder::new();
        let mut rec = Vec::new();
        dec2.push(&[0x01, 0x08, 0xAD], false, |f| rec.push(*f));
        dec2.push(&pkts[0], false, |f| rec.push(*f));
        assert_eq!(dec2.rx_frames, 1, "must resync by 1 byte past false H2 prefix");
        assert_eq!(dec2.plc_concealed, 0);
    }
}
