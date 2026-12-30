// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! SBC, the A2DP mandatory codec (A2DP 1.3 appendix B): the encoder Cufflinks streams
//! with, written for SexOS in integer arithmetic (the SexOS target has no FPU in ring 3
//! servers' ABI: soft float), plus the frame header and CRC both sides share.
//!
//! Analysis follows the specification's reference structure: a 10 x M sample window
//! (the specification's prototype filters, `WINDOW4`/`WINDOW8`, in Q24), partial sums,
//! and an M x 2M cosine matrix (`MATRIX4`/`MATRIX8`, Q15) factored via its exact
//! even/odd row and column symmetries. Subband samples are kept in Q8 (eight fraction
//! bits over 16-bit PCM). Then scale factors, joint-stereo decisions, the specification's
//! bit allocation (SNR or loudness), quantization and buffered bit packing with a
//! 256-entry CRC-8 table (x^8 + x^4 + x^3 + x^2 + 1, initial 0x0F).
//!
//! The decoder used to check this encoder is a separate floating-point reference in
//! `tests/common/sbc_ref.rs`; Cufflinks only encodes.

use alloc::vec::Vec;

pub const SYNCWORD: u8 = 0x9C;

/// Channel modes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode { Mono = 0, DualChannel = 1, Stereo = 2, JointStereo = 3 }

/// Bit allocation methods.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Allocation { Loudness = 0, Snr = 1 }

/// One stream's coding parameters (all of a frame header but the CRC).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Config {
    /// Sampling frequency in Hz: 16000, 32000, 44100 or 48000.
    pub rate: u32,
    /// Blocks per frame: 4, 8, 12 or 16.
    pub blocks: u8,
    pub mode: Mode,
    pub allocation: Allocation,
    /// Subbands: 4 or 8.
    pub subbands: u8,
    pub bitpool: u8,
}

impl Config {
    /// The usual high-quality A2DP stream: 48 kHz joint stereo, 16 blocks, 8 subbands,
    /// loudness, bitpool 53 (about 345 kbit/s).
    pub const HIGH_QUALITY_48K: Config = Config { rate: 48_000, blocks: 16, mode: Mode::JointStereo, allocation: Allocation::Loudness, subbands: 8, bitpool: 53 };

    pub fn channels(&self) -> usize { if self.mode == Mode::Mono { 1 } else { 2 } }
    fn rate_index(&self) -> Option<u8> { [16_000, 32_000, 44_100, 48_000].iter().position(|&r| r == self.rate).map(|i| i as u8) }
    /// The largest bitpool this mode and subband count allow.
    pub fn max_bitpool(&self) -> u8 {
        let per = if matches!(self.mode, Mode::Mono | Mode::DualChannel) { 16 } else { 32 };
        (per * self.subbands as u32).min(250) as u8
    }
    pub fn valid(&self) -> bool {
        self.rate_index().is_some() && matches!(self.blocks, 4 | 8 | 12 | 16) && matches!(self.subbands, 4 | 8)
            && self.bitpool >= 2 && self.bitpool <= self.max_bitpool()
    }
    /// PCM frames (sample pairs) one SBC frame codes.
    pub fn samples(&self) -> usize { self.blocks as usize * self.subbands as usize }
    /// Bytes of one encoded frame.
    pub fn frame_bytes(&self) -> usize {
        let (nb, ns, nc, bp) = (self.blocks as usize, self.subbands as usize, self.channels(), self.bitpool as usize);
        let data = match self.mode {
            Mode::Mono | Mode::DualChannel => nb * nc * bp,
            Mode::Stereo => nb * bp,
            Mode::JointStereo => ns + nb * bp,
        };
        4 + (4 * ns * nc) / 8 + data.div_ceil(8)
    }
    /// Header byte 1.
    fn header(&self) -> u8 {
        (self.rate_index().unwrap_or(0) << 6) | (((self.blocks / 4).saturating_sub(1) & 3) << 4) | ((self.mode as u8) << 2)
            | ((self.allocation as u8) << 1) | (self.subbands == 8) as u8
    }
}

/// The configuration and length of the frame starting at `f`, if its header is
/// well formed and the whole frame is there (the CRC is not checked: see [`check_crc`]).
pub fn parse_header(f: &[u8]) -> Option<(Config, usize)> {
    if f.len() < 4 || f[0] != SYNCWORD { return None; }
    let h = f[1];
    let mode = [Mode::Mono, Mode::DualChannel, Mode::Stereo, Mode::JointStereo][(h >> 2 & 3) as usize];
    let allocation = if h & 2 != 0 { Allocation::Snr } else { Allocation::Loudness };
    let c = Config { rate: [16_000, 32_000, 44_100, 48_000][(h >> 6) as usize], blocks: ((h >> 4 & 3) + 1) * 4, mode, allocation,
        subbands: if h & 1 != 0 { 8 } else { 4 }, bitpool: f[2] };
    if !c.valid() { return None; }
    let n = c.frame_bytes();
    (f.len() >= n).then_some((c, n))
}

const fn build_crc8_table() -> [u8; 256] {
    let mut table = [0u8; 256];
    let mut byte = 0usize;
    while byte < 256 {
        let mut crc = byte as u8;
        let mut bit = 0;
        while bit < 8 {
            crc = if crc & 0x80 != 0 { (crc << 1) ^ 0x1D } else { crc << 1 };
            bit += 1;
        }
        table[byte] = crc;
        byte += 1;
    }
    table
}

/// 256-entry lookup table for CRC-8 polynomial x^8 + x^4 + x^3 + x^2 + 1 (0x1D), MSB first.
const CRC8_TABLE: [u8; 256] = build_crc8_table();

/// Update a running CRC-8 state with whole bytes.
#[inline]
pub(crate) fn crc8_bytes(mut crc: u8, data: &[u8]) -> u8 {
    for &b in data {
        crc = CRC8_TABLE[(crc ^ b) as usize];
    }
    crc
}

/// Update a running CRC-8 state with `bits` bits of `data`, MSB first, truncated safely
/// to `data.len() * 8` without risking multiplication overflow.
#[inline]
fn crc8_update(mut crc: u8, data: &[u8], bits: usize) -> u8 {
    let q = bits / 8;
    let full_bytes = q.min(data.len());
    crc = crc8_bytes(crc, &data[..full_bytes]);
    let rem_bits = if q < data.len() { bits % 8 } else { 0 };
    if rem_bits != 0 {
        let last = data[full_bytes];
        for shift in (8 - rem_bits..8).rev() {
            let bit = (last >> shift) & 1;
            let top = crc >> 7;
            crc <<= 1;
            if top ^ bit != 0 {
                crc ^= 0x1D;
            }
        }
    }
    crc
}

/// Update a running CRC-8 state with `bits` zero bits (preserves zero-pad semantics for
/// truncated frames).
#[inline]
fn crc8_zeros(mut crc: u8, mut bits: usize) -> u8 {
    while bits >= 8 {
        crc = CRC8_TABLE[crc as usize];
        bits -= 8;
    }
    for _ in 0..bits {
        let top = crc >> 7;
        crc <<= 1;
        if top != 0 {
            crc ^= 0x1D;
        }
    }
    crc
}

/// CRC-8 of `bits` bits of `data`, most significant bit first.
pub fn crc8(data: &[u8], bits: usize) -> u8 {
    crc8_update(0x0F, data, bits)
}

/// The bits the CRC covers: header bytes 1 and 2, then (joint stereo) the join flags and
/// the scale factors, which start at byte 4.
fn crc_of(frame: &[u8], c: &Config) -> u8 {
    let ns = c.subbands as usize;
    let bits = if c.mode == Mode::JointStereo { ns } else { 0 } + 4 * ns * c.channels();
    let crc = CRC8_TABLE[(0x0F ^ frame[1]) as usize];
    let crc = CRC8_TABLE[(crc ^ frame[2]) as usize];
    let n = bits.div_ceil(8).min(frame.len().saturating_sub(4)).min(65);
    let crc = crc8_update(crc, &frame[4..4 + n], bits);
    let covered = n * 8;
    let target = bits.min(65 * 8);
    if target > covered {
        crc8_zeros(crc, target - covered)
    } else {
        crc
    }
}

/// Whether a whole frame's CRC matches.
pub fn check_crc(frame: &[u8]) -> bool {
    match parse_header(frame) { Some((c, _)) => crc_of(frame, &c) == frame[3], None => false }
}

/// Smallest scale factor `f` in `0..=15` with `max < 2^(f + 9)`.
#[inline]
pub(crate) fn scale_from_max(max: u32) -> u8 {
    (32 - (max >> 9).leading_zeros()).min(15) as u8
}

/// Loudness offsets (A2DP table 12.4.3), by sampling frequency index.
const OFFSET4: [[i32; 4]; 4] = [[-1, 0, 0, 0], [-2, 0, 0, 1], [-2, 0, 0, 1], [-2, 0, 0, 1]];
const OFFSET8: [[i32; 8]; 4] = [[-2, 0, 0, 0, 0, 0, 0, 1], [-3, 0, 0, 0, 0, 0, 1, 2], [-4, 0, 0, 0, 0, 0, 1, 2], [-4, 0, 0, 0, 0, 0, 1, 2]];

/// Bits for each subband of each channel (A2DP 12.6.3). `scf[ch][sb]`.
pub fn allocate(c: &Config, scf: &[[u8; 8]; 2]) -> [[u8; 8]; 2] {
    let ns = c.subbands as usize;
    let fi = c.rate_index().unwrap_or(3) as usize;
    let nc = c.channels();
    let mut need = [[0i32; 8]; 2];
    match c.allocation {
        Allocation::Snr => {
            for ch in 0..nc {
                for sb in 0..ns {
                    need[ch][sb] = scf[ch][sb] as i32;
                }
            }
        }
        Allocation::Loudness => {
            for ch in 0..nc {
                for sb in 0..ns {
                    let s = scf[ch][sb] as i32;
                    need[ch][sb] = if s == 0 {
                        -5
                    } else {
                        let off = if ns == 4 { OFFSET4[fi][sb] } else { OFFSET8[fi][sb] };
                        let l = s - off;
                        if l > 0 { l / 2 } else { l }
                    };
                }
            }
        }
    }
    let mut bits = [[0u8; 8]; 2];
    let bitpool = c.bitpool as i32;
    // Mono and dual channel allocate each channel alone; stereo modes share the pool.
    let groups: &[(usize, usize)] = match c.mode {
        Mode::Stereo | Mode::JointStereo => &[(0, 2)],
        Mode::DualChannel => &[(0, 1), (1, 2)],
        Mode::Mono => &[(0, 1)],
    };
    for &(ch_start, ch_end) in groups {
        let mut max_need = i32::MIN;
        for ch in ch_start..ch_end {
            for sb in 0..ns {
                if need[ch][sb] > max_need {
                    max_need = need[ch][sb];
                }
            }
        }
        let (mut bitcount, mut slicecount, mut bitslice) = (0i32, 0i32, max_need + 1);
        // Every band takes at most 16 slices and a valid bitpool fits them all, so this
        // ends; the bound only guards against a bitpool `valid` would refuse.
        for _ in 0..64 {
            bitslice -= 1;
            bitcount += slicecount;
            slicecount = 0;
            for ch in ch_start..ch_end {
                for sb in 0..ns {
                    let n = need[ch][sb];
                    if n > bitslice + 1 && n < bitslice + 16 {
                        slicecount += 1;
                    } else if n == bitslice + 1 {
                        slicecount += 2;
                    }
                }
            }
            if bitcount + slicecount >= bitpool {
                break;
            }
        }
        if bitcount + slicecount == bitpool {
            bitcount += slicecount;
            bitslice -= 1;
        }
        for ch in ch_start..ch_end {
            for sb in 0..ns {
                let n = need[ch][sb];
                bits[ch][sb] = if n < bitslice + 2 { 0 } else { (n - bitslice).min(16) as u8 };
            }
        }
        // Hand out what is left: first to bands already coded (or about to be), then
        // one bit at a time, channels interleaved within each subband.
        if bitcount < bitpool {
            'pass1: for s in 0..ns {
                for ch in ch_start..ch_end {
                    let b = &mut bits[ch][s];
                    if *b >= 2 && *b < 16 {
                        *b += 1;
                        bitcount += 1;
                    } else if need[ch][s] == bitslice + 1 && bitpool > bitcount + 1 {
                        *b = 2;
                        bitcount += 2;
                    }
                    if bitcount >= bitpool {
                        break 'pass1;
                    }
                }
            }
        }
        if bitcount < bitpool {
            'pass2: for s in 0..ns {
                for ch in ch_start..ch_end {
                    let b = &mut bits[ch][s];
                    if *b < 16 {
                        *b += 1;
                        bitcount += 1;
                        if bitcount >= bitpool {
                            break 'pass2;
                        }
                    }
                }
            }
        }
    }
    bits
}

/// Buffered MSB-first bit writer writing 32-bit big-endian words into a zeroed buffer.
pub(crate) struct BitWriter<'a> {
    out: &'a mut [u8],
    acc: u64,
    bits: u32,
    pos: usize,
}

impl<'a> BitWriter<'a> {
    #[inline]
    pub(crate) fn new(out: &'a mut [u8]) -> Self {
        Self { out, acc: 0, bits: 0, pos: 0 }
    }

    #[inline]
    pub(crate) fn put(&mut self, value: u32, n: u32) {
        if n == 0 {
            return;
        }
        debug_assert!(n <= 32);
        let mask = if n == 32 { u32::MAX } else { (1u32 << n) - 1 };
        self.acc = (self.acc << n) | (value & mask) as u64;
        self.bits += n;
        if self.bits >= 32 {
            let shift = self.bits - 32;
            let word = (self.acc >> shift) as u32;
            if self.pos + 4 <= self.out.len() {
                self.out[self.pos..self.pos + 4].copy_from_slice(&word.to_be_bytes());
                self.pos += 4;
                self.bits = shift;
                self.acc &= (1u64 << shift) - 1;
            } else {
                self.flush_bytes();
            }
        }
    }

    #[inline]
    fn flush_bytes(&mut self) {
        while self.bits >= 8 {
            self.bits -= 8;
            let byte = (self.acc >> self.bits) as u8;
            if let Some(slot) = self.out.get_mut(self.pos) {
                *slot = byte;
            }
            self.pos += 1;
        }
        self.acc &= (1u64 << self.bits) - 1;
    }

    #[inline]
    pub(crate) fn flush(&mut self) {
        self.flush_bytes();
        if self.bits > 0 {
            let byte = (self.acc << (8 - self.bits)) as u8;
            if let Some(slot) = self.out.get_mut(self.pos) {
                *slot = byte;
            }
            self.pos += 1;
            self.bits = 0;
            self.acc = 0;
        }
    }
}

/// 8-subband cosine analysis matrix multiply exploiting even/odd row & column symmetry
/// (21 multiplies instead of 128; exact bit-for-bit parity with `MATRIX8`).
#[inline]
pub(crate) fn matrix8_analyse(y: &[i64; 16]) -> [i32; 8] {
    let a0 = y[0] + y[8];
    let a1 = y[1] + y[7];
    let a2 = y[2] + y[6];
    let a3 = y[3] + y[5];
    let a4 = y[4] << 15;
    let a5 = y[9] - y[15];
    let a6 = y[10] - y[14];
    let a7 = y[11] - y[13];

    let p0 = 23_170 * a0;
    let c0 = a4 + p0;
    let c1 = a4 - p0;
    let q0 = 30_274 * a2 + 12_540 * a6;
    let q1 = 12_540 * a2 - 30_274 * a6;

    let e07 = c0 + q0;
    let e34 = c0 - q0;
    let e16 = c1 + q1;
    let e25 = c1 - q1;

    let o07 = 27_246 * a1 + 32_138 * a3 + 18_205 * a5 + 6_393 * a7;
    let o16 = -6_393 * a1 + 27_246 * a3 - 32_138 * a5 - 18_205 * a7;
    let o25 = -32_138 * a1 + 18_205 * a3 + 6_393 * a5 + 27_246 * a7;
    let o34 = -18_205 * a1 + 6_393 * a3 + 27_246 * a5 - 32_138 * a7;

    [
        ((e07 + o07) >> 23) as i32,
        ((e16 + o16) >> 23) as i32,
        ((e25 + o25) >> 23) as i32,
        ((e34 + o34) >> 23) as i32,
        ((e34 - o34) >> 23) as i32,
        ((e25 - o25) >> 23) as i32,
        ((e16 - o16) >> 23) as i32,
        ((e07 - o07) >> 23) as i32,
    ]
}

/// 8-subband cosine synthesis matrix multiply (transpose of `MATRIX8`) exploiting
/// even/odd row & column symmetry (21 multiplies instead of 128; exact bit-for-bit parity,
/// negating before `>> 15` so two's-complement rounding matches exactly).
#[inline]
pub(crate) fn matrix8_synthesise(s: &[i32; 8]) -> [i32; 16] {
    let s0 = s[0] as i64;
    let s1 = s[1] as i64;
    let s2 = s[2] as i64;
    let s3 = s[3] as i64;
    let s4 = s[4] as i64;
    let s5 = s[5] as i64;
    let s6 = s[6] as i64;
    let s7 = s[7] as i64;

    let se0 = s0 + s7;
    let so0 = s0 - s7;
    let se1 = s1 + s6;
    let so1 = s1 - s6;
    let se2 = s2 + s5;
    let so2 = s2 - s5;
    let se3 = s3 + s4;
    let so3 = s3 - s4;

    let u0 = se0 + se3;
    let u1 = se0 - se3;
    let u2 = se1 + se2;
    let u3 = se1 - se2;

    let raw0 = 23_170 * (u0 - u2);
    let raw2 = 30_274 * u1 + 12_540 * u3;
    let raw10 = 12_540 * u1 - 30_274 * u3;

    let raw1 = 27_246 * so0 - 6_393 * so1 - 32_138 * so2 - 18_205 * so3;
    let raw3 = 32_138 * so0 + 27_246 * so1 + 18_205 * so2 + 6_393 * so3;
    let raw9 = 18_205 * so0 - 32_138 * so1 + 6_393 * so2 + 27_246 * so3;
    let raw11 = 6_393 * so0 - 18_205 * so1 + 27_246 * so2 - 32_138 * so3;

    let v0 = (raw0 >> 15) as i32;
    let v1 = (raw1 >> 15) as i32;
    let v2 = (raw2 >> 15) as i32;
    let v3 = (raw3 >> 15) as i32;
    let v4 = (u0 + u2) as i32;

    [
        v0,
        v1,
        v2,
        v3,
        v4,
        v3,
        v2,
        v1,
        v0,
        (raw9 >> 15) as i32,
        (raw10 >> 15) as i32,
        (raw11 >> 15) as i32,
        0,
        ((-raw11) >> 15) as i32,
        ((-raw10) >> 15) as i32,
        ((-raw9) >> 15) as i32,
    ]
}

/// 8-subband polyphase windowing + symmetric cosine transform over 80 newest-first samples.
#[inline]
pub(crate) fn analyse8_window(x: &[i32; 80]) -> [i32; 8] {
    let mut y = [0i64; 16];
    for k in 0..16 {
        let acc = WINDOW8[k] as i64 * x[k] as i64
            + WINDOW8[k + 16] as i64 * x[k + 16] as i64
            + WINDOW8[k + 32] as i64 * x[k + 32] as i64
            + WINDOW8[k + 48] as i64 * x[k + 48] as i64
            + WINDOW8[k + 64] as i64 * x[k + 64] as i64;
        y[k] = acc >> 8; // Q16
    }
    matrix8_analyse(&y)
}

/// 4-subband polyphase windowing + symmetric cosine transform over 40 newest-first samples
/// (5 multiplies instead of 32; exact bit-for-bit parity with `MATRIX4`).
#[inline]
fn analyse4_window(x: &[i32; 40]) -> [i32; 8] {
    let mut y = [0i64; 8];
    for k in 0..8 {
        let acc = WINDOW4[k] as i64 * x[k] as i64
            + WINDOW4[k + 8] as i64 * x[k + 8] as i64
            + WINDOW4[k + 16] as i64 * x[k + 16] as i64
            + WINDOW4[k + 24] as i64 * x[k + 24] as i64
            + WINDOW4[k + 32] as i64 * x[k + 32] as i64;
        y[k] = acc >> 8; // Q16
    }
    let a0 = y[0] + y[4];
    let a1 = y[1] + y[3];
    let a2 = y[2] << 15;
    let a3 = y[5] - y[7];

    let p0 = 23_170 * a0;
    let e0 = a2 + p0;
    let e1 = a2 - p0;
    let o0 = 30_274 * a1 + 12_540 * a3;
    let o1 = 12_540 * a1 - 30_274 * a3;

    [
        ((e0 + o0) >> 23) as i32,
        ((e1 + o1) >> 23) as i32,
        ((e1 - o1) >> 23) as i32,
        ((e0 - o0) >> 23) as i32,
        0,
        0,
        0,
        0,
    ]
}

/// The SBC encoder for one stream.
pub struct Encoder {
    pub config: Config,
    /// Mirrored circular analysis history per channel (`2 * 10 * M`), newest at `x_pos[ch]`.
    x: [[i32; 160]; 2],
    x_pos: [usize; 2],
}

impl Encoder {
    pub fn new(config: Config) -> Option<Encoder> {
        config.valid().then_some(Encoder { config, x: [[0; 160]; 2], x_pos: [0; 2] })
    }

    /// Clear the analysis filter history (e.g. after a stream suspend or HFP handoff)
    /// so resuming audio does not blend stale samples into the first frame.
    pub fn reset(&mut self) {
        self.x = [[0; 160]; 2];
        self.x_pos = [0; 2];
    }

    /// Encode one frame from exactly `config.samples()` stereo pairs (a mono stream takes
    /// their average) and append it to `out`. False (nothing appended) when `pcm` is the
    /// wrong length.
    pub fn encode(&mut self, pcm: &[[i16; 2]], out: &mut Vec<u8>) -> bool {
        let c = self.config;
        let (nb, ns, nc) = (c.blocks as usize, c.subbands as usize, c.channels());
        if pcm.len() != c.samples() {
            return false;
        }
        let l = 10 * ns;
        // Subband samples [block][channel][subband], Q8.
        let mut sb = [[[0i32; 8]; 2]; 16];
        if ns == 8 {
            for (blk, blk_sb) in sb.iter_mut().enumerate().take(nb) {
                let frames = &pcm[blk * 8..(blk + 1) * 8];
                for (ch, ch_sb) in blk_sb.iter_mut().enumerate().take(nc) {
                    let pos = if self.x_pos[ch] == 0 { 72 } else { self.x_pos[ch] - 8 };
                    self.x_pos[ch] = pos;
                    let x = &mut self.x[ch];
                    if nc == 1 {
                        for (i, f) in frames.iter().enumerate() {
                            let s = (f[0] as i32 + f[1] as i32) >> 1;
                            let idx = pos + 7 - i;
                            x[idx] = s;
                            x[idx + 80] = s;
                        }
                    } else {
                        for (i, f) in frames.iter().enumerate() {
                            let s = f[ch] as i32;
                            let idx = pos + 7 - i;
                            x[idx] = s;
                            x[idx + 80] = s;
                        }
                    }
                    let win: &[i32; 80] = (&x[pos..pos + 80]).try_into().unwrap();
                    *ch_sb = analyse8_window(win);
                }
            }
        } else {
            for (blk, blk_sb) in sb.iter_mut().enumerate().take(nb) {
                let frames = &pcm[blk * 4..(blk + 1) * 4];
                for (ch, ch_sb) in blk_sb.iter_mut().enumerate().take(nc) {
                    let pos = if self.x_pos[ch] == 0 { l - 4 } else { self.x_pos[ch] - 4 };
                    self.x_pos[ch] = pos;
                    let x = &mut self.x[ch];
                    if nc == 1 {
                        for (i, f) in frames.iter().enumerate() {
                            let s = (f[0] as i32 + f[1] as i32) >> 1;
                            let idx = pos + 3 - i;
                            x[idx] = s;
                            x[idx + 40] = s;
                        }
                    } else {
                        for (i, f) in frames.iter().enumerate() {
                            let s = f[ch] as i32;
                            let idx = pos + 3 - i;
                            x[idx] = s;
                            x[idx + 40] = s;
                        }
                    }
                    let win: &[i32; 40] = (&x[pos..pos + 40]).try_into().unwrap();
                    *ch_sb = analyse4_window(win);
                }
            }
        }

        let mut scf = [[0u8; 8]; 2];
        for (ch, scf_ch) in scf.iter_mut().enumerate().take(nc) {
            for (s, scf_slot) in scf_ch.iter_mut().enumerate().take(ns) {
                let mut max = 0u32;
                for b in sb.iter().take(nb) {
                    let a = b[ch][s].unsigned_abs();
                    if a > max {
                        max = a;
                    }
                }
                *scf_slot = scale_from_max(max);
            }
        }

        let mut join = 0u8;
        if c.mode == Mode::JointStereo {
            // Code a subband as mid/side when that needs smaller scale factors (not the last).
            for s in 0..ns - 1 {
                let mut max_m = 0u32;
                let mut max_d = 0u32;
                for b in sb.iter().take(nb) {
                    let (l, r) = (b[0][s], b[1][s]);
                    let am = ((l + r) >> 1).unsigned_abs();
                    let ad = ((l - r) >> 1).unsigned_abs();
                    if am > max_m {
                        max_m = am;
                    }
                    if ad > max_d {
                        max_d = ad;
                    }
                }
                let mid = scale_from_max(max_m);
                let side = scale_from_max(max_d);
                if (mid as u32 + side as u32) < scf[0][s] as u32 + scf[1][s] as u32 {
                    join |= 0x80 >> s;
                    scf[0][s] = mid;
                    scf[1][s] = side;
                    for b in sb.iter_mut().take(nb) {
                        let (l, r) = (b[0][s], b[1][s]);
                        b[0][s] = (l + r) >> 1;
                        b[1][s] = (l - r) >> 1;
                    }
                }
            }
        }

        let bits = allocate(&c, &scf);
        let mut qparams = [[(0i64, 0i64, 0u32); 8]; 2];
        for ch in 0..nc {
            for s in 0..ns {
                let n = bits[ch][s] as u32;
                if n != 0 {
                    let f = scf[ch][s] as u32;
                    qparams[ch][s] = ((1i64 << n) - 1, 1i64 << (f + 9), f + 10);
                }
            }
        }

        let start = out.len();
        out.resize(start + c.frame_bytes(), 0);
        let frame = &mut out[start..];
        frame[0] = SYNCWORD;
        frame[1] = c.header();
        frame[2] = c.bitpool;
        let mut w = BitWriter::new(&mut frame[4..]);
        if c.mode == Mode::JointStereo {
            w.put(join as u32 >> (8 - ns), ns as u32);
        }
        for scf_ch in scf.iter().take(nc) {
            for &v in scf_ch.iter().take(ns) {
                w.put(v as u32, 4);
            }
        }
        for b in sb.iter().take(nb) {
            for ch in 0..nc {
                for s in 0..ns {
                    let n = bits[ch][s] as u32;
                    if n == 0 {
                        continue;
                    }
                    let (levels, bias, shift) = qparams[ch][s];
                    // q = (s / 2^(scf+1) + 1) * levels / 2, truncated.
                    let q = ((b[ch][s] as i64 + bias) * levels) >> shift;
                    w.put(q.clamp(0, levels - 1) as u32, n);
                }
            }
        }
        w.flush();
        frame[3] = crc_of(frame, &c);
        true
    }
}

pub const WINDOW8: [i32; 80] = [
    0, 2627, 5759, 9305, 13823, 19125, 24770, 29926,
    33753, 35295, 33463, 27121, 15136, -3000, -27678, -58673,
    94951, 134711, 175464, 213863, 245829, 266834, 272141, 257000,
    217050, 148605, 49058, -82473, -245625, -438051, -655572, -892335,
    1140833, 1392253, 1637043, 1865571, 2068036, 2235806, 2361452, 2439237,
    2465497, 2439237, 2361452, 2235806, 2068036, 1865571, 1637043, 1392253,
    -1140833, -892335, -655572, -438051, -245625, -82473, 49058, 148605,
    217050, 257000, 272141, 266834, 245829, 213863, 175464, 134711,
    -94951, -58673, -27678, -3000, 15136, 27121, 33463, 35295,
    33753, 29926, 24770, 19125, 13823, 9305, 5759, 2627,
];
pub const WINDOW4: [i32; 40] = [
    0, 9002, 25030, 45864, 64378, 65298, 31303, -51340,
    183103, 342901, 484455, 540125, 434140, 102885, -483548, -1302690,
    2274878, 3271353, 4137877, 4728293, 4937792, 4728293, 4137877, 3271353,
    -2274878, -1302690, -483548, 102885, 434140, 540125, 484455, 342901,
    -183103, -51340, 31303, 65298, 64378, 45864, 25030, 9002,
];
pub const MATRIX4: [i32; 32] = [
    23170, 30274, 32768, 30274, 23170, 12540, 0, -12540,
    -23170, 12540, 32768, 12540, -23170, -30274, 0, 30274,
    -23170, -12540, 32768, -12540, -23170, 30274, 0, -30274,
    23170, -30274, 32768, -30274, 23170, -12540, 0, 12540,
];
pub const MATRIX8: [i32; 128] = [
    23170, 27246, 30274, 32138, 32768, 32138, 30274, 27246, 23170, 18205, 12540, 6393, 0, -6393, -12540, -18205,
    -23170, -6393, 12540, 27246, 32768, 27246, 12540, -6393, -23170, -32138, -30274, -18205, 0, 18205, 30274, 32138,
    -23170, -32138, -12540, 18205, 32768, 18205, -12540, -32138, -23170, 6393, 30274, 27246, 0, -27246, -30274, -6393,
    23170, -18205, -30274, 6393, 32768, 6393, -30274, -18205, 23170, 27246, -12540, -32138, 0, 32138, 12540, -27246,
    23170, 18205, -30274, -6393, 32768, -6393, -30274, 18205, 23170, -27246, -12540, 32138, 0, -32138, 12540, 27246,
    -23170, 32138, -12540, -18205, 32768, -18205, -12540, 32138, -23170, -6393, 30274, -27246, 0, 27246, -30274, 6393,
    -23170, 6393, 12540, -27246, 32768, -27246, 12540, 6393, -23170, 32138, -30274, 18205, 0, -18205, 30274, -32138,
    23170, -27246, 30274, -32138, 32768, -32138, 30274, -27246, 23170, -18205, 12540, -6393, 0, 6393, -12540, 18205,
];
