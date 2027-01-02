// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Exact bit-for-bit parity tests and release micro-benchmarks for `sex_bt::sbc` and
//! `sex_bt::msbc` against verbatim `origin/master` (`55cd038d4`) reference oracles.

use core::hint::black_box;
use std::time::Instant;

use sex_bt::msbc::{
    self, MsbcDecoder, MsbcEncoder, BLOCKS as MSBC_BLOCKS, FRAME_BYTES as MSBC_FRAME_BYTES,
    FRAME_SAMPLES as MSBC_FRAME_SAMPLES, H2_SEQ_BYTES, H2_SYNC_BYTE, PACKET_BYTES,
    SAMPLE_RATE as MSBC_RATE, SUBBANDS as MSBC_SUBBANDS, SYNCWORD as MSBC_SYNCWORD,
};
use sex_bt::sbc::{self, Allocation, Config, Encoder, Mode, MATRIX4, MATRIX8, WINDOW4, WINDOW8};

// ---------------------------------------------------------------------------
// Verbatim `origin/master` oracles (55cd038d4)
// ---------------------------------------------------------------------------
mod oracle {
    use sex_bt::sbc::{Allocation, Config, Mode, MATRIX4, MATRIX8, SYNCWORD, WINDOW4, WINDOW8};

    pub fn crc8(data: &[u8], bits: usize) -> u8 {
        let mut crc: u8 = 0x0F;
        for i in 0..bits.min(data.len() * 8) {
            let bit = data[i / 8] >> (7 - i % 8) & 1;
            let top = crc >> 7;
            crc <<= 1;
            if top ^ bit != 0 {
                crc ^= 0x1D;
            }
        }
        crc
    }

    fn crc_of(frame: &[u8], c: &Config) -> u8 {
        let ns = c.subbands as usize;
        let bits = if c.mode == Mode::JointStereo { ns } else { 0 } + 4 * ns * c.channels();
        let mut buf = [0u8; 2 + 1 + 64];
        buf[0] = frame[1];
        buf[1] = frame[2];
        let n = bits.div_ceil(8).min(frame.len().saturating_sub(4)).min(65);
        buf[2..2 + n].copy_from_slice(&frame[4..4 + n]);
        crc8(&buf, 16 + bits)
    }

    fn header(c: &Config) -> u8 {
        let ri = [16_000, 32_000, 44_100, 48_000]
            .iter()
            .position(|&r| r == c.rate)
            .unwrap_or(0) as u8;
        (ri << 6)
            | (((c.blocks / 4).saturating_sub(1) & 3) << 4)
            | ((c.mode as u8) << 2)
            | ((c.allocation as u8) << 1)
            | (c.subbands == 8) as u8
    }

    struct Bits<'a> {
        out: &'a mut [u8],
        at: usize,
    }
    impl Bits<'_> {
        fn put(&mut self, value: u32, n: u32) {
            for i in (0..n).rev() {
                let bit = (value >> i & 1) as u8;
                if let Some(b) = self.out.get_mut(self.at / 8) {
                    *b |= bit << (7 - self.at % 8);
                }
                self.at += 1;
            }
        }
    }

    struct BitReader<'a> {
        src: &'a [u8],
        at: usize,
    }
    impl BitReader<'_> {
        fn get(&mut self, n: u32) -> Option<u32> {
            let mut v = 0u32;
            for _ in 0..n {
                let bit = (*self.src.get(self.at / 8)? >> (7 - self.at % 8)) & 1;
                v = (v << 1) | bit as u32;
                self.at += 1;
            }
            Some(v)
        }
    }

    pub struct SbcEncoder {
        pub config: Config,
        x: [[i32; 80]; 2],
    }

    impl SbcEncoder {
        pub fn new(config: Config) -> Option<Self> {
            config.valid().then_some(Self {
                config,
                x: [[0; 80]; 2],
            })
        }

        fn analyse(&mut self, ch: usize, input: &[i32]) -> [i32; 8] {
            let m = self.config.subbands as usize;
            let l = 10 * m;
            let x = &mut self.x[ch][..l];
            x.copy_within(0..l - m, m);
            for (i, &s) in input.iter().enumerate().take(m) {
                x[m - 1 - i] = s;
            }
            let (window, matrix): (&[i32], &[i32]) = if m == 8 {
                (&WINDOW8, &MATRIX8)
            } else {
                (&WINDOW4, &MATRIX4)
            };
            let mut y = [0i64; 16];
            for (k, yk) in y.iter_mut().enumerate().take(2 * m) {
                let mut acc = 0i64;
                for j in 0..5 {
                    let i = k + j * 2 * m;
                    acc += window[i] as i64 * x[i] as i64;
                }
                *yk = acc >> 8;
            }
            let mut s = [0i32; 8];
            for (i, si) in s.iter_mut().enumerate().take(m) {
                let mut acc = 0i64;
                for k in 0..2 * m {
                    acc += matrix[i * 2 * m + k] as i64 * y[k];
                }
                *si = (acc >> 23) as i32;
            }
            s
        }

        pub fn encode(&mut self, pcm: &[[i16; 2]], out: &mut Vec<u8>) -> bool {
            let c = self.config;
            let (nb, ns, nc) = (c.blocks as usize, c.subbands as usize, c.channels());
            if pcm.len() != c.samples() {
                return false;
            }
            let mut sb = [[[0i32; 8]; 2]; 16];
            for blk in 0..nb {
                let frames = &pcm[blk * ns..(blk + 1) * ns];
                for ch in 0..nc {
                    let mut input = [0i32; 8];
                    for (i, f) in frames.iter().enumerate() {
                        input[i] = if nc == 1 {
                            (f[0] as i32 + f[1] as i32) >> 1
                        } else {
                            f[ch] as i32
                        };
                    }
                    sb[blk][ch] = self.analyse(ch, &input[..ns]);
                }
            }
            let scale = |v: &mut dyn Iterator<Item = i32>| -> u8 {
                let max = v.map(|s| s.unsigned_abs()).max().unwrap_or(0);
                let mut f = 0u8;
                while f < 15 && max >= 1u32 << (f as u32 + 9) {
                    f += 1;
                }
                f
            };
            let mut scf = [[0u8; 8]; 2];
            for ch in 0..nc {
                for s in 0..ns {
                    scf[ch][s] = scale(&mut (0..nb).map(|b| sb[b][ch][s]));
                }
            }
            let mut join = 0u8;
            if c.mode == Mode::JointStereo {
                for s in 0..ns - 1 {
                    let mid = scale(&mut (0..nb).map(|b| (sb[b][0][s] + sb[b][1][s]) >> 1));
                    let side = scale(&mut (0..nb).map(|b| (sb[b][0][s] - sb[b][1][s]) >> 1));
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
            let bits = sex_bt::sbc::allocate(&c, &scf);
            let start = out.len();
            out.resize(start + c.frame_bytes(), 0);
            let frame = &mut out[start..];
            frame[0] = SYNCWORD;
            frame[1] = header(&c);
            frame[2] = c.bitpool;
            let mut w = Bits {
                out: &mut frame[4..],
                at: 0,
            };
            if c.mode == Mode::JointStereo {
                w.put(join as u32 >> (8 - ns), ns as u32);
            }
            for ch in 0..nc {
                for s in 0..ns {
                    w.put(scf[ch][s] as u32, 4);
                }
            }
            for b in sb.iter().take(nb) {
                for ch in 0..nc {
                    for s in 0..ns {
                        let n = bits[ch][s] as u32;
                        if n == 0 {
                            continue;
                        }
                        let levels = (1i64 << n) - 1;
                        let f = scf[ch][s] as u32;
                        let q = ((b[ch][s] as i64 + (1i64 << (f + 9))) * levels) >> (f + 10);
                        w.put(q.clamp(0, levels - 1) as u32, n);
                    }
                }
            }
            frame[3] = crc_of(frame, &c);
            true
        }
    }

    const MSBC_SYNC: u8 = 0xAD;
    const MSBC_SUB: usize = 8;
    const MSBC_BLK: usize = 15;
    const MSBC_SAMPLES: usize = MSBC_BLK * MSBC_SUB;
    const MSBC_BYTES: usize = 57;
    const MSBC_ALLOC_CFG: Config = Config {
        rate: 16_000,
        blocks: 16,
        mode: Mode::Mono,
        allocation: Allocation::Loudness,
        subbands: 8,
        bitpool: 26,
    };

    pub fn msbc_frame_crc(frame: &[u8]) -> u8 {
        if frame.len() < 8 {
            return 0;
        }
        let mut buf = [0u8; 6];
        buf[0] = frame[1];
        buf[1] = frame[2];
        buf[2..6].copy_from_slice(&frame[4..8]);
        crc8(&buf, 48)
    }

    pub fn msbc_check_frame(frame: &[u8]) -> bool {
        frame.len() >= MSBC_BYTES
            && frame[0] == MSBC_SYNC
            && frame[1] == 0x00
            && frame[2] == 0x00
            && msbc_frame_crc(frame) == frame[3]
    }

    pub struct MsbcEnc {
        x: [i32; 80],
    }
    impl MsbcEnc {
        pub const fn new() -> Self {
            Self { x: [0; 80] }
        }
        fn analyse(&mut self, input: &[i32; MSBC_SUB]) -> [i32; MSBC_SUB] {
            let m = MSBC_SUB;
            let l = 10 * m;
            self.x.copy_within(0..l - m, m);
            for (i, &s) in input.iter().enumerate() {
                self.x[m - 1 - i] = s;
            }
            let mut y = [0i64; 16];
            for (k, yk) in y.iter_mut().enumerate() {
                let mut acc = 0i64;
                for j in 0..5 {
                    let i = k + j * 2 * m;
                    acc += WINDOW8[i] as i64 * self.x[i] as i64;
                }
                *yk = acc >> 8;
            }
            let mut s = [0i32; MSBC_SUB];
            for (i, si) in s.iter_mut().enumerate() {
                let mut acc = 0i64;
                for (k, &yk) in y.iter().enumerate() {
                    acc += MATRIX8[i * 2 * m + k] as i64 * yk;
                }
                *si = (acc >> 23) as i32;
            }
            s
        }
        pub fn encode_frame(&mut self, pcm: &[i16; MSBC_SAMPLES], frame: &mut [u8; MSBC_BYTES]) {
            let mut sb = [[0i32; MSBC_SUB]; MSBC_BLK];
            for blk in 0..MSBC_BLK {
                let mut input = [0i32; MSBC_SUB];
                for (i, slot) in input.iter_mut().enumerate() {
                    *slot = pcm[blk * MSBC_SUB + i] as i32;
                }
                sb[blk] = self.analyse(&input);
            }
            let mut scf = [[0u8; 8]; 2];
            for s in 0..MSBC_SUB {
                let max = (0..MSBC_BLK)
                    .map(|b| sb[b][s].unsigned_abs())
                    .max()
                    .unwrap_or(0);
                let mut f = 0u8;
                while f < 15 && max >= 1u32 << (f as u32 + 9) {
                    f += 1;
                }
                scf[0][s] = f;
            }
            let bits = sex_bt::sbc::allocate(&MSBC_ALLOC_CFG, &scf);
            frame.fill(0);
            frame[0] = MSBC_SYNC;
            let mut w = Bits {
                out: &mut frame[4..],
                at: 0,
            };
            for s in 0..MSBC_SUB {
                w.put(scf[0][s] as u32, 4);
            }
            for block in &sb {
                for s in 0..MSBC_SUB {
                    let n = bits[0][s] as u32;
                    if n == 0 {
                        continue;
                    }
                    let levels = (1i64 << n) - 1;
                    let f = scf[0][s] as u32;
                    let q = ((block[s] as i64 + (1i64 << (f + 9))) * levels) >> (f + 10);
                    w.put(q.clamp(0, levels - 1) as u32, n);
                }
            }
            frame[3] = msbc_frame_crc(frame);
        }
    }

    pub struct MsbcDec {
        v: [i32; 160],
        last_good: [i16; MSBC_SAMPLES],
        plc_streak: u32,
    }
    impl MsbcDec {
        pub const fn new() -> Self {
            Self {
                v: [0; 160],
                last_good: [0; MSBC_SAMPLES],
                plc_streak: 0,
            }
        }
        fn synthesise(&mut self, s: &[i32; MSBC_SUB], out: &mut [i16]) {
            let m = MSBC_SUB;
            self.v.copy_within(0..20 * m - 2 * m, 2 * m);
            for k in 0..2 * m {
                let mut acc = 0i64;
                for (i, &si) in s.iter().enumerate() {
                    acc += MATRIX8[i * 2 * m + k] as i64 * si as i64;
                }
                self.v[k] = (acc >> 15) as i32;
            }
            let mut u = [0i32; 80];
            for i in 0..5 {
                for j in 0..m {
                    u[i * 2 * m + j] = self.v[i * 4 * m + j];
                    u[i * 2 * m + j + m] = self.v[i * 4 * m + j + 3 * m];
                }
            }
            let mut w = [0i64; 80];
            for i in 0..10 * m {
                w[i] = -(u[i] as i64) * (WINDOW8[i] as i64);
            }
            for (j, sample) in out.iter_mut().enumerate().take(m) {
                let mut acc = 0i64;
                for i in 0..10 {
                    acc += w[j + m * i];
                }
                let rounded = if acc >= 0 {
                    (acc + (1i64 << 28)) >> 29
                } else {
                    -((-acc + (1i64 << 28)) >> 29)
                };
                *sample = rounded.clamp(i16::MIN as i64, i16::MAX as i64) as i16;
            }
        }
        pub fn decode_frame(&mut self, frame: &[u8], out: &mut [i16; MSBC_SAMPLES]) -> bool {
            if !msbc_check_frame(frame) {
                return false;
            }
            let mut r = BitReader {
                src: &frame[4..MSBC_BYTES],
                at: 0,
            };
            let mut scf = [[0u8; 8]; 2];
            for s in 0..MSBC_SUB {
                let Some(v) = r.get(4) else { return false };
                scf[0][s] = v as u8;
            }
            let bits = sex_bt::sbc::allocate(&MSBC_ALLOC_CFG, &scf);
            let mut sb = [[0i32; MSBC_SUB]; MSBC_BLK];
            for block in &mut sb {
                for s in 0..MSBC_SUB {
                    let n = bits[0][s] as u32;
                    if n == 0 {
                        continue;
                    }
                    let Some(q) = r.get(n) else { return false };
                    let levels = (1i64 << n) - 1;
                    let shift = scf[0][s] as u32;
                    let num = (2 * q as i64 + 1) << (shift + 9);
                    let recon = (num / levels) - (1i64 << (shift + 9));
                    block[s] = recon.clamp(i32::MIN as i64, i32::MAX as i64) as i32;
                }
            }
            for (blk, block) in sb.iter().enumerate() {
                self.synthesise(block, &mut out[blk * MSBC_SUB..(blk + 1) * MSBC_SUB]);
            }
            self.last_good = *out;
            self.plc_streak = 0;
            true
        }
        pub fn conceal_frame(&mut self, out: &mut [i16; MSBC_SAMPLES]) {
            self.plc_streak = self.plc_streak.saturating_add(1);
            let shift = self.plc_streak.min(8);
            if shift >= 8 {
                out.fill(0);
                return;
            }
            for (i, dst) in out.iter_mut().enumerate() {
                let prev = self.last_good[i] as i32;
                let base = prev >> (shift - 1);
                let next = prev >> shift;
                let frac = i as i32;
                let s = base + ((next - base) * frac) / MSBC_SAMPLES as i32;
                *dst = s.clamp(i16::MIN as i32, i16::MAX as i32) as i16;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Deterministic signal generators
// ---------------------------------------------------------------------------
fn gen_stereo_pcm(seed: u64, n: usize) -> Vec<[i16; 2]> {
    let mut s = seed;
    let mut next_u32 = || -> u32 {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (s >> 32) as u32
    };
    (0..n)
        .map(|i| {
            let phase = (i as f64) * 0.087;
            let tone_l = (phase.sin() * 14_000.0 + (phase * 3.7).cos() * 6_000.0) as i32;
            let tone_r = ((phase * 1.5).sin() * 12_000.0 + (phase * 5.3).sin() * 5_000.0) as i32;
            let nl = ((next_u32() & 0x1FFF) as i32) - 0x1000;
            let nr = ((next_u32() & 0x1FFF) as i32) - 0x1000;
            [
                (tone_l + nl).clamp(i16::MIN as i32, i16::MAX as i32) as i16,
                (tone_r + nr).clamp(i16::MIN as i32, i16::MAX as i32) as i16,
            ]
        })
        .collect()
}

fn gen_mono_pcm(seed: u64, n: usize) -> Vec<i16> {
    let mut s = seed;
    (0..n)
        .map(|i| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let t = i as f64 * 0.19;
            let tone = (t.sin() * 12_000.0 + (t * 2.9).cos() * 4_000.0) as i32;
            let noise = ((s >> 48) as i32) - 0x8000;
            (tone + noise / 8).clamp(i16::MIN as i32, i16::MAX as i32) as i16
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Parity tests
// ---------------------------------------------------------------------------
#[test]
fn crc8_exact_parity_all_tails_and_truncations() {
    let mut seed = 0xCAFE_BABE_1234_5678u64;
    let mut data = [0u8; 72];
    for b in &mut data {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        *b = (seed >> 56) as u8;
    }

    // Empty input
    assert_eq!(sbc::crc8(&[], 0), oracle::crc8(&[], 0));
    assert_eq!(sbc::crc8(&[], 1), oracle::crc8(&[], 1));
    assert_eq!(sbc::crc8(&[], 16), oracle::crc8(&[], 16));
    assert_eq!(sbc::crc8(&[], usize::MAX), 0x0F);

    // All bit lengths 0..=64 on every slice length 0..=9 (covers aligned, tail 1..=7, truncated)
    for len in 0..=9 {
        let slice = &data[..len];
        for bits in 0..=64 {
            assert_eq!(
                sbc::crc8(slice, bits),
                oracle::crc8(slice, bits),
                "crc8 mismatch len={len} bits={bits}"
            );
        }
        assert_eq!(sbc::crc8(slice, usize::MAX), oracle::crc8(slice, len * 8));
    }

    // Full 72-byte buffer across every bit length 0..=576
    for bits in 0..=data.len() * 8 {
        assert_eq!(
            sbc::crc8(&data, bits),
            oracle::crc8(&data, bits),
            "crc8 mismatch full buf bits={bits}"
        );
    }
    assert_eq!(sbc::crc8(&data, 600), oracle::crc8(&data, 600));
}

#[test]
fn sbc_encode_exact_bit_parity_all_modes() {
    let pcm_mixed = gen_stereo_pcm(0xDEAD_BEEF_0001, 128 * 30);
    let pcm_silence = vec![[0i16; 2]; 128 * 16];
    let pcm_square: Vec<[i16; 2]> = (0..128 * 16)
        .map(|i| {
            if (i / 17) % 2 == 0 {
                [i16::MAX, i16::MIN]
            } else {
                [i16::MIN, i16::MAX]
            }
        })
        .collect();
    let mut pcm_impulse = vec![[0i16; 2]; 128 * 16];
    pcm_impulse[0] = [i16::MAX, i16::MIN];
    pcm_impulse[137] = [-12345, 23456];
    pcm_impulse[511] = [1, -1];

    let rates = [16_000u32, 32_000, 44_100, 48_000];
    let modes = [
        Mode::Mono,
        Mode::DualChannel,
        Mode::Stereo,
        Mode::JointStereo,
    ];
    let allocs = [Allocation::Loudness, Allocation::Snr];
    let subbands_list = [4u8, 8];
    let blocks_list = [4u8, 8, 12, 16];

    let mut tested = 0usize;
    for &mode in &modes {
        for &subbands in &subbands_list {
            for &allocation in &allocs {
                for &blocks in &blocks_list {
                    let max_bp = Config {
                        rate: 48_000,
                        blocks,
                        mode,
                        allocation,
                        subbands,
                        bitpool: 2,
                    }
                    .max_bitpool();
                    // Test min, odd/arbitrary, high, and max bitpools.
                    let bitpools = [2u8, 3, 7, 19, 31, 53.min(max_bp), max_bp];
                    let rate = rates[tested % rates.len()];
                    for &bitpool in &bitpools {
                        let c = Config {
                            rate,
                            blocks,
                            mode,
                            allocation,
                            subbands,
                            bitpool,
                        };
                        if !c.valid() {
                            continue;
                        }
                        let mut enc = Encoder::new(c).unwrap();
                        let mut ref_enc = oracle::SbcEncoder::new(c).unwrap();
                        let mut got = Vec::new();
                        let mut want = Vec::new();
                        // Encode 16 frames across mixed + impulse + full-scale + silence
                        // (wraps the ring buffer well past 10 blocks!).
                        let n = c.samples() * 16;
                        for src in [&pcm_mixed[..n], &pcm_square[..n], &pcm_impulse[..n], &pcm_silence[..n]] {
                            for chunk in src.chunks_exact(c.samples()) {
                                got.clear();
                                want.clear();
                                assert!(enc.encode(chunk, &mut got));
                                assert!(ref_enc.encode(chunk, &mut want));
                                assert_eq!(got, want, "SBC frame mismatch for {c:?}");
                                assert!(sbc::check_crc(&got), "CRC failed for {c:?}");
                            }
                            // Verify append-to-non-empty behavior and reset parity.
                            got.clear();
                            want.clear();
                            got.extend_from_slice(&[0xAA, 0x55]);
                            want.extend_from_slice(&[0xAA, 0x55]);
                            assert!(enc.encode(&src[..c.samples()], &mut got));
                            assert!(ref_enc.encode(&src[..c.samples()], &mut want));
                            assert_eq!(got, want, "append mismatch for {c:?}");
                        }
                        enc.reset();
                        let mut ref_fresh = oracle::SbcEncoder::new(c).unwrap();
                        got.clear();
                        want.clear();
                        for chunk in pcm_mixed[..c.samples() * 3].chunks_exact(c.samples()) {
                            assert!(enc.encode(chunk, &mut got));
                            assert!(ref_fresh.encode(chunk, &mut want));
                        }
                        assert_eq!(got, want, "reset mismatch for {c:?}");
                        tested += 1;
                    }
                }
            }
        }
    }
    assert!(tested > 400);
}

#[test]
fn msbc_encode_decode_h2_plc_exact_parity() {
    let mut pcm = gen_mono_pcm(0xFEED_FACE_9999, MSBC_FRAME_SAMPLES * 40);
    // Append silence, impulse, full-scale edges to exercise all quantizers & ring wrap.
    pcm.extend(std::iter::repeat_n(0i16, MSBC_FRAME_SAMPLES * 12));
    pcm.extend(
        (0..MSBC_FRAME_SAMPLES * 12).map(|i| if i % 11 == 0 { i16::MAX } else { i16::MIN }),
    );
    let mut impulse = vec![0i16; MSBC_FRAME_SAMPLES * 12];
    impulse[0] = i16::MAX;
    impulse[7] = i16::MIN;
    impulse[121] = 16384;
    pcm.extend(impulse);

    let mut enc = MsbcEncoder::new();
    let mut ref_enc = oracle::MsbcEnc::new();
    let mut dec = MsbcDecoder::new();
    let mut ref_dec = oracle::MsbcDec::new();

    for (idx, chunk) in pcm.chunks_exact(MSBC_FRAME_SAMPLES).enumerate() {
        let arr: &[i16; MSBC_FRAME_SAMPLES] = chunk.try_into().unwrap();
        let mut got_frame = [0u8; MSBC_FRAME_BYTES];
        let mut want_frame = [0u8; MSBC_FRAME_BYTES];
        enc.encode_frame(arr, &mut got_frame);
        ref_enc.encode_frame(arr, &mut want_frame);
        assert_eq!(got_frame, want_frame, "mSBC encode mismatch frame {idx}");
        assert_eq!(
            msbc::frame_crc(&got_frame),
            oracle::msbc_frame_crc(&want_frame)
        );
        assert!(msbc::check_frame(&got_frame));

        let mut got_pcm = [0i16; MSBC_FRAME_SAMPLES];
        let mut want_pcm = [0i16; MSBC_FRAME_SAMPLES];
        assert!(dec.decode_frame(&got_frame, &mut got_pcm));
        assert!(ref_dec.decode_frame(&want_frame, &mut want_pcm));
        assert_eq!(got_pcm, want_pcm, "mSBC decode mismatch frame {idx}");

        // Exercise corrupted CRC rejection leaving `out` untouched.
        let mut bad = got_frame;
        bad[5] ^= 0x01;
        let sentinel = [0x1234i16; MSBC_FRAME_SAMPLES];
        let mut got_bad = sentinel;
        let mut want_bad = sentinel;
        assert!(!dec.decode_frame(&bad, &mut got_bad));
        assert!(!ref_dec.decode_frame(&bad, &mut want_bad));
        assert_eq!(got_bad, sentinel);
        assert_eq!(want_bad, sentinel);
    }

    // Exercise PLC decay streak 1..=10 against oracle.
    for s in 1..=10 {
        let mut got_plc = [0i16; MSBC_FRAME_SAMPLES];
        let mut want_plc = [0i16; MSBC_FRAME_SAMPLES];
        dec.conceal_frame(&mut got_plc);
        ref_dec.conceal_frame(&mut want_plc);
        assert_eq!(got_plc, want_plc, "mSBC PLC mismatch streak {s}");
    }

    // Truncated CRC checks
    for len in 0..=10 {
        let slice = &vec![0x5Au8; len][..];
        assert_eq!(msbc::frame_crc(slice), oracle::msbc_frame_crc(slice));
        assert_eq!(msbc::check_frame(slice), oracle::msbc_check_frame(slice));
    }

    // H2 packet framing + stream decoder chunked reassembly + PLC + resync
    enc.reset();
    let mut h2 = msbc::H2StreamDecoder::new();
    let mut emitted = Vec::new();
    let mut pkts = Vec::new();
    for (idx, chunk) in pcm[..MSBC_FRAME_SAMPLES * 8]
        .chunks_exact(MSBC_FRAME_SAMPLES)
        .enumerate()
    {
        let pkt = enc.encode_packet(chunk.try_into().unwrap());
        assert_eq!(pkt[0], H2_SYNC_BYTE);
        assert_eq!(pkt[1], H2_SEQ_BYTES[idx & 3]);
        assert_eq!(pkt[2], MSBC_SYNCWORD);
        assert_eq!(pkt[PACKET_BYTES - 1], 0);
        pkts.push(pkt);
    }
    for sub in pkts[0].chunks(17) {
        h2.push(sub, false, |f| emitted.push(*f));
    }
    // Skip pkt[1] -> 1 PLC emitted when pkt[2] arrives.
    h2.push(&pkts[2], false, |f| emitted.push(*f));
    assert_eq!(h2.rx_frames, 2);
    assert_eq!(h2.plc_concealed, 1);
    h2.push(&[0x01, 0x08, 0xAD], false, |f| emitted.push(*f));
    h2.push(&pkts[3], false, |f| emitted.push(*f));
    assert_eq!(h2.rx_frames, 3);
    assert_eq!(h2.plc_concealed, 1);
    h2.push(&[], true, |f| emitted.push(*f));
    assert_eq!(h2.plc_concealed, 2);
    assert_eq!(emitted.len(), 5);
    assert_eq!(MSBC_SUBBANDS, 8);
    assert_eq!(MSBC_BLOCKS, 15);
    assert_eq!(MSBC_RATE, 16_000);
}

#[test]
fn sbc_msbc_matrix_symmetry_fuzz() {
    // Verify arbitrary full-range i16 signals and extreme bitpools/scale factors never
    // overflow or diverge from the verbatim oracle.
    let mut rng = 0x1357_9BDF_2468_ACE0u64;
    let mut rand_i16 = || -> i16 {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (rng >> 48) as i16
    };
    let pcm_stereo: Vec<[i16; 2]> = (0..128 * 32).map(|_| [rand_i16(), rand_i16()]).collect();
    let pcm_mono: Vec<i16> = (0..MSBC_FRAME_SAMPLES * 32).map(|_| rand_i16()).collect();

    for subbands in [4u8, 8] {
        for mode in [Mode::Mono, Mode::Stereo, Mode::JointStereo] {
            let c = Config {
                rate: 48_000,
                blocks: 16,
                mode,
                allocation: Allocation::Loudness,
                subbands,
                bitpool: if subbands == 4 { 40 } else { 53 },
            };
            let mut enc = Encoder::new(c).unwrap();
            let mut ref_enc = oracle::SbcEncoder::new(c).unwrap();
            let mut got = Vec::new();
            let mut want = Vec::new();
            for chunk in pcm_stereo.chunks_exact(c.samples()) {
                got.clear();
                want.clear();
                enc.encode(chunk, &mut got);
                ref_enc.encode(chunk, &mut want);
                assert_eq!(got, want, "fuzz mismatch {c:?}");
            }
        }
    }

    let mut enc = MsbcEncoder::new();
    let mut ref_enc = oracle::MsbcEnc::new();
    let mut dec = MsbcDecoder::new();
    let mut ref_dec = oracle::MsbcDec::new();
    for chunk in pcm_mono.chunks_exact(MSBC_FRAME_SAMPLES) {
        let arr: &[i16; MSBC_FRAME_SAMPLES] = chunk.try_into().unwrap();
        let mut g = [0u8; MSBC_FRAME_BYTES];
        let mut w = [0u8; MSBC_FRAME_BYTES];
        enc.encode_frame(arr, &mut g);
        ref_enc.encode_frame(arr, &mut w);
        assert_eq!(g, w, "msbc fuzz encode mismatch");
        let mut gp = [0i16; MSBC_FRAME_SAMPLES];
        let mut wp = [0i16; MSBC_FRAME_SAMPLES];
        assert!(dec.decode_frame(&g, &mut gp));
        assert!(ref_dec.decode_frame(&w, &mut wp));
        assert_eq!(gp, wp, "msbc fuzz decode mismatch");
    }

    // Confirm tables imported properly (prevents dead-code warnings under debug/release).
    assert_eq!(WINDOW4.len(), 40);
    assert_eq!(WINDOW8.len(), 80);
    assert_eq!(MATRIX4.len(), 32);
    assert_eq!(MATRIX8.len(), 128);
}

// ---------------------------------------------------------------------------
// Release micro-benchmark (black_box, warmup, min/p50/p99, speedup, xRT)
// ---------------------------------------------------------------------------
struct Stats {
    min_ns: f64,
    p50_ns: f64,
    p99_ns: f64,
}

fn measure(warmup: usize, samples: usize, inner: usize, mut f: impl FnMut()) -> Stats {
    for _ in 0..warmup {
        f();
    }
    let mut times = Vec::with_capacity(samples);
    for _ in 0..samples {
        let t0 = Instant::now();
        for _ in 0..inner {
            f();
        }
        times.push(t0.elapsed().as_nanos() as f64 / inner as f64);
    }
    times.sort_by(|a, b| a.total_cmp(b));
    Stats {
        min_ns: times[0],
        p50_ns: times[samples / 2],
        p99_ns: times[(samples * 99 / 100).min(samples - 1)],
    }
}

fn report(name: &str, before: &Stats, after: &Stats, rt_ns_per_unit: Option<f64>) {
    let sp_min = before.min_ns / after.min_ns;
    let sp_p50 = before.p50_ns / after.p50_ns;
    let fps = 1e9 / after.p50_ns;
    if let Some(rt_ns) = rt_ns_per_unit {
        let xrt = rt_ns / after.p50_ns;
        println!(
            "{name:<26} | before min/p50/p99: {:8.1}/{:8.1}/{:8.1} ns | after: {:8.1}/{:8.1}/{:8.1} ns | speedup min {:5.2}x p50 {:5.2}x | {:9.0} /s | {:6.1}x RT",
            before.min_ns, before.p50_ns, before.p99_ns,
            after.min_ns, after.p50_ns, after.p99_ns,
            sp_min, sp_p50, fps, xrt
        );
    } else {
        println!(
            "{name:<26} | before min/p50/p99: {:8.1}/{:8.1}/{:8.1} ns | after: {:8.1}/{:8.1}/{:8.1} ns | speedup min {:5.2}x p50 {:5.2}x | {:9.0} /s",
            before.min_ns, before.p50_ns, before.p99_ns,
            after.min_ns, after.p50_ns, after.p99_ns,
            sp_min, sp_p50, fps
        );
    }
}

#[test]
fn bench_sbc_and_msbc_before_vs_after() {
    let pcm_stereo = gen_stereo_pcm(0xABCD_EF01_2345_6789, 128 * 64);
    let pcm_mono = gen_mono_pcm(0x9876_5432_10FE_DCBA, MSBC_FRAME_SAMPLES * 64);
    let crc_buf = [0xFDu8, 0x35, 0xA3, 0x5C, 0x71, 0x2E, 0x9B, 0x4D, 0x62, 0x18, 0xF0];

    // 1. crc8 (72 bits = JointStereo 8sb header + join + scale factors)
    let crc_before = measure(20, 41, 1000, || {
        black_box(oracle::crc8(black_box(&crc_buf), black_box(88)));
    });
    let crc_after = measure(20, 41, 1000, || {
        black_box(sbc::crc8(black_box(&crc_buf), black_box(88)));
    });

    // 2. SBC HQ 48kHz JointStereo 8sb 16blk bp=53 (128 samples = 2.6667 ms)
    let hq = Config::HIGH_QUALITY_48K;
    let mut enc_b = oracle::SbcEncoder::new(hq).unwrap();
    let mut enc_a = Encoder::new(hq).unwrap();
    let mut out_b = Vec::with_capacity(hq.frame_bytes());
    let mut out_a = Vec::with_capacity(hq.frame_bytes());
    let mut idx = 0usize;
    let sbc_hq_before = measure(10, 41, 64, || {
        let chunk = &pcm_stereo[(idx & 63) * 128..(idx & 63) * 128 + 128];
        idx = idx.wrapping_add(1);
        out_b.clear();
        enc_b.encode(black_box(chunk), black_box(&mut out_b));
        black_box(&out_b);
    });
    idx = 0;
    let sbc_hq_after = measure(10, 41, 64, || {
        let chunk = &pcm_stereo[(idx & 63) * 128..(idx & 63) * 128 + 128];
        idx = idx.wrapping_add(1);
        out_a.clear();
        enc_a.encode(black_box(chunk), black_box(&mut out_a));
        black_box(&out_a);
    });

    // 3. SBC 4-subband Stereo 16blk bp=32 (64 samples @ 48kHz = 1.3333 ms)
    let c4 = Config {
        rate: 48_000,
        blocks: 16,
        mode: Mode::Stereo,
        allocation: Allocation::Snr,
        subbands: 4,
        bitpool: 32,
    };
    let mut enc4_b = oracle::SbcEncoder::new(c4).unwrap();
    let mut enc4_a = Encoder::new(c4).unwrap();
    out_b.clear();
    out_a.clear();
    idx = 0;
    let sbc_4sb_before = measure(10, 41, 64, || {
        let chunk = &pcm_stereo[(idx & 63) * 64..(idx & 63) * 64 + 64];
        idx = idx.wrapping_add(1);
        out_b.clear();
        enc4_b.encode(black_box(chunk), black_box(&mut out_b));
        black_box(&out_b);
    });
    idx = 0;
    let sbc_4sb_after = measure(10, 41, 64, || {
        let chunk = &pcm_stereo[(idx & 63) * 64..(idx & 63) * 64 + 64];
        idx = idx.wrapping_add(1);
        out_a.clear();
        enc4_a.encode(black_box(chunk), black_box(&mut out_a));
        black_box(&out_a);
    });

    // 4. mSBC encode (120 samples @ 16kHz = 7.5 ms)
    let mut menc_b = oracle::MsbcEnc::new();
    let mut menc_a = MsbcEncoder::new();
    let mut mframes = Vec::with_capacity(64);
    for chunk in pcm_mono.chunks_exact(MSBC_FRAME_SAMPLES) {
        let mut f = [0u8; MSBC_FRAME_BYTES];
        menc_b.encode_frame(chunk.try_into().unwrap(), &mut f);
        mframes.push(f);
    }
    let mut mf = [0u8; MSBC_FRAME_BYTES];
    idx = 0;
    let msbc_enc_before = measure(10, 41, 64, || {
        let chunk: &[i16; MSBC_FRAME_SAMPLES] =
            pcm_mono[(idx & 63) * MSBC_FRAME_SAMPLES..(idx & 63) * MSBC_FRAME_SAMPLES + MSBC_FRAME_SAMPLES]
                .try_into()
                .unwrap();
        idx = idx.wrapping_add(1);
        menc_b.encode_frame(black_box(chunk), black_box(&mut mf));
        black_box(&mf);
    });
    idx = 0;
    let msbc_enc_after = measure(10, 41, 64, || {
        let chunk: &[i16; MSBC_FRAME_SAMPLES] =
            pcm_mono[(idx & 63) * MSBC_FRAME_SAMPLES..(idx & 63) * MSBC_FRAME_SAMPLES + MSBC_FRAME_SAMPLES]
                .try_into()
                .unwrap();
        idx = idx.wrapping_add(1);
        menc_a.encode_frame(black_box(chunk), black_box(&mut mf));
        black_box(&mf);
    });

    // 5. mSBC decode (120 samples @ 16kHz = 7.5 ms)
    let mut mdec_b = oracle::MsbcDec::new();
    let mut mdec_a = MsbcDecoder::new();
    let mut mpcm = [0i16; MSBC_FRAME_SAMPLES];
    idx = 0;
    let msbc_dec_before = measure(10, 41, 64, || {
        let f = &mframes[idx & 63];
        idx = idx.wrapping_add(1);
        black_box(mdec_b.decode_frame(black_box(f), black_box(&mut mpcm)));
        black_box(&mpcm);
    });
    idx = 0;
    let msbc_dec_after = measure(10, 41, 64, || {
        let f = &mframes[idx & 63];
        idx = idx.wrapping_add(1);
        black_box(mdec_a.decode_frame(black_box(f), black_box(&mut mpcm)));
        black_box(&mpcm);
    });

    println!("\n=== SBC / mSBC micro-bench (release, black_box, 41 samples x inner) ===");
    report("crc8 (88 bits)", &crc_before, &crc_after, None);
    report("sbc enc HQ48k JS 8sb", &sbc_hq_before, &sbc_hq_after, Some(128.0 / 48_000.0 * 1e9));
    report("sbc enc 48k ST 4sb", &sbc_4sb_before, &sbc_4sb_after, Some(64.0 / 48_000.0 * 1e9));
    report("msbc enc 16k 15blk", &msbc_enc_before, &msbc_enc_after, Some(120.0 / 16_000.0 * 1e9));
    report("msbc dec 16k 15blk", &msbc_dec_before, &msbc_dec_after, Some(120.0 / 16_000.0 * 1e9));
}
