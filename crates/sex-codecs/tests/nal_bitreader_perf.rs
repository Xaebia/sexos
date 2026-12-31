// SPDX-License-Identifier: GPL-3.0-only
//! Bit-exact parity tests and release micro-benchmarks for H.264/VP9 NAL
//! scanning (`split_annexb_nals`), emulation prevention stripping
//! (`strip_emulation_prevention`), and `BitReader`.

use core::hint::black_box;
use sex_codecs::h264_vp9_nal::{
    split_annexb_nals, strip_emulation_prevention, BitReader, CodecParseError, NalType,
    MAX_EXP_GOLOMB_LEADING_ZEROS,
};
use std::time::{Duration, Instant};

// ============================================================================
// Reference Oracles (Original byte-by-byte implementations)
// ============================================================================

fn ref_strip_emulation_prevention(data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len());
    let mut zero_count: usize = 0;
    for &byte in data {
        if zero_count >= 2 && byte == 0x03 {
            zero_count = 0;
            continue;
        }
        out.push(byte);
        if byte == 0x00 {
            zero_count += 1;
        } else {
            zero_count = 0;
        }
    }
    out
}

fn ref_find_annexb_start_code(data: &[u8], from: usize) -> Option<(usize, usize)> {
    if from >= data.len() || data.len().saturating_sub(from) < 3 {
        return None;
    }
    let mut i = from;
    while i + 2 < data.len() {
        if data[i] == 0x00 && data[i + 1] == 0x00 {
            if data[i + 2] == 0x01 {
                return Some((i, i + 3));
            }
            if i + 3 < data.len() && data[i + 2] == 0x00 && data[i + 3] == 0x01 {
                return Some((i, i + 4));
            }
        }
        i += 1;
    }
    None
}

fn ref_split_annexb_nals(data: &[u8]) -> Result<Vec<(u8, &[u8])>, CodecParseError> {
    if data.is_empty() {
        return Err(CodecParseError::EmptyInput);
    }
    let (_, mut nal_start) =
        ref_find_annexb_start_code(data, 0).ok_or(CodecParseError::InvalidStartCode)?;
    let mut nals = Vec::new();
    loop {
        if let Some((next_sc_start, next_nal_start)) = ref_find_annexb_start_code(data, nal_start) {
            let mut nal_end = next_sc_start;
            while nal_end > nal_start && data[nal_end - 1] == 0x00 {
                nal_end -= 1;
            }
            if nal_end > nal_start {
                let slice = &data[nal_start..nal_end];
                let header = *slice.first().ok_or(CodecParseError::InvalidNalHeader)?;
                if (header & 0x80) != 0 {
                    return Err(CodecParseError::InvalidNalHeader);
                }
                nals.push((header, slice));
            }
            nal_start = next_nal_start;
        } else {
            if nal_start < data.len() {
                let slice = &data[nal_start..];
                let header = *slice.first().ok_or(CodecParseError::InvalidNalHeader)?;
                if (header & 0x80) != 0 {
                    return Err(CodecParseError::InvalidNalHeader);
                }
                nals.push((header, slice));
            }
            break;
        }
    }
    if nals.is_empty() {
        return Err(CodecParseError::InvalidNalHeader);
    }
    Ok(nals)
}

#[derive(Clone)]
struct RefBitReader<'a> {
    data: &'a [u8],
    byte_pos: usize,
    bit_pos: u8,
}

impl<'a> RefBitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            byte_pos: 0,
            bit_pos: 0,
        }
    }

    fn bits_remaining(&self) -> usize {
        if self.byte_pos >= self.data.len() {
            return 0;
        }
        (self.data.len() - self.byte_pos)
            .saturating_mul(8)
            .saturating_sub(self.bit_pos as usize)
    }

    fn bit_position(&self) -> usize {
        self.byte_pos
            .saturating_mul(8)
            .saturating_add(self.bit_pos as usize)
    }

    fn is_byte_aligned(&self) -> bool {
        self.bit_pos == 0
    }

    fn align_to_byte(&mut self) {
        if self.bit_pos != 0 {
            self.bit_pos = 0;
            self.byte_pos = self.byte_pos.saturating_add(1).min(self.data.len());
        }
    }

    fn read_bit(&mut self) -> Result<u8, CodecParseError> {
        let byte = *self
            .data
            .get(self.byte_pos)
            .ok_or(CodecParseError::TruncatedBitstream)?;
        let bit = (byte >> (7 - self.bit_pos)) & 1;
        self.bit_pos += 1;
        if self.bit_pos == 8 {
            self.bit_pos = 0;
            self.byte_pos += 1;
        }
        Ok(bit)
    }

    fn read_bits(&mut self, n: u8) -> Result<u32, CodecParseError> {
        if n == 0 {
            return Ok(0);
        }
        if n > 32 || (n as usize) > self.bits_remaining() {
            return Err(CodecParseError::TruncatedBitstream);
        }
        let mut value: u32 = 0;
        let mut remaining = n;
        while remaining > 0 {
            let byte = *self
                .data
                .get(self.byte_pos)
                .ok_or(CodecParseError::TruncatedBitstream)?;
            let avail = 8 - self.bit_pos;
            let take = remaining.min(avail);
            let shift = avail - take;
            let mask: u8 = if take == 8 {
                0xFF
            } else {
                (1u8 << take) - 1
            };
            let bits = (byte >> shift) & mask;
            value = (value << take) | u32::from(bits);
            self.bit_pos += take;
            if self.bit_pos == 8 {
                self.bit_pos = 0;
                self.byte_pos += 1;
            }
            remaining -= take;
        }
        Ok(value)
    }

    fn skip_bits(&mut self, n: usize) -> Result<(), CodecParseError> {
        if n > self.bits_remaining() {
            return Err(CodecParseError::TruncatedBitstream);
        }
        let total_bits = (self.bit_pos as usize)
            .checked_add(n)
            .ok_or(CodecParseError::ArithmeticOverflow)?;
        self.byte_pos = self
            .byte_pos
            .checked_add(total_bits / 8)
            .ok_or(CodecParseError::ArithmeticOverflow)?;
        self.bit_pos = (total_bits % 8) as u8;
        Ok(())
    }

    fn read_ue(&mut self) -> Result<u32, CodecParseError> {
        let mut leading_zeros: u8 = 0;
        loop {
            let bit = self.read_bit()?;
            if bit == 1 {
                break;
            }
            leading_zeros += 1;
            if leading_zeros > MAX_EXP_GOLOMB_LEADING_ZEROS {
                return Err(CodecParseError::ExpGolombOverflow);
            }
        }
        if leading_zeros == 0 {
            return Ok(0);
        }
        let suffix = u64::from(self.read_bits(leading_zeros)?);
        let base = (1u64 << leading_zeros) - 1;
        let code_num = base
            .checked_add(suffix)
            .ok_or(CodecParseError::ExpGolombOverflow)?;
        u32::try_from(code_num).map_err(|_| CodecParseError::ExpGolombOverflow)
    }

    fn read_se(&mut self) -> Result<i32, CodecParseError> {
        let code_num = u64::from(self.read_ue()?);
        if code_num == 0 {
            return Ok(0);
        }
        let signed = if (code_num & 1) == 1 {
            ((code_num + 1) / 2) as i64
        } else {
            -((code_num / 2) as i64)
        };
        i32::try_from(signed).map_err(|_| CodecParseError::ExpGolombOverflow)
    }
}

// ============================================================================
// Deterministic PRNG (xorshift64)
// ============================================================================

struct XorShift64(u64);

impl XorShift64 {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn next_byte(&mut self) -> u8 {
        (self.next_u64() >> 32) as u8
    }
}

// ============================================================================
// Parity Tests
// ============================================================================

#[test]
fn parity_strip_emulation_prevention() {
    // Edge cases
    let fixed: &[&[u8]] = &[
        &[],
        &[0x00],
        &[0x03],
        &[0x00, 0x00],
        &[0x00, 0x03],
        &[0x00, 0x00, 0x03],
        &[0x00, 0x00, 0x00, 0x03],
        &[0x00, 0x00, 0x00, 0x00, 0x03],
        &[0x00, 0x00, 0x03, 0x03],
        &[0x00, 0x00, 0x03, 0x00, 0x03],
        &[0x00, 0x00, 0x03, 0x00, 0x00, 0x03],
        &[0x00, 0x00, 0x03, 0x00, 0x00, 0x03, 0x00, 0x00, 0x03],
        &[0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x03],
        &[0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x03],
        &[0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00],
        &[0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x00, 0x00, 0x03, 0x88],
        &[0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x00, 0x00, 0x03, 0x99],
        &[0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x00, 0x00, 0x03],
    ];
    for &case in fixed {
        assert_eq!(
            strip_emulation_prevention(case),
            ref_strip_emulation_prevention(case),
            "mismatch on fixed case {case:02X?}"
        );
    }

    // All-zero buffers across every length 0..=80
    for len in 0..=80 {
        let buf = vec![0x00u8; len];
        assert_eq!(strip_emulation_prevention(&buf), buf);
    }

    // Place `00 00 03` at every offset 0..=40 inside a 64-byte buffer
    for offset in 0..=40 {
        let mut buf = vec![0xAAu8; 64];
        buf[offset] = 0x00;
        buf[offset + 1] = 0x00;
        buf[offset + 2] = 0x03;
        assert_eq!(
            strip_emulation_prevention(&buf),
            ref_strip_emulation_prevention(&buf),
            "mismatch at offset {offset}"
        );
        // Also test unaligned sub-slice starting at 0..=7
        for start in 0..=7 {
            let sub = &buf[start..];
            assert_eq!(
                strip_emulation_prevention(sub),
                ref_strip_emulation_prevention(sub),
                "mismatch at start={start}, offset={offset}"
            );
        }
    }

    // Dense adversarial repeating pattern
    let mut dense = Vec::with_capacity(3 * 200);
    for _ in 0..200 {
        dense.extend_from_slice(&[0x00, 0x00, 0x03]);
    }
    assert_eq!(
        strip_emulation_prevention(&dense),
        ref_strip_emulation_prevention(&dense)
    );

    // Random buffers with various zero densities
    let mut rng = XorShift64(0xDEAD_BEEF_CAFE_BABE);
    for zero_pct in [1u8, 10, 40, 75] {
        let mut buf = Vec::with_capacity(4096);
        for _ in 0..4096 {
            let r = rng.next_byte();
            let b = if (r % 100) < zero_pct {
                0x00
            } else if r % 7 == 0 {
                0x03
            } else {
                r
            };
            buf.push(b);
        }
        assert_eq!(
            strip_emulation_prevention(&buf),
            ref_strip_emulation_prevention(&buf),
            "mismatch for zero_pct={zero_pct}"
        );
    }
}

#[test]
fn parity_split_annexb_nals() {
    let fixed: &[&[u8]] = &[
        &[],
        &[0x00],
        &[0x00, 0x00],
        &[0x00, 0x00, 0x00],
        &[0x00, 0x00, 0x01],
        &[0x00, 0x00, 0x00, 0x01],
        &[0x00, 0x00, 0x00, 0x02, 0x01, 0x02],
        &[0x00, 0x00, 0x01, 0x67, 0x64],
        &[0x00, 0x00, 0x00, 0x01, 0x67, 0x64],
        &[0x00, 0x00, 0x00, 0x00, 0x01, 0x67, 0x64],
        &[0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x65, 0x88],
        &[0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x65, 0x88],
        &[0x00, 0x00, 0x01, 0x67, 0x00, 0x00, 0x01, 0x68, 0x00, 0x00, 0x00, 0x01, 0x65],
        &[0x00, 0x00, 0x01, 0x67, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x68],
        &[0x00, 0x00, 0x01, 0x87, 0x64], // forbidden_zero_bit set
        &[0x00, 0x00, 0x01, 0x67, 0x00, 0x00],
        &[0x00, 0x00, 0x01, 0x67, 0x00, 0x00, 0x00],
        &[0x00, 0x00, 0x01, 0x67, 0x00, 0x00, 0x01],
    ];
    for &case in fixed {
        let got = split_annexb_nals(case)
            .map(|v| v.into_iter().map(|n| (n.raw_bytes[0], n.raw_bytes)).collect::<Vec<_>>());
        let expected = ref_split_annexb_nals(case);
        assert_eq!(got, expected, "mismatch on fixed case {case:02X?}");
    }

    // Start code at every alignment offset 0..=40, both 3-byte and 4-byte, plus 5..=12 zero pad
    for pad_zeros in 2..=12 {
        for lead in 0..=24 {
            let mut buf = vec![0x55u8; 64];
            let mut stream = Vec::new();
            stream.extend_from_slice(&vec![0x00u8; pad_zeros]);
            stream.push(0x01);
            stream.push(0x67);
            stream.extend_from_slice(&buf[..lead]);
            stream.extend_from_slice(&vec![0x00u8; pad_zeros]);
            stream.push(0x01);
            stream.push(0x65);
            stream.extend_from_slice(&[0x11, 0x22, 0x33]);
            // Also inject a non-start-code 00 00 02 run
            buf[0] = 0x00;
            buf[1] = 0x00;
            buf[2] = 0x02;
            stream.extend_from_slice(&buf[..16]);

            let got = split_annexb_nals(&stream)
                .map(|v| v.into_iter().map(|n| (n.raw_bytes[0], n.raw_bytes)).collect::<Vec<_>>());
            let expected = ref_split_annexb_nals(&stream);
            assert_eq!(got, expected, "pad={pad_zeros}, lead={lead}");
        }
    }

    // Random Annex-B-like stream with false zero runs
    let mut rng = XorShift64(0x1234_5678_9ABC_DEF0);
    let mut stream = vec![0x00, 0x00, 0x00, 0x01, 0x67, 0x64, 0x00, 0x28];
    for _ in 0..100 {
        let len = (rng.next_u64() % 97) as usize;
        for _ in 0..len {
            let r = rng.next_byte();
            let b = match r % 16 {
                0..=3 => 0x00,
                4 => 0x02,
                5 => 0x03,
                _ => (r & 0x7F).max(0x04),
            };
            stream.push(b);
        }
        let sc = if (rng.next_u64() & 1) == 0 {
            &[0x00, 0x00, 0x01][..]
        } else {
            &[0x00, 0x00, 0x00, 0x01][..]
        };
        stream.extend_from_slice(sc);
        stream.push(0x41); // non-IDR slice
    }
    let got = split_annexb_nals(&stream).expect("valid random Annex-B");
    let expected = ref_split_annexb_nals(&stream).expect("ref valid random Annex-B");
    assert_eq!(got.len(), expected.len());
    for (g, e) in got.iter().zip(expected.iter()) {
        assert_eq!(g.raw_bytes, e.1);
        assert_eq!(g.nal_type, NalType::from_u8(e.0 & 0x1F));
    }
}

fn assert_reader_state_eq(a: &BitReader<'_>, b: &RefBitReader<'_>, ctx: &str) {
    assert_eq!(a.bit_position(), b.bit_position(), "{ctx}: bit_position");
    assert_eq!(a.bits_remaining(), b.bits_remaining(), "{ctx}: bits_remaining");
    assert_eq!(a.is_byte_aligned(), b.is_byte_aligned(), "{ctx}: is_byte_aligned");
}

#[test]
fn parity_bitreader_edge_cases_and_fuzz() {
    // Empty input
    let empty: &[u8] = &[];
    let mut a = BitReader::new(empty);
    let mut b = RefBitReader::new(empty);
    assert_reader_state_eq(&a, &b, "empty init");
    assert_eq!(a.read_bits(0), b.read_bits(0));
    assert_eq!(a.read_bit(), b.read_bit());
    assert_eq!(a.read_bits(1), b.read_bits(1));
    assert_eq!(a.read_ue(), b.read_ue());
    assert_eq!(a.read_se(), b.read_se());
    assert_eq!(a.skip_bits(0), b.skip_bits(0));
    assert_eq!(a.skip_bits(1), b.skip_bits(1));
    a.align_to_byte();
    b.align_to_byte();
    assert_reader_state_eq(&a, &b, "empty after align");

    // Exp-Golomb overflow vs truncation across 0..=40 leading zero bits
    for total_bytes in 0..=5 {
        let zeros = vec![0x00u8; total_bytes];
        let mut a = BitReader::new(&zeros);
        let mut b = RefBitReader::new(&zeros);
        assert_eq!(a.read_ue(), b.read_ue(), "all-zeros len={total_bytes}");
        assert_reader_state_eq(&a, &b, &format!("all-zeros len={total_bytes}"));
    }

    // Leading zeros = 31 (max valid ue(v) = 0xFFFF_FFFE)
    let max_ue = [0x00, 0x00, 0x00, 0x01, 0xFF, 0xFF, 0xFF, 0xFE];
    let mut a = BitReader::new(&max_ue);
    let mut b = RefBitReader::new(&max_ue);
    assert_eq!(a.read_ue(), Ok(0xFFFF_FFFE));
    assert_eq!(b.read_ue(), Ok(0xFFFF_FFFE));
    assert_reader_state_eq(&a, &b, "max_ue");

    // 31 zeros + stop 1 + truncated suffix (only 24 bits left instead of 31)
    let trunc_ue = [0x00, 0x00, 0x00, 0x01, 0xFF, 0xFF, 0xFF];
    let mut a = BitReader::new(&trunc_ue);
    let mut b = RefBitReader::new(&trunc_ue);
    assert_eq!(a.read_ue(), b.read_ue());
    assert_reader_state_eq(&a, &b, "trunc_ue");

    // Leading zeros = 32 (overflow with trailing 1)
    let ovf_ue = [0x00, 0x00, 0x00, 0x00, 0x80, 0x00, 0x00, 0x00];
    let mut a = BitReader::new(&ovf_ue);
    let mut b = RefBitReader::new(&ovf_ue);
    assert_eq!(a.read_ue(), Err(CodecParseError::ExpGolombOverflow));
    assert_eq!(b.read_ue(), Err(CodecParseError::ExpGolombOverflow));
    assert_reader_state_eq(&a, &b, "ovf_ue");

    // skip_bits(64) when buf_bits == 64 (full buffer)
    let skip_buf = [0xDE, 0xAD, 0xBE, 0xEF, 0x01, 0x23, 0x45, 0x67, 0x89, 0xAB];
    let mut a = BitReader::new(&skip_buf);
    let mut b = RefBitReader::new(&skip_buf);
    assert_eq!(a.read_bits(0), b.read_bits(0));
    let _ = a.read_bits(1);
    let _ = b.read_bits(1);
    let mut a = BitReader::new(&skip_buf);
    let mut b = RefBitReader::new(&skip_buf);
    // Prime buffer with 8 bytes by reading 8 bits then checking skip_bits(64)
    assert_eq!(a.read_u8(), b.read_bits(8).map(|v| v as u8));
    assert_eq!(a.skip_bits(64), b.skip_bits(64));
    assert_reader_state_eq(&a, &b, "after skip 64");
    assert_eq!(a.read_u8(), b.read_bits(8).map(|v| v as u8));

    // Also test read_bits(33) invalid width
    let mut a = BitReader::new(&skip_buf);
    let mut b = RefBitReader::new(&skip_buf);
    assert_eq!(a.read_bits(33), b.read_bits(33));
    assert_reader_state_eq(&a, &b, "after read_bits(33)");

    // Also test skip_bits past EOF does not corrupt state
    let mut a = BitReader::new(&skip_buf);
    let mut b = RefBitReader::new(&skip_buf);
    assert_eq!(a.skip_bits(999), b.skip_bits(999));
    assert_reader_state_eq(&a, &b, "after skip_bits(999)");

    // Randomized fuzz parity across 6000 ops on multiple buffer sizes
    let mut rng = XorShift64(0xCAFE_F00D_1234_5678);
    for len in [1usize, 2, 3, 7, 8, 9, 15, 16, 17, 64, 512, 2048] {
        let data: Vec<u8> = (0..len).map(|_| rng.next_byte()).collect();
        let mut a = BitReader::new(&data);
        let mut b = RefBitReader::new(&data);
        for step in 0..500 {
            let op = rng.next_u64() % 10;
            match op {
                0..=1 => assert_eq!(a.read_bit(), b.read_bit(), "len={len} step={step} bit"),
                2..=4 => {
                    let n = (rng.next_u64() % 34) as u8;
                    assert_eq!(
                        a.read_bits(n),
                        b.read_bits(n),
                        "len={len} step={step} bits({n})"
                    );
                }
                5 => assert_eq!(a.read_ue(), b.read_ue(), "len={len} step={step} ue"),
                6 => assert_eq!(a.read_se(), b.read_se(), "len={len} step={step} se"),
                7 => {
                    let skip = (rng.next_u64() % 80) as usize;
                    assert_eq!(
                        a.skip_bits(skip),
                        b.skip_bits(skip),
                        "len={len} step={step} skip({skip})"
                    );
                }
                8 => {
                    a.align_to_byte();
                    b.align_to_byte();
                }
                _ => {
                    assert_eq!(a.read_u8(), b.read_bits(8).map(|v| v as u8));
                    assert_eq!(a.read_u16(), b.read_bits(16).map(|v| v as u16));
                }
            }
            assert_reader_state_eq(&a, &b, &format!("len={len} step={step}"));
        }
    }
}

// ============================================================================
// Release Micro-Benchmarks (warmup, min / p50 / p99, MiB/s)
// ============================================================================

fn bench_stats(name: &str, bytes_per_iter: usize, warmup: usize, iters: usize, mut f: impl FnMut()) {
    for _ in 0..warmup {
        f();
    }
    let mut samples: Vec<Duration> = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        f();
        samples.push(t0.elapsed());
    }
    samples.sort();
    let min = samples[0];
    let p50 = samples[iters / 2];
    let p99 = samples[(iters * 99) / 100];
    let mib_s = (bytes_per_iter as f64 / (1024.0 * 1024.0)) / p50.as_secs_f64();
    println!(
        "{name:34} | min {:7.2} us | p50 {:7.2} us | p99 {:7.2} us | {:8.1} MiB/s",
        min.as_secs_f64() * 1e6,
        p50.as_secs_f64() * 1e6,
        p99.as_secs_f64() * 1e6,
        mib_s,
    );
}

#[test]
fn bench_nal_and_bitreader_perf() {
    let mut rng = XorShift64(0xB007_C0DE_5EED_0001);

    // 1. 1 MiB realistic H.264 EBSP payload (~0.4% zero bytes + rare 00 00 03)
    let mut ebsp = Vec::with_capacity(1024 * 1024);
    for i in 0..(1024 * 1024) {
        if i > 0 && i % 65536 == 0 {
            ebsp.push(0x00);
            ebsp.push(0x00);
            ebsp.push(0x03);
        } else {
            let r = rng.next_byte();
            ebsp.push(if r == 0 { 0x00 } else { r });
        }
    }
    ebsp.truncate(1024 * 1024);

    // 2. 1 MiB Annex-B stream with ~100 NAL units of ~10 KiB each
    let mut annexb = Vec::with_capacity(1024 * 1024);
    for i in 0..100 {
        if i & 1 == 0 {
            annexb.extend_from_slice(&[0x00, 0x00, 0x00, 0x01]);
        } else {
            annexb.extend_from_slice(&[0x00, 0x00, 0x01]);
        }
        annexb.push(0x41); // non-IDR slice header
        for _ in 0..10240 {
            let r = rng.next_byte();
            annexb.push(if r == 0x01 { 0x02 } else { r });
        }
    }

    // 3. 256 KiB Exp-Golomb bitstream (mix of small ue(v)/se(v) like H.264 headers/slices)
    let mut eg_buf = vec![0u8; 256 * 1024];
    let mut bit_idx = 0usize;
    let total_bits = eg_buf.len() * 8;
    let push_bit = |buf: &mut [u8], idx: &mut usize, bit: u8| {
        if *idx < buf.len() * 8 {
            if bit != 0 {
                buf[*idx / 8] |= 1 << (7 - (*idx % 8));
            }
            *idx += 1;
        }
    };
    while bit_idx + 20 < total_bits {
        let val = (rng.next_u64() % 31) as u32; // typical ue(v) values
        let code_num = u64::from(val) + 1;
        let bit_len = 64 - code_num.leading_zeros() as usize;
        for _ in 0..(bit_len - 1) {
            push_bit(&mut eg_buf, &mut bit_idx, 0);
        }
        for shift in (0..bit_len).rev() {
            push_bit(&mut eg_buf, &mut bit_idx, ((code_num >> shift) & 1) as u8);
        }
    }
    // Fill tail with 1s so reader never hits overflow
    while bit_idx < total_bits {
        push_bit(&mut eg_buf, &mut bit_idx, 1);
    }

    // 4. 256 KiB mixed bit reads (1..=16 bits)
    let bits_buf: Vec<u8> = (0..256 * 1024).map(|_| rng.next_byte()).collect();

    println!("\n=== NAL & BitReader Micro-Benchmarks ===");
    bench_stats("ebsp_to_rbsp [ref oracle]", ebsp.len(), 5, 50, || {
        let out = ref_strip_emulation_prevention(black_box(&ebsp));
        black_box(out);
    });
    bench_stats("ebsp_to_rbsp [current]", ebsp.len(), 5, 50, || {
        let out = strip_emulation_prevention(black_box(&ebsp));
        black_box(out);
    });

    bench_stats("split_annexb [ref oracle]", annexb.len(), 5, 50, || {
        let nals = ref_split_annexb_nals(black_box(&annexb)).unwrap();
        black_box(nals);
    });
    bench_stats("split_annexb [current]", annexb.len(), 5, 50, || {
        let nals = split_annexb_nals(black_box(&annexb)).unwrap();
        black_box(nals);
    });

    bench_stats("BitReader::read_ue [ref oracle]", eg_buf.len(), 5, 50, || {
        let mut br = RefBitReader::new(black_box(&eg_buf));
        let mut acc: u64 = 0;
        while br.bits_remaining() >= 16 {
            acc = acc.wrapping_add(u64::from(br.read_ue().unwrap()));
        }
        black_box(acc);
    });
    bench_stats("BitReader::read_ue [current]", eg_buf.len(), 5, 50, || {
        let mut br = BitReader::new(black_box(&eg_buf));
        let mut acc: u64 = 0;
        while br.bits_remaining() >= 16 {
            acc = acc.wrapping_add(u64::from(br.read_ue().unwrap()));
        }
        black_box(acc);
    });

    bench_stats("BitReader::read_bits [ref oracle]", bits_buf.len(), 5, 50, || {
        let mut br = RefBitReader::new(black_box(&bits_buf));
        let mut acc: u64 = 0;
        let widths = [1u8, 3, 5, 8, 12, 2, 7, 16];
        let mut idx = 0usize;
        while br.bits_remaining() >= 16 {
            let w = widths[idx & 7];
            idx += 1;
            acc = acc.wrapping_add(u64::from(br.read_bits(w).unwrap()));
        }
        black_box(acc);
    });
    bench_stats("BitReader::read_bits [current]", bits_buf.len(), 5, 50, || {
        let mut br = BitReader::new(black_box(&bits_buf));
        let mut acc: u64 = 0;
        let widths = [1u8, 3, 5, 8, 12, 2, 7, 16];
        let mut idx = 0usize;
        while br.bits_remaining() >= 16 {
            let w = widths[idx & 7];
            idx += 1;
            acc = acc.wrapping_add(u64::from(br.read_bits(w).unwrap()));
        }
        black_box(acc);
    });
}
