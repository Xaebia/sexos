// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Exact bit-for-bit (0 ULP) parity tests and release micro-benchmarks comparing
//! `sex_satin::texels` against the verbatim `origin/master` CPU oracle.

use core::hint::black_box;
use std::time::Instant;

use sex_satin::image::{Num, Pack};
use sex_satin::texels;

/// Verbatim `origin/master` implementation of `crates/sex-satin/src/texels.rs` (55cd038d4).
mod oracle {
    use sex_bobbin::tensor::f16_to_f32;
    use sex_satin::image::{Num, Pack};

    fn bits(b: &[u8], from: usize, n: usize) -> u32 {
        (0..n).fold(0, |v, k| v | u32::from(b[(from + k) / 8] >> ((from + k) % 8) & 1) << k)
    }

    fn small_float(v: u32, m: u32) -> f32 {
        f16_to_f32((v << (10 - m)) as u16)
    }

    pub fn packed(pack: Pack, num: Num, v: u32) -> Option<[f32; 4]> {
        Some(match pack {
            Pack::Rgb10a2 => {
                let c = [v & 1023, v >> 10 & 1023, v >> 20 & 1023, v >> 30];
                match num {
                    Num::Unorm => [c[0] as f32 / 1023.0, c[1] as f32 / 1023.0, c[2] as f32 / 1023.0, c[3] as f32 / 3.0],
                    _ => c.map(f32::from_bits),
                }
            }
            Pack::Rg11b10 => [small_float(v & 2047, 6), small_float(v >> 11 & 2047, 6), small_float(v >> 22, 5), 1.0],
            Pack::Rgb9e5 => {
                let scale = f32::from_bits((v >> 27) + 127 - 24 << 23);
                let c = |s: u32| (v >> s & 511) as f32 * scale;
                [c(0), c(9), c(18), 1.0]
            }
            _ => return None,
        })
    }

    pub fn block(pack: Pack, num: Num, b: &[u8]) -> Option<[[f32; 4]; 16]> {
        let mut out = [[0.0, 0.0, 0.0, 1.0]; 16];
        match pack {
            Pack::Bc1 => colours(&b[..8], true, &mut out),
            Pack::Bc2 => {
                colours(&b[8..], false, &mut out);
                for (i, t) in out.iter_mut().enumerate() {
                    t[3] = bits(b, 4 * i, 4) as f32 / 15.0;
                }
            }
            Pack::Bc3 => {
                colours(&b[8..], false, &mut out);
                channel(&b[..8], Num::Unorm, 3, &mut out);
            }
            Pack::Bc4 => channel(&b[..8], num, 0, &mut out),
            Pack::Bc5 => {
                channel(&b[..8], num, 0, &mut out);
                channel(&b[8..], num, 1, &mut out);
            }
            Pack::Bc6 { signed } => return half_floats(b, signed),
            Pack::Bc7 => {
                if bits(b, 0, 7) != 0x40 {
                    return None;
                }
                let end = |c: usize, e: usize| bits(b, 7 + 14 * c + 7 * e, 7) << 1 | bits(b, 63 + e, 1);
                for (t, w) in out.iter_mut().zip(weights(b)) {
                    *t = core::array::from_fn(|c| ((end(c, 0) * (64 - w) + end(c, 1) * w + 32) >> 6) as f32 / 255.0);
                }
            }
            _ => return None,
        }
        Some(out)
    }

    fn colours(b: &[u8], may_be_three: bool, out: &mut [[f32; 4]; 16]) {
        let ends = [bits(b, 0, 16), bits(b, 16, 16)];
        let [p, q] = ends.map(|v| [(v >> 11) as f32 / 31.0, (v >> 5 & 63) as f32 / 63.0, (v & 31) as f32 / 31.0, 1.0]);
        let between = |s: f32, t: f32, n: f32| core::array::from_fn(|c| (p[c] * s + q[c] * t) / n);
        let table: [[f32; 4]; 4] = if !may_be_three || ends[0] > ends[1] {
            [p, q, between(2.0, 1.0, 3.0), between(1.0, 2.0, 3.0)]
        } else {
            [p, q, between(1.0, 1.0, 2.0), [0.0; 4]]
        };
        for (i, t) in out.iter_mut().enumerate() {
            *t = table[bits(b, 32 + 2 * i, 2) as usize];
        }
    }

    fn channel(b: &[u8], num: Num, c: usize, out: &mut [[f32; 4]; 16]) {
        let signed = num == Num::Snorm;
        let end = |v: u8| if signed { f32::from((v as i8).max(-127)) / 127.0 } else { f32::from(v) / 255.0 };
        let (p, q) = (end(b[0]), end(b[1]));
        let eight = if signed { b[0] as i8 > b[1] as i8 } else { b[0] > b[1] };
        for (i, t) in out.iter_mut().enumerate() {
            let k = bits(b, 16 + 3 * i, 3) as f32;
            t[c] = match k as u32 {
                0 => p,
                1 => q,
                _ if eight => (p * (8.0 - k) + q * (k - 1.0)) / 7.0,
                6 => if signed { -1.0 } else { 0.0 },
                7 => 1.0,
                _ => (p * (6.0 - k) + q * (k - 1.0)) / 5.0,
            };
        }
    }

    fn weights(b: &[u8]) -> [u32; 16] {
        const OF_64: [u32; 16] = [0, 4, 9, 13, 17, 21, 26, 30, 34, 38, 43, 47, 51, 55, 60, 64];
        core::array::from_fn(|i| OF_64[if i == 0 { bits(b, 65, 3) } else { bits(b, 64 + 4 * i, 4) } as usize])
    }

    fn half_floats(b: &[u8], signed: bool) -> Option<[[f32; 4]; 16]> {
        if bits(b, 0, 5) != 3 {
            return None;
        }
        let end = |c: usize, e: usize| {
            let v = bits(b, 5 + 30 * e + 10 * c, 10) as i32;
            if !signed {
                return match v {
                    0 => 0,
                    1023 => 0xffff,
                    v => ((v << 16) + 0x8000) >> 10,
                };
            }
            let v = v << 22 >> 22;
            let size = match v.abs() {
                0 => 0,
                511.. => 0x7fff,
                v => ((v << 15) + 0x4000) >> 9,
            };
            if v < 0 { -size } else { size }
        };
        let mut out = [[1.0; 4]; 16];
        for (t, w) in out.iter_mut().zip(weights(b)) {
            for (c, t) in t.iter_mut().enumerate().take(3) {
                let v = (end(c, 0) * (64 - w as i32) + end(c, 1) * w as i32 + 32) >> 6;
                let half = if !signed {
                    v * 31 >> 6
                } else if v < 0 {
                    (-v * 31 >> 5) | 0x8000
                } else {
                    v * 31 >> 5
                };
                *t = f16_to_f32(half as u16);
            }
        }
        Some(out)
    }
}

struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn next_block(&mut self) -> [u8; 16] {
        let lo = self.next_u64().to_le_bytes();
        let hi = self.next_u64().to_le_bytes();
        let mut b = [0u8; 16];
        b[..8].copy_from_slice(&lo);
        b[8..].copy_from_slice(&hi);
        b
    }
}

fn assert_texel_bits_eq(got: [f32; 4], want: [f32; 4], ctx: &str) {
    let g = got.map(f32::to_bits);
    let w = want.map(f32::to_bits);
    assert_eq!(g, w, "bit mismatch for {ctx}: got={g:#010x?} want={w:#010x?}");
}

fn assert_block_bits_eq(pack: Pack, num: Num, b: &[u8], label: &str) {
    let got = texels::block(pack, num, b);
    let want = oracle::block(pack, num, b);
    match (got, want) {
        (None, None) => {}
        (Some(g), Some(w)) => {
            for i in 0..16 {
                assert_texel_bits_eq(g[i], w[i], &format!("{label} ({pack:?} {num:?}) texel {i}"));
            }
        }
        _ => panic!("Some/None mismatch for {label} ({pack:?} {num:?})"),
    }
}

fn assert_packed_bits_eq(pack: Pack, num: Num, v: u32, label: &str) {
    let got = texels::packed(pack, num, v);
    let want = oracle::packed(pack, num, v);
    match (got, want) {
        (None, None) => {}
        (Some(g), Some(w)) => assert_texel_bits_eq(g, w, &format!("{label} ({pack:?} {num:?}) v={v:#010x}")),
        _ => panic!("Some/None mismatch for {label} ({pack:?} {num:?}) v={v:#010x}"),
    }
}

fn make_bc6_block(ends0: [u16; 3], ends1: [u16; 3], weights_raw: u64) -> [u8; 16] {
    let mut lo: u64 = 3; // mode 3 (bits 0..5 = 00011)
    lo |= u64::from(ends0[0] & 0x3ff) << 5;
    lo |= u64::from(ends0[1] & 0x3ff) << 15;
    lo |= u64::from(ends0[2] & 0x3ff) << 25;
    lo |= u64::from(ends1[0] & 0x3ff) << 35;
    lo |= u64::from(ends1[1] & 0x3ff) << 45;
    lo |= u64::from(ends1[2] & 0x3ff) << 55;
    let hi: u64 = (weights_raw & !1) | u64::from((ends1[2] >> 9) & 1);
    let mut b = [0u8; 16];
    b[..8].copy_from_slice(&lo.to_le_bytes());
    b[8..].copy_from_slice(&hi.to_le_bytes());
    b
}

#[test]
fn parity_packed_formats_bit_exact() {
    let mut rng = Rng(0x5a71_cafe_1234_5678);

    // Exhaustive per-channel sweep for Rgb10a2 Unorm + random packed values.
    for x in 0..1024u32 {
        let a = x & 3;
        let v = x | ((1023 - x) << 10) | (((x * 37) & 1023) << 20) | (a << 30);
        assert_packed_bits_eq(Pack::Rgb10a2, Num::Unorm, v, "rgb10a2 sweep");
        assert_packed_bits_eq(Pack::Rgb10a2, Num::Uint, v, "rgb10a2 uint");
        assert_packed_bits_eq(Pack::Rgb10a2, Num::Sint, v, "rgb10a2 sint");
    }

    // Exhaustive sweep of all 11-bit R/G and 10-bit B encodings in Rg11b10 (incl. subnormals/Inf/NaN).
    for x in 0..2048u32 {
        let b = (x & 1023) << 22;
        let v = x | ((2047 - x) << 11) | b;
        assert_packed_bits_eq(Pack::Rg11b10, Num::Float, v, "rg11b10 sweep");
    }

    // Sweep all 32 shared exponents and edge mantissas in Rgb9e5.
    for e in 0..32u32 {
        for m in [0u32, 1, 2, 127, 255, 256, 510, 511] {
            let v = m | (((m * 7) & 511) << 9) | (((511 - m) & 511) << 18) | (e << 27);
            assert_packed_bits_eq(Pack::Rgb9e5, Num::Float, v, "rgb9e5 sweep");
        }
    }

    // Random stress across packed formats + Plain None.
    for _ in 0..4096 {
        let v = rng.next_u64() as u32;
        assert_packed_bits_eq(Pack::Rgb10a2, Num::Unorm, v, "rgb10a2 rng");
        assert_packed_bits_eq(Pack::Rgb10a2, Num::Uint, v, "rgb10a2 uint rng");
        assert_packed_bits_eq(Pack::Rg11b10, Num::Float, v, "rg11b10 rng");
        assert_packed_bits_eq(Pack::Rgb9e5, Num::Float, v, "rgb9e5 rng");
        assert_packed_bits_eq(Pack::Plain, Num::Unorm, v, "plain none");
    }
}

#[test]
fn parity_bc1_bc2_bc3_bit_exact() {
    let mut rng = Rng(0xbc12_3000_dead_beef);

    // Exhaustive 5-bit R/B and 6-bit G pairs in both 4-color and 3-color modes.
    for p in 0..64u16 {
        for q in 0..64u16 {
            let p5 = p & 31;
            let q5 = q & 31;
            let c0 = (p5 << 11) | (p << 5) | (31 - p5);
            let c1 = (q5 << 11) | (q << 5) | q5;
            let mut b = [0u8; 8];
            b[..2].copy_from_slice(&c0.to_le_bytes());
            b[2..4].copy_from_slice(&c1.to_le_bytes());
            b[4..8].copy_from_slice(&0xe4e4_e4e4u32.to_le_bytes()); // all 4 indices
            assert_block_bits_eq(Pack::Bc1, Num::Unorm, &b, "bc1 pair");

            // Also force exact equality (3-color mode for BC1).
            b[2..4].copy_from_slice(&c0.to_le_bytes());
            assert_block_bits_eq(Pack::Bc1, Num::Unorm, &b, "bc1 eq");
        }
    }

    // Random BC1 (both 3-color and 4-color), BC2, BC3.
    let mut seen_bc1_3 = false;
    let mut seen_bc1_4 = false;
    for _ in 0..4096 {
        let b = rng.next_block();
        let c0 = u16::from_le_bytes([b[0], b[1]]);
        let c1 = u16::from_le_bytes([b[2], b[3]]);
        if c0 <= c1 {
            seen_bc1_3 = true;
        } else {
            seen_bc1_4 = true;
        }
        assert_block_bits_eq(Pack::Bc1, Num::Unorm, &b[..8], "bc1 rng");
        assert_block_bits_eq(Pack::Bc2, Num::Unorm, &b, "bc2 rng");
        assert_block_bits_eq(Pack::Bc3, Num::Unorm, &b, "bc3 rng");
    }
    assert!(seen_bc1_3 && seen_bc1_4, "must cover both BC1 3-color and 4-color modes");
}

#[test]
fn parity_bc4_bc5_bit_exact() {
    let mut rng = Rng(0xbc45_feed_face_0001);

    // Edge cases for snorm clamping (-128 vs -127) and 8-entry vs 6-entry selection.
    let edges: &[(u8, u8)] = &[
        (0, 0),
        (0, 255),
        (255, 0),
        (127, 128),
        (128, 127),
        (128, 129),
        (129, 128),
        (128, 128),
        (1, 0),
        (0, 1),
    ];
    let idx_pattern: u64 = 0 | (1 << 3) | (2 << 6) | (3 << 9) | (4 << 12) | (5 << 15) | (6 << 18) | (7 << 21)
        | (7 << 24) | (6 << 27) | (5 << 30) | (4 << 33) | (3 << 36) | (2 << 39) | (1 << 42);
    for &(e0, e1) in edges {
        let mut b = [0u8; 16];
        let half = (u64::from(e0)) | (u64::from(e1) << 8) | (idx_pattern << 16);
        b[..8].copy_from_slice(&half.to_le_bytes());
        b[8..].copy_from_slice(&((u64::from(e1)) | (u64::from(e0) << 8) | (!idx_pattern << 16)).to_le_bytes());
        assert_block_bits_eq(Pack::Bc4, Num::Unorm, &b[..8], "bc4u edge");
        assert_block_bits_eq(Pack::Bc4, Num::Snorm, &b[..8], "bc4s edge");
        assert_block_bits_eq(Pack::Bc5, Num::Unorm, &b, "bc5u edge");
        assert_block_bits_eq(Pack::Bc5, Num::Snorm, &b, "bc5s edge");
    }

    for _ in 0..4096 {
        let b = rng.next_block();
        assert_block_bits_eq(Pack::Bc4, Num::Unorm, &b[..8], "bc4u rng");
        assert_block_bits_eq(Pack::Bc4, Num::Snorm, &b[..8], "bc4s rng");
        assert_block_bits_eq(Pack::Bc5, Num::Unorm, &b, "bc5u rng");
        assert_block_bits_eq(Pack::Bc5, Num::Snorm, &b, "bc5s rng");
    }
}

#[test]
fn parity_bc6h_bit_exact() {
    let mut rng = Rng(0xbc64_aaaa_bbbb_0003);

    // Exhaustive interesting endpoints covering zero, subnormal, normal, max, and negative signs.
    let vals: &[u16] = &[0, 1, 2, 15, 16, 17, 31, 32, 64, 510, 511, 512, 513, 1021, 1022, 1023];
    let w_seq: u64 = 0xfedc_ba98_7654_3210;
    for &a in vals {
        for &c in vals {
            let b = make_bc6_block([a, c, a ^ c], [c, a, 1023 - a], w_seq);
            assert_block_bits_eq(Pack::Bc6 { signed: false }, Num::Float, &b, "bc6u edge");
            assert_block_bits_eq(Pack::Bc6 { signed: true }, Num::Float, &b, "bc6s edge");
        }
    }

    // Random mode-3 blocks with all 16 weight slots exercised.
    for _ in 0..4096 {
        let mut b = rng.next_block();
        b[0] = (b[0] & !0x1f) | 3;
        assert_block_bits_eq(Pack::Bc6 { signed: false }, Num::Float, &b, "bc6u rng");
        assert_block_bits_eq(Pack::Bc6 { signed: true }, Num::Float, &b, "bc6s rng");
    }

    // Non-mode-3 must return None (including 1-byte slice).
    for mode in 0u8..32 {
        if mode == 3 {
            continue;
        }
        let b = [mode; 16];
        assert_eq!(texels::block(Pack::Bc6 { signed: false }, Num::Float, &b), None);
        assert_eq!(texels::block(Pack::Bc6 { signed: true }, Num::Float, &b), None);
        assert_eq!(texels::block(Pack::Bc6 { signed: false }, Num::Float, &[mode]), None);
    }
}

#[test]
fn parity_bc7_bit_exact() {
    let mut rng = Rng(0xbc70_6666_7777_0040);

    // Extremes + all 4 (p0, p1) parity bit combinations + full 0..=15 weight ladder.
    let w_seq: u64 = 0xfedc_ba98_7654_3210;
    for p0 in 0u64..=1 {
        for p1 in 0u64..=1 {
            for e in [0u64, 1, 63, 64, 126, 127] {
                let mut lo: u64 = 0x40;
                for c in 0..4 {
                    lo |= e << (7 + 14 * c);
                    lo |= (127 - e) << (14 + 14 * c);
                }
                lo |= p0 << 63;
                let hi = (w_seq & !1) | p1;
                let mut b = [0u8; 16];
                b[..8].copy_from_slice(&lo.to_le_bytes());
                b[8..].copy_from_slice(&hi.to_le_bytes());
                assert_block_bits_eq(Pack::Bc7, Num::Unorm, &b, "bc7 mode6 edge");
            }
        }
    }

    // Check anchor bit 64 does not affect texel 0 weight (only p1).
    for hi_low in [0u64, 1] {
        let mut b = [0u8; 16];
        b[0] = 0x40;
        b[8] = hi_low as u8 | 0x0e;
        assert_block_bits_eq(Pack::Bc7, Num::Unorm, &b, "bc7 anchor");
    }

    // Random mode-6 blocks.
    for _ in 0..4096 {
        let mut b = rng.next_block();
        b[0] = 0x40;
        assert_block_bits_eq(Pack::Bc7, Num::Unorm, &b, "bc7 rng");
    }

    // Non-mode-6 must return None (including 1-byte slice).
    for header in 0u8..128 {
        if header == 0x40 {
            continue;
        }
        let b = [header; 16];
        assert_eq!(texels::block(Pack::Bc7, Num::Unorm, &b), None);
        assert_eq!(texels::block(Pack::Bc7, Num::Unorm, &[header]), None);
    }

    // Non-compressed format must return None.
    let zero = [0u8; 16];
    assert_eq!(texels::block(Pack::Plain, Num::Unorm, &zero), None);
    assert_eq!(texels::block(Pack::Rgb10a2, Num::Unorm, &zero), None);
}

#[derive(Clone, Copy)]
struct Stats {
    min_ns_per_item: f64,
    p50_ns_per_item: f64,
    p99_ns_per_item: f64,
    m_per_s_p50: f64,
}

fn bench<F: FnMut() -> u32>(name: &str, unit: &str, items_per_sample: usize, mut f: F) -> Stats {
    const WARMUP: usize = 5;
    const SAMPLES: usize = 41;

    for _ in 0..WARMUP {
        black_box(f());
    }

    let mut samples = [0.0f64; SAMPLES];
    for s in &mut samples {
        let t0 = Instant::now();
        let acc = f();
        let dt = t0.elapsed();
        black_box(acc);
        *s = dt.as_nanos() as f64 / items_per_sample as f64;
    }
    samples.sort_by(|a, b| a.total_cmp(b));
    let min = samples[0];
    let p50 = samples[SAMPLES / 2];
    let p99 = samples[(SAMPLES * 99) / 100];
    let mps = 1000.0 / p50;
    println!("{name:<22} min={min:7.2}ns  p50={p50:7.2}ns  p99={p99:7.2}ns  ({mps:7.2} {unit}/s)");
    Stats { min_ns_per_item: min, p50_ns_per_item: p50, p99_ns_per_item: p99, m_per_s_p50: mps }
}

fn fold_block(b: Option<[[f32; 4]; 16]>) -> u32 {
    let t = b.unwrap();
    t[0][0].to_bits() ^ t[15][3].to_bits() ^ t[7][1].to_bits()
}

fn fold_packed(p: Option<[f32; 4]>) -> u32 {
    let t = p.unwrap();
    t[0].to_bits() ^ t[1].to_bits() ^ t[2].to_bits() ^ t[3].to_bits()
}

#[test]
fn perf_microbench() {
    const N_BLOCKS: usize = 1024;
    const N_PACKED: usize = 8192;

    let mut rng = Rng(0x1234_5678_9abc_def0);
    let blocks_raw: Vec<[u8; 16]> = (0..N_BLOCKS).map(|_| rng.next_block()).collect();
    let blocks_bc6: Vec<[u8; 16]> = blocks_raw
        .iter()
        .map(|&b| {
            let mut m = b;
            m[0] = (m[0] & !0x1f) | 3;
            m
        })
        .collect();
    let blocks_bc7: Vec<[u8; 16]> = blocks_raw
        .iter()
        .map(|&b| {
            let mut m = b;
            m[0] = 0x40;
            m
        })
        .collect();
    let packed_vals: Vec<u32> = (0..N_PACKED).map(|_| rng.next_u64() as u32).collect();

    let block_cases: &[(&str, Pack, Num, &[[u8; 16]])] = &[
        ("BC1", Pack::Bc1, Num::Unorm, &blocks_raw),
        ("BC2", Pack::Bc2, Num::Unorm, &blocks_raw),
        ("BC3", Pack::Bc3, Num::Unorm, &blocks_raw),
        ("BC4 Unorm", Pack::Bc4, Num::Unorm, &blocks_raw),
        ("BC5 Snorm", Pack::Bc5, Num::Snorm, &blocks_raw),
        ("BC6H Unsigned", Pack::Bc6 { signed: false }, Num::Float, &blocks_bc6),
        ("BC6H Signed", Pack::Bc6 { signed: true }, Num::Float, &blocks_bc6),
        ("BC7 Mode6", Pack::Bc7, Num::Unorm, &blocks_bc7),
    ];

    println!("=== sex-satin texels micro-bench (BEFORE oracle vs AFTER sex_satin::texels) ===");
    for &(label, pack, num, data) in block_cases {
        let before = bench(&format!("{label} BEFORE"), "Mblk", N_BLOCKS, || {
            let mut acc = 0u32;
            for b in data {
                acc ^= fold_block(oracle::block(pack, num, black_box(b)));
            }
            acc
        });
        let after = bench(&format!("{label} AFTER"), "Mblk", N_BLOCKS, || {
            let mut acc = 0u32;
            for b in data {
                acc ^= fold_block(texels::block(pack, num, black_box(b)));
            }
            acc
        });
        let speedup = before.p50_ns_per_item / after.p50_ns_per_item;
        println!(
            "  => {label:<14} speedup={speedup:5.2}x  (min {:.2}->{:.2}ns, p50 {:.2}->{:.2}ns, p99 {:.2}->{:.2}ns, {:.2}->{:.2} Mblk/s)",
            before.min_ns_per_item, after.min_ns_per_item,
            before.p50_ns_per_item, after.p50_ns_per_item,
            before.p99_ns_per_item, after.p99_ns_per_item,
            before.m_per_s_p50, after.m_per_s_p50,
        );
    }

    let packed_cases: &[(&str, Pack, Num)] = &[
        ("Rgb10a2 Unorm", Pack::Rgb10a2, Num::Unorm),
        ("Rg11b10 Float", Pack::Rg11b10, Num::Float),
        ("Rgb9e5 Float", Pack::Rgb9e5, Num::Float),
    ];
    for &(label, pack, num) in packed_cases {
        let before = bench(&format!("{label} BEFORE"), "Mtex", N_PACKED, || {
            let mut acc = 0u32;
            for &v in &packed_vals {
                acc ^= fold_packed(oracle::packed(pack, num, black_box(v)));
            }
            acc
        });
        let after = bench(&format!("{label} AFTER"), "Mtex", N_PACKED, || {
            let mut acc = 0u32;
            for &v in &packed_vals {
                acc ^= fold_packed(texels::packed(pack, num, black_box(v)));
            }
            acc
        });
        let speedup = before.p50_ns_per_item / after.p50_ns_per_item;
        println!(
            "  => {label:<14} speedup={speedup:5.2}x  (min {:.2}->{:.2}ns, p50 {:.2}->{:.2}ns, p99 {:.2}->{:.2}ns, {:.2}->{:.2} Mtex/s)",
            before.min_ns_per_item, after.min_ns_per_item,
            before.p50_ns_per_item, after.p50_ns_per_item,
            before.p99_ns_per_item, after.p99_ns_per_item,
            before.m_per_s_p50, after.m_per_s_p50,
        );
    }
}
