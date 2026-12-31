// SPDX-License-Identifier: GPL-3.0-only
//! Falsification micro-benchmarks and bit-exact parity tests for
//! `sex_graphics::{png_encode, png, simd_blit::box_blur_2d_u32}`.

use core::hint::black_box;
use sex_graphics::png;
use sex_graphics::png_encode::Encoder;
use sex_graphics::simd_blit::{box_blur_2d_u32, box_blur_row_u32, simd_level};
use std::time::Instant;

fn fnv1a_bytes(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

fn fnv1a_u32(words: &[u32]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &w in words {
        for b in w.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    h
}

/// Deterministic realistic desktop/UI + gradient + fine-texture ARGB frame.
fn make_realistic_frame(w: usize, h: usize) -> Vec<u32> {
    let mut out = vec![0u32; w * h];
    let mut rng = 0x1234_5678_9abc_def0u64;
    for y in 0..h {
        let row_base = y * w;
        let gy = ((y * 255) / h.max(1)) as u32;
        for x in 0..w {
            let gx = ((x * 255) / w.max(1)) as u32;
            // Realistic mix of smooth UI panels, flat titlebars, window borders, and textured areas.
            let px = if y < 36 {
                // Flat translucent-style top bar with subtle gradient
                0xFF00_0000 | ((28 + (gx >> 4)) << 16) | ((32 + (gx >> 4)) << 8) | (46 + (gx >> 3))
            } else if (x >= 120 && x < w.saturating_sub(120))
                && (y >= 90 && y < h.saturating_sub(90))
                && ((x / 64 + y / 64) % 3 == 0)
            {
                // Textured photographic/canvas tile with pseudo-random dither
                rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let n = ((rng >> 56) as u32) & 0x1F;
                let r = (gx.wrapping_add(n)) & 0xFF;
                let g = (gy.wrapping_add(n >> 1)) & 0xFF;
                let b = ((gx ^ gy).wrapping_add(n)) & 0xFF;
                let a = if (x + y) % 17 == 0 { 0xC0 } else { 0xFF };
                (a << 24) | (r << 16) | (g << 8) | b
            } else {
                // Smooth wallpaper gradient with subtle banding
                let r = ((gx * 3 + gy) >> 2) & 0xFF;
                let g = ((gx + gy * 3) >> 2) & 0xFF;
                let b = (255u32.saturating_sub((gx + gy) >> 1)) & 0xFF;
                0xFF00_0000 | (r << 16) | (g << 8) | b
            };
            out[row_base + x] = px;
        }
    }
    out
}

/// Reference bit-exact scalar Pass 1 + Pass 2 2D box blur (matches original `box_blur_2d_u32`).
fn reference_box_blur_2d(
    buf: &mut [u32],
    width: usize,
    height: usize,
    stride: usize,
    radius: usize,
) {
    if width == 0 || height == 0 || radius == 0 || stride < width {
        return;
    }
    let mut scratch = vec![0u32; width * height];
    for y in 0..height {
        let src_row = &buf[y * stride..y * stride + width];
        let dst_row = &mut scratch[y * width..(y + 1) * width];
        box_blur_row_u32(src_row, dst_row, radius);
    }
    let win = 2 * radius + 1;
    let inv = (((1u64 << 24) + (win as u64) - 1) / (win as u64)) as u32 as u64;
    let r_isize = radius as isize;
    let max_y = (height - 1) as isize;
    for x in 0..width {
        let (mut sb, mut sg, mut sr, mut sa) = (0u32, 0u32, 0u32, 0u32);
        for dy in -r_isize..=r_isize {
            let sy = dy.clamp(0, max_y) as usize;
            let px = scratch[sy * width + x];
            sb += px & 0xFF;
            sg += (px >> 8) & 0xFF;
            sr += (px >> 16) & 0xFF;
            sa += px >> 24;
        }
        for y in 0..height {
            let ob = (((sb as u64 * inv) >> 24) as u32).min(255);
            let og = (((sg as u64 * inv) >> 24) as u32).min(255);
            let or = (((sr as u64 * inv) >> 24) as u32).min(255);
            let oa = (((sa as u64 * inv) >> 24) as u32).min(255);
            buf[y * stride + x] = (oa << 24) | (or << 16) | (og << 8) | ob;
            if y + 1 < height {
                let y_i = y as isize;
                let rem_y = (y_i - r_isize).clamp(0, max_y) as usize;
                let add_y = (y_i + r_isize + 1).clamp(0, max_y) as usize;
                let p_rem = scratch[rem_y * width + x];
                let p_add = scratch[add_y * width + x];
                sb = sb + (p_add & 0xFF) - (p_rem & 0xFF);
                sg = sg + ((p_add >> 8) & 0xFF) - ((p_rem >> 8) & 0xFF);
                sr = sr + ((p_add >> 16) & 0xFF) - ((p_rem >> 16) & 0xFF);
                sa = sa + (p_add >> 24) - (p_rem >> 24);
            }
        }
    }
}

// ── Minimal self-contained RFC 1951 dynamic-Huffman + LZ77 PNG builder ───────

fn test_crc32(data: &[u8]) -> u32 {
    let mut c = !0u32;
    for &b in data {
        c ^= b as u32;
        for _ in 0..8 {
            c = if c & 1 != 0 {
                0xedb8_8320 ^ (c >> 1)
            } else {
                c >> 1
            };
        }
    }
    !c
}

fn test_adler32(data: &[u8]) -> u32 {
    let (mut a, mut b) = (1u32, 0u32);
    for chunk in data.chunks(5552) {
        for &d in chunk {
            a += d as u32;
            b += a;
        }
        a %= 65521;
        b %= 65521;
    }
    (b << 16) | a
}

fn push_png_chunk(out: &mut Vec<u8>, kind: &[u8; 4], body: &[u8]) {
    out.extend_from_slice(&(body.len() as u32).to_be_bytes());
    let start = out.len();
    out.extend_from_slice(kind);
    out.extend_from_slice(body);
    let c = test_crc32(&out[start..]);
    out.extend_from_slice(&c.to_be_bytes());
}

struct BitWriter {
    out: Vec<u8>,
    buf: u64,
    nbits: u32,
}

impl BitWriter {
    fn new() -> Self {
        Self {
            out: Vec::new(),
            buf: 0,
            nbits: 0,
        }
    }
    fn put(&mut self, val: u32, bits: u32) {
        self.buf |= (val as u64) << self.nbits;
        self.nbits += bits;
        while self.nbits >= 8 {
            self.out.push(self.buf as u8);
            self.buf >>= 8;
            self.nbits -= 8;
        }
    }
    fn flush(mut self) -> Vec<u8> {
        if self.nbits > 0 {
            self.out.push(self.buf as u8);
        }
        self.out
    }
}

fn bit_reverse(mut v: u32, bits: u8) -> u32 {
    let mut r = 0u32;
    for _ in 0..bits {
        r = (r << 1) | (v & 1);
        v >>= 1;
    }
    r
}

/// Build length-limited canonical Huffman lengths (<= `max_bits`) from frequencies.
fn build_huffman_lengths(freqs: &[u32], max_bits: u8) -> Vec<u8> {
    let n = freqs.len();
    let active: Vec<usize> = (0..n).filter(|&i| freqs[i] > 0).collect();
    let mut lens = vec![0u8; n];
    if active.is_empty() {
        return lens;
    }
    if active.len() == 1 {
        lens[active[0]] = 1;
        return lens;
    }

    // Build standard binary Huffman tree using sorted-node merges.
    #[derive(Clone)]
    struct Node {
        weight: u64,
        left: Option<usize>,
        right: Option<usize>,
        sym: Option<usize>,
    }
    let mut nodes: Vec<Node> = active
        .iter()
        .map(|&s| Node {
            weight: freqs[s] as u64,
            left: None,
            right: None,
            sym: Some(s),
        })
        .collect();
    let mut pool: Vec<usize> = (0..nodes.len()).collect();
    while pool.len() > 1 {
        pool.sort_by_key(|&idx| (nodes[idx].weight, idx));
        let a = pool.remove(0);
        let b = pool.remove(0);
        let id = nodes.len();
        nodes.push(Node {
            weight: nodes[a].weight + nodes[b].weight,
            left: Some(a),
            right: Some(b),
            sym: None,
        });
        pool.push(id);
    }

    // Compute depths
    let mut stack = vec![(pool[0], 0u8)];
    let mut max_depth = 0u8;
    while let Some((id, d)) = stack.pop() {
        if let Some(s) = nodes[id].sym {
            lens[s] = d.max(1);
            if lens[s] > max_depth {
                max_depth = lens[s];
            }
        } else {
            stack.push((nodes[id].left.unwrap(), d + 1));
            stack.push((nodes[id].right.unwrap(), d + 1));
        }
    }

    // Length-limit to `max_bits` while preserving exact Kraft equality sum(2^(max_bits - l)) == 2^max_bits.
    if max_depth > max_bits {
        let mut syms: Vec<usize> = active.clone();
        syms.sort_by_key(|&s| (std::cmp::Reverse(lens[s]), freqs[s]));
        for &s in &syms {
            if lens[s] > max_bits {
                lens[s] = max_bits;
            }
        }
        let target = 1i64 << max_bits;
        let mut kraft: i64 = syms.iter().map(|&s| 1i64 << (max_bits - lens[s])).sum();
        // Oversubscribed (kraft > target): lengthen shortest codes until kraft <= target.
        while kraft > target {
            if let Some(&s) = syms.iter().rev().find(|&&s| lens[s] < max_bits) {
                let before = 1i64 << (max_bits - lens[s]);
                lens[s] += 1;
                let after = 1i64 << (max_bits - lens[s]);
                kraft -= before - after;
            } else {
                break;
            }
        }
        // Undersubscribed (kraft < target): shorten longest codes if possible.
        while kraft < target {
            let mut progressed = false;
            for &s in &syms {
                if lens[s] > 1 {
                    let delta = 1i64 << (max_bits - lens[s]);
                    if kraft + delta <= target {
                        lens[s] -= 1;
                        kraft += delta;
                        progressed = true;
                        break;
                    }
                }
            }
            if !progressed {
                break;
            }
        }
    }
    lens
}

fn canonical_codes(lens: &[u8]) -> Vec<u32> {
    let mut bl_count = [0u32; 16];
    for &l in lens {
        if l > 0 {
            bl_count[l as usize] += 1;
        }
    }
    let mut next_code = [0u32; 16];
    let mut code = 0u32;
    for bits in 1..16 {
        code = (code + bl_count[bits - 1]) << 1;
        next_code[bits] = code;
    }
    let mut codes = vec![0u32; lens.len()];
    for (sym, &l) in lens.iter().enumerate() {
        if l > 0 {
            codes[sym] = bit_reverse(next_code[l as usize], l);
            next_code[l as usize] += 1;
        }
    }
    codes
}

const LEN_BASE: [u16; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131,
    163, 195, 227, 258,
];
const LEN_EXTRA: [u8; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];
const DIST_BASE: [u16; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
    2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
];
const DIST_EXTRA: [u8; 30] = [
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13,
    13,
];

fn len_code(len: usize) -> (usize, u32, u32) {
    for i in (0..29).rev() {
        let base = LEN_BASE[i] as usize;
        if len >= base {
            return (257 + i, (len - base) as u32, LEN_EXTRA[i] as u32);
        }
    }
    unreachable!()
}

fn dist_code(dist: usize) -> (usize, u32, u32) {
    for i in (0..30).rev() {
        let base = DIST_BASE[i] as usize;
        if dist >= base {
            return (i, (dist - base) as u32, DIST_EXTRA[i] as u32);
        }
    }
    unreachable!()
}

fn paeth(a: u8, b: u8, c: u8) -> u8 {
    let (a, b, c) = (a as i16, b as i16, c as i16);
    let p = a + b - c;
    let (pa, pb, pc) = ((p - a).abs(), (p - b).abs(), (p - c).abs());
    if pa <= pb && pa <= pc {
        a as u8
    } else if pb <= pc {
        b as u8
    } else {
        c as u8
    }
}

/// Build a valid, realistic dynamic-Huffman + LZ77 + filtered RGBA PNG (color type 6, 8-bit)
/// split across 64 KiB IDAT chunks.
fn make_compressed_rgba_png(pixels: &[u32], w: usize, h: usize) -> Vec<u8> {
    let stride = w * 4;
    let mut raw = Vec::with_capacity(h * (stride + 1));
    let mut prev_row = vec![0u8; stride];
    let mut cur_row = vec![0u8; stride];

    for y in 0..h {
        for x in 0..w {
            let p = pixels[y * w + x];
            cur_row[x * 4] = ((p >> 16) & 0xFF) as u8; // R
            cur_row[x * 4 + 1] = ((p >> 8) & 0xFF) as u8; // G
            cur_row[x * 4 + 2] = (p & 0xFF) as u8; // B
            cur_row[x * 4 + 3] = (p >> 24) as u8; // A
        }
        // Exercise all 5 PNG filters, emphasizing Paeth (4) and Sub (1) like real encoders.
        let filter = match y % 8 {
            0 => 0,
            1 | 2 => 1,
            3 => 2,
            4 => 3,
            _ => 4,
        };
        raw.push(filter);
        for x in 0..stride {
            let a = if x >= 4 { cur_row[x - 4] } else { 0 };
            let b = if y > 0 { prev_row[x] } else { 0 };
            let c = if y > 0 && x >= 4 { prev_row[x - 4] } else { 0 };
            let pred = match filter {
                0 => 0,
                1 => a,
                2 => b,
                3 => ((a as u16 + b as u16) >> 1) as u8,
                _ => paeth(a, b, c),
            };
            raw.push(cur_row[x].wrapping_sub(pred));
        }
        prev_row.copy_from_slice(&cur_row);
    }

    // Greedy hash-table LZ77 encoder producing literals + matches (short & long distances).
    #[derive(Clone, Copy)]
    enum Tok {
        Lit(u8),
        Match(u16, u16),
    }
    let mut tokens = Vec::with_capacity(raw.len() / 2);
    let mut head = vec![u32::MAX; 1 << 15];
    let mut pos = 0usize;
    let hash3 = |s: &[u8], i: usize| -> usize {
        let v = (s[i] as u32) | ((s[i + 1] as u32) << 8) | ((s[i + 2] as u32) << 16);
        ((v.wrapping_mul(0x1e35_a7bd)) >> 17) as usize & 0x7fff
    };
    while pos < raw.len() {
        let mut best_len = 0usize;
        let mut best_dist = 0usize;
        if pos + 3 <= raw.len() {
            let h = hash3(&raw, pos);
            let prev = head[h];
            head[h] = pos as u32;
            if prev != u32::MAX {
                let prev = prev as usize;
                let dist = pos - prev;
                if dist > 0 && dist <= 32768 {
                    let max_l = (raw.len() - pos).min(258);
                    let mut l = 0;
                    while l < max_l && raw[prev + l] == raw[pos + l] {
                        l += 1;
                    }
                    if l >= 3 {
                        best_len = l;
                        best_dist = dist;
                    }
                }
            }
        }
        if best_len >= 3 {
            tokens.push(Tok::Match(best_len as u16, best_dist as u16));
            // Insert next few positions into hash table for better match density
            for k in 1..best_len.min(4) {
                if pos + k + 3 <= raw.len() {
                    let h = hash3(&raw, pos + k);
                    head[h] = (pos + k) as u32;
                }
            }
            pos += best_len;
        } else {
            tokens.push(Tok::Lit(raw[pos]));
            pos += 1;
        }
    }

    // Frequency histograms for dynamic Huffman tables
    let mut lit_freq = [0u32; 286];
    let mut dist_freq = [0u32; 30];
    for &t in &tokens {
        match t {
            Tok::Lit(b) => lit_freq[b as usize] += 1,
            Tok::Match(len, dist) => {
                let (lc, _, _) = len_code(len as usize);
                let (dc, _, _) = dist_code(dist as usize);
                lit_freq[lc] += 1;
                dist_freq[dc] += 1;
            }
        }
    }
    lit_freq[256] = 1; // EOB
    if dist_freq.iter().all(|&f| f == 0) {
        dist_freq[0] = 1;
    }

    let lit_lens = build_huffman_lengths(&lit_freq, 15);
    let dist_lens = build_huffman_lengths(&dist_freq, 15);
    let lit_codes = canonical_codes(&lit_lens);
    let dist_codes = canonical_codes(&dist_lens);

    let hlit = (257..=286)
        .rev()
        .find(|&n| lit_lens[n - 1] > 0)
        .unwrap_or(257);
    let hdist = (1..=30)
        .rev()
        .find(|&n| dist_lens[n - 1] > 0)
        .unwrap_or(1);

    let mut combined = Vec::with_capacity(hlit + hdist);
    combined.extend_from_slice(&lit_lens[..hlit]);
    combined.extend_from_slice(&dist_lens[..hdist]);

    // Encode code lengths using simple literal symbols 0..=15 for the code-length alphabet.
    let mut cl_freq = [0u32; 19];
    for &l in &combined {
        cl_freq[l as usize] += 1;
    }
    let cl_lens = build_huffman_lengths(&cl_freq, 7);
    let cl_codes = canonical_codes(&cl_lens);

    const ORDER: [usize; 19] = [
        16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
    ];
    let hclen = (4..=19)
        .rev()
        .find(|&n| cl_lens[ORDER[n - 1]] > 0)
        .unwrap_or(4);

    let mut bw = BitWriter::new();
    // BFINAL=1, BTYPE=2 (dynamic Huffman)
    bw.put(1, 1);
    bw.put(2, 2);
    bw.put((hlit - 257) as u32, 5);
    bw.put((hdist - 1) as u32, 5);
    bw.put((hclen - 4) as u32, 4);
    for &idx in &ORDER[..hclen] {
        bw.put(cl_lens[idx] as u32, 3);
    }
    for &l in &combined {
        let sym = l as usize;
        bw.put(cl_codes[sym], cl_lens[sym] as u32);
    }
    for &t in &tokens {
        match t {
            Tok::Lit(b) => {
                let s = b as usize;
                bw.put(lit_codes[s], lit_lens[s] as u32);
            }
            Tok::Match(len, dist) => {
                let (lc, le_val, le_bits) = len_code(len as usize);
                let (dc, de_val, de_bits) = dist_code(dist as usize);
                bw.put(lit_codes[lc], lit_lens[lc] as u32);
                if le_bits > 0 {
                    bw.put(le_val, le_bits);
                }
                bw.put(dist_codes[dc], dist_lens[dc] as u32);
                if de_bits > 0 {
                    bw.put(de_val, de_bits);
                }
            }
        }
    }
    bw.put(lit_codes[256], lit_lens[256] as u32);

    let deflate_stream = bw.flush();
    let mut zlib = Vec::with_capacity(deflate_stream.len() + 6);
    zlib.push(0x78);
    zlib.push(0x01);
    zlib.extend_from_slice(&deflate_stream);
    zlib.extend_from_slice(&test_adler32(&raw).to_be_bytes());

    let mut png_bytes = Vec::with_capacity(zlib.len() + 128);
    png_bytes.extend_from_slice(&[137, 80, 78, 71, 13, 10, 26, 10]);
    let mut ihdr = [0u8; 13];
    ihdr[0..4].copy_from_slice(&(w as u32).to_be_bytes());
    ihdr[4..8].copy_from_slice(&(h as u32).to_be_bytes());
    ihdr[8] = 8; // bit depth
    ihdr[9] = 6; // RGBA
    push_png_chunk(&mut png_bytes, b"IHDR", &ihdr);
    for chunk in zlib.chunks(65536) {
        push_png_chunk(&mut png_bytes, b"IDAT", chunk);
    }
    push_png_chunk(&mut png_bytes, b"IEND", &[]);
    png_bytes
}

// ── Always-on parity & edge-case tests ───────────────────────────────────────

#[test]
fn png_encode_multi_chunk_parity_and_roundtrip() {
    let w = 131;
    let h = 97;
    let frame = make_realistic_frame(w, h);
    let encode_with_chunk = |chunk: usize| -> Vec<u8> {
        let mut enc = Encoder::new(w, h).unwrap();
        let mut out = Vec::with_capacity(enc.total_bytes());
        let mut buf = vec![0u8; chunk];
        loop {
            let n = enc.fill(&frame, &mut buf).unwrap();
            out.extend_from_slice(&buf[..n]);
            if n == 0 {
                break;
            }
        }
        assert!(enc.done());
        assert_eq!(out.len(), enc.total_bytes());
        out
    };

    let golden = encode_with_chunk(65536);
    for &chunk in &[1usize, 2, 3, 5, 7, 13, 37, 64, 255, 4096, 65535] {
        let got = encode_with_chunk(chunk);
        assert_eq!(got, golden, "PNG encode mismatch at chunk={chunk}");
    }

    // Roundtrip through png::decode_into
    let mut scratch = vec![0u8; png::scratch_bytes(w, h)];
    let mut decoded = vec![0u32; w * h];
    let (dw, dh) = png::decode_into(&golden, &mut scratch, &mut decoded, w, h).unwrap();
    assert_eq!((dw, dh), (w, h));
    for (i, (&src, &dst)) in frame.iter().zip(decoded.iter()).enumerate() {
        assert_eq!(dst, (src & 0x00FF_FFFF) | 0xFF00_0000, "pixel {i}");
    }
}

#[test]
fn png_decode_compressed_dynamic_huffman_and_filters_exact() {
    for &(w, h) in &[(1usize, 1usize), (17, 19), (64, 48), (193, 137)] {
        let frame = make_realistic_frame(w, h);
        let compressed = make_compressed_rgba_png(&frame, w, h);
        let mut scratch = vec![0u8; png::scratch_bytes(w, h)];
        let mut decoded = vec![0u32; w * h];
        let (dw, dh) = png::decode_into(&compressed, &mut scratch, &mut decoded, w, h)
            .unwrap_or_else(|e| panic!("decode failed for {w}x{h}: {e:?}"));
        assert_eq!((dw, dh), (w, h));
        assert_eq!(decoded, frame, "decoded pixel mismatch for {w}x{h}");
    }
}

#[test]
fn box_blur_2d_bit_exact_matrix() {
    let dims: &[(usize, usize)] = &[
        (1, 1),
        (1, 12),
        (7, 3),
        (15, 12),
        (16, 16),
        (63, 25),
        (64, 33),
        (65, 19),
        (127, 40),
        (128, 30),
        (129, 29),
        (257, 65),
    ];
    let radii: &[usize] = &[0, 1, 2, 5, 12, 50, 127, 128];
    for &(w, h) in dims {
        for &pad in &[0usize, 7] {
            let stride = w + pad;
            let mut base = vec![0xA55A_5AA5u32; stride * h + 13];
            let realistic = make_realistic_frame(w, h);
            for y in 0..h {
                base[y * stride..y * stride + w].copy_from_slice(&realistic[y * w..(y + 1) * w]);
            }
            for &r in radii {
                let mut expected = base.clone();
                reference_box_blur_2d(&mut expected, w, h, stride, r);

                let mut actual = base.clone();
                let mut scratch = vec![0u32; w * h];
                box_blur_2d_u32(&mut actual, w, h, stride, r, &mut scratch);

                assert_eq!(
                    actual, expected,
                    "box_blur_2d_u32 0-LSB mismatch at w={w} h={h} stride={stride} r={r}"
                );
            }
        }
    }
    // Exercise fused-u16 (h >= 2*r + 4, r <= 127) vs 2-pass u32 (r = 128) on taller geometry.
    for &r in &[1usize, 12, 127, 128] {
        let (w, h, stride) = (133, 262, 141);
        let mut base = vec![0x5AA5_A55Au32; stride * h];
        let realistic = make_realistic_frame(w, h);
        for y in 0..h {
            base[y * stride..y * stride + w].copy_from_slice(&realistic[y * w..(y + 1) * w]);
        }
        let mut expected = base.clone();
        reference_box_blur_2d(&mut expected, w, h, stride, r);
        let mut actual = base.clone();
        let mut scratch = vec![0u32; w * h];
        box_blur_2d_u32(&mut actual, w, h, stride, r, &mut scratch);
        assert_eq!(actual, expected, "tall blur mismatch at r={r}");
    }
}

#[test]
fn png_decode_adversarial_and_chunk_split_hardening() {
    // 1. Split compressed IDAT across tiny 1-byte, 7-byte, and empty 0-byte IDAT chunks.
    let (w, h) = (37, 29);
    let frame = make_realistic_frame(w, h);
    let normal = make_compressed_rgba_png(&frame, w, h);
    // Extract raw zlib payload from single IDAT in `normal`
    let ihdr_end = 8 + 12 + 13;
    let idat_len = u32::from_be_bytes([
        normal[ihdr_end],
        normal[ihdr_end + 1],
        normal[ihdr_end + 2],
        normal[ihdr_end + 3],
    ]) as usize;
    let zlib = &normal[ihdr_end + 8..ihdr_end + 8 + idat_len];

    let mut split_png = Vec::new();
    split_png.extend_from_slice(&normal[..ihdr_end]);
    push_png_chunk(&mut split_png, b"IDAT", &[]); // empty leading IDAT
    for (idx, ch) in zlib.chunks(7).enumerate() {
        push_png_chunk(&mut split_png, b"IDAT", ch);
        if idx == 3 {
            push_png_chunk(&mut split_png, b"IDAT", &[]); // empty mid IDAT
        }
    }
    push_png_chunk(&mut split_png, b"IEND", &[]);

    let mut scratch = vec![0u8; png::scratch_bytes(w, h)];
    let mut decoded = vec![0u32; w * h];
    let (dw, dh) = png::decode_into(&split_png, &mut scratch, &mut decoded, w, h).unwrap();
    assert_eq!((dw, dh), (w, h));
    assert_eq!(decoded, frame);

    // 2. Trailing byte after valid Adler-32 inside IDAT MUST be refused (Error::Zlib).
    let mut trailing_zlib = zlib.to_vec();
    trailing_zlib.push(0x00);
    let mut bad_trailing = Vec::new();
    bad_trailing.extend_from_slice(&normal[..ihdr_end]);
    push_png_chunk(&mut bad_trailing, b"IDAT", &trailing_zlib);
    push_png_chunk(&mut bad_trailing, b"IEND", &[]);
    assert_eq!(
        png::decode_into(&bad_trailing, &mut scratch, &mut decoded, w, h),
        Err(png::Error::Zlib)
    );

    // 3. Fixed-Huffman stream emitting invalid symbol 286 MUST return Err(Error::Deflate), never panic!
    // Fixed Huffman: sym 286 is 8-bit canonical code 0b11000110 -> reversed LSB-first = 0b01100011.
    let mut bw = BitWriter::new();
    bw.put(1, 1); // BFINAL = 1
    bw.put(1, 2); // BTYPE = 1 (fixed Huffman)
    bw.put(bit_reverse(0b1100_0110, 8), 8); // invalid symbol 286
    // Pad with >= 24 bytes so fast-span loop is exercised!
    for _ in 0..24 {
        bw.put(0, 8);
    }
    let mut bad_z = vec![0x78u8, 0x01];
    bad_z.extend_from_slice(&bw.flush());
    bad_z.extend_from_slice(&[0, 0, 0, 1]);
    let mut bad_sym286 = Vec::new();
    bad_sym286.extend_from_slice(&normal[..ihdr_end]);
    push_png_chunk(&mut bad_sym286, b"IDAT", &bad_z);
    push_png_chunk(&mut bad_sym286, b"IEND", &[]);
    assert_eq!(
        png::decode_into(&bad_sym286, &mut scratch, &mut decoded, w, h),
        Err(png::Error::Deflate)
    );

    // 4. Deterministic fuzzing: corrupted/truncated variants never panic.
    for cut in [0, 7, 8, 15, ihdr_end, ihdr_end + 10, normal.len() - 1] {
        assert!(png::decode_into(&normal[..cut], &mut scratch, &mut decoded, w, h).is_err());
    }
    for pos in [8, 20, ihdr_end + 9, ihdr_end + 25, normal.len() - 15, normal.len() - 1] {
        let mut mutated = normal.clone();
        mutated[pos] ^= 0x5A;
        assert!(png::decode_into(&mutated, &mut scratch, &mut decoded, w, h).is_err());
    }
}

/// Helper to build a fixed-Huffman PNG with custom DEFLATE payload and IHDR color type.
fn make_custom_png(w: usize, h: usize, color_type: u8, zlib_body: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&[137, 80, 78, 71, 13, 10, 26, 10]);
    let mut ihdr = [0u8; 13];
    ihdr[0..4].copy_from_slice(&(w as u32).to_be_bytes());
    ihdr[4..8].copy_from_slice(&(h as u32).to_be_bytes());
    ihdr[8] = 8;
    ihdr[9] = color_type;
    push_png_chunk(&mut out, b"IHDR", &ihdr);
    push_png_chunk(&mut out, b"IDAT", zlib_body);
    push_png_chunk(&mut out, b"IEND", &[]);
    out
}

/// Fixed-Huffman code writer matching RFC 1951 3.2.6.
fn put_fixed_lit(bw: &mut BitWriter, sym: u16) {
    let (code, bits) = match sym {
        0..=143 => (0x30 + sym as u32, 8u8),
        144..=255 => (0x190 + (sym - 144) as u32, 9u8),
        256..=279 => ((sym - 256) as u32, 7u8),
        280..=287 => (0xc0 + (sym - 280) as u32, 8u8),
        _ => unreachable!(),
    };
    bw.put(bit_reverse(code, bits), bits as u32);
}

#[test]
fn png_decode_tiny_output_canary_no_oob_write() {
    const CANARY: u8 = 0xA5;
    const GUARD_BYTES: usize = 512;

    // Case 1: Hostile 1x1 RGBA PNG (`need = 5`): 1 literal + match(len=258, dist=1) + 32 B IDAT padding.
    // Previously `saturating_sub(268)` clamped to 0, letting `inflate_fast_span` write 260 B OOB!
    {
        let mut bw = BitWriter::new();
        bw.put(1, 1); // BFINAL=1
        bw.put(1, 2); // BTYPE=1 (fixed Huffman)
        put_fixed_lit(&mut bw, 0x00); // filter byte 0
        put_fixed_lit(&mut bw, 285); // length 258 (extra_bits = 0)
        bw.put(bit_reverse(0, 5), 5); // dist code 0 => back = 1
        put_fixed_lit(&mut bw, 256); // EOB
        for _ in 0..32 {
            bw.put(0, 8); // ensures z.src.left >= 16!
        }
        let mut z = vec![0x78u8, 0x01];
        z.extend_from_slice(&bw.flush());
        z.extend_from_slice(&[0, 0, 0, 1]);
        let png_bytes = make_custom_png(1, 1, 6, &z);

        let need = 5; // 1 * (1*4 + 1)
        let mut backing = vec![CANARY; need + GUARD_BYTES];
        let mut out = vec![0u32; 1];
        let res = png::decode_into(&png_bytes, &mut backing[..need], &mut out, 1, 1);
        assert_eq!(res, Err(png::Error::Size), "hostile 1x1 len=258 must fail with Error::Size");
        assert!(
            backing[need..].iter().all(|&b| b == CANARY),
            "canary corrupted past &mut backing[..{need}] on hostile 1x1 RGBA!"
        );
    }

    // Case 2: 100% RFC-1951 valid 1x1 RGBA multi-block PNG (`need = 5`):
    // block 1 (non-final fixed): lit(0) + match(len=4, dist=1) + EOB;
    // blocks 2..6 (empty stored blocks so IDAT payload has >= 24 bytes => z.src.left >= 16!).
    {
        let mut bw = BitWriter::new();
        bw.put(0, 1); // BFINAL=0
        bw.put(1, 2); // BTYPE=1 (fixed Huffman)
        put_fixed_lit(&mut bw, 0x00); // 1 literal: byte 0 (filter=None)
        put_fixed_lit(&mut bw, 258); // length 4 (code 258, extra=0)
        bw.put(bit_reverse(0, 5), 5); // dist code 0 => back = 1 -> writes [0,0,0,0]
        put_fixed_lit(&mut bw, 256); // EOB
        // Pad to byte boundary and append 5 empty stored blocks (25 bytes, last one final)
        while bw.nbits % 8 != 0 {
            bw.put(0, 1);
        }
        for blk in 0..5 {
            bw.put(if blk == 4 { 1 } else { 0 }, 1); // BFINAL on last
            bw.put(0, 2); // BTYPE=0 stored
            while bw.nbits % 8 != 0 {
                bw.put(0, 1);
            }
            bw.put(0x0000, 16); // len = 0
            bw.put(0xffff, 16); // nlen = !0
        }
        let raw_expected = [0u8; 5];
        let mut z = vec![0x78u8, 0x01];
        z.extend_from_slice(&bw.flush());
        z.extend_from_slice(&test_adler32(&raw_expected).to_be_bytes());
        let png_bytes = make_custom_png(1, 1, 6, &z);

        let need = 5;
        let mut backing = vec![CANARY; need + GUARD_BYTES];
        let mut out = vec![0xDEAD_BEEFu32; 1];
        let (dw, dh) = png::decode_into(&png_bytes, &mut backing[..need], &mut out, 1, 1)
            .expect("valid 1x1 multi-block RGBA PNG must decode cleanly");
        assert_eq!((dw, dh), (1, 1));
        assert_eq!(out[0], 0x0000_0000);
        assert!(
            backing[need..].iter().all(|&b| b == CANARY),
            "canary corrupted past &mut backing[..{need}] on valid 1x1 multi-block RGBA!"
        );
    }

    // Case 3: Hostile 1x1 8-bit grayscale (`need = 2`) with 3 literals + 32 B padding.
    // Previously a 3-literal burst could write out[2] OOB!
    {
        let mut bw = BitWriter::new();
        bw.put(1, 1);
        bw.put(1, 2);
        put_fixed_lit(&mut bw, 0x00);
        put_fixed_lit(&mut bw, 0x42);
        put_fixed_lit(&mut bw, 0x99); // 3rd literal overflows need=2!
        put_fixed_lit(&mut bw, 256);
        for _ in 0..32 {
            bw.put(0, 8);
        }
        let mut z = vec![0x78u8, 0x01];
        z.extend_from_slice(&bw.flush());
        z.extend_from_slice(&[0, 0, 0, 1]);
        let png_bytes = make_custom_png(1, 1, 0, &z);

        let need = 2; // 1 * (1*1 + 1)
        let mut backing = vec![CANARY; need + GUARD_BYTES];
        let mut out = vec![0u32; 1];
        let res = png::decode_into(&png_bytes, &mut backing[..need], &mut out, 1, 1);
        assert_eq!(res, Err(png::Error::Size), "hostile 1x1 gray 3-literal must fail with Error::Size");
        assert!(
            backing[need..].iter().all(|&b| b == CANARY),
            "canary corrupted past &mut backing[..{need}] on hostile 1x1 gray!"
        );
    }

    // Case 4: Valid 8-bit RGBA PNG across unaligned scratch base offsets (0..4) exercising
    // Sub, Up, Avg, and Paeth filters on every (y+1) mod 4 scanline alignment.
    for &(w, h) in &[(1usize, 5usize), (2, 7), (5, 9), (19, 13)] {
        let frame = make_realistic_frame(w, h);
        let compressed = make_compressed_rgba_png(&frame, w, h);
        let need = png::scratch_bytes(w, h);
        for align_off in 0..4usize {
            let mut backing = vec![CANARY; align_off + need + GUARD_BYTES];
            let mut out = vec![0u32; w * h];
            let (dw, dh) = png::decode_into(
                &compressed,
                &mut backing[align_off..align_off + need],
                &mut out,
                w,
                h,
            )
            .unwrap_or_else(|e| panic!("unaligned decode failed {w}x{h} off={align_off}: {e:?}"));
            assert_eq!((dw, dh), (w, h));
            assert_eq!(out, frame);
            assert!(backing[..align_off].iter().all(|&b| b == CANARY));
            assert!(backing[align_off + need..].iter().all(|&b| b == CANARY));
        }
    }
}

// ── Release micro-bench (invoke with --release -- --ignored --nocapture) ─────

fn bench_stats(
    name: &str,
    bytes_per_iter: usize,
    warmup: usize,
    iters: usize,
    mut f: impl FnMut() -> std::time::Duration,
) {
    for _ in 0..warmup {
        let _ = f();
    }
    let mut times_us = Vec::with_capacity(iters);
    for _ in 0..iters {
        times_us.push(f().as_secs_f64() * 1e6);
    }
    times_us.sort_by(|a, b| a.total_cmp(b));
    let min = times_us[0];
    let p50 = times_us[iters / 2];
    let p99 = times_us[(iters * 99) / 100];
    let mb_s = (bytes_per_iter as f64 / (1024.0 * 1024.0)) / (p50 / 1e6);
    eprintln!(
        "[bench {:?}] {:<44} min={:>8.3} ms  p50={:>8.3} ms  p99={:>8.3} ms  ({:>8.1} MiB/s)",
        simd_level(),
        name,
        min / 1e3,
        p50 / 1e3,
        p99 / 1e3,
        mb_s
    );
}

#[test]
#[ignore]
fn bench_png_and_blur_1080p() {
    const W: usize = 1920;
    const H: usize = 1080;
    const PIXELS: usize = W * H;

    let frame = make_realistic_frame(W, H);

    // 1. PNG encode 1920x1080 in 64 KiB output chunks
    let mut chunk_buf = vec![0u8; 65536];
    let mut enc_len = 0usize;
    bench_stats(
        "png_encode 1920x1080 (64KiB chunks)",
        PIXELS * 4,
        2,
        11,
        || {
            let t0 = Instant::now();
            let mut enc = Encoder::new(W, H).unwrap();
            let mut total = 0usize;
            loop {
                let n = enc
                    .fill(black_box(&frame), black_box(&mut chunk_buf))
                    .unwrap();
                if n == 0 {
                    break;
                }
                black_box(chunk_buf[0]);
                total += n;
            }
            enc_len = black_box(total);
            t0.elapsed()
        },
    );
    let mut encoded_png = Vec::with_capacity(enc_len);
    {
        let mut enc = Encoder::new(W, H).unwrap();
        loop {
            let n = enc.fill(&frame, &mut chunk_buf).unwrap();
            if n == 0 {
                break;
            }
            encoded_png.extend_from_slice(&chunk_buf[..n]);
        }
        assert_eq!(encoded_png.len(), enc_len);
    }
    let enc_hash = fnv1a_bytes(&encoded_png);
    eprintln!(
        "[digest] png_encode_1080p: len={} fnv1a={:#018x}",
        enc_len, enc_hash
    );

    // 2a. PNG decode_into: 1920x1080 stored RGB (output of Encoder)
    let mut scratch_1080 = vec![0u8; png::scratch_bytes(W, H)];
    let mut out_1080 = vec![0u32; PIXELS];
    bench_stats(
        "png_decode_into 1920x1080 (stored RGB)",
        encoded_png.len(),
        2,
        11,
        || {
            let t0 = Instant::now();
            let (dw, dh) = png::decode_into(
                black_box(&encoded_png),
                black_box(&mut scratch_1080),
                black_box(&mut out_1080),
                W,
                H,
            )
            .unwrap();
            black_box((dw, dh, out_1080[0]));
            t0.elapsed()
        },
    );
    let dec_stored_hash = fnv1a_u32(&out_1080);
    eprintln!(
        "[digest] png_decode_1080p_stored: fnv1a={:#018x}",
        dec_stored_hash
    );

    // 2b. PNG decode_into: 1920x1080 compressed dynamic-Huffman + LZ77 + Paeth/Sub/Up/Avg RGBA
    let compressed_1080 = make_compressed_rgba_png(&frame, W, H);
    eprintln!(
        "[info] compressed_1080p_png: {} bytes ({:.2}x ratio vs raw RGBA)",
        compressed_1080.len(),
        (PIXELS * 4) as f64 / compressed_1080.len() as f64
    );
    bench_stats(
        "png_decode_into 1920x1080 (dyn-Huff RGBA)",
        PIXELS * 4,
        2,
        11,
        || {
            let t0 = Instant::now();
            let (dw, dh) = png::decode_into(
                black_box(&compressed_1080),
                black_box(&mut scratch_1080),
                black_box(&mut out_1080),
                W,
                H,
            )
            .unwrap();
            black_box((dw, dh, out_1080[0]));
            t0.elapsed()
        },
    );
    assert_eq!(out_1080, frame);
    let dec_comp_hash = fnv1a_u32(&out_1080);
    eprintln!(
        "[digest] png_decode_1080p_compressed: fnv1a={:#018x}",
        dec_comp_hash
    );

    // 2c. PNG decode_into: 512x512 compressed dynamic-Huffman + LZ77 + Paeth RGBA
    let frame_512 = make_realistic_frame(512, 512);
    let compressed_512 = make_compressed_rgba_png(&frame_512, 512, 512);
    let mut scratch_512 = vec![0u8; png::scratch_bytes(512, 512)];
    let mut out_512 = vec![0u32; 512 * 512];
    bench_stats(
        "png_decode_into 512x512 (dyn-Huff RGBA)",
        512 * 512 * 4,
        2,
        15,
        || {
            let t0 = Instant::now();
            let (dw, dh) = png::decode_into(
                black_box(&compressed_512),
                black_box(&mut scratch_512),
                black_box(&mut out_512),
                512,
                512,
            )
            .unwrap();
            black_box((dw, dh, out_512[0]));
            t0.elapsed()
        },
    );
    assert_eq!(out_512, frame_512);
    let dec_512_hash = fnv1a_u32(&out_512);
    eprintln!(
        "[digest] png_decode_512_compressed: fnv1a={:#018x}",
        dec_512_hash
    );

    // 3. box_blur_2d_u32 on 1920x1080 with r=12
    let mut blur_buf = frame.clone();
    let mut blur_scratch = vec![0u32; PIXELS];
    bench_stats(
        "box_blur_2d_u32 1920x1080 (r=12)",
        PIXELS * 4,
        3,
        15,
        || {
            blur_buf.copy_from_slice(&frame);
            let t0 = Instant::now();
            box_blur_2d_u32(
                black_box(&mut blur_buf),
                W,
                H,
                W,
                12,
                black_box(&mut blur_scratch),
            );
            let dt = t0.elapsed();
            black_box(blur_buf[0]);
            dt
        },
    );
    let blur_hash = fnv1a_u32(&blur_buf);
    let mut expected_1080 = frame.clone();
    reference_box_blur_2d(&mut expected_1080, W, H, W, 12);
    assert_eq!(blur_buf, expected_1080, "1080p blur mismatch vs reference");
    eprintln!("[digest] box_blur_2d_1080p_r12: fnv1a={:#018x}", blur_hash);
}
