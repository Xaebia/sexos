// SPDX-License-Identifier: GPL-3.0-only
//! Parity tests, edge-case hardening checks, and release micro-benchmarks for
//! `sex_http::h2::hpack` and `sex_http::http_cache_compress`.

use std::collections::BTreeMap;
use std::hint::black_box;
use std::time::{Duration, Instant};

use sex_http::h2::hpack::{huffman_decode, huffman_encode, Decoder, Error as HpackErr};
use sex_http::hpack_dynamic::{
    huffman_decode as dyn_huffman_decode, huffman_encode as dyn_huffman_encode, HUFFMAN_CODES,
};
use sex_http::http_cache_compress::{
    adler32, decode_deflate_raw, decode_gzip, decode_zlib, wrap_zlib_from_deflate, CacheLookup,
    CachedResponse, DecodeError, DecoderLimits, HttpCache,
};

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
    fn next_usize(&mut self, bound: usize) -> usize {
        (self.next_u64() as usize) % bound
    }
}

struct LsbWriter {
    out: Vec<u8>,
    buf: u64,
    bits: u32,
}

impl LsbWriter {
    fn new() -> Self {
        Self { out: Vec::new(), buf: 0, bits: 0 }
    }
    fn write_lsb(&mut self, val: u32, n: u32) {
        self.buf |= (val as u64) << self.bits;
        self.bits += n;
        while self.bits >= 8 {
            self.out.push((self.buf & 0xFF) as u8);
            self.buf >>= 8;
            self.bits -= 8;
        }
    }
    fn write_msb(&mut self, val: u32, n: u32) {
        for i in (0..n).rev() {
            self.write_lsb((val >> i) & 1, 1);
        }
    }
    fn finish(mut self) -> Vec<u8> {
        if self.bits > 0 {
            self.out.push((self.buf & 0xFF) as u8);
            self.buf = 0;
            self.bits = 0;
        }
        self.out
    }
}

fn canonical_codes(lengths: &[u8]) -> Vec<u32> {
    let max_bits = *lengths.iter().max().unwrap_or(&0) as usize;
    let mut bl_count = vec![0u32; max_bits + 2];
    for &l in lengths {
        if l > 0 {
            bl_count[l as usize] += 1;
        }
    }
    let mut code = 0u32;
    let mut next_code = vec![0u32; max_bits + 2];
    for bits in 1..=max_bits {
        code = (code + bl_count[bits - 1]) << 1;
        next_code[bits] = code;
    }
    lengths
        .iter()
        .map(|&l| {
            if l == 0 {
                0
            } else {
                let c = next_code[l as usize];
                next_code[l as usize] += 1;
                c
            }
        })
        .collect()
}

fn build_fixed_deflate_http_payload() -> (Vec<u8>, Vec<u8>) {
    // Fixed Huffman litlen codes: 0..=143 -> 8 bits (0x30..=0xBF),
    // 144..=255 -> 9 bits (0x190..=0x1FF), 256..=279 -> 7 bits (0x00..=0x17),
    // 280..=287 -> 8 bits (0xC0..=0xC7). Dist codes: 0..=31 -> 5 bits.
    let mut w = LsbWriter::new();
    let mut expected = Vec::new();
    w.write_lsb(1, 1); // BFINAL=1
    w.write_lsb(1, 2); // BTYPE=01 (Fixed)

    let emit_lit = |w: &mut LsbWriter, out: &mut Vec<u8>, b: u8| {
        out.push(b);
        if b <= 143 {
            w.write_msb(0x30 + b as u32, 8);
        } else {
            w.write_msb(0x190 + (b - 144) as u32, 9);
        }
    };
    let emit_len_dist = |w: &mut LsbWriter, out: &mut Vec<u8>, len: usize, dist: usize| {
        const LEN_BASE: [usize; 29] = [
            3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99,
            115, 131, 163, 195, 227, 258,
        ];
        const LEN_EXTRA: [u32; 29] = [
            0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
        ];
        const DIST_BASE: [usize; 30] = [
            1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025,
            1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
        ];
        const DIST_EXTRA: [u32; 30] = [
            0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12,
            12, 13, 13,
        ];
        let mut li = 28;
        for i in 0..28 {
            if len >= LEN_BASE[i] && len < LEN_BASE[i + 1] {
                li = i;
                break;
            }
        }
        let sym = 257 + li;
        if sym <= 279 {
            w.write_msb((sym - 256) as u32, 7);
        } else {
            w.write_msb(0xC0 + (sym - 280) as u32, 8);
        }
        if LEN_EXTRA[li] > 0 {
            w.write_lsb((len - LEN_BASE[li]) as u32, LEN_EXTRA[li]);
        }
        let mut di = 29;
        for i in 0..29 {
            if dist >= DIST_BASE[i] && dist < DIST_BASE[i + 1] {
                di = i;
                break;
            }
        }
        w.write_msb(di as u32, 5);
        if DIST_EXTRA[di] > 0 {
            w.write_lsb((dist - DIST_BASE[di]) as u32, DIST_EXTRA[di]);
        }
        for _ in 0..len {
            let b = out[out.len() - dist];
            out.push(b);
        }
    };

    let snippet = b"{\"id\":12345,\"name\":\"SexOS HTTP/2\",\"url\":\"https://example.com/api/v1/items?page=2&sort=asc\",\"ok\":true}\n";
    for &b in snippet {
        emit_lit(&mut w, &mut expected, b);
    }
    // Mix literals, non-overlapping copies, dist=1 RLE, and overlapping copies.
    for round in 0..140usize {
        if round % 5 == 0 {
            emit_lit(&mut w, &mut expected, b' ');
            emit_len_dist(&mut w, &mut expected, 16, 1); // dist=1 RLE
        } else if round % 5 == 1 {
            for &b in b"abc" {
                emit_lit(&mut w, &mut expected, b);
            }
            emit_len_dist(&mut w, &mut expected, 23, 3); // overlapping dist=3
        } else if round % 5 == 2 {
            for &b in b"xyzw!" {
                emit_lit(&mut w, &mut expected, b);
            }
            emit_len_dist(&mut w, &mut expected, 40, 5); // overlapping dist=5
        } else {
            emit_len_dist(&mut w, &mut expected, snippet.len(), snippet.len()); // non-overlapping
        }
    }
    // High-byte literals (9-bit fixed Huffman codes).
    for b in 144u8..=255 {
        emit_lit(&mut w, &mut expected, b);
    }
    w.write_msb(0, 7); // EOB (256)
    (w.finish(), expected)
}

fn build_dynamic_deflate_with_deep_codes() -> (Vec<u8>, Vec<u8>) {
    // Complete prefix-free litlen tree exercising 1..=15 bit codes (tests 10-bit LUT + 11..15 fallback).
    // Lengths: 1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,15 -> sum of 2^-l = 1.
    let deep_syms: [usize; 16] = [
        b' ' as usize, // 1
        b'e' as usize, // 2
        b't' as usize, // 3
        b'a' as usize, // 4
        b'o' as usize, // 5
        b'i' as usize, // 6
        b'n' as usize, // 7
        b's' as usize, // 8
        b'r' as usize, // 9
        256,           // 10 (EOB)
        b'u' as usize, // 11
        b'v' as usize, // 12
        b'w' as usize, // 13
        b'x' as usize, // 14
        b'y' as usize, // 15
        b'z' as usize, // 15
    ];
    let mut litlen_lens = [0u8; 257];
    for (idx, &sym) in deep_syms.iter().enumerate() {
        litlen_lens[sym] = if idx < 15 { (idx + 1) as u8 } else { 15 };
    }
    let litlen_codes = canonical_codes(&litlen_lens);

    // Code length alphabet: emit raw literal lengths 0..=15 directly (no RLE needed except 0).
    let mut cl_lens = [0u8; 19];
    for s in 0..=15 {
        cl_lens[s] = 4; // 16 symbols of length 4 -> complete tree!
    }
    let cl_codes = canonical_codes(&cl_lens);
    const CL_ORDER: [usize; 19] = [
        16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
    ];

    let mut w = LsbWriter::new();
    w.write_lsb(1, 1); // BFINAL=1
    w.write_lsb(2, 2); // BTYPE=10 (Dynamic)
    w.write_lsb(0, 5); // HLIT=257
    w.write_lsb(0, 5); // HDIST=1
    w.write_lsb(15, 4); // HCLEN=19
    for &sym in &CL_ORDER {
        w.write_lsb(cl_lens[sym] as u32, 3);
    }
    for &l in &litlen_lens {
        w.write_msb(cl_codes[l as usize], 4);
    }
    w.write_msb(cl_codes[0], 4); // 1 distance code of length 0

    let mut expected = Vec::new();
    let sample = b" etaoin sr etaoin uv wxyz etaoin sruvwxyz ";
    for _ in 0..400 {
        for &b in sample {
            expected.push(b);
            let l = litlen_lens[b as usize] as u32;
            w.write_msb(litlen_codes[b as usize], l);
        }
    }
    w.write_msb(litlen_codes[256], litlen_lens[256] as u32);
    (w.finish(), expected)
}

fn ref_adler32(data: &[u8]) -> u32 {
    let (mut a, mut b) = (1u32, 0u32);
    for &byte in data {
        a = (a + byte as u32) % 65521;
        b = (b + a) % 65521;
    }
    (b << 16) | a
}

fn hex(s: &str) -> Vec<u8> {
    let s: String = s.split_whitespace().collect();
    (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
        .collect()
}

fn median_duration(trials: usize, mut f: impl FnMut()) -> Duration {
    // Warmup
    for _ in 0..2 {
        f();
    }
    let mut times = Vec::with_capacity(trials);
    for _ in 0..trials {
        let start = Instant::now();
        f();
        times.push(start.elapsed());
    }
    times.sort();
    times[trials / 2]
}

#[test]
fn hpack_appendix_b_c_and_limit_hardening_parity() {
    // Every single octet 0..=255 individually and concatenated.
    for b in 0u8..=255 {
        let mut enc = Vec::new();
        huffman_encode(&mut enc, &[b]);
        assert_eq!(huffman_decode(&enc, 8).unwrap(), vec![b], "octet {b}");
        assert_eq!(dyn_huffman_encode(&[b]), enc, "dyn encode mismatch {b}");
        assert_eq!(dyn_huffman_decode(&enc).unwrap(), vec![b], "dyn decode mismatch {b}");
        // Verify exact code/len parity with HUFFMAN_CODES.
        let (code, len) = HUFFMAN_CODES[b as usize];
        let pad_bits = (8 - (len % 8)) % 8;
        let expected_bytes = ((len as usize) + 7) / 8;
        assert_eq!(enc.len(), expected_bytes, "len mismatch {b}");
        let mut got_bits: u64 = 0;
        for &eb in &enc {
            got_bits = (got_bits << 8) | eb as u64;
        }
        let expected_bits = ((code as u64) << pad_bits) | ((1u64 << pad_bits) - 1);
        assert_eq!(got_bits, expected_bits, "bits mismatch {b}");
    }

    let desc: Vec<u8> = (0..=255u8).rev().collect();
    let mut enc_desc = Vec::new();
    huffman_encode(&mut enc_desc, &desc);
    assert_eq!(huffman_decode(&enc_desc, 256).unwrap(), desc);
    assert_eq!(huffman_decode(&enc_desc, 255), Err(HpackErr::TooLarge));
    assert_eq!(huffman_decode(&[], 0).unwrap(), Vec::<u8>::new());
    assert_eq!(huffman_decode(&[0x07], 0), Err(HpackErr::TooLarge));

    // EOS embedded alone and after valid symbols (byte-aligned and unaligned).
    assert_eq!(huffman_decode(&[0xff, 0xff, 0xff, 0xff], 16), Err(HpackErr::Huffman));
    let mut with_eos = Vec::new();
    huffman_encode(&mut with_eos, b"a"); // 5 bits (00011) + 3 padding bits (111)
    let eos_bytes = [0xff, 0xff, 0xff, 0xff];
    with_eos.extend_from_slice(&eos_bytes); // 5 bits 'a' + 35 ones => contains 30-bit EOS!
    assert_eq!(huffman_decode(&with_eos, 64), Err(HpackErr::Huffman));
    assert!(dyn_huffman_decode(&with_eos).is_err());

    // Overlong padding (8..=29 ones after '0' which is 5 bits).
    for extra_bytes in 1..=3 {
        let mut buf = vec![0x07u8]; // '0' (00000) + 111
        buf.resize(1 + extra_bytes, 0xff);
        assert_eq!(huffman_decode(&buf, 16), Err(HpackErr::Huffman), "extra_bytes={extra_bytes}");
    }

    // Non-all-1s padding across short samples.
    assert_eq!(huffman_decode(&[0x00], 16), Err(HpackErr::Huffman));
    assert_eq!(huffman_decode(&[0x06], 16), Err(HpackErr::Huffman));
    assert_eq!(huffman_decode(&[0x07], 16).unwrap(), b"0");
    assert_eq!(huffman_decode(&[0xfe], 16), Err(HpackErr::Huffman)); // truncated 10-bit '!'
    assert_eq!(huffman_decode(&[0xff], 16), Err(HpackErr::Huffman)); // truncated 10-bit '?'

    // Mixed URL + special symbols across lengths 5..=30.
    let mixed = b"GET /search?q=hello+world&lang=en#top!(test)*'x'|<>\r\n\x00\x01\x7f\x80\xff";
    let mut enc_mixed = Vec::new();
    huffman_encode(&mut enc_mixed, mixed);
    assert_eq!(huffman_decode(&enc_mixed, mixed.len()).unwrap(), mixed);

    // Random byte slice ok/err parity with hpack_dynamic + zero panics.
    let mut rng = Rng(0xDEAD_BEEF_CAFE_BABEu64);
    for _ in 0..2000 {
        let len = rng.next_usize(48);
        let mut buf = vec![0u8; len];
        for b in &mut buf {
            *b = rng.next_u64() as u8;
        }
        let a = huffman_decode(&buf, 1024);
        let b = dyn_huffman_decode(&buf);
        match (a, b) {
            (Ok(va), Ok(vb)) => assert_eq!(va, vb),
            (Err(_), Err(_)) => {}
            (va, vb) => panic!("parity mismatch for {buf:?}: h2={va:?}, dyn={vb:?}"),
        }
    }

    // RFC 7541 Appendix C.4 & C.6 vectors.
    let mut d = Decoder::new(4096, 65536);
    let h = d.decode(&hex("8286 8441 8cf1 e3c2 e5f2 3a6b a0ab 90f4 ff")).unwrap();
    assert_eq!(h[3], (b":authority".to_vec(), b"www.example.com".to_vec()));
    let h = d.decode(&hex("8286 84be 5886 a8eb 1064 9cbf")).unwrap();
    assert_eq!(h[4], (b"cache-control".to_vec(), b"no-cache".to_vec()));
    let h = d.decode(&hex("8287 85bf 4088 25a8 49e9 5ba9 7d7f 8925 a849 e95b b8e8 b4bf")).unwrap();
    assert_eq!(h[4], (b"custom-key".to_vec(), b"custom-value".to_vec()));

    // Enforce list_limit strictly before pushing / adding to dynamic table.
    let mut small = Decoder::new(4096, 32 + 10);
    let mut exact = vec![0x40, 5]; // literal incremental, name len 5
    exact.extend_from_slice(b"abcde");
    exact.push(5); // value len 5 => 5 + 5 + 32 == 42 == list_limit
    exact.extend_from_slice(b"12345");
    assert_eq!(small.decode(&exact).unwrap(), vec![(b"abcde".to_vec(), b"12345".to_vec())]);

    let mut over_one = vec![0x40, 5];
    over_one.extend_from_slice(b"abcde");
    over_one.push(6); // 5 + 6 + 32 == 43 > 42
    over_one.extend_from_slice(b"123456");
    assert_eq!(small.decode(&over_one), Err(HpackErr::TooLarge));
    // Verify oversized literal was NOT inserted at dynamic index 62 (it would shadow index 62).
    assert_eq!(small.decode(&[0xbe]).unwrap(), vec![(b"abcde".to_vec(), b"12345".to_vec())]);

    // Crafted name = limit-32 + huge value must fail immediately with TooLarge.
    let mut spike = vec![0x00, 10]; // name len 10
    spike.extend_from_slice(b"0123456789");
    spike.push(1); // even 1-byte value pushes over 42
    spike.push(b'x');
    assert_eq!(Decoder::new(4096, 42).decode(&spike), Err(HpackErr::TooLarge));

    // Entry larger than dynamic table max clears table without error (RFC 7541 §4.4).
    let mut tiny_tbl = Decoder::new(40, 4096);
    assert!(tiny_tbl.decode(&exact).is_ok()); // 42 > 40 clears table
    assert_eq!(tiny_tbl.decode(&[0xbe]), Err(HpackErr::Index));

    // Random Decoder::decode inputs never panic.
    for _ in 0..1000 {
        let len = rng.next_usize(64);
        let mut buf = vec![0u8; len];
        for b in &mut buf {
            *b = rng.next_u64() as u8;
        }
        let mut dec = Decoder::new(256, 256);
        let _ = dec.decode(&buf);
    }
}

#[test]
fn adler32_and_deflate_parity_and_edge_cases() {
    assert_eq!(adler32(b""), 1);
    assert_eq!(adler32(b"Wikipedia"), 0x11E6_0398);

    // Boundaries around NMAX = 5552 plus worst-case 0xFF overflow stress.
    for &n in &[0usize, 1, 15, 16, 17, 5550, 5551, 5552, 5553, 5554, 11103, 11104, 11105, 65536] {
        let data: Vec<u8> = (0..n).map(|i| (i.wrapping_mul(37).wrapping_add(13)) as u8).collect();
        assert_eq!(adler32(&data), ref_adler32(&data), "mismatch at len {n}");
    }
    let ones = vec![0xFFu8; 65_536];
    assert_eq!(adler32(&ones), ref_adler32(&ones));

    // Fixed Huffman + LZ77 payload parity.
    let (fixed_stream, fixed_expected) = build_fixed_deflate_http_payload();
    let limits = DecoderLimits { max_output_bytes: 1 << 20, max_expansion_ratio: 200 };
    assert_eq!(decode_deflate_raw(&fixed_stream, &limits).unwrap(), fixed_expected);
    let zlib_ok = wrap_zlib_from_deflate(&fixed_stream, &fixed_expected);
    assert_eq!(decode_zlib(&zlib_ok, &limits).unwrap(), fixed_expected);
    let mut zlib_bad = zlib_ok;
    let last = zlib_bad.len() - 1;
    zlib_bad[last] ^= 0x01;
    assert_eq!(decode_zlib(&zlib_bad, &limits), Err(DecodeError::ChecksumMismatch));

    // Dynamic Huffman with 1..=15-bit codes parity.
    let (dyn_stream, dyn_expected) = build_dynamic_deflate_with_deep_codes();
    assert_eq!(decode_deflate_raw(&dyn_stream, &limits).unwrap(), dyn_expected);

    // Every single truncation prefix must return Err and never panic.
    for cut in 0..fixed_stream.len() {
        assert!(decode_deflate_raw(&fixed_stream[..cut], &limits).is_err(), "fixed cut {cut}");
    }
    for cut in 0..dyn_stream.len() {
        assert!(decode_deflate_raw(&dyn_stream[..cut], &limits).is_err(), "dyn cut {cut}");
    }

    // Stream whose 7-bit EOB sits in the final 7 bits (no extra trailing byte!).
    let eob_only = [0x03u8]; // BFINAL=1 (1), BTYPE=01 (01), EOB=0000000 -> 10 bits -> 2 bytes: 0x03, 0x00
    assert_eq!(decode_deflate_raw(&[0x03, 0x00], &limits).unwrap(), b"");
    assert!(decode_deflate_raw(&eob_only, &limits).is_err());

    // Random bytes never panic.
    let mut rng = Rng(0x1234_5678_9ABC_DEF0u64);
    for _ in 0..1000 {
        let len = rng.next_usize(64);
        let mut buf = vec![0u8; len];
        for b in &mut buf {
            *b = rng.next_u64() as u8;
        }
        let _ = decode_deflate_raw(&buf, &limits);
        let _ = decode_zlib(&buf, &limits);
        let _ = decode_gzip(&buf, &limits);
    }
}

#[derive(Clone)]
struct RefEntry {
    url: String,
    vary_pairs: Vec<(String, String)>,
    response: CachedResponse,
    last_used_tick: u64,
    stored_tick: u64,
    byte_size: usize,
}

struct RefCache {
    max_bytes: usize,
    current_bytes: usize,
    tick: u64,
    evictions: u64,
    entries: BTreeMap<(String, Vec<(String, String)>), RefEntry>,
}

impl RefCache {
    fn new(max_bytes: usize) -> Self {
        Self { max_bytes, current_bytes: 0, tick: 0, evictions: 0, entries: BTreeMap::new() }
    }
    fn next_tick(&mut self) -> u64 {
        self.tick = self.tick.saturating_add(1);
        self.tick
    }
    fn extract_vary(vary_headers: &[String], req_headers: &[(String, String)]) -> Vec<(String, String)> {
        vary_headers
            .iter()
            .map(|name| {
                let vals: Vec<&str> = req_headers
                    .iter()
                    .filter(|(rk, _)| rk.eq_ignore_ascii_case(name))
                    .map(|(_, rv)| rv.trim())
                    .collect();
                (name.clone(), vals.join(", "))
            })
            .collect()
    }
    fn evict(&mut self, needed: usize) {
        while self.current_bytes + needed > self.max_bytes {
            let Some(k) = self.entries.iter().min_by_key(|(_, e)| e.last_used_tick).map(|(k, _)| k.clone()) else {
                break;
            };
            if let Some(old) = self.entries.remove(&k) {
                self.current_bytes = self.current_bytes.saturating_sub(old.byte_size);
                self.evictions += 1;
            }
        }
    }
    fn store(&mut self, url: &str, req: &[(String, String)], mut resp: CachedResponse, now: u64) -> bool {
        if resp.cache_control.no_store || resp.vary_headers.iter().any(|v| v == "*") {
            return false;
        }
        resp.stored_at_secs = now;
        let vp = Self::extract_vary(&resp.vary_headers, req);
        let key = (url.to_string(), vp.clone());
        let bytes = resp.byte_size() + url.len() + vp.iter().map(|(k, v)| k.len() + v.len()).sum::<usize>();
        if bytes > self.max_bytes {
            return false;
        }
        if let Some(old) = self.entries.remove(&key) {
            self.current_bytes = self.current_bytes.saturating_sub(old.byte_size);
        }
        self.evict(bytes);
        let tick = self.next_tick();
        self.entries.insert(key, RefEntry {
            url: url.to_string(),
            vary_pairs: vp,
            response: resp,
            last_used_tick: tick,
            stored_tick: tick,
            byte_size: bytes,
        });
        self.current_bytes += bytes;
        true
    }
    fn find(&self, url: &str, req: &[(String, String)]) -> Option<(String, Vec<(String, String)>)> {
        self.entries
            .iter()
            .filter(|(_, e)| {
                e.url == url
                    && !e.response.vary_headers.iter().any(|v| v == "*")
                    && e.vary_pairs == Self::extract_vary(&e.response.vary_headers, req)
            })
            .max_by_key(|(_, e)| (e.response.stored_at_secs, e.stored_tick))
            .map(|(k, _)| k.clone())
    }
    fn lookup(&mut self, url: &str, req: &[(String, String)], now: u64) -> CacheLookup {
        let Some(k) = self.find(url, req) else { return CacheLookup::Miss; };
        let tick = self.next_tick();
        let e = self.entries.get_mut(&k).unwrap();
        e.last_used_tick = tick;
        let resp = e.response.clone();
        let age = resp.age_secs.saturating_add(now.saturating_sub(resp.stored_at_secs));
        let fresh = resp.cache_control.max_age.unwrap_or(0);
        if resp.cache_control.no_cache {
            return match resp.etag.clone() {
                Some(etag) => CacheLookup::RevalidateWithEtag { etag, last_modified: resp.last_modified.clone(), stale: resp },
                None => CacheLookup::Miss,
            };
        }
        if age < fresh {
            return CacheLookup::Fresh { response: resp, current_age_secs: age };
        }
        match resp.etag.clone() {
            Some(etag) => CacheLookup::RevalidateWithEtag { etag, last_modified: resp.last_modified.clone(), stale: resp },
            None => CacheLookup::Miss,
        }
    }
    fn revalidate_304(&mut self, url: &str, req: &[(String, String)], hdrs: &[(String, String)], now: u64) -> Option<CachedResponse> {
        let k = self.find(url, req)?;
        let tick = self.next_tick();
        let e = self.entries.get_mut(&k)?;
        let mut merged = e.response.headers.clone();
        for (nk, nv) in hdrs {
            if let Some((_, ev)) = merged.iter_mut().find(|(ek, _)| ek.eq_ignore_ascii_case(nk)) {
                *ev = nv.clone();
            } else {
                merged.push((nk.clone(), nv.clone()));
            }
        }
        let refreshed = CachedResponse::from_response(e.response.status, merged, e.response.body.clone(), now);
        if refreshed.cache_control.no_store || refreshed.vary_headers.iter().any(|v| v == "*") {
            if let Some(old) = self.entries.remove(&k) {
                self.current_bytes = self.current_bytes.saturating_sub(old.byte_size);
            }
            return None;
        }
        let new_vp = Self::extract_vary(&refreshed.vary_headers, req);
        let new_key = (url.to_string(), new_vp.clone());
        let new_bytes = refreshed.byte_size() + new_key.0.len() + new_key.1.iter().map(|(a, b)| a.len() + b.len()).sum::<usize>();
        let mut old_entry = self.entries.remove(&k)?;
        self.current_bytes = self.current_bytes.saturating_sub(old_entry.byte_size);
        if new_key != k {
            if let Some(dup) = self.entries.remove(&new_key) {
                self.current_bytes = self.current_bytes.saturating_sub(dup.byte_size);
            }
        }
        old_entry.vary_pairs = new_vp;
        old_entry.byte_size = new_bytes;
        old_entry.response = refreshed.clone();
        old_entry.last_used_tick = tick;
        self.current_bytes += new_bytes;
        self.entries.insert(new_key, old_entry);
        if self.current_bytes > self.max_bytes {
            self.evict(0);
        }
        Some(refreshed)
    }
}

#[test]
fn http_cache_exact_parity_against_reference_model() {
    let cap = 22_000;
    let mut cache = HttpCache::new(cap);
    let mut ref_cache = RefCache::new(cap);
    let mut rng = Rng(0xA5A5_5A5A_1357_2468u64);

    let encs = ["gzip", "br", "identity", "gzip, br"];
    let langs = ["en-US", "fr-FR", "ja-JP"];

    for step in 0..2000u64 {
        let url_id = rng.next_usize(180);
        let url = format!("https://cdn.example/{url_id}/res");
        let mut req_headers = vec![
            ("Accept-Encoding".to_string(), encs[rng.next_usize(encs.len())].to_string()),
            ("accept-language".to_string(), langs[rng.next_usize(langs.len())].to_string()),
        ];
        if rng.next_usize(4) == 0 {
            req_headers.push(("ACCEPT-ENCODING".to_string(), "zstd".to_string()));
        }
        let now = 100 + step / 5;
        match rng.next_usize(10) {
            0..=4 => {
                let vary = match rng.next_usize(4) {
                    0 => "",
                    1 => "Accept-Encoding",
                    2 => "Accept-Language, Accept-Encoding",
                    _ => "X-Missing",
                };
                let mut hdrs = vec![
                    ("Cache-Control".to_string(), "max-age=60".to_string()),
                    ("ETag".to_string(), format!("\"v{step}\"")),
                ];
                if !vary.is_empty() {
                    hdrs.push(("Vary".to_string(), vary.to_string()));
                }
                let body = vec![(step & 0xFF) as u8; 80 + rng.next_usize(200)];
                let r1 = CachedResponse::from_response(200, hdrs.clone(), body.clone(), now);
                let r2 = CachedResponse::from_response(200, hdrs, body, now);
                assert_eq!(cache.store(&url, &req_headers, r1, now), ref_cache.store(&url, &req_headers, r2, now));
            }
            5..=8 => {
                assert_eq!(cache.lookup(&url, &req_headers, now), ref_cache.lookup(&url, &req_headers, now));
            }
            _ => {
                let upd = match rng.next_usize(6) {
                    0 => vec![("Cache-Control".to_string(), "max-age=120".to_string()), ("X-Pad".to_string(), "z".repeat(400))],
                    1 => vec![("Cache-Control".to_string(), "max-age=120".to_string()), ("Vary".to_string(), "Accept-Encoding, Accept-Language".to_string())],
                    2 => vec![("Cache-Control".to_string(), "max-age=120".to_string()), ("Vary".to_string(), "*".to_string())],
                    _ => vec![("Cache-Control".to_string(), "max-age=120".to_string())],
                };
                assert_eq!(
                    cache.revalidate_304(&url, &req_headers, &upd, now),
                    ref_cache.revalidate_304(&url, &req_headers, &upd, now),
                );
            }
        }
        assert_eq!(cache.len(), ref_cache.entries.len(), "len mismatch at step {step}");
        assert_eq!(cache.current_bytes(), ref_cache.current_bytes, "bytes mismatch at step {step}");
        assert_eq!(cache.evictions(), ref_cache.evictions, "evictions mismatch at step {step}");
    }
}

#[test]
fn http_cache_revalidate_304_vary_expansion_and_star_eviction() {
    let url = "https://example.com/profile";
    let alice_req = vec![
        ("Accept-Encoding".to_string(), "gzip".to_string()),
        ("Cookie".to_string(), "sid=alice".to_string()),
    ];
    let bob_req = vec![
        ("Accept-Encoding".to_string(), "gzip".to_string()),
        ("Cookie".to_string(), "sid=bob".to_string()),
    ];
    let anon_req = vec![("Accept-Encoding".to_string(), "gzip".to_string())];

    // 1. Expanding Vary on 304 isolates Alice's response from Bob and anonymous requests.
    let mut cache = HttpCache::new(16 * 1024);
    let resp = CachedResponse::from_response(
        200,
        vec![
            ("Cache-Control".to_string(), "max-age=10".to_string()),
            ("ETag".to_string(), "\"p1\"".to_string()),
            ("Vary".to_string(), "Accept-Encoding".to_string()),
        ],
        b"alice-secret-profile".to_vec(),
        100,
    );
    assert!(cache.store(url, &alice_req, resp, 100));
    let refreshed = cache
        .revalidate_304(
            url,
            &alice_req,
            &[
                ("Cache-Control".to_string(), "max-age=300".to_string()),
                ("Vary".to_string(), "Accept-Encoding, Cookie".to_string()),
            ],
            120,
        )
        .unwrap();
    assert_eq!(refreshed.body, b"alice-secret-profile");
    assert!(matches!(cache.lookup(url, &alice_req, 130), CacheLookup::Fresh { response, .. } if response.body == b"alice-secret-profile"));
    assert_eq!(cache.lookup(url, &bob_req, 130), CacheLookup::Miss, "must not leak Alice's response to Bob");
    assert_eq!(cache.lookup(url, &anon_req, 130), CacheLookup::Miss, "must not leak Alice's response when Cookie is absent");

    // 2. Colliding pre-existing (url, new_vary_pairs) slot is deduplicated cleanly.
    let mut dup_cache = HttpCache::new(16 * 1024);
    let old_alice_cookie = CachedResponse::from_response(
        200,
        vec![
            ("Cache-Control".to_string(), "max-age=10".to_string()),
            ("ETag".to_string(), "\"old\"".to_string()),
            ("Vary".to_string(), "Accept-Encoding, Cookie".to_string()),
        ],
        b"stale-cookie-variant".to_vec(),
        90,
    );
    let newer_enc_only = CachedResponse::from_response(
        200,
        vec![
            ("Cache-Control".to_string(), "max-age=10".to_string()),
            ("ETag".to_string(), "\"new\"".to_string()),
            ("Vary".to_string(), "Accept-Encoding".to_string()),
        ],
        b"newer-enc-variant".to_vec(),
        100,
    );
    assert!(dup_cache.store(url, &alice_req, old_alice_cookie, 90));
    assert!(dup_cache.store(url, &alice_req, newer_enc_only, 100));
    assert_eq!(dup_cache.len(), 2);
    let merged = dup_cache
        .revalidate_304(
            url,
            &alice_req,
            &[
                ("Cache-Control".to_string(), "max-age=300".to_string()),
                ("Vary".to_string(), "Accept-Encoding, Cookie".to_string()),
            ],
            120,
        )
        .unwrap();
    assert_eq!(dup_cache.len(), 1);
    let expected_bytes = merged.byte_size()
        + url.len()
        + "accept-encoding".len() + "gzip".len()
        + "cookie".len() + "sid=alice".len();
    assert_eq!(dup_cache.current_bytes(), expected_bytes);
    assert_eq!(dup_cache.lookup(url, &bob_req, 130), CacheLookup::Miss);

    // 3. 304 returning Vary: * evicts the slot completely (no zombie len()/current_bytes()).
    let mut star_cache = HttpCache::new(16 * 1024);
    let star_seed = CachedResponse::from_response(
        200,
        vec![
            ("Cache-Control".to_string(), "max-age=10".to_string()),
            ("ETag".to_string(), "\"s1\"".to_string()),
        ],
        b"evict-me".to_vec(),
        100,
    );
    assert!(star_cache.store(url, &alice_req, star_seed, 100));
    assert_eq!(star_cache.len(), 1);
    assert!(star_cache.revalidate_304(url, &alice_req, &[("Vary".to_string(), "*".to_string())], 120).is_none());
    assert_eq!(star_cache.len(), 0);
    assert_eq!(star_cache.current_bytes(), 0);
    assert_eq!(star_cache.lookup(url, &alice_req, 121), CacheLookup::Miss);
}

#[test]
fn perf_bench_hpack_adler32_inflate_and_cache() {
    let trials = 7;

    // 1. HPACK Huffman decode — ASCII headers
    let ascii_headers: [&[u8]; 10] = [
        b"www.example.com",
        b"no-cache, no-store, must-revalidate",
        b"text/html; charset=utf-8",
        b"Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36",
        b"gzip, deflate, br, zstd",
        b"en-US,en;q=0.9",
        b"application/json",
        b"max-age=31536000; includeSubDomains; preload",
        b"keep-alive",
        b"same-origin",
    ];
    let ascii_enc: Vec<Vec<u8>> = ascii_headers
        .iter()
        .map(|h| {
            let mut v = Vec::new();
            huffman_encode(&mut v, h);
            v
        })
        .collect();
    let ascii_total_bytes: usize = ascii_headers.iter().map(|h| h.len()).sum::<usize>() * 1000;
    let t_hpack_ascii = median_duration(trials, || {
        let mut sum = 0usize;
        for _ in 0..1000 {
            for e in &ascii_enc {
                sum += black_box(huffman_decode(black_box(e), 4096).unwrap()).len();
            }
        }
        black_box(sum);
    });

    // 2. HPACK Huffman decode — mixed URLs
    let urls: [&[u8]; 6] = [
        b"/api/v2/search?q=sexos+http2&page=12&limit=50&sort=updated_at&filter=active",
        b"/assets/bundle.9f8a7c6b.min.js?v=20261224&cdn=edge-01",
        b"/docs/rfc7541#section-5.2?highlight=huffman%20table&mode=dark",
        b"/u/profile?name=Alice%20Smith&role=admin&tz=America%2FLos_Angeles",
        b"/webhook/events?sig=ab12cd34ef56&ts=1798148902&retry=3",
        b"/download/archive_2026-12-24.tar.zst?token=xyz_ABC-123~456",
    ];
    let url_enc: Vec<Vec<u8>> = urls
        .iter()
        .map(|u| {
            let mut v = Vec::new();
            huffman_encode(&mut v, u);
            v
        })
        .collect();
    let url_total_bytes: usize = urls.iter().map(|u| u.len()).sum::<usize>() * 1000;
    let t_hpack_url = median_duration(trials, || {
        let mut sum = 0usize;
        for _ in 0..1000 {
            for e in &url_enc {
                sum += black_box(huffman_decode(black_box(e), 4096).unwrap()).len();
            }
        }
        black_box(sum);
    });

    // 3. adler32 (64 KiB & 1 MiB)
    let buf_64k: Vec<u8> = (0..65_536usize).map(|i| (i.wrapping_mul(131).wrapping_add(17)) as u8).collect();
    let buf_1m: Vec<u8> = (0..1_048_576usize).map(|i| (i.wrapping_mul(131).wrapping_add(17)) as u8).collect();
    let t_adler_64k = median_duration(trials, || {
        let mut acc = 0u32;
        for _ in 0..100 {
            acc ^= black_box(adler32(black_box(&buf_64k)));
        }
        black_box(acc);
    });
    let t_adler_1m = median_duration(trials, || {
        let mut acc = 0u32;
        for _ in 0..20 {
            acc ^= black_box(adler32(black_box(&buf_1m)));
        }
        black_box(acc);
    });

    // 4. inflate (fixed Huffman + LZ77, and dynamic Huffman with 1..=15-bit codes)
    let (fixed_stream, fixed_expected) = build_fixed_deflate_http_payload();
    let (dyn_stream, dyn_expected) = build_dynamic_deflate_with_deep_codes();
    let limits = DecoderLimits { max_output_bytes: 1 << 20, max_expansion_ratio: 200 };
    let t_inflate_fixed = median_duration(trials, || {
        let mut sum = 0usize;
        for _ in 0..200 {
            sum += black_box(decode_deflate_raw(black_box(&fixed_stream), &limits).unwrap()).len();
        }
        black_box(sum);
    });
    let t_inflate_dyn = median_duration(trials, || {
        let mut sum = 0usize;
        for _ in 0..200 {
            sum += black_box(decode_deflate_raw(black_box(&dyn_stream), &limits).unwrap()).len();
        }
        black_box(sum);
    });

    // 5. HttpCache lookup/insert/evict (N=1,000 entries)
    let urls_1k: Vec<String> = (0..1500).map(|i| format!("https://bench.example/item/{i}")).collect();
    let req_hdrs = vec![("Accept-Encoding".to_string(), "gzip".to_string())];
    let resp_tmpl = CachedResponse::from_response(
        200,
        vec![("Cache-Control".to_string(), "max-age=600".to_string()), ("Vary".to_string(), "Accept-Encoding".to_string())],
        vec![0x42u8; 256],
        100,
    );
    // Size cap fits ~1,000 entries comfortably; inserting 1,500 forces 500 LRU evictions.
    let single_bytes = resp_tmpl.byte_size() + urls_1k[1000].len() + "accept-encoding".len() + "gzip".len();
    let cap_1k = single_bytes * 1000 + 2000;
    let t_cache = median_duration(trials, || {
        let mut cache = HttpCache::new(cap_1k);
        for (i, u) in urls_1k.iter().take(1000).enumerate() {
            black_box(cache.store(u, &req_hdrs, resp_tmpl.clone(), 100 + i as u64));
        }
        let mut hits = 0usize;
        for i in 0..3000usize {
            let u = &urls_1k[i % 1000];
            if matches!(cache.lookup(u, &req_hdrs, 2000), CacheLookup::Fresh { .. }) {
                hits += 1;
            }
        }
        for (i, u) in urls_1k.iter().skip(1000).enumerate() {
            black_box(cache.store(u, &req_hdrs, resp_tmpl.clone(), 2000 + i as u64));
        }
        black_box((hits, cache.evictions()));
    });

    println!(
        "BENCH hpack_ascii_us={:.2} bytes={} MBps={:.2}",
        t_hpack_ascii.as_secs_f64() * 1e6,
        ascii_total_bytes,
        (ascii_total_bytes as f64) / t_hpack_ascii.as_secs_f64() / 1e6
    );
    println!(
        "BENCH hpack_url_us={:.2} bytes={} MBps={:.2}",
        t_hpack_url.as_secs_f64() * 1e6,
        url_total_bytes,
        (url_total_bytes as f64) / t_hpack_url.as_secs_f64() / 1e6
    );
    println!(
        "BENCH adler32_64k_x100_us={:.2} MBps={:.2}",
        t_adler_64k.as_secs_f64() * 1e6,
        (65_536.0 * 100.0) / t_adler_64k.as_secs_f64() / 1e6
    );
    println!(
        "BENCH adler32_1m_x20_us={:.2} MBps={:.2}",
        t_adler_1m.as_secs_f64() * 1e6,
        (1_048_576.0 * 20.0) / t_adler_1m.as_secs_f64() / 1e6
    );
    println!(
        "BENCH inflate_fixed_x200_us={:.2} out_bytes={} MBps={:.2}",
        t_inflate_fixed.as_secs_f64() * 1e6,
        fixed_expected.len() * 200,
        (fixed_expected.len() as f64 * 200.0) / t_inflate_fixed.as_secs_f64() / 1e6
    );
    println!(
        "BENCH inflate_dyn_x200_us={:.2} out_bytes={} MBps={:.2}",
        t_inflate_dyn.as_secs_f64() * 1e6,
        dyn_expected.len() * 200,
        (dyn_expected.len() as f64 * 200.0) / t_inflate_dyn.as_secs_f64() / 1e6
    );
    println!("BENCH http_cache_n1000_us={:.2}", t_cache.as_secs_f64() * 1e6);
}
