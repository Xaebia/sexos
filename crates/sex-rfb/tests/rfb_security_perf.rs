// SPDX-License-Identifier: GPL-3.0-only
//! Security hardening (zlib bomb, OOM/overflow caps, forged headers) and
//! release-mode performance benchmarks for `sex-rfb`.

use sex_rfb::client::{Client, Event};
use sex_rfb::server::{self, ZrleEncoder};
use sex_rfb::sxrd::{
    self, DamageFrameHeader, SxrdClient, SxrdError, SxrdEvent, SxrdFraming, TileSize,
    DAMAGE_HEADER_LEN, DISPLAY_FLAG_KEYFRAME, DISPLAY_MAGIC, DISPLAY_VERSION,
};
use sex_rfb::{encoding, Error, PixelFormat};
use std::alloc::{GlobalAlloc, Layout, System};
use std::hint::black_box;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

struct CountingAlloc;

static ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);
static ALLOC_BYTES: AtomicUsize = AtomicUsize::new(0);

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        ALLOC_BYTES.fetch_add(layout.size(), Ordering::Relaxed);
        System.alloc(layout)
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        ALLOC_BYTES.fetch_add(layout.size(), Ordering::Relaxed);
        System.alloc_zeroed(layout)
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        if new_size > layout.size() {
            ALLOC_BYTES.fetch_add(new_size - layout.size(), Ordering::Relaxed);
        }
        System.realloc(ptr, layout, new_size)
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        System.dealloc(ptr, layout);
    }
}

fn reset_alloc_counters() -> (usize, usize) {
    (
        ALLOC_COUNT.swap(0, Ordering::SeqCst),
        ALLOC_BYTES.swap(0, Ordering::SeqCst),
    )
}

fn read_alloc_counters() -> (usize, usize) {
    (
        ALLOC_COUNT.load(Ordering::SeqCst),
        ALLOC_BYTES.load(Ordering::SeqCst),
    )
}

fn connected(w: u16, h: u16) -> Client {
    let mut c = Client::new(None);
    c.feed(b"RFB 003.008\n\x01\x01\x00\x00\x00\x00");
    c.feed(&server::server_init(w, h, &PixelFormat::RGB32, b"t"));
    assert_eq!(c.next_event(), Ok(Some(Event::Connected)));
    assert_eq!(c.next_event(), Ok(None));
    c.take_output();
    c
}

/// Builds a genuine zlib stream representing a large payload by encoding a
/// repeating 17-colour raw pattern through `ZrleEncoder`.
fn make_zlib_bomb_payload(w: usize, h: usize) -> Vec<u8> {
    let mut src = Vec::with_capacity(w * h);
    for y in 0..h {
        for x in 0..w {
            // 17 repeating colours force raw ZRLE tiles that zlib crushes hard.
            let idx = (x + y * 3) % 17;
            src.push((idx as u32) * 0x0F_05_03);
        }
    }
    let mut enc = ZrleEncoder::new();
    let mut framed = Vec::new();
    enc.encode(&src, w, 0, 0, w, h, &mut framed);
    // Strip the 4-byte big-endian length prefix.
    framed[4..].to_vec()
}

/// Builds a representative 1920x1080 desktop image mixing solid, packed-palette
/// (2, 3, 4, 5, 16 colours), raw (>16 colours), and non-64-aligned edge tiles.
fn make_1080p_desktop() -> Vec<u32> {
    let (w, h) = (1920usize, 1080usize);
    let mut src = vec![0x001E_222Au32; w * h];
    for y in 0..h {
        let ty = y / 64;
        for x in 0..w {
            let tx = x / 64;
            let p = match (tx + ty * 3) % 7 {
                // Solid tiles (~14%)
                0 => 0x0024_2933,
                // 2-colour packed palette (text-like stripes)
                1 => if (x + y) % 5 == 0 { 0x00E5_E9F0 } else { 0x002E_3440 },
                // 4-colour packed palette (UI chrome)
                2 => [0x002E_3440, 0x003B_4252, 0x0088_C0D0, 0x00EC_EFF4][(x / 4 + y / 4) & 3],
                // 3-colour packed palette
                3 => [0x0010_1418, 0x004C_566A, 0x00BF_616A][(x / 3 + y) % 3],
                // 5-colour packed palette
                4 => [0x002E_3440, 0x0043_4C5E, 0x0081_A1C1, 0x00A3_BE8C, 0x00EB_CB8B][(x + y) % 5],
                // 16-colour packed palette (syntax-highlighted editor / icons)
                5 => (((x / 2 + y / 2) & 15) as u32) * 0x0011_0E_09,
                // Raw (>16 colours: gradient / media viewport)
                _ => ((((x * 3) & 0xFF) << 16) | (((y * 5) & 0xFF) << 8) | (((x ^ y) * 7) & 0xFF)) as u32,
            };
            src[y * w + x] = p;
        }
    }
    src
}

fn rgba_from_rgb32(src: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(src.len() * 4);
    for &p in src {
        out.push(((p >> 16) & 0xFF) as u8);
        out.push(((p >> 8) & 0xFF) as u8);
        out.push((p & 0xFF) as u8);
        out.push(0xFF);
    }
    out
}

fn stored_zlib(first: bool, data: &[u8]) -> Vec<u8> {
    let mut out = if first { vec![0x78, 0x01] } else { Vec::new() };
    let mut pos = 0;
    while pos < data.len() {
        let take = (data.len() - pos).min(65535);
        let n = take as u16;
        out.push(0);
        out.extend_from_slice(&n.to_le_bytes());
        out.extend_from_slice(&(!n).to_le_bytes());
        out.extend_from_slice(&data[pos..pos + take]);
        pos += take;
    }
    out
}

fn push_cpixel(out: &mut Vec<u8>, c: u32) {
    out.extend_from_slice(&c.to_le_bytes()[..3]);
}

fn push_run_len(out: &mut Vec<u8>, len: usize) {
    let mut rem = len - 1;
    while rem >= 255 {
        out.push(255);
        rem -= 255;
    }
    out.push(rem as u8);
}

#[test]
fn tiny_rect_zlib_bomb_rejected_at_exact_bound() {
    // ~1.5 MiB decompressed raw ZRLE packed into a tiny zlib stream, sent inside a 1x1 rect.
    let bomb = make_zlib_bomb_payload(512, 1024);
    assert!(bomb.len() < 128 * 1024, "expected strong compression, got {} bytes", bomb.len());

    let mut c = connected(16, 16);
    let mut m = server::update_header(1).to_vec();
    m.extend_from_slice(&server::rect_header(0, 0, 1, 1, encoding::ZRLE));
    m.extend_from_slice(&(bomb.len() as u32).to_be_bytes());
    m.extend_from_slice(&bomb);
    c.feed(&m);

    // Must fail inside inflate_all (not after inflating megabytes and reaching zrle::decode).
    assert_eq!(c.next_event(), Err(Error::Protocol("ZRLE zlib stream")));
}

#[test]
fn tiny_rect_zlib_exact_limit_boundary() {
    // Valid worst-case 1x1 tile: 127-colour palette RLE (1 + 127*3 + 2 = 384 bytes).
    let mut exact = Vec::with_capacity(384);
    exact.push(255); // palette RLE, 127 colours
    for i in 0..127u32 {
        push_cpixel(&mut exact, i * 0x01_02_03);
    }
    exact.push(0x80 | 5); // index 5 with run flag
    exact.push(0); // run length = 1
    assert_eq!(exact.len(), 384);

    let z_ok = stored_zlib(true, &exact);
    let mut c = connected(4, 4);
    let mut m = server::update_header(1).to_vec();
    m.extend_from_slice(&server::rect_header(1, 2, 1, 1, encoding::ZRLE));
    m.extend_from_slice(&(z_ok.len() as u32).to_be_bytes());
    m.extend_from_slice(&z_ok);
    c.feed(&m);
    assert_eq!(
        c.next_event(),
        Ok(Some(Event::Updated {
            area: Some(sex_rfb::Rect { x: 1, y: 2, w: 1, h: 1 }),
            rects: 1,
        }))
    );
    assert_eq!(c.fb.pixels[2 * 4 + 1], 5 * 0x01_02_03);

    // 385 bytes (1 byte past the RFC 6143 1x1 maximum) must fail in inflate_all.
    let mut over = exact;
    over.push(0);
    let z_over = stored_zlib(true, &over);
    let mut c2 = connected(4, 4);
    let mut m2 = server::update_header(1).to_vec();
    m2.extend_from_slice(&server::rect_header(0, 0, 1, 1, encoding::ZRLE));
    m2.extend_from_slice(&(z_over.len() as u32).to_be_bytes());
    m2.extend_from_slice(&z_over);
    c2.feed(&m2);
    assert_eq!(c2.next_event(), Err(Error::Protocol("ZRLE zlib stream")));
}

#[test]
fn cursor_and_raw_reject_oversize_and_u32_overflow() {
    // CURSOR with w=32768, h=32768 (w*h*4 == 2^32, wraps to 0 on 32-bit usize).
    let mut c = connected(16, 16);
    let mut m = server::update_header(1).to_vec();
    m.extend_from_slice(&server::rect_header(0, 0, 32768, 32768, encoding::CURSOR));
    c.feed(&m);
    assert_eq!(c.next_event(), Err(Error::TooLarge));

    // CURSOR just above MAX_SIDE (4096).
    let mut c = connected(16, 16);
    let mut m = server::update_header(1).to_vec();
    m.extend_from_slice(&server::rect_header(0, 0, 4097, 1, encoding::CURSOR));
    c.feed(&m);
    assert_eq!(c.next_event(), Err(Error::TooLarge));

    // RAW with w=32768, h=32768 and zero payload bytes must reject immediately.
    let mut c = connected(16, 16);
    let mut m = server::update_header(1).to_vec();
    m.extend_from_slice(&server::rect_header(0, 0, 32768, 32768, encoding::RAW));
    c.feed(&m);
    assert_eq!(
        c.next_event(),
        Err(Error::Protocol("rectangle outside the framebuffer"))
    );

    // Out-of-bounds RRE with huge subrect count must reject immediately.
    let mut c = connected(16, 16);
    let mut m = server::update_header(1).to_vec();
    m.extend_from_slice(&server::rect_header(15, 15, 4, 4, encoding::RRE));
    m.extend_from_slice(&u32::MAX.to_be_bytes());
    m.extend_from_slice(&[0; 4]);
    c.feed(&m);
    assert_eq!(
        c.next_event(),
        Err(Error::Protocol("rectangle outside the framebuffer"))
    );

    // Out-of-bounds ZRLE with huge length must reject immediately.
    let mut c = connected(16, 16);
    let mut m = server::update_header(1).to_vec();
    m.extend_from_slice(&server::rect_header(15, 15, 4, 4, encoding::ZRLE));
    m.extend_from_slice(&u32::MAX.to_be_bytes());
    c.feed(&m);
    assert_eq!(
        c.next_event(),
        Err(Error::Protocol("rectangle outside the framebuffer"))
    );
}

#[test]
fn sxrd_forged_tile_count_and_rle_caps() {
    // 20-byte header claiming 65,535 tiles on a 16x16 frame (1x1 grid = max 1 tile).
    let hdr = DamageFrameHeader {
        magic: DISPLAY_MAGIC,
        version: DISPLAY_VERSION,
        flags: DISPLAY_FLAG_KEYFRAME,
        tile_size: TileSize::Tile16,
        frame_width: 16,
        frame_height: 16,
        frame_seq: 1,
        tile_count: u16::MAX,
        quality_level: 100,
        reserved: 0,
    };
    let mut wire = [0u8; DAMAGE_HEADER_LEN];
    hdr.encode(&mut wire).unwrap();

    let mut rgba = vec![0u8; 16 * 16 * 4];
    assert_eq!(
        sxrd::decode_damage_frame(&wire, &mut rgba, 16, 16),
        Err(SxrdError::TileOutOfBounds)
    );
    assert_eq!(
        sxrd::probe_raw_sxrd_frame_len(&wire),
        Err(SxrdError::TileOutOfBounds)
    );

    // Valid grid count (2 tiles on 32x16), but truncated wire (0 tile bytes).
    let hdr2 = DamageFrameHeader {
        tile_count: 2,
        frame_width: 32,
        ..hdr
    };
    hdr2.encode(&mut wire).unwrap();
    let mut rgba2 = vec![0u8; 32 * 16 * 4];
    assert_eq!(
        sxrd::decode_damage_frame(&wire, &mut rgba2, 32, 16),
        Err(SxrdError::Truncated)
    );

    // Forged expected_pixels on rle_decode_rgba must not panic or allocate huge memory.
    let mut out = Vec::new();
    assert_eq!(
        sxrd::rle_decode_rgba(&[0x80, 1, 2, 3, 4], usize::MAX / 4, &mut out),
        Err(SxrdError::FrameTooLarge(usize::MAX - 3))
    );
    assert_eq!(
        sxrd::rle_decode_rgba(&[0x80, 1, 2, 3, 4], 1_000_000, &mut out),
        Err(SxrdError::CorruptRleStream)
    );
}

#[test]
fn zrle_roundtrip_all_subencodings_and_edge_tiles() {
    // 1. Solid, packed-palette (2, 3, 4, 5, 16 colours), and raw (17+ colours)
    //    across non-64-aligned dimensions (193x131, 65x65, 63x63, 1x1).
    for (w, h) in [(193usize, 131usize), (65, 65), (63, 63), (1, 1), (130, 70)] {
        let mut src = vec![0u32; w * h];
        for y in 0..h {
            for x in 0..w {
                let block = (x / 64) + (y / 64) * 4;
                src[y * w + x] = match block % 7 {
                    0 => 0x0012_3456, // solid
                    1 => [0x00AA_0011, 0x0000_BB22][(x * 3 + y) & 1], // 2 colours
                    2 => [0x01, 0x02_00, 0x03_00_00][(x + y) % 3], // 3 colours
                    3 => [0x11, 0x22, 0x33, 0x44][(x ^ y) & 3], // 4 colours
                    4 => [0x10, 0x20, 0x30, 0x40, 0x50][(x + y * 2) % 5], // 5 colours
                    5 => (((x + y * 3) & 15) as u32) * 0x01_02_03, // 16 colours
                    _ => ((x * 13 + y * 29) as u32) * 0x01_03_05 & 0x00FF_FFFF, // raw
                };
            }
        }
        let mut enc = ZrleEncoder::new();
        let mut c = connected(w as u16, h as u16);
        let mut m = server::update_header(1).to_vec();
        m.extend_from_slice(&server::rect_header(0, 0, w as u16, h as u16, encoding::ZRLE));
        enc.encode(&src, w, 0, 0, w, h, &mut m);
        c.feed(&m);
        assert_eq!(
            c.next_event(),
            Ok(Some(Event::Updated {
                area: Some(sex_rfb::Rect { x: 0, y: 0, w: w as u16, h: h as u16 }),
                rects: 1,
            }))
        );
        assert_eq!(c.fb.pixels, src, "ZRLE mismatch for {}x{}", w, h);
    }

    // 2. Plain RLE (subencoding 128) including multi-row runs and >255 runs.
    let (w, h) = (67usize, 65usize);
    let mut want = vec![0u32; w * h];
    let mut tile_bytes = Vec::new();
    for ty in (0..h).step_by(64) {
        let th = 64.min(h - ty);
        for tx in (0..w).step_by(64) {
            let tw = 64.min(w - tx);
            let total = tw * th;
            tile_bytes.push(128);
            let mut i = 0;
            let mut run_id = 0u32;
            while i < total {
                let len = (if run_id % 3 == 0 { 300 } else { 17 + (run_id as usize * 7) % 90 }).min(total - i);
                let col = (run_id.wrapping_mul(0x13_57_9B)) & 0x00FF_FFFF;
                push_cpixel(&mut tile_bytes, col);
                push_run_len(&mut tile_bytes, len);
                for k in i..i + len {
                    want[(ty + k / tw) * w + tx + (k % tw)] = col;
                }
                i += len;
                run_id += 1;
            }
        }
    }
    let z = stored_zlib(true, &tile_bytes);
    let mut c = connected(w as u16, h as u16);
    let mut m = server::update_header(1).to_vec();
    m.extend_from_slice(&server::rect_header(0, 0, w as u16, h as u16, encoding::ZRLE));
    m.extend_from_slice(&(z.len() as u32).to_be_bytes());
    m.extend_from_slice(&z);
    c.feed(&m);
    assert!(c.next_event().unwrap().is_some());
    assert_eq!(c.fb.pixels, want, "plain RLE mismatch");

    // 3. Palette RLE (subencoding 255 = 127 colours) with single-pixel & >255 runs.
    let mut want_prle = vec![0u32; w * h];
    let mut prle_bytes = Vec::new();
    let mut pal = [0u32; 127];
    for (idx, p) in pal.iter_mut().enumerate() {
        *p = ((idx as u32) * 0x02_05_07) & 0x00FF_FFFF;
    }
    for ty in (0..h).step_by(64) {
        let th = 64.min(h - ty);
        for tx in (0..w).step_by(64) {
            let tw = 64.min(w - tx);
            let total = tw * th;
            prle_bytes.push(255);
            for &col in &pal {
                push_cpixel(&mut prle_bytes, col);
            }
            let mut i = 0;
            let mut step = 0usize;
            while i < total {
                let pal_idx = step % 127;
                let len = if step % 4 == 0 {
                    1
                } else if step % 4 == 1 {
                    270.min(total - i)
                } else {
                    19.min(total - i)
                };
                if len == 1 {
                    prle_bytes.push(pal_idx as u8);
                } else {
                    prle_bytes.push(0x80 | (pal_idx as u8));
                    push_run_len(&mut prle_bytes, len);
                }
                for k in i..i + len {
                    want_prle[(ty + k / tw) * w + tx + (k % tw)] = pal[pal_idx];
                }
                i += len;
                step += 1;
            }
        }
    }
    let z2 = stored_zlib(true, &prle_bytes);
    let mut c2 = connected(w as u16, h as u16);
    let mut m2 = server::update_header(1).to_vec();
    m2.extend_from_slice(&server::rect_header(0, 0, w as u16, h as u16, encoding::ZRLE));
    m2.extend_from_slice(&(z2.len() as u32).to_be_bytes());
    m2.extend_from_slice(&z2);
    c2.feed(&m2);
    assert!(c2.next_event().unwrap().is_some());
    assert_eq!(c2.fb.pixels, want_prle, "palette RLE mismatch");
}

#[test]
fn zrle_corrupt_and_truncated_streams_rejected() {
    let cases: &[(&str, &[u8])] = &[
        ("empty", &[]),
        ("invalid_sub_17", &[17]),
        ("invalid_sub_129", &[129]),
        ("truncated_solid", &[1, 0x11, 0x22]),
        ("truncated_raw", &[0, 0x11, 0x22, 0x33, 0x44]),
        ("packed_oob_index", &[3, 0, 0, 0, 1, 0, 0, 2, 0, 0, 0b11_00_00_00]),
        ("prle_oob_index", &[130, 0, 0, 0, 1, 0, 0, 2]),
        ("plain_rle_overflow", &[128, 1, 2, 3, 20]),
        ("trailing_byte", &[1, 0x11, 0x22, 0x33, 0x00]),
    ];
    for (name, tile) in cases {
        let z = stored_zlib(true, tile);
        let mut c = connected(2, 2);
        let mut m = server::update_header(1).to_vec();
        m.extend_from_slice(&server::rect_header(0, 0, 2, 2, encoding::ZRLE));
        m.extend_from_slice(&(z.len() as u32).to_be_bytes());
        m.extend_from_slice(&z);
        c.feed(&m);
        assert!(c.next_event().is_err(), "expected error for case {}", name);
    }

    // Corrupt zlib header.
    let mut c = connected(2, 2);
    let mut m = server::update_header(1).to_vec();
    m.extend_from_slice(&server::rect_header(0, 0, 2, 2, encoding::ZRLE));
    let bad_z = [0x00u8, 0x00, 0xFF, 0xFF];
    m.extend_from_slice(&(bad_z.len() as u32).to_be_bytes());
    m.extend_from_slice(&bad_z);
    c.feed(&m);
    assert_eq!(c.next_event(), Err(Error::Protocol("ZRLE zlib stream")));
}

#[test]
fn zlib_fdict_need_dict_rejected() {
    // Valid RFC 1950 zlib header with FDICT=1 (0x78*256 + 0x20 == 31*992) + 4-byte DICTID.
    let fdict_z = [0x78u8, 0x20, 0x00, 0x00, 0x00, 0x01, 0x00];
    let mut c = connected(2, 2);
    let mut m = server::update_header(1).to_vec();
    m.extend_from_slice(&server::rect_header(0, 0, 2, 2, encoding::ZRLE));
    m.extend_from_slice(&(fdict_z.len() as u32).to_be_bytes());
    m.extend_from_slice(&fdict_z);
    c.feed(&m);
    assert_eq!(c.next_event(), Err(Error::Protocol("ZRLE zlib stream")));
}

#[test]
fn sxrd_decode_is_atomic_on_corrupt_second_tile_and_trailing_bytes() {
    let (w, h) = (32u16, 16u16);
    let base = vec![0x22u8; (w as usize) * (h as usize) * 4];
    let key = sxrd::encode_damage_frame(None, &base, w, h, TileSize::Tile16, 1, 100).unwrap();

    let mut next = base.clone();
    // Dirty both tile (0, 0) and tile (1, 0).
    next[0..4].copy_from_slice(&[0xEE, 0x11, 0x22, 0xFF]);
    next[16 * 4..16 * 4 + 4].copy_from_slice(&[0x11, 0xAA, 0xBB, 0xFF]);
    let delta = sxrd::encode_damage_frame(Some(&base), &next, w, h, TileSize::Tile16, 2, 100).unwrap();

    let mut rgba = vec![0u8; base.len()];
    let mut fb = sex_rfb::Framebuffer::new(w as usize, h as usize);
    let mut scratch = Vec::new();
    sxrd::decode_damage_frame_with_blit(&key, &mut rgba, Some(&mut fb), w, h, &mut scratch).unwrap();
    let rgba_before = rgba.clone();
    let fb_before = fb.pixels.clone();

    // Case 1: valid tile 0 followed by corrupt RLE payload in tile 1.
    let mut corrupt = delta.clone();
    let tile0_len = u32::from_le_bytes(corrupt[24..28].try_into().unwrap()) as usize;
    let tile1_payload = DAMAGE_HEADER_LEN + 8 + tile0_len + 8;
    corrupt[tile1_payload] = 0x7F; // literal of 128 pixels (needs 512B inside small tile payload)
    assert!(sxrd::decode_damage_frame_with_blit(
        &corrupt,
        &mut rgba,
        Some(&mut fb),
        w,
        h,
        &mut scratch
    )
    .is_err());
    assert_eq!(rgba, rgba_before);
    assert_eq!(fb.pixels, fb_before);

    // Case 2: valid tiles followed by an unexpected trailing byte.
    let mut trailing = delta;
    trailing.push(0x00);
    assert_eq!(
        sxrd::decode_damage_frame_with_blit(
            &trailing,
            &mut rgba,
            Some(&mut fb),
            w,
            h,
            &mut scratch
        ),
        Err(SxrdError::CorruptRleStream)
    );
    assert_eq!(rgba, rgba_before);
    assert_eq!(fb.pixels, fb_before);
}

#[test]
#[ignore]
fn bench_release_baselines() {
    let (w, h) = (1920usize, 1080usize);
    let desktop = make_1080p_desktop();
    let rgba = rgba_from_rgb32(&desktop);

    // 1. ZRLE raw tile encode (zero-alloc target) + alloc count.
    let mut tiles = Vec::with_capacity(w * h * 3);
    // Warmup
    tiles.clear();
    server::zrle_tiles(black_box(&desktop), w, 0, 0, w, h, &mut tiles);
    reset_alloc_counters();
    tiles.clear();
    let iters_zrle = 25u32;
    let t0 = Instant::now();
    for _ in 0..iters_zrle {
        tiles.clear();
        server::zrle_tiles(black_box(&desktop), w, 0, 0, w, h, &mut tiles);
        black_box(&tiles);
    }
    let dt_zrle_enc = t0.elapsed();
    let (enc_allocs, enc_bytes) = read_alloc_counters();

    // 2. Full ZRLE encode (with zlib) + decode on 1920x1080 desktop.
    let mut enc = ZrleEncoder::new();
    let mut wire = Vec::new();
    wire.extend_from_slice(&server::update_header(1));
    wire.extend_from_slice(&server::rect_header(0, 0, w as u16, h as u16, encoding::ZRLE));
    enc.encode(&desktop, w, 0, 0, w, h, &mut wire);

    let mut zrle_frames = Vec::new();
    for _ in 0..10 {
        let mut frame = Vec::new();
        frame.extend_from_slice(&server::update_header(1));
        frame.extend_from_slice(&server::rect_header(0, 0, w as u16, h as u16, encoding::ZRLE));
        enc.encode(&desktop, w, 0, 0, w, h, &mut frame);
        zrle_frames.push(frame);
    }
    // Warmup decode
    let mut c = connected(w as u16, h as u16);
    c.feed(&wire);
    assert!(c.next_event().unwrap().is_some());
    assert_eq!(c.fb.pixels, desktop);

    let t1 = Instant::now();
    for frame in &zrle_frames {
        c.feed(black_box(frame));
        while let Some(ev) = c.next_event().unwrap() {
            black_box(ev);
        }
    }
    let dt_zrle_dec = t1.elapsed();

    // 3. Pipelined Client::next_event burst (4000 bells + 200 small RAW rects in one feed).
    let mut rfb_burst = Vec::new();
    for _ in 0..4000 {
        rfb_burst.push(2u8); // Bell
    }
    for i in 0..200u16 {
        rfb_burst.extend_from_slice(&server::update_header(1));
        rfb_burst.extend_from_slice(&server::rect_header(i % 64, i / 64, 4, 4, encoding::RAW));
        rfb_burst.extend_from_slice(&[0x33u8; 4 * 4 * 4]);
    }
    let mut cb = connected(256, 256);
    cb.feed(&rfb_burst);
    while let Some(ev) = cb.next_event().unwrap() {
        black_box(ev);
    }
    let iters_burst = 10u32;
    let t2 = Instant::now();
    for _ in 0..iters_burst {
        cb.feed(black_box(&rfb_burst));
        while let Some(ev) = cb.next_event().unwrap() {
            black_box(ev);
        }
    }
    let dt_rfb_burst = t2.elapsed();

    // 4. SXRD 1080p keyframe + delta-XOR decode_damage_frame_with_blit.
    let key_sxrd = sxrd::encode_damage_frame(None, &rgba, w as u16, h as u16, TileSize::Tile32, 1, 100).unwrap();
    let mut rgba2 = rgba.clone();
    for y in 0..h {
        if y % 3 == 0 {
            let off = (y * w + (y % 1200)) * 4;
            rgba2[off] ^= 0xFF;
            rgba2[off + 1] ^= 0x55;
        }
    }
    let delta_sxrd = sxrd::encode_damage_frame(Some(&rgba), &rgba2, w as u16, h as u16, TileSize::Tile32, 2, 100).unwrap();
    let mut dst_rgba = vec![0u8; rgba.len()];
    let mut fb = sex_rfb::Framebuffer::new(w, h);
    let mut scratch = Vec::new();
    // Warmup
    sxrd::decode_damage_frame_with_blit(&key_sxrd, &mut dst_rgba, Some(&mut fb), w as u16, h as u16, &mut scratch).unwrap();
    let iters_sxrd = 30u32;
    let t3 = Instant::now();
    for _ in 0..iters_sxrd {
        let dec = sxrd::decode_damage_frame_with_blit(
            black_box(&key_sxrd),
            &mut dst_rgba,
            Some(&mut fb),
            w as u16,
            h as u16,
            &mut scratch,
        )
        .unwrap();
        black_box(dec);
    }
    let dt_sxrd_key = t3.elapsed();

    let t4 = Instant::now();
    for _ in 0..iters_sxrd {
        let dec = sxrd::decode_damage_frame_with_blit(
            black_box(&delta_sxrd),
            &mut dst_rgba,
            Some(&mut fb),
            w as u16,
            h as u16,
            &mut scratch,
        )
        .unwrap();
        black_box(dec);
    }
    let dt_sxrd_delta = t4.elapsed();

    // 5. Pipelined SxrdClient::next_event burst (500 small raw SXRD frames in one feed).
    let small_f0 = vec![0x42u8; 32 * 32 * 4];
    let small_key = sxrd::encode_damage_frame(None, &small_f0, 32, 32, TileSize::Tile32, 1, 100).unwrap();
    let mut small_f1 = small_f0.clone();
    small_f1[0] = 0x99;
    let small_delta = sxrd::encode_damage_frame(Some(&small_f0), &small_f1, 32, 32, TileSize::Tile32, 2, 100).unwrap();
    let mut sxrd_burst = Vec::new();
    sxrd_burst.extend_from_slice(&small_key);
    for seq in 2..=500u32 {
        let mut frame = small_delta.clone();
        frame[12..16].copy_from_slice(&seq.to_le_bytes());
        sxrd_burst.extend_from_slice(&frame);
    }
    let mut sc = SxrdClient::new(SxrdFraming::Raw);
    sc.feed(&sxrd_burst);
    while let Some(ev) = sc.next_event().unwrap() {
        black_box(ev);
    }
    let iters_sburst = 10u32;
    let t5 = Instant::now();
    for _ in 0..iters_sburst {
        sc.feed(black_box(&sxrd_burst));
        while let Some(ev) = sc.next_event().unwrap() {
            black_box(ev);
        }
    }
    let dt_sxrd_burst = t5.elapsed();
    let _ = SxrdEvent::Connected { width: 0, height: 0 };

    println!("=== AMOK19-S14 BENCH (Apple M5 arm64 --release) ===");
    println!(
        "zrle_tiles_encode_1080p: {:.3} ms/frame | allocs={}/frame | alloc_bytes={}/frame | out_bytes={} | fnv1a64={:#018x}",
        dt_zrle_enc.as_secs_f64() * 1000.0 / iters_zrle as f64,
        enc_allocs as f64 / iters_zrle as f64,
        enc_bytes as f64 / iters_zrle as f64,
        tiles.len(),
        sxrd::fnv1a64(&tiles)
    );
    println!(
        "zrle_client_decode_1080p: {:.3} ms/frame (10 frames, wire0={} bytes)",
        dt_zrle_dec.as_secs_f64() * 1000.0 / zrle_frames.len() as f64,
        wire.len()
    );
    println!(
        "rfb_client_burst_4200msgs: {:.3} ms/burst",
        dt_rfb_burst.as_secs_f64() * 1000.0 / iters_burst as f64
    );
    println!(
        "sxrd_decode_blit_1080p_key: {:.3} ms/frame",
        dt_sxrd_key.as_secs_f64() * 1000.0 / iters_sxrd as f64
    );
    println!(
        "sxrd_decode_blit_1080p_delta: {:.3} ms/frame",
        dt_sxrd_delta.as_secs_f64() * 1000.0 / iters_sxrd as f64
    );
    println!(
        "sxrd_client_burst_500frames: {:.3} ms/burst",
        dt_sxrd_burst.as_secs_f64() * 1000.0 / iters_sburst as f64
    );
}
