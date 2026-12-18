// SPDX-License-Identifier: GPL-3.0-only
//! Byte-exact tests for both directions.
use crate::client::{Client, Event};
use crate::server::{self, ClientMessage, ZrleEncoder};
use crate::*;
use alloc::vec;
use alloc::vec::Vec;

/// ServerInit for a `w` by `h` screen called "t".
fn init(w: u16, h: u16) -> Vec<u8> { server::server_init(w, h, &PixelFormat::RGB32, b"t") }

/// A client past the handshake (None security, 3.8), its output cleared.
fn connected(w: u16, h: u16) -> Client {
    let mut c = Client::new(None);
    c.feed(b"RFB 003.008\n\x01\x01\x00\x00\x00\x00");
    c.feed(&init(w, h));
    assert_eq!(c.next_event(), Ok(Some(Event::Connected)));
    assert_eq!(c.next_event(), Ok(None));
    c.take_output();
    c
}

fn events(c: &mut Client) -> Vec<Event> {
    let mut out = Vec::new();
    while let Some(e) = c.next_event().unwrap() { out.push(e); }
    out
}

fn px(c: u32) -> [u8; 4] { c.to_le_bytes() }

#[test]
fn des_fips_vector() {
    // The classic worked example (key 133457799BBCDFF1).
    let out = des::encrypt_block([0x13, 0x34, 0x57, 0x79, 0x9B, 0xBC, 0xDF, 0xF1], [0x01, 0x23, 0x45, 0x67, 0x89, 0xAB, 0xCD, 0xEF]);
    assert_eq!(out, [0x85, 0xE8, 0x13, 0x54, 0x0F, 0x0A, 0xB4, 0x05]);
}

#[test]
fn des_zero_key_vector() {
    // DES with an all-zero key on zero plaintext: 8CA64DE9C1B123A7.
    assert_eq!(des::encrypt_block([0; 8], [0; 8]), [0x8C, 0xA6, 0x4D, 0xE9, 0xC1, 0xB1, 0x23, 0xA7]);
}

#[test]
fn vnc_response_reverses_key_bits() {
    let challenge = [0u8; 16];
    // An empty password is the all-zero key, so each half is DES(0, 0).
    let r = des::vnc_response(b"", &challenge);
    assert_eq!(&r[..8], &[0x8C, 0xA6, 0x4D, 0xE9, 0xC1, 0xB1, 0x23, 0xA7]);
    assert_eq!(&r[..8], &r[8..]);
    // Bits reversed: 0x80 -> 0x01 per byte; passwords longer than 8 bytes are cut.
    let key: Vec<u8> = b"password".iter().map(|b| b.reverse_bits()).collect();
    let mut c = [0u8; 16];
    for (i, b) in c.iter_mut().enumerate() { *b = i as u8; }
    let want = [des::encrypt_block(key.clone().try_into().unwrap(), c[..8].try_into().unwrap()), des::encrypt_block(key.try_into().unwrap(), c[8..].try_into().unwrap())].concat();
    assert_eq!(des::vnc_response(b"password-and-more", &c).to_vec(), want);
}

#[test]
fn handshake_none_38_bytes() {
    let mut c = Client::new(None);
    c.feed(b"RFB 003.008\n");
    assert_eq!(c.next_event(), Ok(None));
    assert_eq!(c.take_output(), b"RFB 003.008\n");
    c.feed(&[2, 2, 1]); // offers VNC auth and None; no password: None
    assert_eq!(c.next_event(), Ok(None));
    assert_eq!(c.take_output(), [1]);
    c.feed(&[0, 0, 0, 0]);
    assert_eq!(c.next_event(), Ok(None));
    assert_eq!(c.take_output(), [1]); // ClientInit, shared
    c.feed(&init(640, 480));
    assert_eq!(c.next_event(), Ok(Some(Event::Connected)));
    assert_eq!((c.fb.width, c.fb.height, &c.name[..]), (640, 480, &b"t"[..]));
    let want: Vec<u8> = [
        &[0u8, 0, 0, 0, 32, 24, 0, 1, 0, 255, 0, 255, 0, 255, 16, 8, 0, 0, 0, 0][..],
        &[2, 0, 0, 7, 0, 0, 0, 1, 0, 0, 0, 16, 0, 0, 0, 5, 0, 0, 0, 2, 0, 0, 0, 0, 0xFF, 0xFF, 0xFF, 0x11, 0xFF, 0xFF, 0xFF, 0x21],
        &[3, 0, 0, 0, 0, 0, 2, 0x80, 1, 0xE0],
    ].concat();
    assert_eq!(c.take_output(), want);
}

#[test]
fn handshake_vnc_auth() {
    let mut c = Client::new(Some(b"secret"));
    c.feed(b"RFB 003.008\n\x02\x01\x02");
    c.next_event().unwrap();
    assert_eq!(c.take_output(), b"RFB 003.008\n\x02");
    let challenge = [7u8; 16];
    c.feed(&challenge);
    c.next_event().unwrap();
    // Golden from OpenSSL: `openssl enc -des-ecb -nopad -K cea6c64ea62e0000` (the
    // bit-reversed "secret") over sixteen 0x07 bytes.
    let golden = [0x02, 0xB0, 0x48, 0xD0, 0x34, 0x8E, 0x64, 0x76, 0x02, 0xB0, 0x48, 0xD0, 0x34, 0x8E, 0x64, 0x76];
    assert_eq!(des::vnc_response(b"secret", &challenge), golden);
    assert_eq!(c.take_output(), golden);
    c.feed(&server::security_result(Some(b"bad")));
    assert_eq!(c.next_event(), Err(Error::AuthFailed(b"bad".to_vec())));
}

#[test]
fn handshake_33_and_refusals() {
    let mut c = Client::new(None);
    c.feed(b"RFB 003.003\n\x00\x00\x00\x01");
    c.feed(&init(4, 4));
    assert_eq!(c.next_event(), Ok(Some(Event::Connected)));
    assert!(c.take_output().starts_with(b"RFB 003.003\n\x01"));
    let mut c = Client::new(None);
    c.feed(b"RFB 003.008\n\x00\x00\x00\x00\x02no");
    assert_eq!(c.next_event(), Err(Error::Refused(b"no".to_vec())));
    let mut c = Client::new(None);
    c.feed(b"RFB 003.008\n\x01\x02");
    assert_eq!(c.next_event(), Err(Error::NeedPassword));
    let mut c = Client::new(None);
    c.feed(b"RFB 004.000\n");
    assert!(c.next_event().is_err());
    let mut c = Client::new(None);
    c.feed(&server::server_init(5000, 5, &PixelFormat::RGB32, b""));
    let mut c2 = Client::new(None);
    c2.feed(b"RFB 003.008\n\x01\x01\x00\x00\x00\x00");
    c2.feed(&server::server_init(5000, 5, &PixelFormat::RGB32, b""));
    assert_eq!(c2.next_event(), Err(Error::TooLarge));
    let _ = c.next_event();
}

#[test]
fn raw_rect() {
    let mut c = connected(4, 2);
    let mut m = server::update_header(1).to_vec();
    m.extend_from_slice(&server::rect_header(1, 0, 2, 2, encoding::RAW));
    for p in [0x112233, 0x445566, 0x778899, 0xAABBCC] { m.extend_from_slice(&px(p)); }
    c.feed(&m);
    assert_eq!(events(&mut c), [Event::Updated { area: Some(Rect { x: 1, y: 0, w: 2, h: 2 }), rects: 1 }]);
    assert_eq!(c.fb.pixels, [0, 0x112233, 0x445566, 0, 0, 0x778899, 0xAABBCC, 0]);
    assert_eq!(c.updates, 1);
}

#[test]
fn copy_rect_overlapping() {
    let mut c = connected(4, 1);
    c.fb.pixels = vec![1, 2, 3, 4];
    let mut m = server::update_header(1).to_vec();
    m.extend_from_slice(&server::rect_header(1, 0, 3, 1, encoding::COPY_RECT));
    m.extend_from_slice(&[0, 0, 0, 0]);
    c.feed(&m);
    events(&mut c);
    assert_eq!(c.fb.pixels, [1, 1, 2, 3]);
}

#[test]
fn rre_rect() {
    let mut c = connected(3, 3);
    let mut m = server::update_header(1).to_vec();
    m.extend_from_slice(&server::rect_header(0, 0, 3, 3, encoding::RRE));
    m.extend_from_slice(&[0, 0, 0, 1]);
    m.extend_from_slice(&px(0x0000FF));
    m.extend_from_slice(&px(0xFF0000));
    m.extend_from_slice(&[0, 1, 0, 1, 0, 1, 0, 1]);
    c.feed(&m);
    events(&mut c);
    assert_eq!(c.fb.pixels, [0xFF, 0xFF, 0xFF, 0xFF, 0xFF0000, 0xFF, 0xFF, 0xFF, 0xFF]);
}

#[test]
fn hextile_rect() {
    // 18x2: two tiles, 16x2 and 2x2.
    let mut c = connected(18, 2);
    let mut m = server::update_header(1).to_vec();
    m.extend_from_slice(&server::rect_header(0, 0, 18, 2, encoding::HEXTILE));
    // Tile 1: background green, foreground red, one subrect (x 1, y 1, 2x1) in foreground.
    m.push(2 | 4 | 8);
    m.extend_from_slice(&px(0x00FF00));
    m.extend_from_slice(&px(0xFF0000));
    m.extend_from_slice(&[1, 0x11, 0x10]);
    // Tile 2: raw.
    m.push(1);
    for p in [1, 2, 3, 4] { m.extend_from_slice(&px(p)); }
    // Byte by byte, to show half-arrived tiles paint nothing and wait.
    for b in &m { c.feed(&[*b]); let _ = c.next_event().unwrap(); }
    let mut want = vec![0x00FF00; 36];
    want[18 + 1] = 0xFF0000;
    want[18 + 2] = 0xFF0000;
    want[16] = 1; want[17] = 2; want[34] = 3; want[35] = 4;
    assert_eq!(c.fb.pixels, want);
    assert_eq!(c.updates, 1);
}

/// zlib bytes with the data in stored blocks: the header on the first, no end.
fn stored(first: bool, data: &[u8]) -> Vec<u8> {
    let mut out = if first { vec![0x78, 0x01] } else { Vec::new() };
    let n = data.len() as u16;
    out.push(0);
    out.extend_from_slice(&n.to_le_bytes());
    out.extend_from_slice(&(!n).to_le_bytes());
    out.extend_from_slice(data);
    out
}

#[test]
fn zrle_hand_made_stream() {
    let mut c = connected(4, 2);
    // Rect 1, 4x2: palette RLE with 2 colours: index 0 run 5, index 1 alone, index 0 run 2.
    let tiles1 = [130u8, 0x00, 0x00, 0xFF, 0x00, 0xFF, 0x00, 0x80, 4, 0x01, 0x80, 1];
    // Rect 2, 1x1 at (3, 1): solid blue-ish (bytes B, G, R).
    let tiles2 = [1u8, 0x30, 0x20, 0x10];
    for (first, rect, tiles) in [(true, (0, 0, 4, 2), &tiles1[..]), (false, (3, 1, 1, 1), &tiles2[..])] {
        let z = stored(first, tiles);
        let mut m = server::update_header(1).to_vec();
        m.extend_from_slice(&server::rect_header(rect.0, rect.1, rect.2, rect.3, encoding::ZRLE));
        m.extend_from_slice(&(z.len() as u32).to_be_bytes());
        m.extend_from_slice(&z);
        c.feed(&m);
        events(&mut c);
    }
    let (r, g) = (0xFF0000, 0x00FF00);
    assert_eq!(c.fb.pixels, [r, r, r, r, r, g, r, 0x102030]);
}

#[test]
fn zrle_packed_palette_and_raw() {
    let mut c = connected(3, 1);
    // Packed palette of 2 (1 bit): 0b010 then raw would be another rect.
    let tiles = [2u8, 1, 0, 0, 2, 0, 0, 0b0100_0000];
    let z = stored(true, &tiles);
    let mut m = server::update_header(1).to_vec();
    m.extend_from_slice(&server::rect_header(0, 0, 3, 1, encoding::ZRLE));
    m.extend_from_slice(&(z.len() as u32).to_be_bytes());
    m.extend_from_slice(&z);
    c.feed(&m);
    events(&mut c);
    assert_eq!(c.fb.pixels, [1, 2, 1]);
}

#[test]
fn pseudo_encodings_bell_and_cut_text() {
    let mut c = connected(2, 2);
    let mut m = server::update_header(2).to_vec();
    m.extend_from_slice(&server::rect_header(0, 0, 3, 1, encoding::DESKTOP_SIZE));
    m.extend_from_slice(&server::rect_header(1, 0, 2, 1, encoding::CURSOR));
    m.extend_from_slice(&px(0xABCDEF));
    m.extend_from_slice(&px(0x123456));
    m.push(0b1000_0000);
    m.push(2);
    m.extend_from_slice(&[3, 0, 0, 0, 0, 0, 0, 2, b'h', b'i']);
    c.feed(&m);
    assert_eq!(events(&mut c), [
        Event::Resized { width: 3, height: 1 },
        Event::Cursor,
        Event::Updated { area: Some(Rect { x: 0, y: 0, w: 3, h: 1 }), rects: 2 },
        Event::Bell,
        Event::CutText(b"hi".to_vec()),
    ]);
    let cur = c.cursor.clone().unwrap();
    assert_eq!((cur.hot_x, cur.hot_y, cur.pixels), (1, 0, vec![0xFFAB_CDEF, 0]));
    assert_eq!(c.fb.pixels.len(), 3);
}

#[test]
fn rejects_bad_rects() {
    let mut c = connected(2, 2);
    let mut m = server::update_header(1).to_vec();
    m.extend_from_slice(&server::rect_header(1, 1, 2, 2, encoding::RAW));
    m.extend_from_slice(&[0; 16]);
    c.feed(&m);
    assert!(c.next_event().is_err());
    let mut c = connected(2, 2);
    let mut m = server::update_header(1).to_vec();
    m.extend_from_slice(&server::rect_header(0, 0, 1, 1, 7));
    c.feed(&m);
    assert_eq!(c.next_event(), Err(Error::Encoding(7)));
}

#[test]
fn client_messages_bytes() {
    let mut c = connected(8, 8);
    c.request_update(true);
    c.tap(keysym::RETURN, true);
    c.pointer(1, 300, 2);
    c.cut_text(b"ok");
    let want: Vec<u8> = [
        &[3u8, 1, 0, 0, 0, 0, 0, 8, 0, 8][..],
        &[4, 1, 0, 0, 0, 0, 0xFF, 0xE3, 4, 1, 0, 0, 0, 0, 0xFF, 0x0D, 4, 0, 0, 0, 0, 0, 0xFF, 0x0D, 4, 0, 0, 0, 0, 0, 0xFF, 0xE3],
        &[5, 1, 1, 44, 0, 2],
        &[6, 0, 0, 0, 0, 0, 0, 2, b'o', b'k'],
    ].concat();
    let out = c.take_output();
    assert_eq!(out, want);
    // And the server half parses them back.
    let mut at = 0;
    let mut got = Vec::new();
    while let Some((m, n)) = server::parse_client_message(&out[at..]).unwrap() { got.push(m); at += n; }
    assert_eq!(at, out.len());
    assert_eq!(got[0], ClientMessage::UpdateRequest { incremental: true, x: 0, y: 0, w: 8, h: 8 });
    assert_eq!(got[2], ClientMessage::Key { down: true, keysym: keysym::RETURN });
    assert_eq!(got[5], ClientMessage::Pointer { buttons: 1, x: 300, y: 2 });
    assert_eq!(got[6], ClientMessage::CutText(b"ok".to_vec()));
    assert_eq!(server::parse_client_message(&out[..3]), Ok(None));
}

#[test]
fn server_handshake_bytes() {
    assert_eq!(server::VERSION, b"RFB 003.008\n");
    assert_eq!(server::security_types(&[1, 2]), [2, 1, 2]);
    assert_eq!(server::security_result(None), [0, 0, 0, 0]);
    assert_eq!(server::security_result(Some(b"x")), [0, 0, 0, 1, 0, 0, 0, 1, b'x']);
    assert_eq!(server::server_init(800, 600, &PixelFormat::RGB32, b"Lurk"), [
        3, 32, 2, 88, 32, 24, 0, 1, 0, 255, 0, 255, 0, 255, 16, 8, 0, 0, 0, 0, 0, 0, 0, 4, b'L', b'u', b'r', b'k',
    ]);
    assert_eq!(server::rect_header(1, 2, 3, 4, encoding::ZRLE), [0, 1, 0, 2, 0, 3, 0, 4, 0, 0, 0, 16]);
    assert_eq!(server::rect_header(0, 0, 0, 0, encoding::DESKTOP_SIZE)[8..], [0xFF, 0xFF, 0xFF, 0x21]);
    let mut raw = Vec::new();
    server::encode_raw(&[0x112233, 0xFF445566, 7, 8], 2, 0, 0, 2, 1, &mut raw);
    assert_eq!(raw, [0x33, 0x22, 0x11, 0, 0x66, 0x55, 0x44, 0]);
    let mut pf = PixelFormat::RGB32.to_bytes();
    assert_eq!(PixelFormat::from_bytes(&pf), PixelFormat::RGB32);
    pf[0] = 16;
    assert_ne!(PixelFormat::from_bytes(&pf), PixelFormat::RGB32);
}

#[test]
fn zrle_tile_bytes() {
    // 3x1, one colour: solid.
    let mut out = Vec::new();
    server::zrle_tiles(&[0x102030; 3], 3, 0, 0, 3, 1, &mut out);
    assert_eq!(out, [1, 0x30, 0x20, 0x10]);
    // 3x2, three colours: packed palette, 2 bits, rows padded to a byte.
    out.clear();
    server::zrle_tiles(&[1, 2, 3, 3, 2, 1], 3, 0, 0, 3, 2, &mut out);
    assert_eq!(out, [3, 1, 0, 0, 2, 0, 0, 3, 0, 0, 0b00_01_10_00, 0b10_01_00_00]);
    // 17 colours: raw cpixels.
    let many: Vec<u32> = (0..17).collect();
    out.clear();
    server::zrle_tiles(&many, 17, 0, 0, 17, 1, &mut out);
    assert_eq!(out.len(), 1 + 17 * 3);
    assert_eq!(&out[..7], [0, 0, 0, 0, 1, 0, 0]);
}

#[test]
fn zrle_server_to_client_roundtrip() {
    // 130x70 crosses tile edges (64) in both directions.
    let (w, h) = (130usize, 70usize);
    let src: Vec<u32> = (0..w * h).map(|i| {
        let (x, y) = (i % w, i / w);
        match (x < 65, y < 35) { (true, true) => 0xFF0000, (false, true) => 0x00FF00, (true, false) => 0x0000FF, _ => ((x * 7 + y * 13) as u32) * 0x010203 & 0xFFFFFF }
    }).collect();
    let mut enc = ZrleEncoder::new();
    let mut c = connected(w as u16, h as u16);
    // Two updates over the same zlib stream: the whole screen, then a corner.
    for (x, y, rw, rh) in [(0, 0, w, h), (100, 50, 30, 20)] {
        let mut m = server::update_header(1).to_vec();
        m.extend_from_slice(&server::rect_header(x as u16, y as u16, rw as u16, rh as u16, encoding::ZRLE));
        enc.encode(&src, w, x, y, rw, rh, &mut m);
        c.feed(&m);
        events(&mut c);
    }
    assert_eq!(c.updates, 2);
    assert_eq!(c.fb.pixels, src);
}

#[test]
fn keysyms() {
    assert_eq!(keysym::from_key(0x1C, Some('\n')), Some(keysym::RETURN));
    assert_eq!(keysym::from_key(0x1E, Some('a')), Some(0x61));
    assert_eq!(keysym::from_key(0x1E, Some('A')), Some(0x41));
    assert_eq!(keysym::from_key(0x1A, Some('ü')), Some(0xFC));
    assert_eq!(keysym::from_key(0x12, Some('€')), Some(0x0100_20AC));
    assert_eq!(keysym::from_key(0x4B, None), Some(keysym::LEFT));
    assert_eq!(keysym::from_key(0x69, None), Some(keysym::LEFT));
    assert_eq!(keysym::from_key(0x3B, None), Some(keysym::F1));
    assert_eq!(keysym::from_key(0x58, None), Some(keysym::F1 + 11));
    assert_eq!(keysym::from_key(0x2A, None), None);
}

// ============================================================================
// Native SXRD (delta-XOR + RLE) & SXIN (24-byte input) tests
// ============================================================================

#[test]
fn sxrd_rle_roundtrip_runs_literals_and_errors() {
    use crate::sxrd::*;

    // Mix of >128-pixel solid run, >128-pixel literal run, and short repeat.
    let mut pixels = Vec::new();
    for _ in 0..140 {
        pixels.extend_from_slice(&[0x10, 0x20, 0x30, 0xFF]);
    }
    for i in 0..135u8 {
        pixels.extend_from_slice(&[i, i.wrapping_mul(3), i.wrapping_mul(7), 0xFF]);
    }
    for _ in 0..5 {
        pixels.extend_from_slice(&[0xAA, 0xBB, 0xCC, 0xDD]);
    }

    let mut enc = Vec::new();
    rle_encode_rgba(&pixels, &mut enc).unwrap();
    // 140 solid pixels should compress to 2 run tokens (128 + 12) = 10 bytes.
    assert!(enc.len() < pixels.len());

    let mut dec = Vec::new();
    rle_decode_rgba(&enc, pixels.len() / 4, &mut dec).unwrap();
    assert_eq!(dec, pixels);

    // Wrong expected pixel count -> CorruptRleStream.
    assert_eq!(
        rle_decode_rgba(&enc, pixels.len() / 4 - 1, &mut dec),
        Err(SxrdError::CorruptRleStream)
    );
    assert_eq!(
        rle_decode_rgba(&enc, pixels.len() / 4 + 1, &mut dec),
        Err(SxrdError::CorruptRleStream)
    );
    // Truncated run payload -> Truncated.
    assert_eq!(
        rle_decode_rgba(&[0x83, 0x11, 0x22], 4, &mut dec),
        Err(SxrdError::Truncated)
    );
    // Truncated literal payload -> Truncated.
    assert_eq!(
        rle_decode_rgba(&[0x01, 0x11, 0x22, 0x33, 0x44, 0x55], 2, &mut dec),
        Err(SxrdError::Truncated)
    );
    // Non-multiple-of-4 input to encoder -> BufferLengthMismatch.
    assert_eq!(
        rle_encode_rgba(&[1, 2, 3], &mut enc),
        Err(SxrdError::BufferLengthMismatch)
    );
}

#[test]
fn sxrd_header_layout_and_validation() {
    use crate::sxrd::*;

    let hdr = DamageFrameHeader {
        magic: DISPLAY_MAGIC,
        version: DISPLAY_VERSION,
        flags: DISPLAY_FLAG_KEYFRAME | DISPLAY_FLAG_SXUI_OVERLAY,
        tile_size: TileSize::Tile32,
        frame_width: 320,
        frame_height: 240,
        frame_seq: 0x0102_0304,
        tile_count: 80,
        quality_level: 95,
        reserved: 0,
    };
    let mut wire = [0u8; DAMAGE_HEADER_LEN];
    assert_eq!(hdr.encode(&mut wire).unwrap(), 20);
    assert_eq!(&wire[0..4], b"SXRD");
    assert_eq!(&wire[4..6], &1u16.to_le_bytes());
    assert_eq!(wire[6], DISPLAY_FLAG_KEYFRAME | DISPLAY_FLAG_SXUI_OVERLAY);
    assert_eq!(wire[7], 32);
    assert_eq!(&wire[8..10], &320u16.to_le_bytes());
    assert_eq!(&wire[10..12], &240u16.to_le_bytes());
    assert_eq!(&wire[12..16], &0x0102_0304u32.to_le_bytes());
    assert_eq!(&wire[16..18], &80u16.to_le_bytes());
    assert_eq!(wire[18], 95);
    assert_eq!(wire[19], 0);
    assert_eq!(DamageFrameHeader::decode(&wire).unwrap(), hdr);

    // Reject bad magic, version, flags, tile size, reserved, and oversized dims.
    let mut bad = wire;
    bad[0] = b'X';
    assert_eq!(DamageFrameHeader::decode(&bad), Err(SxrdError::InvalidMagic));

    let mut bad = wire;
    bad[4] = 2;
    assert_eq!(DamageFrameHeader::decode(&bad), Err(SxrdError::UnsupportedVersion(2)));

    let mut bad = wire;
    bad[6] = 0x80;
    assert_eq!(DamageFrameHeader::decode(&bad), Err(SxrdError::InvalidFlags(0x80)));

    let mut bad = wire;
    bad[7] = 64;
    assert_eq!(DamageFrameHeader::decode(&bad), Err(SxrdError::InvalidTileSize(64)));

    let mut bad = wire;
    bad[19] = 1;
    assert_eq!(DamageFrameHeader::decode(&bad), Err(SxrdError::NonZeroReserved));

    let mut bad = wire;
    bad[8..10].copy_from_slice(&5000u16.to_le_bytes());
    assert_eq!(DamageFrameHeader::decode(&bad), Err(SxrdError::TooLarge));
}

#[test]
fn sxrd_keyframe_delta_xor_partial_edge_tiles_and_fb_blit() {
    use crate::sxrd::*;

    // 50x37 is non-multiple of 16 in both axes: 4x3 = 12 tiles including 2x5 corner.
    let (w, h) = (50u16, 37u16);
    let mut frame0 = vec![0u8; (w as usize) * (h as usize) * 4];
    for y in 0..h as usize {
        for x in 0..w as usize {
            let off = (y * w as usize + x) * 4;
            frame0[off..off + 4].copy_from_slice(&[
                (x * 4) as u8,
                (y * 6) as u8,
                ((x ^ y) & 0xFF) as u8,
                0xFF,
            ]);
        }
    }

    let wire0 = encode_damage_frame(None, &frame0, w, h, TileSize::Tile16, 1, 100).unwrap();

    // Frame 1 modifies only two tiles: top-left (0,0) and bottom-right partial edge (3,2).
    let mut frame1 = frame0.clone();
    for y in 2..6 {
        for x in 3..9 {
            let off = (y * w as usize + x) * 4;
            frame1[off..off + 4].copy_from_slice(&[0xFF, 0x10, 0x20, 0xFF]);
        }
    }
    let corner_off = (36 * w as usize + 49) * 4;
    frame1[corner_off..corner_off + 4].copy_from_slice(&[0x12, 0x34, 0x56, 0x80]);

    let wire1 = encode_damage_frame(Some(&frame0), &frame1, w, h, TileSize::Tile16, 2, 100).unwrap();
    // Delta frame with 2 dirty tiles is drastically smaller than full raw RGBA.
    assert!(wire1.len() < frame1.len() / 4);

    // Frame 2 modifies nothing -> 0 dirty tiles.
    let wire2 = encode_damage_frame(Some(&frame1), &frame1, w, h, TileSize::Tile16, 3, 100).unwrap();
    assert_eq!(wire2.len(), DAMAGE_HEADER_LEN);

    let mut dst_rgba = vec![0u8; frame0.len()];
    let mut fb = Framebuffer::new(w as usize, h as usize);
    let mut scratch = Vec::new();

    let dec0 = decode_damage_frame_with_blit(&wire0, &mut dst_rgba, Some(&mut fb), w, h, &mut scratch).unwrap();
    assert!(dec0.keyframe);
    assert_eq!(dec0.dirty_tiles.len(), 12);
    assert_eq!(dec0.bounding_rect, Some(Rect { x: 0, y: 0, w, h }));
    assert_eq!(dst_rgba, frame0);
    // Verify RGBA -> 0x00RRGGBB blit at sample pixel (7, 5).
    assert_eq!(fb.pixels[5 * w as usize + 7], (28 << 16) | (30 << 8) | 2);

    let dec1 = decode_damage_frame_with_blit(&wire1, &mut dst_rgba, Some(&mut fb), w, h, &mut scratch).unwrap();
    assert!(!dec1.keyframe);
    assert_eq!(dec1.dirty_tiles.len(), 2);
    assert_eq!(dec1.dirty_tiles[0].tx, 0);
    assert_eq!(dec1.dirty_tiles[0].ty, 0);
    assert_eq!(dec1.dirty_tiles[1].tx, 3);
    assert_eq!(dec1.dirty_tiles[1].ty, 2);
    assert_eq!(dec1.dirty_tiles[1].width, 2);
    assert_eq!(dec1.dirty_tiles[1].height, 5);
    assert_eq!(dst_rgba, frame1);
    assert_eq!(fb.pixels[3 * w as usize + 4], 0x00FF_1020);
    assert_eq!(fb.pixels[36 * w as usize + 49], 0x0012_3456);
    // Untouched pixel (20, 20) still intact.
    assert_eq!(fb.pixels[20 * w as usize + 20], (80 << 16) | (120 << 8));

    let dec2 = decode_damage_frame_with_blit(&wire2, &mut dst_rgba, Some(&mut fb), w, h, &mut scratch).unwrap();
    assert_eq!(dec2.dirty_tiles.len(), 0);
    assert_eq!(dec2.bounding_rect, None);
    assert_eq!(dst_rgba, frame1);
}

#[test]
fn sxrd_blit_rgba_rect_helper_and_bounds() {
    use crate::sxrd::*;

    let (w, h) = (4usize, 3usize);
    let mut rgba = vec![0u8; w * h * 4];
    // Pixel (2, 1) = RGB(0xAB, 0xCD, 0xEF), alpha 0x55.
    let off = (w + 2) * 4;
    rgba[off..off + 4].copy_from_slice(&[0xAB, 0xCD, 0xEF, 0x55]);
    // Pixel (0, 0) = RGB(0x11, 0x22, 0x33) (outside blit rect).
    rgba[0..4].copy_from_slice(&[0x11, 0x22, 0x33, 0xFF]);

    let mut fb = Framebuffer::new(w, h);
    blit_rgba_rect_to_fb(&rgba, &mut fb, 1, 1, 3, 2).unwrap();
    assert_eq!(fb.pixels[0], 0); // untouched outside rect
    assert_eq!(fb.pixels[w + 2], 0x00AB_CDEF);

    assert_eq!(
        blit_rgba_rect_to_fb(&rgba, &mut fb, 3, 0, 2, 1),
        Err(SxrdError::TileOutOfBounds)
    );
    assert_eq!(
        blit_rgba_rect_to_fb(&rgba[..8], &mut fb, 0, 0, 1, 1),
        Err(SxrdError::BufferLengthMismatch)
    );
}

#[test]
fn sxrd_streaming_client_raw_and_sxp9_byte_by_byte() {
    use crate::sxrd::*;

    let (w, h) = (32u16, 32u16);
    let frame0 = vec![0x20u8; (w as usize) * (h as usize) * 4];
    let mut frame1 = frame0.clone();
    for y in 0..8 {
        for x in 0..8 {
            let off = (y * w as usize + x) * 4;
            frame1[off..off + 4].copy_from_slice(&[0xEE, 0x44, 0x11, 0xFF]);
        }
    }
    let key_wire = encode_damage_frame(None, &frame0, w, h, TileSize::Tile32, 1, 95).unwrap();
    let delta_wire = encode_damage_frame(Some(&frame0), &frame1, w, h, TileSize::Tile32, 2, 95).unwrap();

    // 1. Raw SXRD byte-by-byte stream delivery.
    let mut raw_client = SxrdClient::new(SxrdFraming::Raw);
    let mut stream = Vec::new();
    stream.extend_from_slice(&key_wire);
    stream.extend_from_slice(&delta_wire);

    let mut evs = Vec::new();
    for &b in &stream {
        raw_client.feed(&[b]);
        while let Some(e) = raw_client.next_event().unwrap() {
            evs.push(e);
        }
    }
    assert_eq!(
        evs,
        vec![
            SxrdEvent::Connected { width: 32, height: 32 },
            SxrdEvent::Frame {
                frame_seq: 1,
                keyframe: true,
                dirty_tiles: 1,
                area: Some(Rect { x: 0, y: 0, w: 32, h: 32 }),
                sxui_overlay: false,
            },
            SxrdEvent::Frame {
                frame_seq: 2,
                keyframe: false,
                dirty_tiles: 1,
                area: Some(Rect { x: 0, y: 0, w: 32, h: 32 }),
                sxui_overlay: false,
            },
        ]
    );
    assert_eq!(raw_client.updates, 2);
    assert_eq!(raw_client.fb.pixels[0], 0x00EE_4411);
    assert_eq!(raw_client.fb.pixels[31 * 32 + 31], 0x0020_2020);

    // 2. SXP9-multiplexed stream with interleaved audio frame + resize keyframe.
    let mut sxp_stream = Vec::new();
    encode_sxp9_frame(SXP_FLAG_STREAM_PUSH | SXP_FLAG_COMPRESSED, 1, STREAM_DISPLAY, &key_wire, &mut sxp_stream).unwrap();
    // Interleaved audio packet on STREAM_AUDIO (should be skipped cleanly).
    encode_sxp9_frame(SXP_FLAG_STREAM_PUSH, 2, STREAM_AUDIO, b"XA-audio-stub", &mut sxp_stream).unwrap();
    encode_sxp9_frame(SXP_FLAG_STREAM_PUSH | SXP_FLAG_COMPRESSED, 3, STREAM_DISPLAY, &delta_wire, &mut sxp_stream).unwrap();
    // Resize to 16x16 via keyframe.
    let small = vec![0x77u8; 16 * 16 * 4];
    let resize_wire = encode_damage_frame(None, &small, 16, 16, TileSize::Tile16, 4, 100).unwrap();
    encode_sxp9_frame(SXP_FLAG_STREAM_PUSH | SXP_FLAG_COMPRESSED, 4, STREAM_DISPLAY, &resize_wire, &mut sxp_stream).unwrap();

    // Start in Raw framing; receiving SXP9 auto-upgrades outbound framing to Sxp9!
    let mut x9_client = SxrdClient::new(SxrdFraming::Raw);
    let mut x9_evs = Vec::new();
    for chunk in sxp_stream.chunks(7) {
        x9_client.feed(chunk);
        while let Some(e) = x9_client.next_event().unwrap() {
            x9_evs.push(e);
        }
    }
    assert_eq!(x9_client.framing, SxrdFraming::Sxp9);
    assert_eq!(x9_client.fb.width, 16);
    assert_eq!(x9_client.fb.height, 16);
    assert!(x9_client.fb.pixels.iter().all(|&p| p == 0x0077_7777));
    assert!(x9_evs.contains(&SxrdEvent::Resized { width: 16, height: 16 }));
    assert_eq!(x9_client.updates, 3);
}

#[test]
fn sxrd_client_rejects_delta_before_keyframe_bad_checksum_and_legacy_rfb() {
    use crate::sxrd::*;

    // Legacy RFB greeting on strict SxrdClient must fail explicitly.
    let mut c = SxrdClient::new(SxrdFraming::Raw);
    c.feed(b"RFB 003.008\n");
    assert_eq!(c.next_event(), Err(SxrdError::UnexpectedLegacyRfb));

    // Delta frame before any keyframe must fail.
    let f0 = vec![0u8; 16 * 16 * 4];
    let mut f1 = f0.clone();
    f1[0] = 0xFF;
    let delta = encode_damage_frame(Some(&f0), &f1, 16, 16, TileSize::Tile16, 1, 100).unwrap();
    let mut c = SxrdClient::new(SxrdFraming::Raw);
    c.feed(&delta);
    assert_eq!(c.next_event(), Err(SxrdError::DeltaWithoutKeyframe));

    // Corrupt SXP9 checksum must fail.
    let mut sxp = Vec::new();
    encode_sxp9_frame(SXP_FLAG_STREAM_PUSH, 1, STREAM_DISPLAY, &delta, &mut sxp).unwrap();
    let last = sxp.len() - 1;
    sxp[last] ^= 0x01;
    let mut c = SxrdClient::new(SxrdFraming::Sxp9);
    c.feed(&sxp);
    assert_eq!(c.next_event(), Err(SxrdError::ChecksumMismatch));
}

#[test]
fn sxin_24_byte_input_encoding_decoding_and_sxp9_wrap() {
    use crate::sxrd::*;

    let events = vec![
        RemoteInputEvent::PointerMove {
            timestamp_us: 123_456,
            x: 640,
            y: -12,
            buttons_mask: 0x05,
        },
        RemoteInputEvent::PointerButton {
            timestamp_us: 200_000,
            x: 320,
            y: 240,
            button: 2,
            pressed: true,
        },
        RemoteInputEvent::PointerScroll {
            timestamp_us: 300_000,
            dx: -4,
            dy: 12,
        },
        RemoteInputEvent::KeyDown {
            timestamp_us: 400_000,
            keycode: 0x1E,
            modifiers: 0x03,
            repeat: true,
        },
        RemoteInputEvent::KeyUp {
            timestamp_us: 500_000,
            keycode: 0x1E,
            modifiers: 0x03,
        },
        RemoteInputEvent::TextUtf8 {
            timestamp_us: 600_000,
            text: alloc::string::String::from("€你好!"),
        },
    ];

    for ev in &events {
        let mut buf = [0u8; INPUT_EVENT_HEADER_LEN + MAX_INPUT_TEXT_BYTES];
        let n = encode_input_event(ev, &mut buf).unwrap();
        assert_eq!(&buf[0..4], b"SXIN");
        assert_eq!(buf[4], INPUT_VERSION);
        if let RemoteInputEvent::TextUtf8 { text, .. } = ev {
            assert_eq!(n, 24 + text.len());
        } else {
            assert_eq!(n, 24);
        }
        let (decoded, consumed) = decode_input_event(&buf[..n]).unwrap();
        assert_eq!(consumed, n);
        assert_eq!(&decoded, ev);

        // Flip checksum byte -> ChecksumMismatch.
        buf[23] ^= 0xFF;
        assert_eq!(decode_input_event(&buf[..n]), Err(SxrdError::ChecksumMismatch));
    }

    // Reject oversized UTF-8 text (> 256 bytes).
    let huge = RemoteInputEvent::TextUtf8 {
        timestamp_us: 1,
        text: alloc::string::String::from_utf8(vec![b'a'; MAX_INPUT_TEXT_BYTES + 1]).unwrap(),
    };
    let mut small = [0u8; 300];
    assert_eq!(encode_input_event(&huge, &mut small), Err(SxrdError::BufferTooSmall));

    // Verify SxrdClient emits raw 24-byte SXIN in Raw mode and SXP9-framed SXIN on STREAM_INPUT in Sxp9 mode.
    let mut c_raw = SxrdClient::new(SxrdFraming::Raw);
    c_raw.key_down(9001, 0x1E, 0x02, false);
    c_raw.pointer_move(9002, 100, 200, 1);
    let raw_out = c_raw.take_output();
    assert_eq!(raw_out.len(), 48);
    let (e1, n1) = decode_input_event(&raw_out).unwrap();
    let (e2, n2) = decode_input_event(&raw_out[n1..]).unwrap();
    assert_eq!(n1 + n2, 48);
    assert_eq!(e1, RemoteInputEvent::KeyDown { timestamp_us: 9001, keycode: 0x1E, modifiers: 0x02, repeat: false });
    assert_eq!(e2, RemoteInputEvent::PointerMove { timestamp_us: 9002, x: 100, y: 200, buttons_mask: 1 });

    let mut c_x9 = SxrdClient::new(SxrdFraming::Sxp9);
    c_x9.pointer_button(42, 15, 25, 0, true);
    let x9_out = c_x9.take_output();
    assert_eq!(x9_out.len(), SXP_HEADER_LEN + INPUT_EVENT_HEADER_LEN);
    let (hdr, payload, used) = decode_sxp9_frame(&x9_out).unwrap();
    assert_eq!(used, x9_out.len());
    assert_eq!(hdr.stream_id, STREAM_INPUT);
    assert_eq!(hdr.seq, 1);
    let (ev, _) = decode_input_event(payload).unwrap();
    assert_eq!(ev, RemoteInputEvent::PointerButton { timestamp_us: 42, x: 15, y: 25, button: 0, pressed: true });
}

#[test]
fn lurk_target_uri_and_cli_parsing() {
    use crate::sxrd::{SxrdFraming, DEFAULT_PORT};
    use crate::target::{parse_args, Target, Transport, RFB_DEFAULT_PORT};

    // Native primary schemes: sxrd:// and x9://
    assert_eq!(
        parse_args(b"sxrd://10.0.2.2"),
        Some(Target { transport: Transport::Sxrd(SxrdFraming::Raw), host: b"10.0.2.2", port: DEFAULT_PORT, password: None })
    );
    assert_eq!(
        parse_args(b"SXRD://10.0.2.2:8100/screen"),
        Some(Target { transport: Transport::Sxrd(SxrdFraming::Raw), host: b"10.0.2.2", port: 8100, password: None })
    );
    assert_eq!(
        parse_args(b"x9://[fd00::1]"),
        Some(Target { transport: Transport::Sxrd(SxrdFraming::Sxp9), host: b"fd00::1", port: DEFAULT_PORT, password: None })
    );
    assert_eq!(
        parse_args(b"x9://[fd00::1]:7179"),
        Some(Target { transport: Transport::Sxrd(SxrdFraming::Sxp9), host: b"fd00::1", port: 7179, password: None })
    );
    assert_eq!(
        parse_args(b"--x9 peer.local"),
        Some(Target { transport: Transport::Sxrd(SxrdFraming::Sxp9), host: b"peer.local", port: DEFAULT_PORT, password: None })
    );

    // Explicit legacy RFB fallback: --rfb, rfb://, vnc://
    assert_eq!(
        parse_args(b"--rfb 10.0.2.2:1 secret"),
        Some(Target { transport: Transport::Rfb, host: b"10.0.2.2", port: 5901, password: Some(b"secret") })
    );
    assert_eq!(
        parse_args(b"rfb://10.0.2.2"),
        Some(Target { transport: Transport::Rfb, host: b"10.0.2.2", port: RFB_DEFAULT_PORT, password: None })
    );
    assert_eq!(
        parse_args(b"vnc://[::1]:2 pw"),
        Some(Target { transport: Transport::Rfb, host: b"::1", port: 5902, password: Some(b"pw") })
    );

    // Bare HOST[:PORT]: SXRD primary by default, RFB for legacy display <100 or password.
    assert_eq!(
        parse_args(b"10.0.2.2"),
        Some(Target { transport: Transport::SxrdPrimary, host: b"10.0.2.2", port: DEFAULT_PORT, password: None })
    );
    assert_eq!(
        parse_args(b"10.0.2.2:41234"),
        Some(Target { transport: Transport::SxrdPrimary, host: b"10.0.2.2", port: 41234, password: None })
    );
    assert_eq!(
        parse_args(b"10.0.2.2:1"),
        Some(Target { transport: Transport::Rfb, host: b"10.0.2.2", port: 5901, password: None })
    );
    assert_eq!(
        parse_args(b"10.0.2.2:5900 mypass"),
        Some(Target { transport: Transport::Rfb, host: b"10.0.2.2", port: 5900, password: Some(b"mypass") })
    );

    // Rejections
    assert_eq!(parse_args(b""), None);
    assert_eq!(parse_args(b"--rfb"), None);
    assert_eq!(parse_args(b"--rfb sxrd://10.0.2.2"), None);
    assert_eq!(parse_args(b"sxrd://10.0.2.2 secret"), None);
    assert_eq!(parse_args(b"x9://10.0.2.2:0"), None);
    assert_eq!(parse_args(b"http://10.0.2.2"), None);
    assert_eq!(parse_args(b"sxrd://:7178"), None);
    assert_eq!(parse_args(b"--unknown 10.0.2.2"), None);
}
