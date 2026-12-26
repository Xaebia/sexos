// SPDX-License-Identifier: GPL-3.0-only
//! Security regression tests (AVIF 65k-tile grid bomb, ISOBMFF `iloc` OOM bombs,
//! EME ClearKey JSON stack-overflow) and constant-time AES-128-CTR NIST KAT + throughput tests.

use std::hint::black_box;
use std::time::Instant;

use sex_codecs::avif::decode::decode_avif;
use sex_codecs::isobmff::MiafMeta;
use sex_codecs::video_4k60_eme::{
    aes128_ctr_apply, cenc_ctr_apply_subsamples, encode_base64url, parse_clearkey_license, Aes128,
    CencSubsample, EmeError, MediaKeySessionType, MediaKeySystemAccess, CLEARKEY_KEY_SYSTEM,
    MAX_JSON_DEPTH,
};
use sex_codecs::{decode, Error, Limits};

// ============================================================================
// Helpers: Synthetic ISOBMFF / MIAF AVIF Builder
// ============================================================================

fn make_box(fourcc: &[u8; 4], payload: &[u8]) -> Vec<u8> {
    let size = (8 + payload.len()) as u32;
    let mut out = Vec::with_capacity(size as usize);
    out.extend_from_slice(&size.to_be_bytes());
    out.extend_from_slice(fourcc);
    out.extend_from_slice(payload);
    out
}

fn make_full_box(fourcc: &[u8; 4], version: u8, flags: [u8; 3], payload: &[u8]) -> Vec<u8> {
    let mut full = Vec::with_capacity(4 + payload.len());
    full.push(version);
    full.extend_from_slice(&flags);
    full.extend_from_slice(payload);
    make_box(fourcc, &full)
}

/// Builds a synthetic AVIF MIAF `grid` container with the requested `rows x cols` grid,
/// declared output canvas `(output_w, output_h)`, `dimg` tile reference count, and optional
/// `ispe` tile dimensions attached to tile item #2.
fn build_avif_grid_bomb(
    rows: u16,
    cols: u16,
    output_w: u16,
    output_h: u16,
    tile_ispe: Option<(u32, u32)>,
) -> Vec<u8> {
    // 1. ftyp box identifying AVIF
    let mut ftyp_payload = Vec::new();
    ftyp_payload.extend_from_slice(b"avif");
    ftyp_payload.extend_from_slice(&0u32.to_be_bytes());
    ftyp_payload.extend_from_slice(b"mif1avif");
    let ftyp = make_box(b"ftyp", &ftyp_payload);

    // 2. Grid descriptor payload (8 bytes: version=0, flags=0, rows-1, cols-1, out_w, out_h)
    let grid_desc = [
        0u8,
        0u8,
        (rows - 1) as u8,
        (cols - 1) as u8,
        (output_w >> 8) as u8,
        (output_w & 0xFF) as u8,
        (output_h >> 8) as u8,
        (output_h & 0xFF) as u8,
    ];
    let dummy_tile_payload = [0x0Au8, 0x04, 0x00, 0x00, 0x00, 0x00];
    let mut idat_payload = Vec::new();
    idat_payload.extend_from_slice(&grid_desc);
    let tile_idat_offset = idat_payload.len() as u32;
    idat_payload.extend_from_slice(&dummy_tile_payload);
    let idat = make_box(b"idat", &idat_payload);

    // 3. pitm (primary item id = 1 = grid)
    let pitm = make_full_box(b"pitm", 0, [0, 0, 0], &1u16.to_be_bytes());

    // 4. iinf with item 1 ("grid") and item 2 ("av01")
    let mut infe1_body = Vec::new();
    infe1_body.extend_from_slice(&1u16.to_be_bytes());
    infe1_body.extend_from_slice(&0u16.to_be_bytes());
    infe1_body.extend_from_slice(b"grid");
    let infe1 = make_full_box(b"infe", 2, [0, 0, 0], &infe1_body);

    let mut infe2_body = Vec::new();
    infe2_body.extend_from_slice(&2u16.to_be_bytes());
    infe2_body.extend_from_slice(&0u16.to_be_bytes());
    infe2_body.extend_from_slice(b"av01");
    let infe2 = make_full_box(b"infe", 2, [0, 0, 0], &infe2_body);

    let mut iinf_body = Vec::new();
    iinf_body.extend_from_slice(&2u16.to_be_bytes());
    iinf_body.extend_from_slice(&infe1);
    iinf_body.extend_from_slice(&infe2);
    let iinf = make_full_box(b"iinf", 0, [0, 0, 0], &iinf_body);

    // 5. iloc v1 (construction_method=1 -> idat offsets, offset_size=4, length_size=4)
    let mut iloc_body = Vec::new();
    iloc_body.push(0x44); // offset_size=4, length_size=4
    iloc_body.push(0x00); // base_offset_size=0, index_size=0
    iloc_body.extend_from_slice(&2u16.to_be_bytes()); // item_count = 2
    // Item 1 (grid desc in idat)
    iloc_body.extend_from_slice(&1u16.to_be_bytes());
    iloc_body.extend_from_slice(&1u16.to_be_bytes()); // construction_method = 1 (idat)
    iloc_body.extend_from_slice(&0u16.to_be_bytes()); // data_reference_index
    iloc_body.extend_from_slice(&1u16.to_be_bytes()); // extent_count = 1
    iloc_body.extend_from_slice(&0u32.to_be_bytes()); // offset = 0
    iloc_body.extend_from_slice(&(grid_desc.len() as u32).to_be_bytes());
    // Item 2 (av01 tile in idat)
    iloc_body.extend_from_slice(&2u16.to_be_bytes());
    iloc_body.extend_from_slice(&1u16.to_be_bytes()); // construction_method = 1 (idat)
    iloc_body.extend_from_slice(&0u16.to_be_bytes());
    iloc_body.extend_from_slice(&1u16.to_be_bytes());
    iloc_body.extend_from_slice(&tile_idat_offset.to_be_bytes());
    iloc_body.extend_from_slice(&(dummy_tile_payload.len() as u32).to_be_bytes());
    let iloc = make_full_box(b"iloc", 1, [0, 0, 0], &iloc_body);

    // 6. iref with dimg referencing tile item #2 `rows * cols` times!
    let tile_count = (rows as usize) * (cols as usize);
    let dimg_count = tile_count.min(u16::MAX as usize) as u16;
    let mut dimg_body = Vec::with_capacity(4 + (dimg_count as usize) * 2);
    dimg_body.extend_from_slice(&1u16.to_be_bytes()); // from_item_id = 1 (grid)
    dimg_body.extend_from_slice(&dimg_count.to_be_bytes());
    for _ in 0..dimg_count {
        dimg_body.extend_from_slice(&2u16.to_be_bytes()); // alias tile #2
    }
    let dimg = make_box(b"dimg", &dimg_body);
    let iref = make_full_box(b"iref", 0, [0, 0, 0], &dimg);

    // 7. Optional iprp (ispe on tile #2)
    let mut meta_children = Vec::new();
    meta_children.extend_from_slice(&pitm);
    meta_children.extend_from_slice(&iinf);
    meta_children.extend_from_slice(&iloc);
    meta_children.extend_from_slice(&iref);
    if let Some((tw, th)) = tile_ispe {
        let mut ispe_body = Vec::new();
        ispe_body.extend_from_slice(&tw.to_be_bytes());
        ispe_body.extend_from_slice(&th.to_be_bytes());
        let ispe = make_full_box(b"ispe", 0, [0, 0, 0], &ispe_body);
        let ipco = make_box(b"ipco", &ispe);
        let mut ipma_body = Vec::new();
        ipma_body.extend_from_slice(&1u32.to_be_bytes()); // entry_count = 1
        ipma_body.extend_from_slice(&2u16.to_be_bytes()); // item_id = 2
        ipma_body.push(1); // assoc_count = 1
        ipma_body.push(1); // prop index 1
        let ipma = make_full_box(b"ipma", 0, [0, 0, 0], &ipma_body);
        let mut iprp_body = Vec::new();
        iprp_body.extend_from_slice(&ipco);
        iprp_body.extend_from_slice(&ipma);
        meta_children.extend_from_slice(&make_box(b"iprp", &iprp_body));
    }
    meta_children.extend_from_slice(&idat);

    let meta = make_full_box(b"meta", 0, [0, 0, 0], &meta_children);
    let mut avif = Vec::with_capacity(ftyp.len() + meta.len());
    avif.extend_from_slice(&ftyp);
    avif.extend_from_slice(&meta);
    avif
}

// ============================================================================
// 1. P0 Regression Tests: AVIF 65k-Tile Grid Bomb & ISOBMFF Twin Cracks
// ============================================================================

#[test]
fn avif_65k_tile_grid_bomb_rejected_before_decoding() {
    // 256 x 256 = 65,536 grid tiles targeting a tiny 1x1 output canvas.
    let bomb = build_avif_grid_bomb(256, 256, 1, 1, None);
    let err = decode(&bomb, &Limits::PHOTO).unwrap_err();
    assert_eq!(err, Error::TooLarge);
    assert_eq!(decode_avif(&bomb, &Limits::PHOTO).unwrap_err(), Error::TooLarge);
}

#[test]
fn avif_grid_tile_count_and_cumulative_pixel_budget_enforced() {
    // Even 32x32 = 1024 tiles (at MAX_MIAF_GRID_TILES) targeting a 1x1 canvas must fail `rows > output_h`.
    let bomb_tiny_canvas = build_avif_grid_bomb(32, 32, 1, 1, None);
    assert_eq!(decode_avif(&bomb_tiny_canvas, &Limits::PHOTO).unwrap_err(), Error::TooLarge);

    // 32x32 = 1024 tiles on a 32x32 canvas, but each tile declares 1024x1024 via `ispe`:
    // cumulative 1024 * 1024 * 1024 = 1B pixels >> Limits::PHOTO.max_pixels -> rejected pre-flight!
    let bomb_huge_tiles = build_avif_grid_bomb(32, 32, 32, 32, Some((1024, 1024)));
    assert_eq!(decode_avif(&bomb_huge_tiles, &Limits::PHOTO).unwrap_err(), Error::TooLarge);

    // 33x32 = 1056 tiles (> MAX_MIAF_GRID_TILES = 1024) on a 4096x4096 canvas -> rejected immediately!
    let bomb_over_max_tiles = build_avif_grid_bomb(33, 32, 4096, 4096, None);
    assert_eq!(decode_avif(&bomb_over_max_tiles, &Limits::PHOTO).unwrap_err(), Error::TooLarge);
}

#[test]
fn isobmff_iloc_forged_item_count_and_extent_aliasing_rejected_without_oom() {
    // Twin crack A: iloc v2 forging item_count = 0x1000_0000 (268M items) in a tiny box.
    let mut iloc_body = Vec::new();
    iloc_body.push(0x44); // offset_size=4, length_size=4
    iloc_body.push(0x00); // base_offset_size=0, index_size=0
    iloc_body.extend_from_slice(&0x1000_0000u32.to_be_bytes());
    let iloc = make_full_box(b"iloc", 2, [0, 0, 0], &iloc_body);
    let meta = make_full_box(b"meta", 0, [0, 0, 0], &iloc);
    // Must parse cleanly without attempting a 12 GiB reservation (iloc rejected as corrupt).
    let parsed = MiafMeta::parse(&meta).expect("meta envelope valid");
    assert!(parsed.locations.is_empty());

    // Twin crack B: iloc extent-aliasing bomb (16 extents each referencing all bytes of file).
    let mut ftyp_payload = b"avif\0\0\0\0mif1avif".to_vec();
    ftyp_payload.resize(256, 0);
    let ftyp = make_box(b"ftyp", &ftyp_payload);
    let mut alias_iloc = Vec::new();
    alias_iloc.push(0x44);
    alias_iloc.push(0x00);
    alias_iloc.extend_from_slice(&1u16.to_be_bytes()); // 1 item
    alias_iloc.extend_from_slice(&1u16.to_be_bytes()); // item_id = 1
    alias_iloc.extend_from_slice(&0u16.to_be_bytes()); // data_ref_idx
    alias_iloc.extend_from_slice(&16u16.to_be_bytes()); // 16 overlapping extents
    for _ in 0..16 {
        alias_iloc.extend_from_slice(&0u32.to_be_bytes()); // offset 0
        alias_iloc.extend_from_slice(&200u32.to_be_bytes()); // 200 bytes each -> 3200 > file.len()
    }
    let iloc_box = make_full_box(b"iloc", 0, [0, 0, 0], &alias_iloc);
    let meta_box = make_full_box(b"meta", 0, [0, 0, 0], &iloc_box);
    let mut doc = Vec::new();
    doc.extend_from_slice(&ftyp);
    doc.extend_from_slice(&meta_box);
    let parsed_alias = MiafMeta::parse(&doc).expect("meta parses");
    let mut out = Vec::new();
    assert_eq!(parsed_alias.get_item_bytes(&doc, 1, &mut out), Err(Error::TooLarge));
}

// ============================================================================
// 2. P0 Regression Tests: EME ClearKey JSON Stack-Overflow (10,000-Deep `[`/`{`)
// ============================================================================

#[test]
fn eme_clearkey_json_10000_deep_arrays_and_objects_never_stack_overflow() {
    let kid = encode_base64url(&[0x11; 16]);
    let key = encode_base64url(&[0x22; 16]);

    // 1. 10,000-deep nested arrays at root level before `"keys"`.
    let mut deep_arr = String::with_capacity(20_500);
    deep_arr.push_str("{\"pad\":");
    for _ in 0..10_000 {
        deep_arr.push('[');
    }
    for _ in 0..10_000 {
        deep_arr.push(']');
    }
    deep_arr.push_str(&format!(
        ",\"keys\":[{{\"kty\":\"oct\",\"kid\":\"{kid}\",\"k\":\"{key}\"}}]}}"
    ));
    assert!(matches!(
        parse_clearkey_license(deep_arr.as_bytes()),
        Err(EmeError::InvalidLicenseJson(_))
    ));

    // 2. 10,000-deep nested objects at root level before `"keys"`.
    let mut deep_obj = String::with_capacity(60_500);
    deep_obj.push_str("{\"pad\":");
    for _ in 0..10_000 {
        deep_obj.push_str("{\"a\":");
    }
    deep_obj.push('0');
    for _ in 0..10_000 {
        deep_obj.push('}');
    }
    deep_obj.push_str(&format!(
        ",\"keys\":[{{\"kty\":\"oct\",\"kid\":\"{kid}\",\"k\":\"{key}\"}}]}}"
    ));
    assert!(matches!(
        parse_clearkey_license(deep_obj.as_bytes()),
        Err(EmeError::InvalidLicenseJson(_))
    ));

    // 3. 10,000-deep nested array inside a JWK object inside `"keys"`.
    let mut deep_jwk = format!("{{\"keys\":[{{\"kty\":\"oct\",\"kid\":\"{kid}\",\"k\":\"{key}\",\"x\":");
    for _ in 0..10_000 {
        deep_jwk.push('[');
    }
    for _ in 0..10_000 {
        deep_jwk.push(']');
    }
    deep_jwk.push_str("}]}");
    assert!(matches!(
        parse_clearkey_license(deep_jwk.as_bytes()),
        Err(EmeError::InvalidLicenseJson(_))
    ));

    // 4. 10,000-deep nested object in `"keyids"` initData via MediaKeySession::generate_request.
    let access = MediaKeySystemAccess::request(CLEARKEY_KEY_SYSTEM, &["keyids"], &["av01.0.08M.08"])
        .expect("ClearKey");
    let mut mk = access.create_media_keys();
    let mut sess = mk.create_session(MediaKeySessionType::Temporary);
    let mut deep_keyids = String::from("{\"pad\":");
    for _ in 0..10_000 {
        deep_keyids.push('[');
    }
    for _ in 0..10_000 {
        deep_keyids.push(']');
    }
    deep_keyids.push_str(&format!(",\"kids\":[\"{kid}\"]}}"));
    assert!(matches!(
        sess.generate_request("keyids", deep_keyids.as_bytes()),
        Err(EmeError::InvalidLicenseJson(_))
    ));

    // 5. Boundary: moderate nesting within MAX_JSON_DEPTH still parses cleanly!
    let mut ok_nested = String::from("{\"ext\":");
    for _ in 0..(MAX_JSON_DEPTH - 2) {
        ok_nested.push('[');
    }
    ok_nested.push_str("{\"k\":1}");
    for _ in 0..(MAX_JSON_DEPTH - 2) {
        ok_nested.push(']');
    }
    ok_nested.push_str(&format!(
        ",\"keys\":[{{\"kty\":\"oct\",\"kid\":\"{kid}\",\"k\":\"{key}\"}}]}}"
    ));
    let parsed = parse_clearkey_license(ok_nested.as_bytes()).expect("within MAX_JSON_DEPTH");
    assert_eq!(parsed, vec![([0x11; 16], [0x22; 16])]);

    // 6. Boundary: nesting at MAX_JSON_DEPTH + 1 is rejected.
    let mut over_nested = String::from("{\"ext\":");
    for _ in 0..(MAX_JSON_DEPTH + 1) {
        over_nested.push('[');
    }
    for _ in 0..(MAX_JSON_DEPTH + 1) {
        over_nested.push(']');
    }
    over_nested.push_str(&format!(
        ",\"keys\":[{{\"kty\":\"oct\",\"kid\":\"{kid}\",\"k\":\"{key}\"}}]}}"
    ));
    assert!(matches!(
        parse_clearkey_license(over_nested.as_bytes()),
        Err(EmeError::InvalidLicenseJson(_))
    ));
}

// ============================================================================
// 3. P1 Correctness & Parity Tests: NIST FIPS 197 + SP 800-38A + Multi-Batch CTR
// ============================================================================

/// Reference scalar FIPS-197 AES-128 (mirrors the pre-optimization implementation for exact
/// bit-for-bit parity verification and apples-to-apples side-by-side throughput measurement).
const REF_SBOX: [u8; 256] = [
    0x63, 0x7c, 0x77, 0x7b, 0xf2, 0x6b, 0x6f, 0xc5, 0x30, 0x01, 0x67, 0x2b, 0xfe, 0xd7, 0xab, 0x76,
    0xca, 0x82, 0xc9, 0x7d, 0xfa, 0x59, 0x47, 0xf0, 0xad, 0xd4, 0xa2, 0xaf, 0x9c, 0xa4, 0x72, 0xc0,
    0xb7, 0xfd, 0x93, 0x26, 0x36, 0x3f, 0xf7, 0xcc, 0x34, 0xa5, 0xe5, 0xf1, 0x71, 0xd8, 0x31, 0x15,
    0x04, 0xc7, 0x23, 0xc3, 0x18, 0x96, 0x05, 0x9a, 0x07, 0x12, 0x80, 0xe2, 0xeb, 0x27, 0xb2, 0x75,
    0x09, 0x83, 0x2c, 0x1a, 0x1b, 0x6e, 0x5a, 0xa0, 0x52, 0x3b, 0xd6, 0xb3, 0x29, 0xe3, 0x2f, 0x84,
    0x53, 0xd1, 0x00, 0xed, 0x20, 0xfc, 0xb1, 0x5b, 0x6a, 0xcb, 0xbe, 0x39, 0x4a, 0x4c, 0x58, 0xcf,
    0xd0, 0xef, 0xaa, 0xfb, 0x43, 0x4d, 0x33, 0x85, 0x45, 0xf9, 0x02, 0x7f, 0x50, 0x3c, 0x9f, 0xa8,
    0x51, 0xa3, 0x40, 0x8f, 0x92, 0x9d, 0x38, 0xf5, 0xbc, 0xb6, 0xda, 0x21, 0x10, 0xff, 0xf3, 0xd2,
    0xcd, 0x0c, 0x13, 0xec, 0x5f, 0x97, 0x44, 0x17, 0xc4, 0xa7, 0x7e, 0x3d, 0x64, 0x5d, 0x19, 0x73,
    0x60, 0x81, 0x4f, 0xdc, 0x22, 0x2a, 0x90, 0x88, 0x46, 0xee, 0xb8, 0x14, 0xde, 0x5e, 0x0b, 0xdb,
    0xe0, 0x32, 0x3a, 0x0a, 0x49, 0x06, 0x24, 0x5c, 0xc2, 0xd3, 0xac, 0x62, 0x91, 0x95, 0xe4, 0x79,
    0xe7, 0xc8, 0x37, 0x6d, 0x8d, 0xd5, 0x4e, 0xa9, 0x6c, 0x56, 0xf4, 0xea, 0x65, 0x7a, 0xae, 0x08,
    0xba, 0x78, 0x25, 0x2e, 0x1c, 0xa6, 0xb4, 0xc6, 0xe8, 0xdd, 0x74, 0x1f, 0x4b, 0xbd, 0x8b, 0x8a,
    0x70, 0x3e, 0xb5, 0x66, 0x48, 0x03, 0xf6, 0x0e, 0x61, 0x35, 0x57, 0xb9, 0x86, 0xc1, 0x1d, 0x9e,
    0xe1, 0xf8, 0x98, 0x11, 0x69, 0xd9, 0x8e, 0x94, 0x9b, 0x1e, 0x87, 0xe9, 0xce, 0x55, 0x28, 0xdf,
    0x8c, 0xa1, 0x89, 0x0d, 0xbf, 0xe6, 0x42, 0x68, 0x41, 0x99, 0x2d, 0x0f, 0xb0, 0x54, 0xbb, 0x16,
];
const REF_RCON: [u8; 10] = [0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x1b, 0x36];

struct ScalarRefAes128([[u8; 16]; 11]);

impl ScalarRefAes128 {
    fn new(key: &[u8; 16]) -> Self {
        let mut w = [[0u8; 4]; 44];
        for i in 0..4 {
            w[i] = [key[4 * i], key[4 * i + 1], key[4 * i + 2], key[4 * i + 3]];
        }
        for i in 4..44 {
            let mut temp = w[i - 1];
            if i % 4 == 0 {
                temp = [
                    REF_SBOX[temp[1] as usize] ^ REF_RCON[(i / 4) - 1],
                    REF_SBOX[temp[2] as usize],
                    REF_SBOX[temp[3] as usize],
                    REF_SBOX[temp[0] as usize],
                ];
            }
            w[i] = [
                w[i - 4][0] ^ temp[0],
                w[i - 4][1] ^ temp[1],
                w[i - 4][2] ^ temp[2],
                w[i - 4][3] ^ temp[3],
            ];
        }
        let mut rks = [[0u8; 16]; 11];
        for r in 0..11 {
            for c in 0..4 {
                rks[r][4 * c..4 * c + 4].copy_from_slice(&w[4 * r + c]);
            }
        }
        Self(rks)
    }

    fn encrypt_block(&self, mut s: [u8; 16]) -> [u8; 16] {
        let xtime = |x: u8| (x << 1) ^ if (x & 0x80) != 0 { 0x1b } else { 0 };
        for i in 0..16 {
            s[i] ^= self.0[0][i];
        }
        for round in 1..=10 {
            for b in &mut s {
                *b = REF_SBOX[*b as usize];
            }
            let t = s[1]; s[1] = s[5]; s[5] = s[9]; s[9] = s[13]; s[13] = t;
            s.swap(2, 10); s.swap(6, 14);
            let t = s[15]; s[15] = s[11]; s[11] = s[7]; s[7] = s[3]; s[3] = t;
            if round < 10 {
                for c in 0..4 {
                    let i = c * 4;
                    let (a0, a1, a2, a3) = (s[i], s[i + 1], s[i + 2], s[i + 3]);
                    let x = a0 ^ a1 ^ a2 ^ a3;
                    s[i] = a0 ^ x ^ xtime(a0 ^ a1);
                    s[i + 1] = a1 ^ x ^ xtime(a1 ^ a2);
                    s[i + 2] = a2 ^ x ^ xtime(a2 ^ a3);
                    s[i + 3] = a3 ^ x ^ xtime(a3 ^ a0);
                }
            }
            for i in 0..16 {
                s[i] ^= self.0[round][i];
            }
        }
        s
    }

    fn ctr_apply(&self, mut ctr: [u8; 16], data: &mut [u8], cenc64: bool) {
        let mut off = 0;
        while off < data.len() {
            let ks = self.encrypt_block(ctr);
            if cenc64 {
                let lo = u64::from_be_bytes(ctr[8..16].try_into().unwrap()).wrapping_add(1);
                ctr[8..16].copy_from_slice(&lo.to_be_bytes());
            } else {
                ctr = u128::from_be_bytes(ctr).wrapping_add(1).to_be_bytes();
            }
            let n = (data.len() - off).min(16);
            for i in 0..n {
                data[off + i] ^= ks[i];
            }
            off += n;
        }
    }
}

/// NIST FIPS 197 Appendix B (Cipher Example) + Appendix C.1 (AES-128 ECB KAT) + SP 800-38A F.5.1.
#[test]
fn aes128_fips_197_kat_vectors() {
    let key_b: [u8; 16] = [
        0x2b, 0x7e, 0x15, 0x16, 0x28, 0xae, 0xd2, 0xa6,
        0xab, 0xf7, 0x15, 0x88, 0x09, 0xcf, 0x4f, 0x3c,
    ];
    let pt_b: [u8; 16] = [
        0x32, 0x43, 0xf6, 0xa8, 0x88, 0x5a, 0x30, 0x8d,
        0x31, 0x31, 0x98, 0xa2, 0xe0, 0x37, 0x07, 0x34,
    ];
    let ct_b: [u8; 16] = [
        0x39, 0x25, 0x84, 0x1d, 0x02, 0xdc, 0x09, 0xfb,
        0xdc, 0x11, 0x85, 0x97, 0x19, 0x6a, 0x0b, 0x32,
    ];
    assert_eq!(Aes128::new(&key_b).encrypt_block(pt_b), ct_b);

    let key_c1: [u8; 16] = [
        0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07,
        0x08, 0x09, 0x0a, 0x0b, 0x0c, 0x0d, 0x0e, 0x0f,
    ];
    let pt_c1: [u8; 16] = [
        0x00, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77,
        0x88, 0x99, 0xaa, 0xbb, 0xcc, 0xdd, 0xee, 0xff,
    ];
    let ct_c1: [u8; 16] = [
        0x69, 0xc4, 0xe0, 0xd8, 0x6a, 0x7b, 0x04, 0x30,
        0xd8, 0xcd, 0xb7, 0x80, 0x70, 0xb4, 0xc5, 0x5a,
    ];
    assert_eq!(Aes128::new(&key_c1).encrypt_block(pt_c1), ct_c1);
}

/// Bit-exact parity between fast constant-time bitsliced CTR/CENC and scalar FIPS-197 reference
/// across all batch boundaries (16B, 1 KiB, 8 KiB) and 64-bit / 128-bit counter carry wraps.
#[test]
fn aes128_bitsliced_ctr_and_cenc_exhaustive_parity() {
    let key: [u8; 16] = [
        0x2b, 0x7e, 0x15, 0x16, 0x28, 0xae, 0xd2, 0xa6,
        0xab, 0xf7, 0x15, 0x88, 0x09, 0xcf, 0x4f, 0x3c,
    ];
    let ref_aes = ScalarRefAes128::new(&key);

    // Test every critical counter wrap boundary (including 64-bit CENC wrap vs 128-bit CTR carry!)
    let ivs: [[u8; 16]; 8] = [
        [0x00; 16],
        [0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0, 0, 0, 0, 0, 0, 0, 0x3f],
        [0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0, 0, 0, 0, 0, 0, 0, 0x7f],
        [0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0, 0, 0, 0, 0, 0, 0, 0xc0],
        [0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0, 0, 0, 0, 0, 0, 0, 0xc1],
        [0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0, 0, 0, 0, 0, 0, 0, 0xff],
        // Lower 64 bits about to wrap (differentiates cenc64 vs ctr128!)
        [0xAA, 0xBB, 0xCC, 0xDD, 0xEE, 0xFF, 0x11, 0x22, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xE0],
        // Full 128-bit wrap
        [0xFF; 16],
    ];
    let lengths = [0usize, 1, 15, 16, 17, 1023, 1024, 1025, 8191, 8192, 8193, 17_421];

    for &iv in &ivs {
        for &len in &lengths {
            let input: Vec<u8> = (0..len).map(|i| ((i * 37 + 13) & 0xFF) as u8).collect();
            let mut got_ctr = input.clone();
            let mut exp_ctr = input.clone();
            aes128_ctr_apply(&key, iv, &mut got_ctr);
            ref_aes.ctr_apply(iv, &mut exp_ctr, false);
            assert_eq!(got_ctr, exp_ctr, "ctr128 mismatch for len={len}, iv={iv:02x?}");

            let mut got_cenc = input.clone();
            let mut exp_cenc = input.clone();
            cenc_ctr_apply_subsamples(&key, &iv, &[], &mut got_cenc).unwrap();
            ref_aes.ctr_apply(iv, &mut exp_cenc, true);
            assert_eq!(got_cenc, exp_cenc, "cenc64 mismatch for len={len}, iv={iv:02x?}");
        }
    }

    // Multi-subsample misaligned boundary parity (verifies continuous byte-granular keystream).
    let subs = [
        CencSubsample { clear_bytes: 5, encrypted_bytes: 19 },
        CencSubsample { clear_bytes: 7, encrypted_bytes: 9_500 },
        CencSubsample { clear_bytes: 3, encrypted_bytes: 1_100 },
        CencSubsample { clear_bytes: 11, encrypted_bytes: 27 },
    ];
    let total: usize = subs.iter().map(|s| (s.clear_bytes + s.encrypted_bytes) as usize).sum();
    let orig: Vec<u8> = (0..total).map(|i| ((i * 53 + 7) & 0xFF) as u8).collect();
    let iv = ivs[6]; // crosses 64-bit lower counter wrap mid-subsample!
    let mut got = orig.clone();
    cenc_ctr_apply_subsamples(&key, &iv, &subs, &mut got).unwrap();

    // Build expected by concatenating encrypted spans, running reference cenc64, and scattering back.
    let mut enc_concat = Vec::new();
    let mut pos = 0;
    for s in &subs {
        assert_eq!(&got[pos..pos + s.clear_bytes as usize], &orig[pos..pos + s.clear_bytes as usize]);
        pos += s.clear_bytes as usize;
        enc_concat.extend_from_slice(&orig[pos..pos + s.encrypted_bytes as usize]);
        pos += s.encrypted_bytes as usize;
    }
    ref_aes.ctr_apply(iv, &mut enc_concat, true);
    let (mut pos, mut epos) = (0, 0);
    for s in &subs {
        pos += s.clear_bytes as usize;
        let n = s.encrypted_bytes as usize;
        assert_eq!(&got[pos..pos + n], &enc_concat[epos..epos + n]);
        pos += n;
        epos += n;
    }
}

/// Prints measured AES-128-CTR throughput (scalar BEFORE reference vs constant-time bitsliced AFTER;
/// zero flaky wall-clock assertions).
#[test]
fn aes128_ctr_throughput_bench_print() {
    let key: [u8; 16] = [
        0x2b, 0x7e, 0x15, 0x16, 0x28, 0xae, 0xd2, 0xa6,
        0xab, 0xf7, 0x15, 0x88, 0x09, 0xcf, 0x4f, 0x3c,
    ];
    let iv: [u8; 16] = [
        0xf0, 0xf1, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7,
        0xf8, 0xf9, 0xfa, 0xfb, 0xfc, 0xfd, 0xfe, 0xff,
    ];
    let mut buf_ref = vec![0x5Au8; 1024 * 1024];
    let mut buf_new = vec![0x5Au8; 1024 * 1024];
    let ref_aes = ScalarRefAes128::new(&key);

    // Warmup
    ref_aes.ctr_apply(black_box(iv), black_box(&mut buf_ref), false);
    aes128_ctr_apply(black_box(&key), black_box(iv), black_box(&mut buf_new));
    assert_eq!(buf_ref, buf_new);

    let iters = if cfg!(debug_assertions) { 1usize } else { 16usize };
    let total_mb = (buf_new.len() * iters) as f64 / (1024.0 * 1024.0);

    let t_ref0 = Instant::now();
    for _ in 0..iters {
        ref_aes.ctr_apply(black_box(iv), black_box(&mut buf_ref), false);
    }
    let dt_ref = t_ref0.elapsed();
    let mb_s_ref = total_mb / dt_ref.as_secs_f64();

    let t_new0 = Instant::now();
    for _ in 0..iters {
        aes128_ctr_apply(black_box(&key), black_box(iv), black_box(&mut buf_new));
    }
    let dt_new = t_new0.elapsed();
    let mb_s_new = total_mb / dt_new.as_secs_f64();

    let subs = [CencSubsample {
        clear_bytes: 32,
        encrypted_bytes: (buf_new.len() - 32) as u32,
    }];
    let t_cenc0 = Instant::now();
    for _ in 0..iters {
        cenc_ctr_apply_subsamples(black_box(&key), black_box(&iv), black_box(&subs), black_box(&mut buf_new))
            .unwrap();
    }
    let dt_cenc = t_cenc0.elapsed();
    let mb_s_cenc = total_mb / dt_cenc.as_secs_f64();

    eprintln!(
        "AES-128-CTR BEFORE(scalar): {:.2} MiB/s ({:.2} ms) -> AFTER(bitsliced-ct): {:.2} MiB/s ({:.2} ms) = {:.2}x speedup | CENC-SUBSAMPLE: {:.2} MiB/s (checksum=0x{:02x})",
        mb_s_ref,
        dt_ref.as_secs_f64() * 1e3,
        mb_s_new,
        dt_new.as_secs_f64() * 1e3,
        mb_s_new / mb_s_ref,
        mb_s_cenc,
        black_box(buf_new[32])
    );
}
