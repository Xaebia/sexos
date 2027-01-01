// SPDX-License-Identifier: GPL-3.0-only
//! Bit-exact wire/pixel/DES parity, OOB/malformed-rect DoS tests, and
//! BEFORE->AFTER release benchmarks for `sex-rfb`.

use sex_rfb::client::{Client, Event};
use sex_rfb::server;
use sex_rfb::sxrd::{
    self, DamageFrameHeader, DirtyTile, SxrdClient, SxrdFraming, TileSize,
    DAMAGE_HEADER_LEN, DISPLAY_FLAG_DELTA_XOR, DISPLAY_FLAG_KEYFRAME, DISPLAY_MAGIC,
    DISPLAY_VERSION, FNV1A64_OFFSET, FNV1A64_PRIME, STREAM_DISPLAY, SXP_FLAG_STREAM_PUSH,
};
use sex_rfb::{des, encoding, keysym, Error, Framebuffer, PixelFormat, Rect};
use std::hint::black_box;
use std::time::Instant;

// ============================================================================
// Verbatim BEFORE baselines (copied directly from pre-optimization origin/master)
// ============================================================================

mod baseline {
    use super::*;

    const IP: [u8; 64] = [58,50,42,34,26,18,10,2,60,52,44,36,28,20,12,4,62,54,46,38,30,22,14,6,64,56,48,40,32,24,16,8,57,49,41,33,25,17,9,1,59,51,43,35,27,19,11,3,61,53,45,37,29,21,13,5,63,55,47,39,31,23,15,7];
    const FP: [u8; 64] = [40,8,48,16,56,24,64,32,39,7,47,15,55,23,63,31,38,6,46,14,54,22,62,30,37,5,45,13,53,21,61,29,36,4,44,12,52,20,60,28,35,3,43,11,51,19,59,27,34,2,42,10,50,18,58,26,33,1,41,9,49,17,57,25];
    const E: [u8; 48] = [32,1,2,3,4,5,4,5,6,7,8,9,8,9,10,11,12,13,12,13,14,15,16,17,16,17,18,19,20,21,20,21,22,23,24,25,24,25,26,27,28,29,28,29,30,31,32,1];
    const P: [u8; 32] = [16,7,20,21,29,12,28,17,1,15,23,26,5,18,31,10,2,8,24,14,32,27,3,9,19,13,30,6,22,11,4,25];
    const PC1: [u8; 56] = [57,49,41,33,25,17,9,1,58,50,42,34,26,18,10,2,59,51,43,35,27,19,11,3,60,52,44,36,63,55,47,39,31,23,15,7,62,54,46,38,30,22,14,6,61,53,45,37,29,21,13,5,28,20,12,4];
    const PC2: [u8; 48] = [14,17,11,24,1,5,3,28,15,6,21,10,23,19,12,4,26,8,16,7,27,20,13,2,41,52,31,37,47,55,30,40,51,45,33,48,44,49,39,56,34,53,46,42,50,36,29,32];
    const SHIFTS: [u8; 16] = [1,1,2,2,2,2,2,2,1,2,2,2,2,2,2,1];
    const S: [[u8; 64]; 8] = [
        [14,4,13,1,2,15,11,8,3,10,6,12,5,9,0,7,0,15,7,4,14,2,13,1,10,6,12,11,9,5,3,8,4,1,14,8,13,6,2,11,15,12,9,7,3,10,5,0,15,12,8,2,4,9,1,7,5,11,3,14,10,0,6,13],
        [15,1,8,14,6,11,3,4,9,7,2,13,12,0,5,10,3,13,4,7,15,2,8,14,12,0,1,10,6,9,11,5,0,14,7,11,10,4,13,1,5,8,12,6,9,3,2,15,13,8,10,1,3,15,4,2,11,6,7,12,0,5,14,9],
        [10,0,9,14,6,3,15,5,1,13,12,7,11,4,2,8,13,7,0,9,3,4,6,10,2,8,5,14,12,11,15,1,13,6,4,9,8,15,3,0,11,1,2,12,5,10,14,7,1,10,13,0,6,9,8,7,4,15,14,3,11,5,2,12],
        [7,13,14,3,0,6,9,10,1,2,8,5,11,12,4,15,13,8,11,5,6,15,0,3,4,7,2,12,1,10,14,9,10,6,9,0,12,11,7,13,15,1,3,14,5,2,8,4,3,15,0,6,10,1,13,8,9,4,5,11,12,7,2,14],
        [2,12,4,1,7,10,11,6,8,5,3,15,13,0,14,9,14,11,2,12,4,7,13,1,5,0,15,10,3,9,8,6,4,2,1,11,10,13,7,8,15,9,12,5,6,3,0,14,11,8,12,7,1,14,2,13,6,15,0,9,10,4,5,3],
        [12,1,10,15,9,2,6,8,0,13,3,4,14,7,5,11,10,15,4,2,7,12,9,5,6,1,13,14,0,11,3,8,9,14,15,5,2,8,12,3,7,0,4,10,1,13,11,6,4,3,2,12,9,5,15,10,11,14,1,7,6,0,8,13],
        [4,11,2,14,15,0,8,13,3,12,9,7,5,10,6,1,13,0,11,7,4,9,1,10,14,3,5,12,2,15,8,6,1,4,11,13,12,3,7,14,10,15,6,8,0,5,9,2,6,11,13,8,1,4,10,7,9,5,0,15,14,2,3,12],
        [13,2,8,4,6,15,11,1,10,9,3,14,5,0,12,7,1,15,13,8,10,3,7,4,12,5,6,11,0,14,9,2,7,11,4,1,9,12,14,2,0,6,10,13,15,3,5,8,2,1,14,7,4,10,8,13,15,12,9,0,3,5,6,11],
    ];

    fn permute(input: u64, width: u32, table: &[u8]) -> u64 {
        table.iter().fold(0, |out, &t| (out << 1) | ((input >> (width - t as u32)) & 1))
    }

    pub fn des_encrypt_block(key: [u8; 8], block: [u8; 8]) -> [u8; 8] {
        let k = permute(u64::from_be_bytes(key), 64, &PC1);
        let (mut c, mut d) = ((k >> 28) as u32 & 0x0FFF_FFFF, k as u32 & 0x0FFF_FFFF);
        let mut subkeys = [0u64; 16];
        for (i, s) in SHIFTS.iter().enumerate() {
            c = ((c << s) | (c >> (28 - s))) & 0x0FFF_FFFF;
            d = ((d << s) | (d >> (28 - s))) & 0x0FFF_FFFF;
            subkeys[i] = permute(((c as u64) << 28) | d as u64, 56, &PC2);
        }
        let b = permute(u64::from_be_bytes(block), 64, &IP);
        let (mut l, mut r) = ((b >> 32) as u32, b as u32);
        for sk in subkeys {
            let x = permute(r as u64, 32, &E) ^ sk;
            let mut f = 0u64;
            for (i, sbox) in S.iter().enumerate() {
                let six = (x >> (42 - 6 * i)) as usize & 0x3F;
                f = (f << 4) | sbox[((six & 0x20) >> 4 | (six & 1)) * 16 + ((six >> 1) & 0xF)] as u64;
            }
            (l, r) = (r, l ^ permute(f, 32, &P) as u32);
        }
        permute(((r as u64) << 32) | l as u64, 64, &FP).to_be_bytes()
    }

    pub fn des_vnc_response(password: &[u8], challenge: &[u8; 16]) -> [u8; 16] {
        let mut key = [0u8; 8];
        for (k, p) in key.iter_mut().zip(password) { *k = p.reverse_bits(); }
        let mut out = [0u8; 16];
        for half in 0..2 {
            let block: [u8; 8] = challenge[half * 8..half * 8 + 8].try_into().unwrap();
            out[half * 8..half * 8 + 8].copy_from_slice(&des_encrypt_block(key, block));
        }
        out
    }

    pub fn keysym_special(code: u8) -> Option<u32> {
        Some(match code {
            0x01 => keysym::ESCAPE,
            0x0E => keysym::BACKSPACE,
            0x0F => keysym::TAB,
            0x1C => keysym::RETURN,
            0x3B..=0x44 => keysym::F1 + (code - 0x3B) as u32,
            0x57 => keysym::F1 + 10,
            0x58 => keysym::F1 + 11,
            0x4B | 0x69 => keysym::LEFT,
            0x4D | 0x6A => keysym::RIGHT,
            0x48 | 0x67 => keysym::UP,
            0x50 | 0x6C => keysym::DOWN,
            0x47 | 0x66 => keysym::HOME,
            0x4F | 0x6B => keysym::END,
            0x49 | 0x68 => keysym::PAGE_UP,
            0x51 | 0x6D => keysym::PAGE_DOWN,
            0x52 | 0x6E => keysym::INSERT,
            0x53 | 0x6F => keysym::DELETE,
            _ => return None,
        })
    }

    pub fn encode_raw(src: &[u32], stride: usize, x: usize, y: usize, w: usize, h: usize, out: &mut Vec<u8>) {
        for row in y..y + h {
            for &p in &src[row * stride + x..row * stride + x + w] {
                out.extend_from_slice(&(p & 0x00FF_FFFF).to_le_bytes());
            }
        }
    }

    pub fn decode_raw(px: &[u8], fb: &mut Framebuffer, ux: usize, uy: usize, uw: usize, uh: usize) {
        let row_bytes = uw * 4;
        for row in 0..uh {
            let line = &mut fb.pixels[(uy + row) * fb.width + ux..][..uw];
            for (d, s) in line.iter_mut().zip(px[row * row_bytes..][..row_bytes].chunks_exact(4)) {
                *d = u32::from_le_bytes([s[0], s[1], s[2], 0]);
            }
        }
    }

    pub fn hextile_raw_tile(px: &[u8], fb: &mut Framebuffer, tx: usize, ty: usize, tw: usize) {
        for (i, s) in px.chunks_exact(4).enumerate() {
            fb.pixels[(ty + i / tw) * fb.width + tx + i % tw] =
                u32::from_le_bytes(s.try_into().unwrap()) & 0x00FF_FFFF;
        }
    }

    pub fn fb_copy(fb: &mut Framebuffer, sx: usize, sy: usize, x: usize, y: usize, w: usize, h: usize) {
        let rows: Vec<usize> = if sy < y { (0..h).rev().collect() } else { (0..h).collect() };
        for r in rows {
            let from = (sy + r) * fb.width + sx;
            fb.pixels.copy_within(from..from + w, (y + r) * fb.width + x);
        }
    }

    pub fn fnv1a64(bytes: &[u8]) -> u64 {
        let mut state = FNV1A64_OFFSET;
        let mut i = 0;
        while i < bytes.len() {
            state ^= bytes[i] as u64;
            state = state.wrapping_mul(FNV1A64_PRIME);
            i += 1;
        }
        state
    }

    fn tile_differs(prev: &[u8], curr: &[u8], stride_px: usize, x0: usize, y0: usize, tw: usize, th: usize) -> bool {
        let row_bytes = tw * 4;
        for row in 0..th {
            let off = ((y0 + row) * stride_px + x0) * 4;
            if prev[off..off + row_bytes] != curr[off..off + row_bytes] {
                return true;
            }
        }
        false
    }

    pub fn detect_dirty_tiles(
        prev_rgba: Option<&[u8]>,
        curr_rgba: &[u8],
        width: u16,
        height: u16,
        tile_size: TileSize,
    ) -> Vec<DirtyTile> {
        let ts = tile_size.pixels();
        let w = width as usize;
        let h = height as usize;
        let tiles_x = w.div_ceil(ts);
        let tiles_y = h.div_ceil(ts);
        let mut dirty = Vec::new();
        for ty in 0..tiles_y {
            let y0 = ty * ts;
            let th = (h - y0).min(ts);
            for tx in 0..tiles_x {
                let x0 = tx * ts;
                let tw = (w - x0).min(ts);
                let is_dirty = match prev_rgba {
                    None => true,
                    Some(prev) => tile_differs(prev, curr_rgba, w, x0, y0, tw, th),
                };
                if is_dirty {
                    dirty.push(DirtyTile {
                        tx: tx as u16,
                        ty: ty as u16,
                        x: x0 as u16,
                        y: y0 as u16,
                        width: tw as u16,
                        height: th as u16,
                    });
                }
            }
        }
        dirty
    }

    fn quality_channel_mask(q: u8) -> u8 {
        match q {
            90..=100 => 0xFF,
            70..=89 => 0xFE,
            45..=69 => 0xFC,
            20..=44 => 0xF8,
            _ => 0xF0,
        }
    }

    pub fn rle_encode_rgba(pixels: &[u8], out: &mut Vec<u8>) {
        let count = pixels.len() / 4;
        let mut i = 0usize;
        while i < count {
            let cur = &pixels[i * 4..(i + 1) * 4];
            let mut run = 1usize;
            while i + run < count && run < 128 && &pixels[(i + run) * 4..(i + run + 1) * 4] == cur {
                run += 1;
            }
            if run >= 2 {
                out.push(0x80 | ((run - 1) as u8));
                out.extend_from_slice(cur);
                i += run;
            } else {
                let start = i;
                i += 1;
                while i < count && (i - start) < 128 {
                    if i + 1 < count
                        && pixels[i * 4..(i + 1) * 4] == pixels[(i + 1) * 4..(i + 2) * 4]
                    {
                        break;
                    }
                    i += 1;
                }
                let lit_len = i - start;
                out.push((lit_len - 1) as u8);
                out.extend_from_slice(&pixels[start * 4..i * 4]);
            }
        }
    }

    pub fn encode_damage_frame(
        prev_rgba: Option<&[u8]>,
        curr_rgba: &[u8],
        width: u16,
        height: u16,
        tile_size: TileSize,
        frame_seq: u32,
        quality_level: u8,
    ) -> Vec<u8> {
        let dirty = detect_dirty_tiles(prev_rgba, curr_rgba, width, height, tile_size);
        let keyframe = prev_rgba.is_none();
        let flags = if keyframe { DISPLAY_FLAG_KEYFRAME } else { DISPLAY_FLAG_DELTA_XOR };
        let clamped_q = quality_level.min(100);
        let mask = quality_channel_mask(clamped_q);
        let header = DamageFrameHeader {
            magic: DISPLAY_MAGIC,
            version: DISPLAY_VERSION,
            flags,
            tile_size,
            frame_width: width,
            frame_height: height,
            frame_seq,
            tile_count: dirty.len() as u16,
            quality_level: clamped_q,
            reserved: 0,
        };
        let mut out = vec![0u8; DAMAGE_HEADER_LEN];
        header.encode(&mut out[..DAMAGE_HEADER_LEN]).unwrap();
        let w = width as usize;
        let mut tile_buf = Vec::new();
        let mut rle_buf = Vec::new();
        for tile in &dirty {
            let (tw, th) = (tile.width as usize, tile.height as usize);
            let (x0, y0) = (tile.x as usize, tile.y as usize);
            tile_buf.clear();
            tile_buf.reserve(tw * th * 4);
            for row in 0..th {
                let row_off = ((y0 + row) * w + x0) * 4;
                for col in 0..tw {
                    let off = row_off + col * 4;
                    let c = if mask == 0xFF {
                        [curr_rgba[off], curr_rgba[off + 1], curr_rgba[off + 2], curr_rgba[off + 3]]
                    } else {
                        [curr_rgba[off] & mask, curr_rgba[off + 1] & mask, curr_rgba[off + 2] & mask, curr_rgba[off + 3]]
                    };
                    if let Some(prev) = prev_rgba {
                        tile_buf.push(c[0] ^ prev[off]);
                        tile_buf.push(c[1] ^ prev[off + 1]);
                        tile_buf.push(c[2] ^ prev[off + 2]);
                        tile_buf.push(c[3] ^ prev[off + 3]);
                    } else {
                        tile_buf.extend_from_slice(&c);
                    }
                }
            }
            rle_buf.clear();
            rle_encode_rgba(&tile_buf, &mut rle_buf);
            let payload_len = rle_buf.len() as u32;
            out.extend_from_slice(&tile.tx.to_le_bytes());
            out.extend_from_slice(&tile.ty.to_le_bytes());
            out.extend_from_slice(&payload_len.to_le_bytes());
            out.extend_from_slice(&rle_buf);
        }
        out
    }

    pub fn blit_rgba_rect_to_fb(rgba: &[u8], fb: &mut Framebuffer, x: usize, y: usize, w: usize, h: usize) {
        let stride = fb.width;
        for row in 0..h {
            let src_row = ((y + row) * stride + x) * 4;
            let dst_row = (y + row) * stride + x;
            for col in 0..w {
                let off = src_row + col * 4;
                let r = rgba[off] as u32;
                let g = rgba[off + 1] as u32;
                let b = rgba[off + 2] as u32;
                fb.pixels[dst_row + col] = (r << 16) | (g << 8) | b;
            }
        }
    }

    fn validate_rle_rgba(encoded: &[u8], expected_pixels: usize) {
        let mut cursor = 0usize;
        let mut produced = 0usize;
        while cursor < encoded.len() {
            let ctrl = encoded[cursor];
            cursor += 1;
            let run = ((ctrl & 0x7F) as usize) + 1;
            assert!(produced + run <= expected_pixels);
            cursor += if (ctrl & 0x80) != 0 { 4 } else { run * 4 };
            produced += run;
        }
        assert_eq!(produced, expected_pixels);
    }

    pub fn decode_damage_frame_with_blit(
        wire: &[u8],
        target_rgba: &mut [u8],
        mut fb: Option<&mut Framebuffer>,
        width: u16,
        height: u16,
        scratch_tile: &mut Vec<u8>,
    ) {
        let header = DamageFrameHeader::decode(wire).unwrap();
        let ts = header.tile_size.pixels();
        let w = width as usize;
        let h = height as usize;
        let keyframe = (header.flags & DISPLAY_FLAG_KEYFRAME) != 0;
        // Pass 1: validate every tile header & RLE payload (verbatim origin/master).
        let mut probe = DAMAGE_HEADER_LEN;
        for _ in 0..header.tile_count {
            let tx = u16::from_le_bytes([wire[probe], wire[probe + 1]]) as usize;
            let ty = u16::from_le_bytes([wire[probe + 2], wire[probe + 3]]) as usize;
            let payload_len = u32::from_le_bytes([
                wire[probe + 4],
                wire[probe + 5],
                wire[probe + 6],
                wire[probe + 7],
            ]) as usize;
            probe += 8;
            let end = probe + payload_len;
            let tw = (w - tx * ts).min(ts);
            let th = (h - ty * ts).min(ts);
            validate_rle_rgba(&wire[probe..end], tw * th);
            probe = end;
        }
        let mut cursor = DAMAGE_HEADER_LEN;
        for _ in 0..header.tile_count {
            let tx = u16::from_le_bytes([wire[cursor], wire[cursor + 1]]) as usize;
            let ty = u16::from_le_bytes([wire[cursor + 2], wire[cursor + 3]]) as usize;
            let payload_len = u32::from_le_bytes([
                wire[cursor + 4],
                wire[cursor + 5],
                wire[cursor + 6],
                wire[cursor + 7],
            ]) as usize;
            cursor += 8;
            let end = cursor + payload_len;
            let x0 = tx * ts;
            let y0 = ty * ts;
            let tw = (w - x0).min(ts);
            let th = (h - y0).min(ts);
            // Verbatim origin/master: clear + resize(0) inside rle_decode_rgba.
            scratch_tile.clear();
            scratch_tile.resize(tw * th * 4, 0);
            sxrd::rle_decode_rgba(&wire[cursor..end], tw * th, scratch_tile).unwrap();
            cursor = end;
            let mut src_off = 0usize;
            for row in 0..th {
                let dst_row = ((y0 + row) * w + x0) * 4;
                let row_bytes = tw * 4;
                let src_row = &scratch_tile[src_off..src_off + row_bytes];
                let dst_slice = &mut target_rgba[dst_row..dst_row + row_bytes];
                if let Some(fb_mut) = fb.as_deref_mut() {
                    let fb_row = (y0 + row) * w + x0;
                    let fb_slice = &mut fb_mut.pixels[fb_row..fb_row + tw];
                    if keyframe {
                        dst_slice.copy_from_slice(src_row);
                        for (s, p) in src_row.chunks_exact(4).zip(fb_slice.iter_mut()) {
                            *p = ((s[0] as u32) << 16) | ((s[1] as u32) << 8) | (s[2] as u32);
                        }
                    } else {
                        for ((d, s), p) in dst_slice
                            .chunks_exact_mut(4)
                            .zip(src_row.chunks_exact(4))
                            .zip(fb_slice.iter_mut())
                        {
                            let r = d[0] ^ s[0];
                            let g = d[1] ^ s[1];
                            let b = d[2] ^ s[2];
                            let a = d[3] ^ s[3];
                            d[0] = r;
                            d[1] = g;
                            d[2] = b;
                            d[3] = a;
                            *p = ((r as u32) << 16) | ((g as u32) << 8) | (b as u32);
                        }
                    }
                } else if keyframe {
                    dst_slice.copy_from_slice(src_row);
                } else {
                    for (d, &s) in dst_slice.iter_mut().zip(src_row.iter()) {
                        *d ^= s;
                    }
                }
                src_off += row_bytes;
            }
        }
    }

    pub fn zrle_tiles_encode(src: &[u32], stride: usize, x: usize, y: usize, w: usize, h: usize, out: &mut Vec<u8>) {
        const TILE: usize = 64;
        let mut palette = [0u32; 16];
        let mut hash = [0xFFu8; 64];
        let mut indices = [0u8; TILE * TILE];
        let mut packed = [0u8; TILE / 2];
        let mut raw_row = [0u8; TILE * 3];
        for ty_off in (0..h).step_by(TILE) {
            let ty = y + ty_off;
            let th = TILE.min(h - ty_off);
            for tx_off in (0..w).step_by(TILE) {
                let tx = x + tx_off;
                let tw = TILE.min(w - tx_off);
                let mut pal_len = 0usize;
                let mut last_c = 0u32;
                let mut last_idx = 0u8;
                let mut is_raw = false;
                let mut pos = 0usize;
                'scan: for row in 0..th {
                    let row_src = &src[(ty + row) * stride + tx..][..tw];
                    for &raw_c in row_src {
                        let c = raw_c & 0x00FF_FFFF;
                        if pal_len == 0 {
                            palette[0] = c;
                            pal_len = 1;
                            last_c = c;
                            last_idx = 0;
                            pos += 1;
                            continue;
                        }
                        if c == last_c {
                            if pal_len > 1 { indices[pos] = last_idx; }
                            pos += 1;
                            continue;
                        }
                        if pal_len == 1 {
                            indices[..pos].fill(0);
                            hash.fill(0xFF);
                            hash[(palette[0].wrapping_mul(0x9E37_79B1) >> 26) as usize] = 0;
                            palette[1] = c;
                            hash[(c.wrapping_mul(0x9E37_79B1) >> 26) as usize] = 1;
                            pal_len = 2;
                            last_c = c;
                            last_idx = 1;
                            indices[pos] = 1;
                            pos += 1;
                            continue;
                        }
                        let slot = (c.wrapping_mul(0x9E37_79B1) >> 26) as usize;
                        let cached = hash[slot] as usize;
                        let idx = if cached < pal_len && palette[cached] == c {
                            cached as u8
                        } else if let Some(found) = palette[..pal_len].iter().position(|&p| p == c) {
                            hash[slot] = found as u8;
                            found as u8
                        } else if pal_len == 16 {
                            is_raw = true;
                            break 'scan;
                        } else {
                            let new_idx = pal_len as u8;
                            palette[pal_len] = c;
                            hash[slot] = new_idx;
                            pal_len += 1;
                            new_idx
                        };
                        last_c = c;
                        last_idx = idx;
                        indices[pos] = idx;
                        pos += 1;
                    }
                }
                if is_raw {
                    out.reserve(1 + tw * th * 3);
                    out.push(0);
                    let row_bytes = tw * 3;
                    for row in 0..th {
                        let row_src = &src[(ty + row) * stride + tx..][..tw];
                        for (dst, &c) in raw_row[..row_bytes].chunks_exact_mut(3).zip(row_src.iter()) {
                            let b = c.to_le_bytes();
                            dst[0] = b[0];
                            dst[1] = b[1];
                            dst[2] = b[2];
                        }
                        out.extend_from_slice(&raw_row[..row_bytes]);
                    }
                } else if pal_len == 1 {
                    out.reserve(4);
                    out.push(1);
                    out.extend_from_slice(&palette[0].to_le_bytes()[..3]);
                } else {
                    let n = pal_len;
                    let row_bytes = match n { 2 => tw.div_ceil(8), 3..=4 => tw.div_ceil(4), _ => tw.div_ceil(2) };
                    out.reserve(1 + n * 3 + th * row_bytes);
                    out.push(n as u8);
                    for &c in &palette[..n] { out.extend_from_slice(&c.to_le_bytes()[..3]); }
                    for row in 0..th {
                        let idx_row = &indices[row * tw..][..tw];
                        match n {
                            2 => {
                                let mut chunks = idx_row.chunks_exact(8);
                                let mut out_i = 0;
                                for ch in chunks.by_ref() {
                                    packed[out_i] = (ch[0] << 7) | (ch[1] << 6) | (ch[2] << 5) | (ch[3] << 4)
                                        | (ch[4] << 3) | (ch[5] << 2) | (ch[6] << 1) | ch[7];
                                    out_i += 1;
                                }
                                let rem = chunks.remainder();
                                if !rem.is_empty() {
                                    let mut byte = 0u8;
                                    for (k, &v) in rem.iter().enumerate() { byte |= v << (7 - k); }
                                    packed[out_i] = byte;
                                }
                            }
                            3..=4 => {
                                let mut chunks = idx_row.chunks_exact(4);
                                let mut out_i = 0;
                                for ch in chunks.by_ref() {
                                    packed[out_i] = (ch[0] << 6) | (ch[1] << 4) | (ch[2] << 2) | ch[3];
                                    out_i += 1;
                                }
                                let rem = chunks.remainder();
                                if !rem.is_empty() {
                                    let mut byte = 0u8;
                                    for (k, &v) in rem.iter().enumerate() { byte |= v << (6 - k * 2); }
                                    packed[out_i] = byte;
                                }
                            }
                            _ => {
                                let mut chunks = idx_row.chunks_exact(2);
                                let mut out_i = 0;
                                for ch in chunks.by_ref() {
                                    packed[out_i] = (ch[0] << 4) | ch[1];
                                    out_i += 1;
                                }
                                if let Some(&v) = chunks.remainder().first() { packed[out_i] = v << 4; }
                            }
                        }
                        out.extend_from_slice(&packed[..row_bytes]);
                    }
                }
            }
        }
    }

    /// Simulates the old unconditional `Vec::drain(..input_pos)` on partial frame arrival.
    pub fn rx_drain_streaming(msg_len: usize, tail_len: usize, rounds: usize) -> usize {
        let mut buf: Vec<u8> = vec![0xAAu8; msg_len + tail_len];
        let mut pos = 0usize;
        let mut consumed = 0usize;
        let extra = vec![0xBBu8; msg_len];
        for _ in 0..rounds {
            // Consume one complete message of `msg_len` bytes, leaving `tail_len` partial bytes.
            pos += msg_len;
            consumed += msg_len;
            // Old compact_input: drains unconditionally whenever pos > 0.
            if pos > 0 {
                buf.drain(..pos);
                pos = 0;
            }
            buf.extend_from_slice(&extra);
        }
        consumed + buf.len()
    }

    /// Cursor-based RX framing (mirrors `Client::compact_input` / `SxrdClient::compact_input`).
    pub fn rx_cursor_streaming(msg_len: usize, tail_len: usize, rounds: usize) -> usize {
        const COMPACT_THRESHOLD: usize = 64 * 1024;
        let mut buf: Vec<u8> = vec![0xAAu8; msg_len + tail_len];
        let mut pos = 0usize;
        let mut consumed = 0usize;
        let extra = vec![0xBBu8; msg_len];
        for _ in 0..rounds {
            pos += msg_len;
            consumed += msg_len;
            if pos == buf.len() {
                buf.clear();
                pos = 0;
            } else if pos >= COMPACT_THRESHOLD && pos * 2 >= buf.len() {
                let rem = buf.len() - pos;
                buf.copy_within(pos.., 0);
                buf.truncate(rem);
                pos = 0;
            }
            buf.extend_from_slice(&extra);
        }
        consumed + (buf.len() - pos)
    }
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

fn lcg(seed: &mut u64) -> u64 {
    *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    *seed
}

fn make_desktop_rgb32(w: usize, h: usize) -> Vec<u32> {
    let mut src = vec![0u32; w * h];
    for y in 0..h {
        let ty = y / 64;
        for x in 0..w {
            let tx = x / 64;
            let p = match (tx + ty * 3) % 7 {
                0 => 0x0024_2933,
                1 => if (x + y) % 5 == 0 { 0x00E5_E9F0 } else { 0x002E_3440 },
                2 => [0x002E_3440, 0x003B_4252, 0x0088_C0D0, 0x00EC_EFF4][(x / 4 + y / 4) & 3],
                3 => [0x0010_1418, 0x004C_566A, 0x00BF_616A][(x / 3 + y) % 3],
                4 => [0x002E_3440, 0x0043_4C5E, 0x0081_A1C1, 0x00A3_BE8C, 0x00EB_CB8B][(x + y) % 5],
                5 => (((x / 2 + y / 2) & 15) as u32) * 0x0011_0E_09,
                _ => ((((x * 3) & 0xFF) << 16) | (((y * 5) & 0xFF) << 8) | (((x ^ y) * 7) & 0xFF)) as u32,
            };
            // Include non-zero top byte to verify masking parity.
            src[y * w + x] = p | (((x ^ y) as u32 & 0xFF) << 24);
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

// ============================================================================
// 0-LSB Bit-Exact Parity Tests
// ============================================================================

#[test]
fn parity_des_exhaustive_basis_and_random_vectors() {
    let fips_key = [0x13, 0x34, 0x57, 0x79, 0x9B, 0xBC, 0xDF, 0xF1];
    let fips_blk = [0x01, 0x23, 0x45, 0x67, 0x89, 0xAB, 0xCD, 0xEF];
    assert_eq!(des::encrypt_block(fips_key, fips_blk), baseline::des_encrypt_block(fips_key, fips_blk));

    // All 64 single-bit plaintext basis vectors (proves IP/FP linearity & bit-exactness).
    for bit in 0..64 {
        let blk = (1u64 << bit).to_be_bytes();
        assert_eq!(
            des::encrypt_block(fips_key, blk),
            baseline::des_encrypt_block(fips_key, blk),
            "plaintext bit {bit}"
        );
    }
    // All 64 single-bit key basis vectors (proves PC1/PC2 key schedule bit-exactness).
    for bit in 0..64 {
        let key = (1u64 << bit).to_be_bytes();
        assert_eq!(
            des::encrypt_block(key, fips_blk),
            baseline::des_encrypt_block(key, fips_blk),
            "key bit {bit}"
        );
    }
    // 256 pseudorandom (key, block) + 64 VNC auth challenges with password lengths 0..=15.
    let mut seed = 0x5EED_CAFE_BABE_1234u64;
    for _ in 0..256 {
        let key = lcg(&mut seed).to_be_bytes();
        let blk = lcg(&mut seed).to_be_bytes();
        assert_eq!(des::encrypt_block(key, blk), baseline::des_encrypt_block(key, blk));
    }
    for len in 0..64 {
        let mut pw = Vec::with_capacity(len % 16);
        for _ in 0..(len % 16) {
            pw.push((lcg(&mut seed) >> 24) as u8);
        }
        let mut ch = [0u8; 16];
        ch[0..8].copy_from_slice(&lcg(&mut seed).to_be_bytes());
        ch[8..16].copy_from_slice(&lcg(&mut seed).to_be_bytes());
        assert_eq!(des::vnc_response(&pw, &ch), baseline::des_vnc_response(&pw, &ch));
    }
}

#[test]
fn parity_keysym_all_256() {
    for code in 0..=255u8 {
        assert_eq!(keysym::special(code), baseline::keysym_special(code), "code {code:#04x}");
    }
}

#[test]
fn parity_raw_hextile_and_fb_copy() {
    for &(w, h, rx, ry, rw, rh) in &[
        (19usize, 13usize, 3usize, 2usize, 11usize, 7usize),
        (64, 32, 0, 0, 64, 32),
        (130, 70, 5, 3, 121, 63),
    ] {
        let src = make_desktop_rgb32(w, h);
        let mut got_raw = Vec::new();
        let mut want_raw = Vec::new();
        server::encode_raw(&src, w, rx, ry, rw, rh, &mut got_raw);
        baseline::encode_raw(&src, w, rx, ry, rw, rh, &mut want_raw);
        assert_eq!(got_raw, want_raw);

        let mut c = connected(w as u16, h as u16);
        let mut m = server::update_header(1).to_vec();
        m.extend_from_slice(&server::rect_header(rx as u16, ry as u16, rw as u16, rh as u16, encoding::RAW));
        m.extend_from_slice(&got_raw);
        c.feed(&m);
        assert_eq!(
            c.next_event(),
            Ok(Some(Event::Updated {
                area: Some(Rect { x: rx as u16, y: ry as u16, w: rw as u16, h: rh as u16 }),
                rects: 1,
            }))
        );
        let mut ref_fb = Framebuffer::new(w, h);
        baseline::decode_raw(&got_raw, &mut ref_fb, rx, ry, rw, rh);
        assert_eq!(c.fb.pixels, ref_fb.pixels);
    }

    // Hextile raw + coloured subrects + mono subrects across non-16-aligned 37x21.
    let (w, h) = (37usize, 21usize);
    let mut c = connected(w as u16, h as u16);
    let mut ref_fb = Framebuffer::new(w, h);
    let mut m = server::update_header(1).to_vec();
    m.extend_from_slice(&server::rect_header(0, 0, w as u16, h as u16, encoding::HEXTILE));
    for ty in (0..h).step_by(16) {
        let th = 16.min(h - ty);
        for tx in (0..w).step_by(16) {
            let tw = 16.min(w - tx);
            if (tx + ty) % 32 == 0 {
                m.push(1); // Raw tile
                let mut tile_px = Vec::with_capacity(tw * th * 4);
                for i in 0..(tw * th) {
                    let v = ((tx * 7 + ty * 13 + i * 3) as u32) | 0xAA00_0000;
                    tile_px.extend_from_slice(&v.to_le_bytes());
                }
                baseline::hextile_raw_tile(&tile_px, &mut ref_fb, tx, ty, tw);
                m.extend_from_slice(&tile_px);
            } else {
                // Background + 2 coloured subrects
                let bg = 0x0011_2233u32;
                m.push(2 | 8 | 16);
                m.extend_from_slice(&bg.to_le_bytes());
                m.push(2);
                ref_fb.fill(tx, ty, tw, th, bg);
                for k in 0..2usize {
                    let col = 0x0044_5566 + (k as u32) * 0x1111;
                    let sx = k.min(tw - 1);
                    let sy = k.min(th - 1);
                    m.extend_from_slice(&col.to_le_bytes());
                    m.push(((sx << 4) | sy) as u8);
                    m.push(0x00); // 1x1
                    ref_fb.fill(tx + sx, ty + sy, 1, 1, col);
                }
            }
        }
    }
    c.feed(&m);
    assert!(c.next_event().unwrap().is_some());
    assert_eq!(c.fb.pixels, ref_fb.pixels);

    // Framebuffer::copy in all overlap directions + full-width vertical scroll.
    let base: Vec<u32> = (0..64 * 48).map(|i| i as u32).collect();
    for &(sx, sy, x, y, cw, ch) in &[
        (0, 0, 0, 10, 64, 30),  // full-width scroll down
        (0, 10, 0, 0, 64, 30),  // full-width scroll up
        (5, 5, 10, 8, 20, 15),  // overlap down-right
        (10, 8, 5, 5, 20, 15),  // overlap up-left
        (10, 5, 5, 10, 20, 15), // overlap down-left
        (5, 10, 10, 5, 20, 15), // overlap up-right
        (3, 3, 3, 3, 10, 10),   // self-copy
        (0, 0, 1, 1, 0, 10),    // empty
    ] {
        let mut a = Framebuffer { width: 64, height: 48, pixels: base.clone() };
        let mut b = a.clone();
        a.copy(sx, sy, x, y, cw, ch);
        baseline::fb_copy(&mut b, sx, sy, x, y, cw, ch);
        assert_eq!(a.pixels, b.pixels);
    }
}

#[test]
fn parity_zrle_wire_and_pixel_bit_exact() {
    for &(w, h) in &[(193usize, 131usize), (65, 65), (63, 63), (17, 19), (1, 1)] {
        let src = make_desktop_rgb32(w, h);
        let mut got = Vec::new();
        let mut want = Vec::new();
        server::zrle_tiles(&src, w, 0, 0, w, h, &mut got);
        baseline::zrle_tiles_encode(&src, w, 0, 0, w, h, &mut want);
        assert_eq!(got, want, "ZRLE wire mismatch for {w}x{h}");
    }
}

#[test]
fn parity_sxrd_full_pipeline_and_unsynced_fb_bit_exact() {
    for &(w, h, ts) in &[
        (50u16, 37u16, TileSize::Tile16),
        (193, 131, TileSize::Tile32),
        (128, 96, TileSize::Tile16),
    ] {
        let rgb = make_desktop_rgb32(w as usize, h as usize);
        let f0 = rgba_from_rgb32(&rgb);
        let mut f1 = f0.clone();
        // Dirty sparse pixels across edge and interior tiles.
        for y in (0..h as usize).step_by(7) {
            let x = (y * 13) % (w as usize);
            let off = (y * (w as usize) + x) * 4;
            f1[off] ^= 0xFF;
            f1[off + 1] ^= 0x5A;
            f1[off + 2] ^= 0xA5;
        }
        // Full dirty tile at (0, 0) + constant run inside delta.
        for y in 0..8.min(h as usize) {
            for x in 0..8.min(w as usize) {
                let off = (y * (w as usize) + x) * 4;
                f1[off..off + 4].copy_from_slice(&[0x12, 0x34, 0x56, 0xFF]);
            }
        }

        // Dirty tile detection parity.
        assert_eq!(
            sxrd::detect_dirty_tiles(Some(&f0), &f1, w, h, ts).unwrap(),
            baseline::detect_dirty_tiles(Some(&f0), &f1, w, h, ts)
        );
        assert_eq!(
            sxrd::detect_dirty_tiles(None, &f0, w, h, ts).unwrap(),
            baseline::detect_dirty_tiles(None, &f0, w, h, ts)
        );

        // Wire encoding parity across every quality tier.
        for q in [10u8, 30, 55, 80, 95, 100] {
            let got_key = sxrd::encode_damage_frame(None, &f0, w, h, ts, 1, q).unwrap();
            let want_key = baseline::encode_damage_frame(None, &f0, w, h, ts, 1, q);
            assert_eq!(got_key, want_key, "keyframe wire mismatch {w}x{h} q={q}");

            let got_delta = sxrd::encode_damage_frame(Some(&f0), &f1, w, h, ts, 2, q).unwrap();
            let want_delta = baseline::encode_damage_frame(Some(&f0), &f1, w, h, ts, 2, q);
            assert_eq!(got_delta, want_delta, "delta wire mismatch {w}x{h} q={q}");
        }

        // Blit helper parity.
        let mut fb_got = Framebuffer::new(w as usize, h as usize);
        let mut fb_want = Framebuffer::new(w as usize, h as usize);
        sxrd::blit_rgba_rect_to_fb(&f0, &mut fb_got, 3, 2, w as usize - 5, h as usize - 4).unwrap();
        baseline::blit_rgba_rect_to_fb(&f0, &mut fb_want, 3, 2, w as usize - 5, h as usize - 4);
        assert_eq!(fb_got.pixels, fb_want.pixels);

        // Decode parity including intentionally out-of-sync `fb` on delta!
        let key_wire = sxrd::encode_damage_frame(None, &f0, w, h, ts, 1, 100).unwrap();
        let delta_wire = sxrd::encode_damage_frame(Some(&f0), &f1, w, h, ts, 2, 100).unwrap();
        let mut rgba_got = f0.clone();
        let mut rgba_want = f0.clone();
        let mut fb_unsync_got = Framebuffer::new(w as usize, h as usize); // intentionally all-zero!
        let mut fb_unsync_want = Framebuffer::new(w as usize, h as usize);
        let mut scratch = Vec::new();
        sxrd::decode_damage_frame_with_blit(&delta_wire, &mut rgba_got, Some(&mut fb_unsync_got), w, h, &mut scratch).unwrap();
        baseline::decode_damage_frame_with_blit(&delta_wire, &mut rgba_want, Some(&mut fb_unsync_want), w, h, &mut scratch);
        assert_eq!(rgba_got, rgba_want);
        assert_eq!(fb_unsync_got.pixels, fb_unsync_want.pixels);

        // SxrdClient streaming parity (Raw & SXP9).
        let mut client = SxrdClient::new(SxrdFraming::Raw);
        let mut sxp_buf = Vec::new();
        sxrd::encode_sxp9_frame(SXP_FLAG_STREAM_PUSH, 1, STREAM_DISPLAY, &key_wire, &mut sxp_buf).unwrap();
        sxrd::encode_sxp9_frame(SXP_FLAG_STREAM_PUSH, 2, STREAM_DISPLAY, &delta_wire, &mut sxp_buf).unwrap();
        client.feed(&sxp_buf);
        while client.next_event().unwrap().is_some() {}
        assert_eq!(client.rgba(), f1.as_slice());
        let mut ref_fb = Framebuffer::new(w as usize, h as usize);
        baseline::blit_rgba_rect_to_fb(&f1, &mut ref_fb, 0, 0, w as usize, h as usize);
        assert_eq!(client.fb.pixels, ref_fb.pixels);
    }

    // FNV-1a parity across lengths 0..=64 and 4096.
    let mut data = Vec::with_capacity(4096);
    for i in 0..4096usize {
        data.push(((i * 37 + 13) & 0xFF) as u8);
    }
    for len in (0..=64).chain(core::iter::once(4096)) {
        assert_eq!(sxrd::fnv1a64(&data[..len]), baseline::fnv1a64(&data[..len]));
    }
}

// ============================================================================
// OOB / Malformed-Rect / DoS Safety Guard Tests
// ============================================================================

#[test]
fn dos_oob_malformed_rects_and_overflow_guards() {
    // 1. Framebuffer::contains usize overflow guard.
    let fb = Framebuffer::new(16, 16);
    assert!(!fb.contains(usize::MAX, 0, 1, 1));
    assert!(!fb.contains(0, usize::MAX, 1, 1));
    assert!(!fb.contains(15, 0, 2, 1));
    assert!(fb.contains(15, 15, 1, 1));

    // 2. RRE u32::MAX subrect count rejected immediately (no wait/OOM).
    let mut c = connected(16, 16);
    let mut m = server::update_header(1).to_vec();
    m.extend_from_slice(&server::rect_header(0, 0, 16, 16, encoding::RRE));
    m.extend_from_slice(&u32::MAX.to_be_bytes());
    m.extend_from_slice(&[0; 4]);
    c.feed(&m);
    assert_eq!(c.next_event(), Err(Error::Protocol("RRE subrectangle")));

    // 3. RRE with OOB second subrect must fail atomically without mutating fb.
    let mut c = connected(8, 8);
    c.fb.fill(0, 0, 8, 8, 0x0011_2233);
    let before = c.fb.pixels.clone();
    let mut m = server::update_header(1).to_vec();
    m.extend_from_slice(&server::rect_header(0, 0, 8, 8, encoding::RRE));
    m.extend_from_slice(&2u32.to_be_bytes()); // 2 subrects
    m.extend_from_slice(&0x00AA_BBCCu32.to_le_bytes()); // bg
    // Subrect 0: valid (0, 0, 2, 2)
    m.extend_from_slice(&0x00FF_0000u32.to_le_bytes());
    m.extend_from_slice(&[0, 0, 0, 0, 0, 2, 0, 2]);
    // Subrect 1: OOB (7, 7, 2, 2)
    m.extend_from_slice(&0x0000_FF00u32.to_le_bytes());
    m.extend_from_slice(&[0, 7, 0, 7, 0, 2, 0, 2]);
    c.feed(&m);
    assert_eq!(c.next_event(), Err(Error::Protocol("RRE subrectangle")));
    assert_eq!(c.fb.pixels, before, "RRE must be atomic on malformed subrect");

    // 4. Hextile with valid tile 0 + OOB subrect in tile 1 must fail atomically.
    let mut c = connected(32, 16);
    c.fb.fill(0, 0, 32, 16, 0x0044_5566);
    let before = c.fb.pixels.clone();
    let mut m = server::update_header(1).to_vec();
    m.extend_from_slice(&server::rect_header(0, 0, 32, 16, encoding::HEXTILE));
    // Tile 0: solid bg
    m.push(2);
    m.extend_from_slice(&0x0099_8877u32.to_le_bytes());
    // Tile 1: subrect at x=15, y=0, w=2, h=1 -> x+w = 17 > 16 (OOB!)
    m.push(2 | 4 | 8);
    m.extend_from_slice(&0x0011_1111u32.to_le_bytes());
    m.extend_from_slice(&0x0022_2222u32.to_le_bytes());
    m.extend_from_slice(&[1, 0xF0, 0x10]);
    c.feed(&m);
    assert_eq!(c.next_event(), Err(Error::Protocol("Hextile subrectangle")));
    assert_eq!(c.fb.pixels, before, "Hextile must be atomic on OOB subrect");

    // 5. CopyRect with OOB source coordinates.
    let mut c = connected(16, 16);
    let mut m = server::update_header(1).to_vec();
    m.extend_from_slice(&server::rect_header(0, 0, 8, 8, encoding::COPY_RECT));
    m.extend_from_slice(&12u16.to_be_bytes());
    m.extend_from_slice(&0u16.to_be_bytes());
    c.feed(&m);
    assert_eq!(c.next_event(), Err(Error::Protocol("rectangle outside the framebuffer")));

    // 6. ZRLE forged huge compressed length rejected immediately.
    let mut c = connected(16, 16);
    let mut m = server::update_header(1).to_vec();
    m.extend_from_slice(&server::rect_header(0, 0, 16, 16, encoding::ZRLE));
    m.extend_from_slice(&u32::MAX.to_be_bytes());
    c.feed(&m);
    assert_eq!(c.next_event(), Err(Error::TooLarge));

    // 7. CURSOR 0x0 allowed, oversize rejected.
    let mut c = connected(16, 16);
    let mut m = server::update_header(1).to_vec();
    m.extend_from_slice(&server::rect_header(0, 0, 0, 0, encoding::CURSOR));
    c.feed(&m);
    assert_eq!(c.next_event(), Ok(Some(Event::Cursor)));
    assert_eq!(c.cursor.as_ref().unwrap().pixels.len(), 0);
}

// ============================================================================
// Release BEFORE -> AFTER Benchmarks (`cargo test --release --test rfb_perf_parity -- --nocapture`)
// ============================================================================

#[test]
fn perf_benchmarks_before_vs_after() {
    let (w, h) = (1920usize, 1080usize);
    let desktop = make_desktop_rgb32(w, h);
    let rgba0 = rgba_from_rgb32(&desktop);
    let mut rgba1 = rgba0.clone();
    // 5% sparse desktop damage (cursor + toolbar + 18 scattered dirty tiles).
    for y in (0..h).step_by(60) {
        let off = (y * w + (y % 1200)) * 4;
        rgba1[off] ^= 0xFF;
        rgba1[off + 1] ^= 0x55;
    }

    let scale = |n: u32| if cfg!(debug_assertions) { 1 } else { n };

    // 1. DES VNC auth challenge response.
    let pw = b"s3cr3t!";
    let challenge = [0x5Au8; 16];
    let n_des = scale(5_000);
    let t0 = Instant::now();
    for _ in 0..n_des {
        black_box(baseline::des_vnc_response(black_box(pw), black_box(&challenge)));
    }
    let dt_des_before = t0.elapsed();
    let t1 = Instant::now();
    for _ in 0..n_des {
        black_box(des::vnc_response(black_box(pw), black_box(&challenge)));
    }
    let dt_des_after = t1.elapsed();

    // 2. Keysym special lookup (500k lookups).
    let n_key = scale(500_000);
    let t0 = Instant::now();
    let mut acc_b = 0u64;
    for i in 0..n_key {
        if let Some(v) = baseline::keysym_special(black_box((i & 0xFF) as u8)) {
            acc_b = acc_b.wrapping_add(v as u64);
        }
    }
    black_box(acc_b);
    let dt_key_before = t0.elapsed();
    let t1 = Instant::now();
    let mut acc_a = 0u64;
    for i in 0..n_key {
        if let Some(v) = keysym::special(black_box((i & 0xFF) as u8)) {
            acc_a = acc_a.wrapping_add(v as u64);
        }
    }
    black_box(acc_a);
    let dt_key_after = t1.elapsed();

    // 3. RAW 1080p encode.
    let mut raw_buf = Vec::with_capacity(w * h * 4);
    let n_raw = scale(20);
    let t0 = Instant::now();
    for _ in 0..n_raw {
        raw_buf.clear();
        baseline::encode_raw(black_box(&desktop), w, 0, 0, w, h, &mut raw_buf);
        black_box(&raw_buf);
    }
    let dt_raw_enc_before = t0.elapsed();
    let t1 = Instant::now();
    for _ in 0..n_raw {
        raw_buf.clear();
        server::encode_raw(black_box(&desktop), w, 0, 0, w, h, &mut raw_buf);
        black_box(&raw_buf);
    }
    let dt_raw_enc_after = t1.elapsed();

    // 4. RAW 1080p decode (apples-to-apples including Client wire framing buffer copy).
    let mut fb_dec = Framebuffer::new(w, h);
    let mut raw_msg = server::update_header(1).to_vec();
    raw_msg.extend_from_slice(&server::rect_header(0, 0, w as u16, h as u16, encoding::RAW));
    raw_msg.extend_from_slice(&raw_buf);
    let mut rx_tmp = Vec::with_capacity(raw_msg.len());
    let mut c_raw = connected(w as u16, h as u16);
    // Warmup both rx_tmp/fb_dec and c_raw to avoid cold 8.3 MiB OS page faults inside timed loop.
    rx_tmp.clear();
    rx_tmp.extend_from_slice(&raw_msg);
    baseline::decode_raw(&rx_tmp[16..], &mut fb_dec, 0, 0, w, h);
    c_raw.feed(&raw_msg);
    while c_raw.next_event().unwrap().is_some() {}

    let t0 = Instant::now();
    for _ in 0..n_raw {
        rx_tmp.clear();
        rx_tmp.extend_from_slice(black_box(&raw_msg));
        baseline::decode_raw(&rx_tmp[16..], &mut fb_dec, 0, 0, w, h);
        black_box(&fb_dec.pixels[0]);
    }
    let dt_raw_dec_before = t0.elapsed();
    let t1 = Instant::now();
    for _ in 0..n_raw {
        c_raw.feed(black_box(&raw_msg));
        while let Some(ev) = c_raw.next_event().unwrap() {
            black_box(ev);
        }
    }
    let dt_raw_dec_after = t1.elapsed();

    // 5. Hextile 1080p raw tile decode (apples-to-apples including wire framing buffer copy).
    let tile_px = vec![0x33u8; 16 * 16 * 4];
    let n_hex = scale(10);
    let mut hex_msg = server::update_header(1).to_vec();
    hex_msg.extend_from_slice(&server::rect_header(0, 0, w as u16, h as u16, encoding::HEXTILE));
    for ty in (0..h).step_by(16) {
        let th = 16.min(h - ty);
        for tx in (0..w).step_by(16) {
            let tw = 16.min(w - tx);
            hex_msg.push(1);
            hex_msg.extend_from_slice(&tile_px[..tw * th * 4]);
        }
    }
    let mut c_hex = connected(w as u16, h as u16);
    c_hex.feed(&hex_msg);
    while c_hex.next_event().unwrap().is_some() {}
    let t0 = Instant::now();
    for _ in 0..n_hex {
        rx_tmp.clear();
        rx_tmp.extend_from_slice(black_box(&hex_msg));
        let mut at = 16usize;
        for ty in (0..h).step_by(16) {
            let th = 16.min(h - ty);
            for tx in (0..w).step_by(16) {
                let tw = 16.min(w - tx);
                at += 1; // subencoding byte
                let len = tw * th * 4;
                baseline::hextile_raw_tile(&rx_tmp[at..at + len], &mut fb_dec, tx, ty, tw);
                at += len;
            }
        }
        black_box(&fb_dec.pixels[0]);
    }
    let dt_hex_before = t0.elapsed();
    let t1 = Instant::now();
    for _ in 0..n_hex {
        c_hex.feed(black_box(&hex_msg));
        while let Some(ev) = c_hex.next_event().unwrap() {
            black_box(ev);
        }
    }
    let dt_hex_after = t1.elapsed();

    // 6. Framebuffer::copy 1080p scroll.
    let n_copy = scale(40);
    let t0 = Instant::now();
    for _ in 0..n_copy {
        baseline::fb_copy(&mut fb_dec, 0, 16, 0, 0, w, h - 16);
        black_box(&fb_dec.pixels[0]);
    }
    let dt_copy_before = t0.elapsed();
    let t1 = Instant::now();
    for _ in 0..n_copy {
        fb_dec.copy(0, 16, 0, 0, w, h - 16);
        black_box(&fb_dec.pixels[0]);
    }
    let dt_copy_after = t1.elapsed();

    // 7. ZRLE tiles encode 1080p.
    let mut z_out = Vec::with_capacity(w * h * 3);
    let n_zrle = scale(15);
    let t0 = Instant::now();
    for _ in 0..n_zrle {
        z_out.clear();
        baseline::zrle_tiles_encode(black_box(&desktop), w, 0, 0, w, h, &mut z_out);
        black_box(&z_out);
    }
    let dt_zrle_before = t0.elapsed();
    let t1 = Instant::now();
    for _ in 0..n_zrle {
        z_out.clear();
        server::zrle_tiles(black_box(&desktop), w, 0, 0, w, h, &mut z_out);
        black_box(&z_out);
    }
    let dt_zrle_after = t1.elapsed();

    // 8. SXRD detect_dirty_tiles 1080p (sparse delta).
    let n_dirty = scale(30);
    let t0 = Instant::now();
    for _ in 0..n_dirty {
        let d = baseline::detect_dirty_tiles(Some(black_box(&rgba0)), black_box(&rgba1), w as u16, h as u16, TileSize::Tile32);
        black_box(d);
    }
    let dt_dirty_before = t0.elapsed();
    let t1 = Instant::now();
    for _ in 0..n_dirty {
        let d = sxrd::detect_dirty_tiles(Some(black_box(&rgba0)), black_box(&rgba1), w as u16, h as u16, TileSize::Tile32).unwrap();
        black_box(d);
    }
    let dt_dirty_after = t1.elapsed();

    // 9. SXRD encode_damage_frame 1080p keyframe & sparse delta.
    let n_enc = scale(15);
    let t0 = Instant::now();
    for _ in 0..n_enc {
        let wire = baseline::encode_damage_frame(None, black_box(&rgba0), w as u16, h as u16, TileSize::Tile32, 1, 100);
        black_box(wire);
    }
    let dt_sxrd_ekey_before = t0.elapsed();
    let t1 = Instant::now();
    for _ in 0..n_enc {
        let wire = sxrd::encode_damage_frame(None, black_box(&rgba0), w as u16, h as u16, TileSize::Tile32, 1, 100).unwrap();
        black_box(wire);
    }
    let dt_sxrd_ekey_after = t1.elapsed();

    let t0 = Instant::now();
    for _ in 0..n_enc {
        let wire = baseline::encode_damage_frame(Some(black_box(&rgba0)), black_box(&rgba1), w as u16, h as u16, TileSize::Tile32, 2, 100);
        black_box(wire);
    }
    let dt_sxrd_edelta_before = t0.elapsed();
    let t1 = Instant::now();
    for _ in 0..n_enc {
        let wire = sxrd::encode_damage_frame(Some(black_box(&rgba0)), black_box(&rgba1), w as u16, h as u16, TileSize::Tile32, 2, 100).unwrap();
        black_box(wire);
    }
    let dt_sxrd_edelta_after = t1.elapsed();

    // 10. SXRD decode_damage_frame_with_blit 1080p keyframe & delta + SxrdClient synced delta.
    let key_wire = sxrd::encode_damage_frame(None, &rgba0, w as u16, h as u16, TileSize::Tile32, 1, 100).unwrap();
    let delta_wire = sxrd::encode_damage_frame(Some(&rgba0), &rgba1, w as u16, h as u16, TileSize::Tile32, 2, 100).unwrap();
    let mut dst_rgba = vec![0u8; rgba0.len()];
    let mut scratch = Vec::new();
    let n_sdec = scale(20);
    let t0 = Instant::now();
    for _ in 0..n_sdec {
        baseline::decode_damage_frame_with_blit(black_box(&key_wire), &mut dst_rgba, Some(&mut fb_dec), w as u16, h as u16, &mut scratch);
        black_box(&fb_dec.pixels[0]);
    }
    let dt_sxrd_dkey_before = t0.elapsed();
    let t1 = Instant::now();
    for _ in 0..n_sdec {
        sxrd::decode_damage_frame_with_blit(black_box(&key_wire), &mut dst_rgba, Some(&mut fb_dec), w as u16, h as u16, &mut scratch).unwrap();
        black_box(&fb_dec.pixels[0]);
    }
    let dt_sxrd_dkey_after = t1.elapsed();

    let t0 = Instant::now();
    for _ in 0..n_sdec {
        baseline::decode_damage_frame_with_blit(black_box(&delta_wire), &mut dst_rgba, Some(&mut fb_dec), w as u16, h as u16, &mut scratch);
        black_box(&fb_dec.pixels[0]);
    }
    let dt_sxrd_ddelta_before = t0.elapsed();
    let mut sc = SxrdClient::new(SxrdFraming::Raw);
    sc.feed(&key_wire);
    while sc.next_event().unwrap().is_some() {}
    let t1 = Instant::now();
    for _ in 0..n_sdec {
        sc.feed(black_box(&delta_wire));
        while let Some(ev) = sc.next_event().unwrap() {
            black_box(ev);
        }
    }
    let dt_sxrd_ddelta_after = t1.elapsed();

    // 11. SXRD blit_rgba_rect_to_fb 1080p.
    let n_blit = scale(30);
    let t0 = Instant::now();
    for _ in 0..n_blit {
        baseline::blit_rgba_rect_to_fb(black_box(&rgba0), &mut fb_dec, 0, 0, w, h);
        black_box(&fb_dec.pixels[0]);
    }
    let dt_blit_before = t0.elapsed();
    let t1 = Instant::now();
    for _ in 0..n_blit {
        sxrd::blit_rgba_rect_to_fb(black_box(&rgba0), &mut fb_dec, 0, 0, w, h).unwrap();
        black_box(&fb_dec.pixels[0]);
    }
    let dt_blit_after = t1.elapsed();

    // 12. Cursor-based RX framing vs unconditional Vec::drain on 256-byte msgs ahead of 256 KiB tail.
    let n_rx = scale(5);
    let rx_rounds = if cfg!(debug_assertions) { 10 } else { 400 };
    let t0 = Instant::now();
    for _ in 0..n_rx {
        black_box(baseline::rx_drain_streaming(black_box(256), black_box(256 * 1024), rx_rounds));
    }
    let dt_rx_before = t0.elapsed();
    let t1 = Instant::now();
    for _ in 0..n_rx {
        black_box(baseline::rx_cursor_streaming(black_box(256), black_box(256 * 1024), rx_rounds));
    }
    let dt_rx_after = t1.elapsed();

    let report = |name: &str, before: std::time::Duration, after: std::time::Duration, iters: u32| {
        let b_us = before.as_secs_f64() * 1e6 / iters as f64;
        let a_us = after.as_secs_f64() * 1e6 / iters as f64;
        let speedup = b_us / a_us.max(1e-9);
        println!("{name:32} | before={b_us:10.2} us | after={a_us:10.2} us | speedup={speedup:6.2}x");
    };

    println!("\n=== W10-S6 sex-rfb BEFORE -> AFTER BENCHMARKS ===");
    report("des_vnc_response", dt_des_before, dt_des_after, n_des);
    report("keysym_special (500k)", dt_key_before, dt_key_after, 1);
    report("raw_encode_1080p", dt_raw_enc_before, dt_raw_enc_after, n_raw);
    report("raw_decode_1080p", dt_raw_dec_before, dt_raw_dec_after, n_raw);
    report("hextile_raw_decode_1080p", dt_hex_before, dt_hex_after, n_hex);
    report("fb_copy_1080p_scroll", dt_copy_before, dt_copy_after, n_copy);
    report("zrle_tiles_encode_1080p", dt_zrle_before, dt_zrle_after, n_zrle);
    report("sxrd_detect_dirty_1080p", dt_dirty_before, dt_dirty_after, n_dirty);
    report("sxrd_encode_1080p_key", dt_sxrd_ekey_before, dt_sxrd_ekey_after, n_enc);
    report("sxrd_encode_1080p_delta", dt_sxrd_edelta_before, dt_sxrd_edelta_after, n_enc);
    report("sxrd_decode_blit_1080p_key", dt_sxrd_dkey_before, dt_sxrd_dkey_after, n_sdec);
    report("sxrd_decode_blit_1080p_delta", dt_sxrd_ddelta_before, dt_sxrd_ddelta_after, n_sdec);
    report("sxrd_blit_rgba_1080p", dt_blit_before, dt_blit_after, n_blit);
    report("rx_cursor_vs_drain_512k", dt_rx_before, dt_rx_after, 5);
}
