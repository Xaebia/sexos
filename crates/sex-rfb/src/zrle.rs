// SPDX-License-Identifier: GPL-3.0-only
//! ZRLE's tiles (RFC 6143 section 7.7.6), after and before zlib. With
//! [`PixelFormat::RGB32`](crate::PixelFormat::RGB32) a CPIXEL is the low three bytes:
//! blue, green, red.
use crate::{Error, Framebuffer, Reader};
use alloc::vec::Vec;

const TILE: usize = 64;
const BAD: Error = Error::Protocol("ZRLE tile");

fn cpixel(r: &mut Reader) -> Result<u32, Error> {
    let b = r.bytes(3).ok_or(BAD)?;
    Ok(u32::from_le_bytes([b[0], b[1], b[2], 0]))
}

fn run_length(r: &mut Reader) -> Result<usize, Error> {
    let mut n = 1;
    loop {
        let b = r.u8().ok_or(BAD)?;
        n += b as usize;
        if b != 255 { return Ok(n); }
        if n > TILE * TILE { return Err(BAD); }
    }
}

fn tiles(x: usize, y: usize, w: usize, h: usize) -> impl Iterator<Item = (usize, usize, usize, usize)> {
    (0..h).step_by(TILE).flat_map(move |ty| (0..w).step_by(TILE).map(move |tx| (x + tx, y + ty, TILE.min(w - tx), TILE.min(h - ty))))
}

/// Paints the decompressed tile data of a `w` by `h` rectangle at `(x, y)`.
pub fn decode(data: &[u8], fb: &mut Framebuffer, x: usize, y: usize, w: usize, h: usize) -> Result<(), Error> {
    let mut r = Reader::new(data);
    let mut palette = [0u32; 128];
    let fb_width = fb.width;
    for (tx, ty, tw, th) in tiles(x, y, w, h) {
        let total = tw * th;
        let sub = r.u8().ok_or(BAD)?;
        match sub {
            0 => {
                let raw = r.bytes(total * 3).ok_or(BAD)?;
                let row_bytes = tw * 3;
                for row in 0..th {
                    let dst = &mut fb.pixels[(ty + row) * fb_width + tx..][..tw];
                    let src = &raw[row * row_bytes..][..row_bytes];
                    for (d, b) in dst.iter_mut().zip(src.chunks_exact(3)) {
                        *d = u32::from_le_bytes([b[0], b[1], b[2], 0]);
                    }
                }
            }
            1 => {
                let c = cpixel(&mut r)?;
                fb.fill(tx, ty, tw, th, c);
            }
            2 => {
                palette[0] = cpixel(&mut r)?;
                palette[1] = cpixel(&mut r)?;
                let row_bytes = tw.div_ceil(8);
                for row in 0..th {
                    let packed = r.bytes(row_bytes).ok_or(BAD)?;
                    let dst = &mut fb.pixels[(ty + row) * fb_width + tx..][..tw];
                    let mut col = 0;
                    for &byte in packed {
                        let take = (tw - col).min(8);
                        if take == 8 {
                            dst[col] = palette[((byte >> 7) & 1) as usize];
                            dst[col + 1] = palette[((byte >> 6) & 1) as usize];
                            dst[col + 2] = palette[((byte >> 5) & 1) as usize];
                            dst[col + 3] = palette[((byte >> 4) & 1) as usize];
                            dst[col + 4] = palette[((byte >> 3) & 1) as usize];
                            dst[col + 5] = palette[((byte >> 2) & 1) as usize];
                            dst[col + 6] = palette[((byte >> 1) & 1) as usize];
                            dst[col + 7] = palette[(byte & 1) as usize];
                        } else {
                            for k in 0..take {
                                dst[col + k] = palette[((byte >> (7 - k)) & 1) as usize];
                            }
                        }
                        col += take;
                    }
                }
            }
            3..=4 => {
                let n = sub as usize;
                for p in palette.iter_mut().take(n) { *p = cpixel(&mut r)?; }
                let row_bytes = tw.div_ceil(4);
                for row in 0..th {
                    let packed = r.bytes(row_bytes).ok_or(BAD)?;
                    let dst = &mut fb.pixels[(ty + row) * fb_width + tx..][..tw];
                    let mut col = 0;
                    for &byte in packed {
                        let take = (tw - col).min(4);
                        if n == 4 && take == 4 {
                            dst[col] = palette[((byte >> 6) & 3) as usize];
                            dst[col + 1] = palette[((byte >> 4) & 3) as usize];
                            dst[col + 2] = palette[((byte >> 2) & 3) as usize];
                            dst[col + 3] = palette[(byte & 3) as usize];
                        } else {
                            for k in 0..take {
                                let index = ((byte >> (6 - k * 2)) & 3) as usize;
                                if index >= n { return Err(BAD); }
                                dst[col + k] = palette[index];
                            }
                        }
                        col += take;
                    }
                }
            }
            5..=16 => {
                let n = sub as usize;
                for p in palette.iter_mut().take(n) { *p = cpixel(&mut r)?; }
                let row_bytes = tw.div_ceil(2);
                for row in 0..th {
                    let packed = r.bytes(row_bytes).ok_or(BAD)?;
                    let dst = &mut fb.pixels[(ty + row) * fb_width + tx..][..tw];
                    let mut col = 0;
                    for &byte in packed {
                        let hi = (byte >> 4) as usize;
                        if hi >= n { return Err(BAD); }
                        dst[col] = palette[hi];
                        col += 1;
                        if col < tw {
                            let lo = (byte & 0x0F) as usize;
                            if lo >= n { return Err(BAD); }
                            dst[col] = palette[lo];
                            col += 1;
                        }
                    }
                }
            }
            128 | 130..=255 => {
                let n = if sub == 128 { 0 } else { sub as usize - 128 };
                for p in palette.iter_mut().take(n) { *p = cpixel(&mut r)?; }
                let mut i = 0;
                let mut row = 0;
                let mut col = 0;
                while i < total {
                    let (c, len) = if n == 0 {
                        (cpixel(&mut r)?, run_length(&mut r)?)
                    } else {
                        let index = r.u8().ok_or(BAD)?;
                        let c = *palette[..n].get(index as usize & 127).ok_or(BAD)?;
                        (c, if index & 128 != 0 { run_length(&mut r)? } else { 1 })
                    };
                    if len > total - i { return Err(BAD); }
                    if len == 1 {
                        fb.pixels[(ty + row) * fb_width + tx + col] = c;
                        col += 1;
                        if col == tw {
                            col = 0;
                            row += 1;
                        }
                    } else {
                        let mut rem = len;
                        while rem > 0 {
                            let take = rem.min(tw - col);
                            let start = (ty + row) * fb_width + tx + col;
                            fb.pixels[start..start + take].fill(c);
                            col += take;
                            if col == tw {
                                col = 0;
                                row += 1;
                            }
                            rem -= take;
                        }
                    }
                    i += len;
                }
            }
            _ => return Err(BAD),
        }
    }
    if r.at != data.len() { return Err(Error::Protocol("ZRLE data after the last tile")); }
    Ok(())
}

#[inline]
fn pal_hash(c: u32) -> usize {
    (c.wrapping_mul(0x9E37_79B1) >> 26) as usize
}

#[inline]
fn push_cpixel(out: &mut Vec<u8>, c: u32) { out.extend_from_slice(&c.to_le_bytes()[..3]); }

/// The tile data (before zlib) for the `w` by `h` block of `src` (rows `stride` pixels
/// apart) at `(x, y)`: solid tiles as solid, up to 16 colours as a packed palette,
/// the rest raw. Uses fixed stack buffers with zero internal heap allocations.
pub fn encode(src: &[u32], stride: usize, x: usize, y: usize, w: usize, h: usize, out: &mut Vec<u8>) {
    let mut palette = [0u32; 16];
    let mut hash = [0xFFu8; 64];
    let mut indices = [0u8; TILE * TILE];
    let mut packed = [0u8; TILE / 2];
    let mut raw_row = [0u8; TILE * 3];

    for (tx, ty, tw, th) in tiles(x, y, w, h) {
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
                    if pal_len > 1 {
                        indices[pos] = last_idx;
                    }
                    pos += 1;
                    continue;
                }
                if pal_len == 1 {
                    indices[..pos].fill(0);
                    hash.fill(0xFF);
                    hash[pal_hash(palette[0])] = 0;
                    palette[1] = c;
                    hash[pal_hash(c)] = 1;
                    pal_len = 2;
                    last_c = c;
                    last_idx = 1;
                    indices[pos] = 1;
                    pos += 1;
                    continue;
                }
                let slot = pal_hash(c);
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
            push_cpixel(out, palette[0]);
        } else {
            let n = pal_len;
            let row_bytes = match n {
                2 => tw.div_ceil(8),
                3..=4 => tw.div_ceil(4),
                _ => tw.div_ceil(2),
            };
            out.reserve(1 + n * 3 + th * row_bytes);
            out.push(n as u8);
            for &c in &palette[..n] {
                push_cpixel(out, c);
            }
            for row in 0..th {
                let idx_row = &indices[row * tw..][..tw];
                match n {
                    2 => {
                        let mut chunks = idx_row.chunks_exact(8);
                        let mut out_i = 0;
                        for ch in chunks.by_ref() {
                            packed[out_i] = (ch[0] << 7)
                                | (ch[1] << 6)
                                | (ch[2] << 5)
                                | (ch[3] << 4)
                                | (ch[4] << 3)
                                | (ch[5] << 2)
                                | (ch[6] << 1)
                                | ch[7];
                            out_i += 1;
                        }
                        let rem = chunks.remainder();
                        if !rem.is_empty() {
                            let mut byte = 0u8;
                            for (k, &v) in rem.iter().enumerate() {
                                byte |= v << (7 - k);
                            }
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
                            for (k, &v) in rem.iter().enumerate() {
                                byte |= v << (6 - k * 2);
                            }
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
                        if let Some(&v) = chunks.remainder().first() {
                            packed[out_i] = v << 4;
                        }
                    }
                }
                out.extend_from_slice(&packed[..row_bytes]);
            }
        }
    }
}
