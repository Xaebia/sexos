// SPDX-License-Identifier: GPL-3.0-only
//! ZRLE's tiles (RFC 6143 section 7.7.6), after and before zlib. With
//! [`PixelFormat::RGB32`](crate::PixelFormat::RGB32) a CPIXEL is the low three bytes:
//! blue, green, red.
use crate::{Error, Framebuffer, Reader};
use alloc::vec::Vec;

const TILE: usize = 64;
const BAD: Error = Error::Protocol("ZRLE tile");

#[inline]
fn cpixel(r: &mut Reader) -> Result<u32, Error> {
    let b = r.bytes(3).ok_or(BAD)?;
    Ok(u32::from_le_bytes([b[0], b[1], b[2], 0]))
}

#[inline]
fn run_length(r: &mut Reader) -> Result<usize, Error> {
    let mut n = 1;
    loop {
        let b = r.u8().ok_or(BAD)?;
        n += b as usize;
        if b != 255 {
            return Ok(n);
        }
        if n > TILE * TILE {
            return Err(BAD);
        }
    }
}

fn tiles(x: usize, y: usize, w: usize, h: usize) -> impl Iterator<Item = (usize, usize, usize, usize)> {
    (0..h)
        .step_by(TILE)
        .flat_map(move |ty| (0..w).step_by(TILE).map(move |tx| (x + tx, y + ty, TILE.min(w - tx), TILE.min(h - ty))))
}

/// Bulk unpacks 3-byte CPIXELs (`[B, G, R]`) into `0x00RRGGBB` using 12-byte (4-pixel) 3x`u32` SWAR loads.
#[inline]
fn unpack_cpixels_row(src: &[u8], dst: &mut [u32]) {
    debug_assert_eq!(src.len(), dst.len() * 3);
    let mut s_chunks = src.chunks_exact(12);
    let mut d_chunks = dst.chunks_exact_mut(4);
    for (b, d) in s_chunks.by_ref().zip(d_chunks.by_ref()) {
        let w0 = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
        let w1 = u32::from_le_bytes([b[4], b[5], b[6], b[7]]);
        let w2 = u32::from_le_bytes([b[8], b[9], b[10], b[11]]);
        d[0] = w0 & 0x00FF_FFFF;
        d[1] = ((w0 >> 24) | (w1 << 8)) & 0x00FF_FFFF;
        d[2] = ((w1 >> 16) | (w2 << 16)) & 0x00FF_FFFF;
        d[3] = w2 >> 8;
    }
    for (b, d) in s_chunks
        .remainder()
        .chunks_exact(3)
        .zip(d_chunks.into_remainder().iter_mut())
    {
        *d = u32::from_le_bytes([b[0], b[1], b[2], 0]);
    }
}

/// Bulk packs `0x00RRGGBB` pixels into 3-byte CPIXELs (`[B, G, R]`) using 4-pixel -> 12-byte 3x`u32` SWAR stores.
#[inline]
fn pack_cpixels_row(src: &[u32], dst: &mut [u8]) {
    debug_assert_eq!(dst.len(), src.len() * 3);
    let mut s_chunks = src.chunks_exact(4);
    let mut d_chunks = dst.chunks_exact_mut(12);
    for (s, d) in s_chunks.by_ref().zip(d_chunks.by_ref()) {
        let p0 = s[0] & 0x00FF_FFFF;
        let p1 = s[1] & 0x00FF_FFFF;
        let p2 = s[2] & 0x00FF_FFFF;
        let p3 = s[3] & 0x00FF_FFFF;
        let w0 = p0 | (p1 << 24);
        let w1 = (p1 >> 8) | (p2 << 16);
        let w2 = (p2 >> 16) | (p3 << 8);
        d[0..4].copy_from_slice(&w0.to_le_bytes());
        d[4..8].copy_from_slice(&w1.to_le_bytes());
        d[8..12].copy_from_slice(&w2.to_le_bytes());
    }
    for (&c, d) in s_chunks
        .remainder()
        .iter()
        .zip(d_chunks.into_remainder().chunks_exact_mut(3))
    {
        let b = c.to_le_bytes();
        d[0] = b[0];
        d[1] = b[1];
        d[2] = b[2];
    }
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
                    unpack_cpixels_row(src, dst);
                }
            }
            1 => {
                let c = cpixel(&mut r)?;
                fb.fill(tx, ty, tw, th, c);
            }
            2 => {
                palette[0] = cpixel(&mut r)?;
                palette[1] = cpixel(&mut r)?;
                let p0 = palette[0];
                let p1 = palette[1];
                let row_bytes = tw.div_ceil(8);
                for row in 0..th {
                    let packed = r.bytes(row_bytes).ok_or(BAD)?;
                    let dst = &mut fb.pixels[(ty + row) * fb_width + tx..][..tw];
                    let mut col = 0;
                    for &byte in packed {
                        let take = (tw - col).min(8);
                        if take == 8 {
                            let out = &mut dst[col..col + 8];
                            out[0] = if (byte & 0x80) != 0 { p1 } else { p0 };
                            out[1] = if (byte & 0x40) != 0 { p1 } else { p0 };
                            out[2] = if (byte & 0x20) != 0 { p1 } else { p0 };
                            out[3] = if (byte & 0x10) != 0 { p1 } else { p0 };
                            out[4] = if (byte & 0x08) != 0 { p1 } else { p0 };
                            out[5] = if (byte & 0x04) != 0 { p1 } else { p0 };
                            out[6] = if (byte & 0x02) != 0 { p1 } else { p0 };
                            out[7] = if (byte & 0x01) != 0 { p1 } else { p0 };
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
                for p in palette.iter_mut().take(n) {
                    *p = cpixel(&mut r)?;
                }
                let row_bytes = tw.div_ceil(4);
                for row in 0..th {
                    let packed = r.bytes(row_bytes).ok_or(BAD)?;
                    let dst = &mut fb.pixels[(ty + row) * fb_width + tx..][..tw];
                    let mut col = 0;
                    for &byte in packed {
                        let take = (tw - col).min(4);
                        if n == 4 && take == 4 {
                            let out = &mut dst[col..col + 4];
                            out[0] = palette[((byte >> 6) & 3) as usize];
                            out[1] = palette[((byte >> 4) & 3) as usize];
                            out[2] = palette[((byte >> 2) & 3) as usize];
                            out[3] = palette[(byte & 3) as usize];
                        } else {
                            for k in 0..take {
                                let index = ((byte >> (6 - k * 2)) & 3) as usize;
                                if index >= n {
                                    return Err(BAD);
                                }
                                dst[col + k] = palette[index];
                            }
                        }
                        col += take;
                    }
                }
            }
            5..=16 => {
                let n = sub as usize;
                for p in palette.iter_mut().take(n) {
                    *p = cpixel(&mut r)?;
                }
                let row_bytes = tw.div_ceil(2);
                let full_pairs = tw / 2;
                let has_odd = (tw & 1) != 0;
                for row in 0..th {
                    let packed = r.bytes(row_bytes).ok_or(BAD)?;
                    let dst = &mut fb.pixels[(ty + row) * fb_width + tx..][..tw];
                    if n == 16 {
                        for (&byte, pair) in packed[..full_pairs].iter().zip(dst.chunks_exact_mut(2)) {
                            pair[0] = palette[(byte >> 4) as usize];
                            pair[1] = palette[(byte & 0x0F) as usize];
                        }
                        if has_odd {
                            dst[tw - 1] = palette[(packed[full_pairs] >> 4) as usize];
                        }
                    } else {
                        for (&byte, pair) in packed[..full_pairs].iter().zip(dst.chunks_exact_mut(2)) {
                            let hi = (byte >> 4) as usize;
                            let lo = (byte & 0x0F) as usize;
                            if hi.max(lo) >= n {
                                return Err(BAD);
                            }
                            pair[0] = palette[hi];
                            pair[1] = palette[lo];
                        }
                        if has_odd {
                            let hi = (packed[full_pairs] >> 4) as usize;
                            if hi >= n {
                                return Err(BAD);
                            }
                            dst[tw - 1] = palette[hi];
                        }
                    }
                }
            }
            128 | 130..=255 => {
                let n = if sub == 128 { 0 } else { sub as usize - 128 };
                for p in palette.iter_mut().take(n) {
                    *p = cpixel(&mut r)?;
                }
                let mut i = 0;
                let mut row_base = ty * fb_width + tx;
                let mut col = 0;
                while i < total {
                    let (c, len) = if n == 0 {
                        (cpixel(&mut r)?, run_length(&mut r)?)
                    } else {
                        let index = r.u8().ok_or(BAD)?;
                        let c = *palette[..n].get(index as usize & 127).ok_or(BAD)?;
                        (c, if index & 128 != 0 { run_length(&mut r)? } else { 1 })
                    };
                    if len > total - i {
                        return Err(BAD);
                    }
                    if len == 1 {
                        fb.pixels[row_base + col] = c;
                        col += 1;
                        if col == tw {
                            col = 0;
                            row_base += fb_width;
                        }
                    } else {
                        let mut rem = len;
                        while rem > 0 {
                            let take = rem.min(tw - col);
                            let start = row_base + col;
                            fb.pixels[start..start + take].fill(c);
                            col += take;
                            if col == tw {
                                col = 0;
                                row_base += fb_width;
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
    if r.at != data.len() {
        return Err(Error::Protocol("ZRLE data after the last tile"));
    }
    Ok(())
}

#[inline]
fn pal_hash(c: u32) -> usize {
    (c.wrapping_mul(0x9E37_79B1) >> 26) as usize
}

#[inline]
fn push_cpixel(out: &mut Vec<u8>, c: u32) {
    out.extend_from_slice(&c.to_le_bytes()[..3]);
}

/// Scans a tile to check if every pixel equals `c0` (4-pixel unrolled SWAR fast path).
/// Returns `None` if the tile is solid, or `Some((row, col, color))` for the first differing pixel.
#[inline]
fn find_first_diff(
    src: &[u32],
    stride: usize,
    tx: usize,
    ty: usize,
    tw: usize,
    th: usize,
    c0: u32,
) -> Option<(usize, usize, u32)> {
    for row in 0..th {
        let row_src = &src[(ty + row) * stride + tx..][..tw];
        let mut col = 0usize;
        let mut chunks = row_src.chunks_exact(4);
        for ch in chunks.by_ref() {
            let diff = ((ch[0] ^ c0) | (ch[1] ^ c0) | (ch[2] ^ c0) | (ch[3] ^ c0)) & 0x00FF_FFFF;
            if diff != 0 {
                for (k, &raw_c) in ch.iter().enumerate() {
                    let c = raw_c & 0x00FF_FFFF;
                    if c != c0 {
                        return Some((row, col + k, c));
                    }
                }
            }
            col += 4;
        }
        for (k, &raw_c) in chunks.remainder().iter().enumerate() {
            let c = raw_c & 0x00FF_FFFF;
            if c != c0 {
                return Some((row, col + k, c));
            }
        }
    }
    None
}

/// The tile data (before zlib) for the `w` by `h` block of `src` (rows `stride` pixels
/// apart) at `(x, y)`: solid tiles as solid, up to 16 colours as a packed palette,
/// the rest raw. Uses fixed stack buffers with zero internal heap allocations.
pub fn encode(src: &[u32], stride: usize, x: usize, y: usize, w: usize, h: usize, out: &mut Vec<u8>) {
    let mut palette = [0xFFFF_FFFFu32; 16];
    let mut hash = [0u8; 64];
    let mut indices = [0u8; TILE * TILE];
    let mut raw_row = [0u8; TILE * 3];
    let mut packed_row = [0u8; TILE / 2];

    for (tx, ty, tw, th) in tiles(x, y, w, h) {
        let c0 = src[ty * stride + tx] & 0x00FF_FFFF;
        let Some((m_row, m_col, m_c)) = find_first_diff(src, stride, tx, ty, tw, th, c0) else {
            out.reserve(4);
            out.push(1);
            push_cpixel(out, c0);
            continue;
        };

        let pos0 = m_row * tw + m_col;
        indices[..pos0].fill(0);
        palette.fill(0xFFFF_FFFF);
        hash.fill(0);
        palette[0] = c0;
        palette[1] = m_c;
        hash[pal_hash(c0)] = 0;
        hash[pal_hash(m_c)] = 1;
        let c1 = m_c;
        let mut pal_len = 2usize;
        let mut last_c = m_c;
        let mut last_idx = 1u8;
        indices[pos0] = 1;
        let mut is_raw = false;

        'scan: for row in m_row..th {
            let start_col = if row == m_row { m_col + 1 } else { 0 };
            let count = tw - start_col;
            let row_src = &src[(ty + row) * stride + tx + start_col..][..count];
            let row_idx = &mut indices[row * tw + start_col..][..count];
            for (&raw_c, dst_idx) in row_src.iter().zip(row_idx.iter_mut()) {
                let c = raw_c & 0x00FF_FFFF;
                if c == last_c {
                    *dst_idx = last_idx;
                    continue;
                }
                let idx = if c == c0 {
                    0u8
                } else if c == c1 {
                    1u8
                } else {
                    let slot = pal_hash(c);
                    let cached = hash[slot] as usize;
                    if palette[cached] == c {
                        cached as u8
                    } else if let Some(found) = palette[2..pal_len].iter().position(|&p| p == c) {
                        let f = (found + 2) as u8;
                        hash[slot] = f;
                        f
                    } else if pal_len == 16 {
                        is_raw = true;
                        break 'scan;
                    } else {
                        let new_idx = pal_len as u8;
                        palette[pal_len] = c;
                        hash[slot] = new_idx;
                        pal_len += 1;
                        new_idx
                    }
                };
                last_c = c;
                last_idx = idx;
                *dst_idx = idx;
            }
        }

        if is_raw {
            let row_bytes = tw * 3;
            out.reserve(1 + th * row_bytes);
            out.push(0);
            for row in 0..th {
                let row_src = &src[(ty + row) * stride + tx..][..tw];
                pack_cpixels_row(row_src, &mut raw_row[..row_bytes]);
                out.extend_from_slice(&raw_row[..row_bytes]);
            }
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
                let dst_row = &mut packed_row[..row_bytes];
                match n {
                    2 => {
                        let mut chunks = idx_row.chunks_exact(8);
                        let mut out_i = 0;
                        for ch in chunks.by_ref() {
                            dst_row[out_i] = (ch[0] << 7)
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
                            dst_row[out_i] = byte;
                        }
                    }
                    3..=4 => {
                        let mut chunks = idx_row.chunks_exact(4);
                        let mut out_i = 0;
                        for ch in chunks.by_ref() {
                            dst_row[out_i] = (ch[0] << 6) | (ch[1] << 4) | (ch[2] << 2) | ch[3];
                            out_i += 1;
                        }
                        let rem = chunks.remainder();
                        if !rem.is_empty() {
                            let mut byte = 0u8;
                            for (k, &v) in rem.iter().enumerate() {
                                byte |= v << (6 - k * 2);
                            }
                            dst_row[out_i] = byte;
                        }
                    }
                    _ => {
                        let mut chunks = idx_row.chunks_exact(2);
                        let mut out_i = 0;
                        for ch in chunks.by_ref() {
                            dst_row[out_i] = (ch[0] << 4) | ch[1];
                            out_i += 1;
                        }
                        if let Some(&v) = chunks.remainder().first() {
                            dst_row[out_i] = v << 4;
                        }
                    }
                }
                out.extend_from_slice(dst_row);
            }
        }
    }
}
