//! Allocation-free PNG decoder for small owned assets.
//!
//! Independently implemented from the PNG specification (ISO/IEC 15948,
//! W3C PNG 2nd edition) and RFC 1950/1951 (zlib/DEFLATE). Supported: every
//! standard colour type and bit depth (grayscale 1/2/4/8/16, palette 1/2/4/8
//! with tRNS alpha, RGB/gray+alpha/RGBA 8/16), non-interlaced or Adam7, up
//! to the same `MAX_DIMENSION` as the QOI decoder. 16-bit samples keep their
//! high byte. Every
//! chunk CRC and the zlib Adler-32 are checked; anything else is refused.
//! Pixels are unpremultiplied `0xAARRGGBB`, like `qoi`.
//!
//! The caller supplies the scratch buffer for the inflated scanlines, so the
//! decoder itself holds no allocation and no large stack array. DEFLATE back
//! references read from that same buffer: the whole image fits in it, so no
//! separate window is needed.

use crate::qoi::{MAX_DIMENSION, MAX_INPUT_BYTES, MAX_PIXELS};

/// Inflated bytes for the largest accepted image: one filter byte per row.
/// 16-bit RGBA rows plus one filter byte per row for each of the seven
/// Adam7 passes.
pub const SCRATCH_BYTES: usize = MAX_DIMENSION * (MAX_DIMENSION * 8 + 1) + 7 * MAX_DIMENSION;
const SIGNATURE: [u8; 8] = [0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a];

const ADLER_NMAX: usize = 5552;
const ADLER_BASE: u32 = 65521;

/// 10-bit primary literal/length table (`1024 * 4 = 4 KiB`) and 9-bit distance
/// table (`512 * 4 = 2 KiB`), zero heap allocation.
const LIT_FAST_BITS: u32 = 10;
const LIT_FAST_SIZE: usize = 1 << LIT_FAST_BITS;
const LIT_FAST_MASK: usize = LIT_FAST_SIZE - 1;

const DIST_FAST_BITS: u32 = 9;
const DIST_FAST_SIZE: usize = 1 << DIST_FAST_BITS;
const DIST_FAST_MASK: usize = DIST_FAST_SIZE - 1;

/// Packed `LitHuffman::fast` entry tags (top 2 bits):
/// - `00`: literal (`(code_len << 16) | byte_val`, so `entry < LIT_SPECIAL`)
/// - `10`: match length (`LIT_LEN_TAG | (code_len << 16) | (extra_bits << 9) | base_len`)
/// - `01`: end-of-block (`LIT_EOB_TAG | (code_len << 16)`)
/// - `11`: slow path (code length > 10 or unpopulated)
const LIT_SPECIAL: u32 = 1 << 30;
const LIT_EOB_TAG: u32 = 1 << 30;
const LIT_LEN_TAG: u32 = 1 << 31;
const LIT_SLOW_TAG: u32 = LIT_EOB_TAG | LIT_LEN_TAG;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Error {
    Signature,
    InputTooLarge,
    Truncated,
    Crc,
    Header,
    Unsupported,
    Palette,
    Zlib,
    Deflate,
    Adler,
    Size,
    Filter,
}

pub fn is_png(input: &[u8]) -> bool { input.starts_with(&SIGNATURE) }

#[inline(always)]
fn be32(b: &[u8]) -> u32 { u32::from_be_bytes([b[0], b[1], b[2], b[3]]) }
#[inline(always)]
fn be16(b: &[u8]) -> u32 { u16::from_be_bytes([b[0], b[1]]) as u32 }

#[cfg(not(all(target_arch = "aarch64", target_feature = "crc")))]
const fn crc_tables() -> [[u32; 256]; 8] {
    let mut t = [[0u32; 256]; 8];
    let mut n = 0;
    while n < 256 {
        let mut c = n as u32;
        let mut k = 0;
        while k < 8 {
            c = if c & 1 != 0 { 0xedb8_8320 ^ (c >> 1) } else { c >> 1 };
            k += 1;
        }
        t[0][n] = c;
        n += 1;
    }
    let mut s = 1;
    while s < 8 {
        let mut n = 0;
        while n < 256 {
            let prev = t[s - 1][n];
            t[s][n] = (prev >> 8) ^ t[0][(prev & 0xff) as usize];
            n += 1;
        }
        s += 1;
    }
    t
}

#[cfg(not(all(target_arch = "aarch64", target_feature = "crc")))]
const CRC_T: [[u32; 256]; 8] = crc_tables();

#[cfg(all(target_arch = "aarch64", target_feature = "crc"))]
#[inline]
fn crc32_update(mut c: u32, data: &[u8]) -> u32 {
    use core::arch::aarch64::{__crc32b, __crc32d, __crc32h, __crc32w};
    let mut chunks = data.chunks_exact(8);
    // SAFETY: `target_feature = "crc"` is enabled at compile time.
    unsafe {
        for ch in &mut chunks {
            let w = u64::from_le_bytes([ch[0], ch[1], ch[2], ch[3], ch[4], ch[5], ch[6], ch[7]]);
            c = __crc32d(c, w);
        }
        let mut rem = chunks.remainder();
        if rem.len() >= 4 {
            let w = u32::from_le_bytes([rem[0], rem[1], rem[2], rem[3]]);
            c = __crc32w(c, w);
            rem = &rem[4..];
        }
        if rem.len() >= 2 {
            let w = u16::from_le_bytes([rem[0], rem[1]]);
            c = __crc32h(c, w);
            rem = &rem[2..];
        }
        if !rem.is_empty() {
            c = __crc32b(c, rem[0]);
        }
    }
    c
}

#[cfg(not(all(target_arch = "aarch64", target_feature = "crc")))]
#[inline]
fn crc32_update(mut c: u32, data: &[u8]) -> u32 {
    let mut chunks = data.chunks_exact(8);
    for ch in &mut chunks {
        let lo = c ^ u32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
        let hi = u32::from_le_bytes([ch[4], ch[5], ch[6], ch[7]]);
        c = CRC_T[7][(lo & 0xff) as usize]
            ^ CRC_T[6][((lo >> 8) & 0xff) as usize]
            ^ CRC_T[5][((lo >> 16) & 0xff) as usize]
            ^ CRC_T[4][(lo >> 24) as usize]
            ^ CRC_T[3][(hi & 0xff) as usize]
            ^ CRC_T[2][((hi >> 8) & 0xff) as usize]
            ^ CRC_T[1][((hi >> 16) & 0xff) as usize]
            ^ CRC_T[0][(hi >> 24) as usize];
    }
    for &b in chunks.remainder() {
        c = CRC_T[0][((c ^ b as u32) & 0xff) as usize] ^ (c >> 8);
    }
    c
}

#[inline]
fn crc32(parts: [&[u8]; 2]) -> u32 {
    let mut c = !0u32;
    for part in parts {
        c = crc32_update(c, part);
    }
    !c
}

/// Decode `input` into `out` (row-major, `width * height` pixels used).
/// Returns `(width, height)`. On error `out` and `scratch` are erased.
pub fn decode(input: &[u8], scratch: &mut [u8; SCRATCH_BYTES], out: &mut [u32; MAX_PIXELS]) -> Result<(usize, usize), Error> {
    let result = decode_inner(input, scratch, out);
    if result.is_err() {
        for b in scratch.iter_mut() { unsafe { core::ptr::write_volatile(b, 0); } }
        for p in out.iter_mut() { unsafe { core::ptr::write_volatile(p, 0); } }
    }
    result
}

/// The same decoder for a larger picture, into buffers the caller sizes: up to `max_w` by
/// `max_h` pixels, with `scratch` holding every inflated scanline (see `scratch_bytes`).
pub fn decode_into(input: &[u8], scratch: &mut [u8], out: &mut [u32], max_w: usize, max_h: usize) -> Result<(usize, usize), Error> {
    let min_out = max_w.checked_mul(max_h).ok_or(Error::Size)?;
    if out.len() < min_out { return Err(Error::Size); }
    let result = decode_with(input, scratch, out, max_w, max_h, usize::MAX);
    if result.is_err() { for b in scratch.iter_mut() { unsafe { core::ptr::write_volatile(b, 0); } } }
    result
}
/// Inflated bytes a non-interlaced 8-bit RGBA image of this size needs, the common worst case.
pub const fn scratch_bytes(w: usize, h: usize) -> usize { h * (w * 4 + 1) }
fn decode_inner(input: &[u8], scratch: &mut [u8; SCRATCH_BYTES], out: &mut [u32; MAX_PIXELS]) -> Result<(usize, usize), Error> {
    decode_with(input, scratch, out, MAX_DIMENSION, MAX_DIMENSION, MAX_INPUT_BYTES)
}
fn decode_with(input: &[u8], scratch: &mut [u8], out: &mut [u32], max_w: usize, max_h: usize, max_input: usize) -> Result<(usize, usize), Error> {
    if input.len() > max_input { return Err(Error::InputTooLarge); }
    if !is_png(input) { return Err(Error::Signature); }
    let mut at = 8;
    let mut header: Option<(usize, usize, u8, u8, bool)> = None;
    let mut palette = [0u32; 256];
    let mut palette_len = 0usize;
    let mut key: Option<[u32; 3]> = None;
    // IDAT data may be split across chunks; they are read as one stream.
    let mut idat = Chunks { input, at: 0, left: 0, started: false };
    let mut ended = false;
    let mut last_idat = false;
    while at < input.len() {
        if input.len() - at < 12 { return Err(Error::Truncated); }
        let len = be32(&input[at..]) as usize;
        let kind = &input[at + 4..at + 8];
        let end = at.checked_add(12).and_then(|v| v.checked_add(len)).ok_or(Error::Truncated)?;
        if end > input.len() { return Err(Error::Truncated); }
        let data = &input[at + 8..at + 8 + len];
        if crc32([kind, data]) != be32(&input[at + 8 + len..]) { return Err(Error::Crc); }
        match kind {
            b"IHDR" => {
                if header.is_some() || at != 8 || len != 13 { return Err(Error::Header); }
                let (w, h) = (be32(data) as usize, be32(&data[4..]) as usize);
                let (depth, color, method, filter, interlace) = (data[8], data[9], data[10], data[11], data[12]);
                if w == 0 || h == 0 || w > max_w || h > max_h { return Err(Error::Size); }
                let depth_ok = match color { 0 => matches!(depth, 1 | 2 | 4 | 8 | 16), 3 => matches!(depth, 1 | 2 | 4 | 8), 2 | 4 | 6 => matches!(depth, 8 | 16), _ => false };
                if !depth_ok || method != 0 || filter != 0 || interlace > 1 { return Err(Error::Unsupported); }
                header = Some((w, h, color, depth, interlace == 1));
            }
            b"PLTE" => {
                if header.is_none() || len % 3 != 0 || len == 0 || len > 768 || idat.started { return Err(Error::Palette); }
                palette_len = len / 3;
                for i in 0..palette_len {
                    palette[i] = 0xff00_0000 | (data[i * 3] as u32) << 16 | (data[i * 3 + 1] as u32) << 8 | data[i * 3 + 2] as u32;
                }
            }
            b"tRNS" => {
                let Some((_, _, color, _, _)) = header else { return Err(Error::Header) };
                if color == 3 {
                    if len > palette_len { return Err(Error::Palette); }
                    for i in 0..len { palette[i] = (palette[i] & 0x00ff_ffff) | (data[i] as u32) << 24; }
                }
                // Gray/RGB colour key: that exact sample value is transparent.
                if color == 0 && len == 2 { key = Some([be16(data), 0, 0]); }
                if color == 2 && len == 6 { key = Some([be16(data), be16(&data[2..]), be16(&data[4..])]); }
            }
            b"IDAT" => {
                if header.is_none() { return Err(Error::Header); }
                // IDAT chunks must be consecutive; the reader follows them.
                if idat.started && !last_idat { return Err(Error::Zlib); }
                if !idat.started { idat.started = true; idat.at = at + 8; idat.left = len; }
            }
            b"IEND" => { ended = true; at = end; break; }
            _ => {
                // Ancillary chunks (lowercase first letter) are skipped;
                // unknown critical chunks are refused.
                if kind[0] & 0x20 == 0 { return Err(Error::Unsupported); }
            }
        }
        last_idat = kind == b"IDAT";
        at = end;
    }
    if !ended || at != input.len() { return Err(Error::Truncated); }
    let (w, h, color, depth, interlaced) = header.ok_or(Error::Header)?;
    if color == 3 && palette_len == 0 { return Err(Error::Palette); }
    let channels = match color { 0 => 1, 2 => 3, 3 => 1, 4 => 2, _ => 4 };
    let bits = channels * depth as usize;
    // Bytes back to the corresponding byte of the previous pixel (filters).
    let bpp = (bits + 7) / 8;
    let row_bytes = |pw: usize| (pw * bits + 7) / 8;
    // (x0, y0, dx, dy) per pass: Adam7 or one full pass.
    const ADAM7: [(usize, usize, usize, usize); 7] = [(0, 0, 8, 8), (4, 0, 8, 8), (0, 4, 4, 8), (2, 0, 4, 4), (0, 2, 2, 4), (1, 0, 2, 2), (0, 1, 1, 2)];
    let passes: &[(usize, usize, usize, usize)] = if interlaced { &ADAM7 } else { &[(0, 0, 1, 1)] };
    let size = |&(x0, y0, dx, dy): &(usize, usize, usize, usize)| ((w + dx - 1 - x0.min(w)) / dx, (h + dy - 1 - y0.min(h)) / dy);
    let mut need = 0;
    for p in passes { let (pw, ph) = size(p); if pw > 0 && ph > 0 { need += ph * (row_bytes(pw) + 1); } }
    if need > scratch.len() { return Err(Error::Size); }
    let mut z = Bits { src: idat, bit: 0, nbits: 0 };
    // zlib header: CM=8, window <= 32K, no preset dictionary, check bits.
    let (cmf, flg) = (z.byte()?, z.byte()?);
    if cmf & 0x0f != 8 || cmf >> 4 > 7 || flg & 0x20 != 0 || ((cmf as u16) << 8 | flg as u16) % 31 != 0 { return Err(Error::Zlib); }
    let n = inflate(&mut z, &mut scratch[..need])?;
    if n != need { return Err(Error::Size); }
    z.align();
    let adler = (z.byte()? as u32) << 24 | (z.byte()? as u32) << 16 | (z.byte()? as u32) << 8 | z.byte()? as u32;
    if adler != adler32(&scratch[..need]) { return Err(Error::Adler); }
    // Ensure zero trailing unread bytes remain (neither prefetched in bit buffer nor in IDAT).
    if z.nbits > 0 || z.src.next().is_some() { return Err(Error::Zlib); }

    // Fast path for non-interlaced 8-bit RGB/RGBA without colour key.
    if !interlaced && depth == 8 && key.is_none() && (color == 2 || color == 6) {
        let stride = row_bytes(w);
        let region = &mut scratch[..h * (stride + 1)];
        unfilter(region, stride, bpp, h)?;
        if color == 2 {
            pack_rgb8_rows(region, stride, w, h, out);
        } else {
            pack_rgba8_rows(region, stride, w, h, out);
        }
        return Ok((w, h));
    }

    let max = (1u32 << depth.min(8)) - 1;
    let mut base = 0;
    for p in passes {
        let (pw, ph) = size(p);
        if pw == 0 || ph == 0 { continue; }
        let stride = row_bytes(pw);
        let region = &mut scratch[base..base + ph * (stride + 1)];
        unfilter(region, stride, bpp, ph)?;
        for py in 0..ph {
            let row = &region[py * (stride + 1) + 1..(py + 1) * (stride + 1)];
            for px in 0..pw {
                // Sample `c` of pixel `px`: sub-byte depths pack MSB first;
                // 16-bit samples use their high byte; low depths scale to 8 bits.
                let sample = |c: usize| -> u32 {
                    let i = px * channels + c;
                    match depth {
                        16 => row[i * 2] as u32,
                        8 => row[i] as u32,
                        d => { let bit = i * d as usize; ((row[bit / 8] >> (8 - d as usize - bit % 8)) as u32) & max }
                    }
                };
                let gray = |v: u32| if depth < 8 { v * 255 / max } else { v };
                // Full-precision sample, for the colour key.
                let raw = |c: usize| -> u32 { let i = px * channels + c; if depth == 16 { (row[i * 2] as u32) << 8 | row[i * 2 + 1] as u32 } else { sample(c) } };
                let keyed = match (color, key) { (0, Some(k)) => raw(0) == k[0], (2, Some(k)) => raw(0) == k[0] && raw(1) == k[1] && raw(2) == k[2], _ => false };
                let (x, y) = (p.0 + px * p.2, p.1 + py * p.3);
                out[y * w + x] = match color {
                    0 => (if keyed { 0 } else { 0xff00_0000 }) | gray(sample(0)) * 0x0001_0101,
                    2 => (if keyed { 0 } else { 0xff00_0000 }) | sample(0) << 16 | sample(1) << 8 | sample(2),
                    3 => { let i = sample(0) as usize; if i >= palette_len { return Err(Error::Palette); } palette[i] }
                    4 => sample(1) << 24 | sample(0) * 0x0001_0101,
                    _ => sample(3) << 24 | sample(0) << 16 | sample(1) << 8 | sample(2),
                };
            }
        }
        base += ph * (stride + 1);
    }
    Ok((w, h))
}

#[inline]
fn pack_rgb8_rows(region: &[u8], stride: usize, w: usize, h: usize, out: &mut [u32]) {
    let row_step = stride + 1;
    for y in 0..h {
        let row = &region[y * row_step + 1..y * row_step + 1 + stride];
        let dst = &mut out[y * w..(y + 1) * w];
        #[allow(unused_mut)]
        let mut x = 0;
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        {
            use core::arch::aarch64::{uint8x8x4_t, vdup_n_u8, vld3_u8, vst4_u8};
            // SAFETY: `target_feature = "neon"` enabled; `x + 8 <= w` guarantees
            // `row` has `(x + 8) * 3 <= stride` bytes and `dst` has `x + 8 <= w` pixels.
            unsafe {
                let alpha = vdup_n_u8(0xff);
                let sptr = row.as_ptr();
                let dptr = dst.as_mut_ptr() as *mut u8;
                while x + 8 <= w {
                    let rgb = vld3_u8(sptr.add(x * 3));
                    vst4_u8(dptr.add(x * 4), uint8x8x4_t(rgb.2, rgb.1, rgb.0, alpha));
                    x += 8;
                }
            }
        }
        for (px, s) in dst[x..].iter_mut().zip(row[x * 3..].chunks_exact(3)) {
            *px = 0xff00_0000 | (s[0] as u32) << 16 | (s[1] as u32) << 8 | s[2] as u32;
        }
    }
}

#[inline]
fn pack_rgba8_rows(region: &[u8], stride: usize, w: usize, h: usize, out: &mut [u32]) {
    let row_step = stride + 1;
    for y in 0..h {
        let row = &region[y * row_step + 1..y * row_step + 1 + stride];
        let dst = &mut out[y * w..(y + 1) * w];
        #[allow(unused_mut)]
        let mut x = 0;
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        {
            use core::arch::aarch64::{uint8x8x4_t, vld4_u8, vst4_u8};
            // SAFETY: `target_feature = "neon"` enabled; `x + 8 <= w` guarantees bounds.
            unsafe {
                let sptr = row.as_ptr();
                let dptr = dst.as_mut_ptr() as *mut u8;
                while x + 8 <= w {
                    let rgba = vld4_u8(sptr.add(x * 4));
                    vst4_u8(dptr.add(x * 4), uint8x8x4_t(rgba.2, rgba.1, rgba.0, rgba.3));
                    x += 8;
                }
            }
        }
        for (px, s) in dst[x..].iter_mut().zip(row[x * 4..].chunks_exact(4)) {
            *px = (s[3] as u32) << 24 | (s[0] as u32) << 16 | (s[1] as u32) << 8 | s[2] as u32;
        }
    }
}

fn adler32(data: &[u8]) -> u32 {
    let (mut a, mut b) = (1u32, 0u32);
    for chunk in data.chunks(ADLER_NMAX) {
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        {
            use core::arch::aarch64::*;
            const W_LO: [u8; 8] = [16, 15, 14, 13, 12, 11, 10, 9];
            const W_HI: [u8; 8] = [8, 7, 6, 5, 4, 3, 2, 1];
            let mut blocks = chunk.chunks_exact(16);
            // SAFETY: `target_feature = "neon"` is enabled at compile time.
            unsafe {
                let w_lo = vld1_u8(W_LO.as_ptr());
                let w_hi = vld1_u8(W_HI.as_ptr());
                let mut acc_w = vdupq_n_u32(0);
                for blk in &mut blocks {
                    let v = vld1q_u8(blk.as_ptr());
                    b += a * 16;
                    a += vaddlvq_u8(v) as u32;
                    let prod = vmlal_u8(vmull_u8(vget_low_u8(v), w_lo), vget_high_u8(v), w_hi);
                    acc_w = vpadalq_u16(acc_w, prod);
                }
                b += vaddvq_u32(acc_w);
            }
            for &d in blocks.remainder() {
                a += d as u32;
                b += a;
            }
        }
        #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
        {
            let mut blocks = chunk.chunks_exact(8);
            for blk in &mut blocks {
                a += blk[0] as u32; b += a;
                a += blk[1] as u32; b += a;
                a += blk[2] as u32; b += a;
                a += blk[3] as u32; b += a;
                a += blk[4] as u32; b += a;
                a += blk[5] as u32; b += a;
                a += blk[6] as u32; b += a;
                a += blk[7] as u32; b += a;
            }
            for &d in blocks.remainder() {
                a += d as u32;
                b += a;
            }
        }
        a %= ADLER_BASE;
        b %= ADLER_BASE;
    }
    b << 16 | a
}

#[inline(always)]
fn paeth_byte(a: u8, b: u8, c: u8) -> u8 {
    let a16 = a as i16;
    let b16 = b as i16;
    let c16 = c as i16;
    let d_bc = b16 - c16;
    let d_ac = a16 - c16;
    let pa = d_bc.abs();
    let pb = d_ac.abs();
    let pc = (d_bc + d_ac).abs();
    if pa <= pb && pa <= pc { a } else if pb <= pc { b } else { c }
}

/// 16-byte (4 RGBA pixels/iter) NEON prefix-sum Sub unfilter for `bpp == 4`.
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[inline]
fn unfilter_sub_bpp4_neon(cur: &mut [u8]) {
    use core::arch::aarch64::*;
    let n = cur.len();
    if n < 16 {
        for x in 4..n {
            cur[x] = cur[x].wrapping_add(cur[x - 4]);
        }
        return;
    }
    // SAFETY: `target_feature = "neon"` enabled; loop bounds guarantee `x + 16 <= n`.
    unsafe {
        let zero = vdupq_n_u8(0);
        let mut carry = vdupq_n_u8(0);
        let mut x = 0;
        while x + 16 <= n {
            let mut v = vld1q_u8(cur.as_ptr().add(x));
            v = vaddq_u8(v, vextq_u8::<12>(zero, v));
            v = vaddq_u8(v, vextq_u8::<8>(zero, v));
            v = vaddq_u8(v, carry);
            vst1q_u8(cur.as_mut_ptr().add(x), v);
            carry = vreinterpretq_u8_u32(vdupq_laneq_u32::<3>(vreinterpretq_u32_u8(v)));
            x += 16;
        }
        while x < n {
            cur[x] = cur[x].wrapping_add(cur[x - 4]);
            x += 1;
        }
    }
}

/// 4-channel NEON Average unfilter using single-instruction `uhadd` (`bpp == 4`),
/// using unaligned 4-byte loads/stores because PNG scanlines carry a 1-byte filter prefix.
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[inline]
fn unfilter_avg_bpp4_neon(cur: &mut [u8], prev: &[u8]) {
    use core::arch::aarch64::*;
    let n = cur.len();
    if n < 4 {
        for x in 0..n {
            cur[x] = cur[x].wrapping_add(prev[x] >> 1);
        }
        return;
    }
    for x in 0..4 {
        cur[x] = cur[x].wrapping_add(prev[x] >> 1);
    }
    // SAFETY: `target_feature = "neon"` enabled; `x + 4 <= n` and `prev.len() == n`;
    // all 4-byte accesses use `read_unaligned`/`write_unaligned` (scanlines have align 1).
    unsafe {
        let mut a = vreinterpret_u8_u32(vdup_n_u32(core::ptr::read_unaligned(
            cur.as_ptr() as *const u32,
        )));
        let mut x = 4;
        while x + 4 <= n {
            let b = vreinterpret_u8_u32(vdup_n_u32(core::ptr::read_unaligned(
                prev.as_ptr().add(x) as *const u32,
            )));
            let raw = vreinterpret_u8_u32(vdup_n_u32(core::ptr::read_unaligned(
                cur.as_ptr().add(x) as *const u32,
            )));
            a = vadd_u8(raw, vhadd_u8(a, b));
            core::ptr::write_unaligned(
                cur.as_mut_ptr().add(x) as *mut u32,
                vget_lane_u32::<0>(vreinterpret_u32_u8(a)),
            );
            x += 4;
        }
        while x < n {
            let avg = ((cur[x - 4] as u16 + prev[x] as u16) >> 1) as u8;
            cur[x] = cur[x].wrapping_add(avg);
            x += 1;
        }
    }
}

/// 4-channel NEON Paeth unfilter (`bpp == 4`), loading/storing 16 bytes via align-1
/// `vld1q_u8`/`vst1q_u8` in the hot loop (unaligned 4-byte reads/writes at edges)
/// and minimizing the `a` critical path via
/// `ab = select(pa <= pb, a, b); pred = select(min(pa, pb) <= pc, ab, c)`.
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[inline]
fn unfilter_paeth_bpp4_neon(cur: &mut [u8], prev: &[u8]) {
    use core::arch::aarch64::*;
    let n = cur.len();
    if n < 4 {
        for x in 0..n {
            cur[x] = cur[x].wrapping_add(prev[x]);
        }
        return;
    }
    for x in 0..4 {
        cur[x] = cur[x].wrapping_add(prev[x]);
    }
    // SAFETY: `target_feature = "neon"` enabled; loop bounds guarantee valid reads/writes;
    // all 4-byte edge accesses use `read_unaligned`/`write_unaligned` (scanlines have align 1).
    unsafe {
        let mask_ff = vdup_n_s16(0xff);
        let mut a = vreinterpret_s16_u16(vget_low_u16(vmovl_u8(vreinterpret_u8_u32(
            vdup_n_u32(core::ptr::read_unaligned(cur.as_ptr() as *const u32)),
        ))));
        let mut c = vreinterpret_s16_u16(vget_low_u16(vmovl_u8(vreinterpret_u8_u32(
            vdup_n_u32(core::ptr::read_unaligned(prev.as_ptr() as *const u32)),
        ))));

        #[inline(always)]
        unsafe fn paeth_step(
            a: int16x4_t,
            b: int16x4_t,
            c: int16x4_t,
            d_bc: int16x4_t,
            pa: int16x4_t,
            raw: int16x4_t,
            mask_ff: int16x4_t,
        ) -> int16x4_t {
            let d_ac = vsub_s16(a, c);
            let pb = vabs_s16(d_ac);
            let pc = vabs_s16(vadd_s16(d_bc, d_ac));
            let a_le_b = vcle_s16(pa, pb);
            let ab = vbsl_s16(a_le_b, a, b);
            let d_ab = vmin_s16(pa, pb);
            let pred = vbsl_s16(vcle_s16(d_ab, pc), ab, c);
            vand_s16(vadd_s16(raw, pred), mask_ff)
        }

        let mut x = 4;
        while x + 16 <= n {
            // Load 4 pixels (16 bytes) of `prev` (b0..b3) and `cur` (r0..r3) directly into NEON.
            let bq = vld1q_u8(prev.as_ptr().add(x));
            let rq = vld1q_u8(cur.as_ptr().add(x));
            let b01 = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(bq)));
            let b23 = vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(bq)));
            let r01 = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(rq)));
            let r23 = vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(rq)));

            // Precompute `c0..c3`, `d_bc = b - c`, and `pa = |b - c|` 8-wide OFF the `a` critical path!
            let b0 = vget_low_s16(b01);
            let b1 = vget_high_s16(b01);
            let b2 = vget_low_s16(b23);
            let b3 = vget_high_s16(b23);
            let c01 = vcombine_s16(c, b0);
            let c23 = vcombine_s16(b1, b2);
            let d_bc01 = vsubq_s16(b01, c01);
            let d_bc23 = vsubq_s16(b23, c23);
            let pa01 = vabsq_s16(d_bc01);
            let pa23 = vabsq_s16(d_bc23);

            let o0 = paeth_step(a, b0, c, vget_low_s16(d_bc01), vget_low_s16(pa01), vget_low_s16(r01), mask_ff);
            let o1 = paeth_step(o0, b1, b0, vget_high_s16(d_bc01), vget_high_s16(pa01), vget_high_s16(r01), mask_ff);
            let o2 = paeth_step(o1, b2, b1, vget_low_s16(d_bc23), vget_low_s16(pa23), vget_low_s16(r23), mask_ff);
            let o3 = paeth_step(o2, b3, b2, vget_high_s16(d_bc23), vget_high_s16(pa23), vget_high_s16(r23), mask_ff);
            a = o3;
            c = b3;

            // Pack 4 × int16x4_t (`0..=255`) into one 16-byte vector and store in one instruction!
            let lo8 = vmovn_u16(vreinterpretq_u16_s16(vcombine_s16(o0, o1)));
            let hi8 = vmovn_u16(vreinterpretq_u16_s16(vcombine_s16(o2, o3)));
            vst1q_u8(cur.as_mut_ptr().add(x), vcombine_u8(lo8, hi8));
            x += 16;
        }
        while x + 4 <= n {
            let b = vreinterpret_s16_u16(vget_low_u16(vmovl_u8(vreinterpret_u8_u32(
                vdup_n_u32(core::ptr::read_unaligned(prev.as_ptr().add(x) as *const u32)),
            ))));
            let raw = vreinterpret_s16_u16(vget_low_u16(vmovl_u8(vreinterpret_u8_u32(
                vdup_n_u32(core::ptr::read_unaligned(cur.as_ptr().add(x) as *const u32)),
            ))));
            let d_bc = vsub_s16(b, c);
            let pa = vabs_s16(d_bc);
            a = paeth_step(a, b, c, d_bc, pa, raw, mask_ff);
            c = b;
            let o8 = vmovn_u16(vreinterpretq_u16_s16(vcombine_s16(a, a)));
            core::ptr::write_unaligned(
                cur.as_mut_ptr().add(x) as *mut u32,
                vget_lane_u32::<0>(vreinterpret_u32_u8(o8)),
            );
            x += 4;
        }
        while x < n {
            cur[x] = cur[x].wrapping_add(paeth_byte(cur[x - 4], prev[x], prev[x - 4]));
            x += 1;
        }
    }
}

fn unfilter(buf: &mut [u8], stride: usize, bpp: usize, h: usize) -> Result<(), Error> {
    let row_step = stride + 1;
    for y in 0..h {
        let start = y * row_step;
        let kind = buf[start];
        if kind == 0 {
            continue;
        }
        if y == 0 {
            let cur = &mut buf[start + 1..start + 1 + stride];
            match kind {
                1 | 4 => {
                    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
                    if bpp == 4 {
                        unfilter_sub_bpp4_neon(cur);
                        continue;
                    }
                    for x in bpp..stride {
                        cur[x] = cur[x].wrapping_add(cur[x - bpp]);
                    }
                }
                2 => {}
                3 => {
                    for x in bpp..stride {
                        cur[x] = cur[x].wrapping_add(cur[x - bpp] >> 1);
                    }
                }
                _ => return Err(Error::Filter),
            }
        } else {
            let (before, rest) = buf.split_at_mut(start);
            let prev = &before[start - stride..start];
            let cur = &mut rest[1..1 + stride];
            match kind {
                1 => {
                    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
                    if bpp == 4 {
                        unfilter_sub_bpp4_neon(cur);
                        continue;
                    }
                    for x in bpp..stride {
                        cur[x] = cur[x].wrapping_add(cur[x - bpp]);
                    }
                }
                2 => {
                    for (d, &u) in cur.iter_mut().zip(prev.iter()) {
                        *d = d.wrapping_add(u);
                    }
                }
                3 => {
                    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
                    if bpp == 4 {
                        unfilter_avg_bpp4_neon(cur, prev);
                        continue;
                    }
                    let first = bpp.min(stride);
                    for x in 0..first {
                        cur[x] = cur[x].wrapping_add(prev[x] >> 1);
                    }
                    for x in first..stride {
                        let avg = ((cur[x - bpp] as u16 + prev[x] as u16) >> 1) as u8;
                        cur[x] = cur[x].wrapping_add(avg);
                    }
                }
                4 => {
                    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
                    if bpp == 4 {
                        unfilter_paeth_bpp4_neon(cur, prev);
                        continue;
                    }
                    let first = bpp.min(stride);
                    for x in 0..first {
                        cur[x] = cur[x].wrapping_add(prev[x]);
                    }
                    for x in first..stride {
                        cur[x] = cur[x].wrapping_add(paeth_byte(cur[x - bpp], prev[x], prev[x - bpp]));
                    }
                }
                _ => return Err(Error::Filter),
            }
        }
    }
    Ok(())
}

/// The IDAT payload as one byte stream across consecutive chunks.
#[derive(Clone, Copy)]
struct Chunks<'a> { input: &'a [u8], at: usize, left: usize, started: bool }
impl<'a> Chunks<'a> {
    #[inline]
    fn advance_chunk(&mut self) -> bool {
        if !self.started {
            return false;
        }
        while self.left == 0 {
            let crc_end = self.at + 4;
            if crc_end + 8 > self.input.len() || &self.input[crc_end + 4..crc_end + 8] != b"IDAT" {
                return false;
            }
            self.left = be32(&self.input[crc_end..]) as usize;
            self.at = crc_end + 8;
        }
        true
    }
    #[inline]
    fn next(&mut self) -> Option<u8> {
        if !self.advance_chunk() {
            return None;
        }
        let b = self.input[self.at];
        self.at += 1;
        self.left -= 1;
        Some(b)
    }
    fn copy_bytes(&mut self, dst: &mut [u8]) -> Result<(), Error> {
        let mut pos = 0;
        while pos < dst.len() {
            if !self.advance_chunk() {
                return Err(Error::Deflate);
            }
            let take = self.left.min(dst.len() - pos);
            dst[pos..pos + take].copy_from_slice(&self.input[self.at..self.at + take]);
            self.at += take;
            self.left -= take;
            pos += take;
        }
        Ok(())
    }
}

struct Bits<'a> { src: Chunks<'a>, bit: u64, nbits: u32 }
impl Bits<'_> {
    #[inline(always)]
    fn refill(&mut self) {
        if self.nbits <= 55 {
            if self.src.left >= 8 {
                // SAFETY: `self.src.at + self.src.left <= self.src.input.len()` and `left >= 8`.
                unsafe {
                    let word = core::ptr::read_unaligned(
                        self.src.input.as_ptr().add(self.src.at) as *const u64
                    ).to_le();
                    let take = ((63 - self.nbits) >> 3) as usize;
                    let new_nbits = self.nbits + (take as u32) * 8;
                    let mask = (1u64 << new_nbits) - 1;
                    self.bit = (self.bit | (word << self.nbits)) & mask;
                    self.src.at += take;
                    self.src.left -= take;
                    self.nbits = new_nbits;
                }
            } else {
                self.refill_slow();
            }
        }
    }
    #[cold]
    fn refill_slow(&mut self) {
        while self.nbits <= 55 {
            let Some(b) = self.src.next() else { break; };
            self.bit |= (b as u64) << self.nbits;
            self.nbits += 8;
        }
    }
    #[inline(always)]
    fn bits(&mut self, n: u32) -> Result<u32, Error> {
        if n == 0 { return Ok(0); }
        if self.nbits < n {
            self.refill();
            if self.nbits < n { return Err(Error::Deflate); }
        }
        let v = (self.bit & ((1u64 << n) - 1)) as u32;
        self.bit >>= n;
        self.nbits -= n;
        Ok(v)
    }
    #[inline(always)]
    fn bits_prefilled(&mut self, n: u32) -> Result<u32, Error> {
        if n == 0 { return Ok(0); }
        if self.nbits < n { return Err(Error::Deflate); }
        let v = (self.bit & ((1u64 << n) - 1)) as u32;
        self.bit >>= n;
        self.nbits -= n;
        Ok(v)
    }
    #[inline(always)]
    fn align(&mut self) {
        let r = self.nbits & 7;
        self.bit >>= r;
        self.nbits -= r;
    }
    #[inline]
    fn byte(&mut self) -> Result<u8, Error> {
        self.align();
        self.bits(8).map(|v| v as u8)
    }
    fn read_bytes(&mut self, dst: &mut [u8]) -> Result<(), Error> {
        self.align();
        let mut pos = 0;
        while pos < dst.len() && self.nbits >= 8 {
            dst[pos] = self.bit as u8;
            self.bit >>= 8;
            self.nbits -= 8;
            pos += 1;
        }
        if pos < dst.len() {
            self.src.copy_bytes(&mut dst[pos..])?;
        }
        Ok(())
    }
}

const LEN_BASE: [u16; 29] = [3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258];
const LEN_EXTRA: [u8; 29] = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0];
const DIST_BASE: [u16; 30] = [1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577];
const DIST_EXTRA: [u8; 30] = [0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13];

/// Packed canonical literal/length Huffman decoder (`4 KiB` fast table + canonical slow fallback).
struct LitHuffman {
    fast: [u32; LIT_FAST_SIZE],
    first: [u32; 16],
    counts: [u16; 16],
    offs: [u16; 16],
    symbols: [u16; 288],
}

impl LitHuffman {
    fn new(lengths: &[u8]) -> Result<Self, Error> {
        let mut h = LitHuffman {
            fast: [LIT_SLOW_TAG; LIT_FAST_SIZE],
            first: [0; 16],
            counts: [0; 16],
            offs: [0; 16],
            symbols: [0; 288],
        };
        for &l in lengths {
            if l as usize >= 16 { return Err(Error::Deflate); }
            h.counts[l as usize] += 1;
        }
        h.counts[0] = 0;
        let mut left: i32 = 1;
        for len in 1..16 {
            left = (left << 1) - h.counts[len] as i32;
            if left < 0 { return Err(Error::Deflate); }
        }
        let mut offs = [0u16; 16];
        let mut next_code = [0u32; 16];
        let mut code = 0u32;
        for len in 1..16 {
            if len < 15 {
                offs[len + 1] = offs[len] + h.counts[len];
            }
            h.offs[len] = offs[len];
            code = (code + h.counts[len - 1] as u32) << 1;
            h.first[len] = code;
            next_code[len] = code;
        }
        for (sym, &l) in lengths.iter().enumerate() {
            if l != 0 {
                let lu = l as usize;
                h.symbols[offs[lu] as usize] = sym as u16;
                offs[lu] += 1;
                let c = next_code[lu];
                next_code[lu] = c + 1;
                if (l as u32) <= LIT_FAST_BITS {
                    let entry = if sym < 256 {
                        ((l as u32) << 16) | (sym as u32)
                    } else if sym == 256 {
                        LIT_EOB_TAG | ((l as u32) << 16)
                    } else if sym < 286 {
                        let i = sym - 257;
                        LIT_LEN_TAG
                            | ((l as u32) << 16)
                            | ((LEN_EXTRA[i] as u32) << 9)
                            | (LEN_BASE[i] as u32)
                    } else {
                        LIT_SLOW_TAG
                    };
                    let rev = (c.reverse_bits() >> (32 - l as u32)) as usize;
                    let step = 1usize << l;
                    let mut idx = rev;
                    while idx < LIT_FAST_SIZE {
                        h.fast[idx] = entry;
                        idx += step;
                    }
                }
            }
        }
        Ok(h)
    }

    /// Decode an 11..=15-bit literal/length symbol when `nbits >= 15`; returns `(sym, len)`.
    #[inline]
    fn decode_long(&self, bit: u64) -> Result<(usize, u32), Error> {
        let rev15 = (bit as u32).reverse_bits() >> 17;
        for len in (LIT_FAST_BITS + 1)..=15 {
            let lu = len as usize;
            let code = rev15 >> (15 - len);
            let delta = code.wrapping_sub(self.first[lu]);
            if delta < self.counts[lu] as u32 {
                return Ok((self.symbols[self.offs[lu] as usize + delta as usize] as usize, len));
            }
        }
        Err(Error::Deflate)
    }

    #[inline]
    fn decode_checked(&self, z: &mut Bits) -> Result<usize, Error> {
        let rev15 = (z.bit as u32).reverse_bits() >> 17;
        for len in 1..=15u32 {
            if len > z.nbits {
                return Err(Error::Deflate);
            }
            let lu = len as usize;
            let code = rev15 >> (15 - len);
            let delta = code.wrapping_sub(self.first[lu]);
            if delta < self.counts[lu] as u32 {
                z.bit >>= len;
                z.nbits -= len;
                return Ok(self.symbols[self.offs[lu] as usize + delta as usize] as usize);
            }
        }
        Err(Error::Deflate)
    }
}

/// Packed canonical distance Huffman decoder (`2 KiB` fast table + canonical slow fallback).
/// Entry format: `(code_len << 24) | (extra_bits << 16) | base_dist` (`0` = slow/invalid).
struct DistHuffman {
    fast: [u32; DIST_FAST_SIZE],
    first: [u32; 16],
    counts: [u16; 16],
    offs: [u16; 16],
    symbols: [u16; 32],
}

impl DistHuffman {
    fn new(lengths: &[u8]) -> Result<Self, Error> {
        let mut h = DistHuffman {
            fast: [0; DIST_FAST_SIZE],
            first: [0; 16],
            counts: [0; 16],
            offs: [0; 16],
            symbols: [0; 32],
        };
        for &l in lengths {
            if l as usize >= 16 { return Err(Error::Deflate); }
            h.counts[l as usize] += 1;
        }
        h.counts[0] = 0;
        let mut left: i32 = 1;
        for len in 1..16 {
            left = (left << 1) - h.counts[len] as i32;
            if left < 0 { return Err(Error::Deflate); }
        }
        let mut offs = [0u16; 16];
        let mut next_code = [0u32; 16];
        let mut code = 0u32;
        for len in 1..16 {
            if len < 15 {
                offs[len + 1] = offs[len] + h.counts[len];
            }
            h.offs[len] = offs[len];
            code = (code + h.counts[len - 1] as u32) << 1;
            h.first[len] = code;
            next_code[len] = code;
        }
        for (sym, &l) in lengths.iter().enumerate() {
            if l != 0 {
                let lu = l as usize;
                h.symbols[offs[lu] as usize] = sym as u16;
                offs[lu] += 1;
                let c = next_code[lu];
                next_code[lu] = c + 1;
                if (l as u32) <= DIST_FAST_BITS && sym < 30 {
                    let entry = ((l as u32) << 24)
                        | ((DIST_EXTRA[sym] as u32) << 16)
                        | (DIST_BASE[sym] as u32);
                    let rev = (c.reverse_bits() >> (32 - l as u32)) as usize;
                    let step = 1usize << l;
                    let mut idx = rev;
                    while idx < DIST_FAST_SIZE {
                        h.fast[idx] = entry;
                        idx += step;
                    }
                }
            }
        }
        Ok(h)
    }

    #[inline]
    fn decode_long(&self, bit: u64) -> Result<(usize, u32), Error> {
        let rev15 = (bit as u32).reverse_bits() >> 17;
        for len in (DIST_FAST_BITS + 1)..=15 {
            let lu = len as usize;
            let code = rev15 >> (15 - len);
            let delta = code.wrapping_sub(self.first[lu]);
            if delta < self.counts[lu] as u32 {
                return Ok((self.symbols[self.offs[lu] as usize + delta as usize] as usize, len));
            }
        }
        Err(Error::Deflate)
    }

    #[inline]
    fn decode_checked(&self, z: &mut Bits) -> Result<usize, Error> {
        let rev15 = (z.bit as u32).reverse_bits() >> 17;
        for len in 1..=15u32 {
            if len > z.nbits {
                return Err(Error::Deflate);
            }
            let lu = len as usize;
            let code = rev15 >> (15 - len);
            let delta = code.wrapping_sub(self.first[lu]);
            if delta < self.counts[lu] as u32 {
                z.bit >>= len;
                z.nbits -= len;
                return Ok(self.symbols[self.offs[lu] as usize + delta as usize] as usize);
            }
        }
        Err(Error::Deflate)
    }
}

/// Small 7-bit canonical table for dynamic block code-length headers (19 symbols, max 7 bits).
struct ClHuffman {
    fast: [u16; 128],
}

impl ClHuffman {
    fn new(lengths: &[u8; 19]) -> Result<Self, Error> {
        let mut counts = [0u16; 8];
        for &l in lengths {
            counts[l as usize] += 1;
        }
        counts[0] = 0;
        let mut left: i32 = 1;
        for len in 1..8 {
            left = (left << 1) - counts[len] as i32;
            if left < 0 { return Err(Error::Deflate); }
        }
        let mut next_code = [0u32; 8];
        let mut code = 0u32;
        for len in 1..8 {
            code = (code + counts[len - 1] as u32) << 1;
            next_code[len] = code;
        }
        let mut fast = [0u16; 128];
        for (sym, &l) in lengths.iter().enumerate() {
            if l != 0 {
                let lu = l as usize;
                let c = next_code[lu];
                next_code[lu] = c + 1;
                let rev = (c.reverse_bits() >> (32 - l as u32)) as usize;
                let entry = ((l as u16) << 8) | (sym as u16);
                let step = 1usize << l;
                let mut idx = rev;
                while idx < 128 {
                    fast[idx] = entry;
                    idx += step;
                }
            }
        }
        Ok(ClHuffman { fast })
    }

    #[inline]
    fn decode(&self, z: &mut Bits) -> Result<u16, Error> {
        if z.nbits < 7 {
            z.refill();
        }
        let entry = self.fast[(z.bit as usize) & 127];
        let len = (entry >> 8) as u32;
        if len == 0 || len > z.nbits {
            return Err(Error::Deflate);
        }
        z.bit >>= len;
        z.nbits -= len;
        Ok(entry & 0xff)
    }
}

/// Fast inline LZ77 match copy with 8-byte wild-copy slack (caller guarantees
/// `back > 0 && back <= n && n + len + 8 <= out.len()`). Zero libc `memmove`/`memset` calls!
#[inline(always)]
unsafe fn copy_match_fast(base: *mut u8, n: usize, back: usize, len: usize) {
    let dst = base.add(n);
    let src = base.add(n - back);
    if back >= 8 {
        let mut i = 0;
        while i < len {
            let w = core::ptr::read_unaligned(src.add(i) as *const u64);
            core::ptr::write_unaligned(dst.add(i) as *mut u64, w);
            i += 8;
        }
    } else if back == 1 {
        let w = u64::from_ne_bytes([*src; 8]);
        let mut i = 0;
        while i < len {
            core::ptr::write_unaligned(dst.add(i) as *mut u64, w);
            i += 8;
        }
    } else if back == 4 {
        let w32 = core::ptr::read_unaligned(src as *const u32);
        let w = (w32 as u64) | ((w32 as u64) << 32);
        let mut i = 0;
        while i < len {
            core::ptr::write_unaligned(dst.add(i) as *mut u64, w);
            i += 8;
        }
    } else if back == 2 {
        let w16 = core::ptr::read_unaligned(src as *const u16) as u64;
        let w32 = w16 | (w16 << 16);
        let w = w32 | (w32 << 32);
        let mut i = 0;
        while i < len {
            core::ptr::write_unaligned(dst.add(i) as *mut u64, w);
            i += 8;
        }
    } else {
        for i in 0..len {
            *dst.add(i) = *src.add(i);
        }
    }
}

/// Safe LZ77 match copy near the end of `out` (no slack required).
#[inline]
fn copy_match_safe(out: &mut [u8], n: usize, back: usize, len: usize) {
    let start = n - back;
    if back >= len {
        out.copy_within(start..start + len, n);
    } else if back == 1 {
        let v = out[start];
        out[n..n + len].fill(v);
    } else {
        let mut copied = back;
        out.copy_within(start..n, n);
        while copied < len {
            let step = copied.min(len - copied);
            out.copy_within(n..n + step, n + copied);
            copied += step;
        }
    }
}

/// Minimum output slack required to enter `inflate_fast_span`:
/// at most 2 preceding literals + max 258-byte match + 8-byte wild-copy overshoot (264 B) = 266 B <= 272 B.
const FAST_OUT_SLACK: usize = 272;

/// Register-pinned hot inflate loop: caller MUST guarantee `fast_out_limit + FAST_OUT_SLACK <= out.len()`.
/// Runs while `z.src.left >= 16` and `n <= fast_out_limit`.
/// Returns `Ok(true)` if EOB was reached, `Ok(false)` if we exited to handle chunk/output tail.
#[inline(always)]
fn inflate_fast_span(
    z: &mut Bits,
    lit: &LitHuffman,
    dist: &DistHuffman,
    out: &mut [u8],
    n_ref: &mut usize,
    fast_out_limit: usize,
) -> Result<bool, Error> {
    debug_assert!(fast_out_limit.checked_add(FAST_OUT_SLACK).map_or(false, |end| end <= out.len()));
    let mut bit = z.bit;
    let mut nbits = z.nbits;
    let mut at = z.src.at;
    let mut left = z.src.left;
    let mut n = *n_ref;
    let in_ptr = z.src.input.as_ptr();
    let out_ptr = out.as_mut_ptr();
    let lit_fast = &lit.fast;
    let dist_fast = &dist.fast;

    macro_rules! refill_regs {
        () => {
            if nbits <= 55 {
                // SAFETY: loop guard checks `left >= 16`, and at most one secondary refill occurs per iter.
                let word = unsafe { core::ptr::read_unaligned(in_ptr.add(at) as *const u64) }.to_le();
                let take = ((63 - nbits) >> 3) as usize;
                let new_nbits = nbits + (take as u32) * 8;
                let mask = (1u64 << new_nbits) - 1;
                bit = (bit | (word << nbits)) & mask;
                at += take;
                left -= take;
                nbits = new_nbits;
            }
        };
    }

    let mut eob = false;
    while left >= 16 && n <= fast_out_limit {
        refill_regs!();

        // Fast literal burst: consume up to 3 consecutive fast-table literals per refill
        // (guaranteed `n + 272 <= out.len()` at iteration entry).
        let mut entry = lit_fast[(bit as usize) & LIT_FAST_MASK];
        if entry < LIT_SPECIAL {
            let l = entry >> 16;
            bit >>= l;
            nbits -= l;
            // SAFETY: `n <= fast_out_limit <= out.len() - 272`.
            unsafe { *out_ptr.add(n) = entry as u8; }
            n += 1;

            entry = lit_fast[(bit as usize) & LIT_FAST_MASK];
            if entry < LIT_SPECIAL {
                let l = entry >> 16;
                bit >>= l;
                nbits -= l;
                // SAFETY: `n <= out.len() - 271`.
                unsafe { *out_ptr.add(n) = entry as u8; }
                n += 1;

                entry = lit_fast[(bit as usize) & LIT_FAST_MASK];
                if entry < LIT_SPECIAL {
                    let l = entry >> 16;
                    bit >>= l;
                    nbits -= l;
                    // SAFETY: `n <= out.len() - 270`.
                    unsafe { *out_ptr.add(n) = entry as u8; }
                    n += 1;
                    continue;
                }
                if n > fast_out_limit {
                    break;
                }
                if nbits < 48 {
                    refill_regs!();
                    entry = lit_fast[(bit as usize) & LIT_FAST_MASK];
                }
            } else if nbits < 48 {
                refill_regs!();
                entry = lit_fast[(bit as usize) & LIT_FAST_MASK];
            }
        }

        // Handle match length, EOB, or >10-bit code (`nbits >= 48` and `n + 270 <= out.len()`).
        let len: usize;
        if entry < LIT_SPECIAL {
            let l = entry >> 16;
            bit >>= l;
            nbits -= l;
            unsafe { *out_ptr.add(n) = entry as u8; }
            n += 1;
            continue;
        } else if entry != LIT_SLOW_TAG {
            let code_len = (entry >> 16) & 0x1f;
            bit >>= code_len;
            nbits -= code_len;
            if (entry & LIT_LEN_TAG) == 0 {
                eob = true;
                break;
            }
            let extra_bits = (entry >> 9) & 0x1f;
            let base_len = (entry & 0x1ff) as usize;
            let extra = (bit & ((1u64 << extra_bits) - 1)) as usize;
            bit >>= extra_bits;
            nbits -= extra_bits;
            len = base_len + extra;
        } else {
            let (sym, code_len) = match lit.decode_long(bit) {
                Ok(v) => v,
                Err(e) => {
                    z.bit = bit; z.nbits = nbits; z.src.at = at; z.src.left = left; *n_ref = n;
                    return Err(e);
                }
            };
            bit >>= code_len;
            nbits -= code_len;
            if sym < 256 {
                unsafe { *out_ptr.add(n) = sym as u8; }
                n += 1;
                continue;
            } else if sym == 256 {
                eob = true;
                break;
            } else {
                let i = sym - 257;
                if i >= 29 {
                    z.bit = bit; z.nbits = nbits; z.src.at = at; z.src.left = left; *n_ref = n;
                    return Err(Error::Deflate);
                }
                let extra_bits = LEN_EXTRA[i] as u32;
                let extra = (bit & ((1u64 << extra_bits) - 1)) as usize;
                bit >>= extra_bits;
                nbits -= extra_bits;
                len = LEN_BASE[i] as usize + extra;
            }
        }

        // Decode distance (`nbits >= 48 - 15 - 5 = 28 >= 15 + 13`).
        let dentry = dist_fast[(bit as usize) & DIST_FAST_MASK];
        let back: usize = if dentry != 0 {
            let dlen = dentry >> 24;
            bit >>= dlen;
            nbits -= dlen;
            let extra_bits = (dentry >> 16) & 0xff;
            let base_dist = (dentry & 0xffff) as usize;
            let extra = (bit & ((1u64 << extra_bits) - 1)) as usize;
            bit >>= extra_bits;
            nbits -= extra_bits;
            base_dist + extra
        } else {
            let (d, dlen) = match dist.decode_long(bit) {
                Ok(v) => v,
                Err(e) => {
                    z.bit = bit; z.nbits = nbits; z.src.at = at; z.src.left = left; *n_ref = n;
                    return Err(e);
                }
            };
            bit >>= dlen;
            nbits -= dlen;
            if d >= 30 {
                z.bit = bit; z.nbits = nbits; z.src.at = at; z.src.left = left; *n_ref = n;
                return Err(Error::Deflate);
            }
            let extra_bits = DIST_EXTRA[d] as u32;
            let extra = (bit & ((1u64 << extra_bits) - 1)) as usize;
            bit >>= extra_bits;
            nbits -= extra_bits;
            DIST_BASE[d] as usize + extra
        };

        if back == 0 || back > n {
            z.bit = bit; z.nbits = nbits; z.src.at = at; z.src.left = left; *n_ref = n;
            return Err(Error::Deflate);
        }
        // SAFETY: `n <= fast_out_limit + 1 <= out.len() - 271`, `len <= 258`, and `copy_match_fast`
        // writes at most `((len + 7) & !7) <= 264` bytes => `n + 264 <= out.len() - 7 < out.len()`.
        unsafe { copy_match_fast(out_ptr, n, back, len); }
        n += len;
    }

    z.bit = bit;
    z.nbits = nbits;
    z.src.at = at;
    z.src.left = left;
    *n_ref = n;
    Ok(eob)
}

/// Inflate into `out`, which must hold the complete result. Returns bytes written.
fn inflate(z: &mut Bits, out: &mut [u8]) -> Result<usize, Error> {
    let mut n = 0usize;
    let fast_out_limit = out.len().checked_sub(FAST_OUT_SLACK);
    loop {
        let last = z.bits(1)?;
        match z.bits(2)? {
            0 => {
                z.align();
                let len = z.bits(16)? as usize;
                let nlen = z.bits(16)? as usize;
                if len != !nlen & 0xffff { return Err(Error::Deflate); }
                if n.checked_add(len).map_or(true, |end| end > out.len()) { return Err(Error::Size); }
                z.read_bytes(&mut out[n..n + len])?;
                n += len;
            }
            kind @ (1 | 2) => {
                let (lit, dist) = if kind == 1 {
                    let mut l = [0u8; 288];
                    for (i, v) in l.iter_mut().enumerate() { *v = match i { 0..=143 => 8, 144..=255 => 9, 256..=279 => 7, _ => 8 }; }
                    (LitHuffman::new(&l)?, DistHuffman::new(&[5u8; 30])?)
                } else { dynamic(z)? };

                loop {
                    if let Some(limit) = fast_out_limit {
                        if z.src.left >= 16 && n <= limit {
                            if inflate_fast_span(z, &lit, &dist, out, &mut n, limit)? {
                                break;
                            }
                        }
                    }
                    if z.nbits < 15 {
                        z.refill();
                    }
                    let sym = lit.decode_checked(z)?;
                    if sym < 256 {
                        if n >= out.len() { return Err(Error::Size); }
                        out[n] = sym as u8;
                        n += 1;
                    } else if sym == 256 {
                        break;
                    } else {
                        let i = sym - 257;
                        if i >= 29 { return Err(Error::Deflate); }
                        if z.nbits < 33 {
                            z.refill();
                        }
                        let len = LEN_BASE[i] as usize + z.bits_prefilled(LEN_EXTRA[i] as u32)? as usize;
                        let d = dist.decode_checked(z)?;
                        if d >= 30 { return Err(Error::Deflate); }
                        let back = DIST_BASE[d] as usize + z.bits_prefilled(DIST_EXTRA[d] as u32)? as usize;
                        if back == 0 || back > n { return Err(Error::Deflate); }
                        if n.checked_add(len).map_or(true, |end| end > out.len()) { return Err(Error::Size); }
                        copy_match_safe(out, n, back, len);
                        n += len;
                    }
                }
            }
            _ => return Err(Error::Deflate),
        }
        if last == 1 { return Ok(n); }
    }
}

fn dynamic(z: &mut Bits) -> Result<(LitHuffman, DistHuffman), Error> {
    let hlit = z.bits(5)? as usize + 257;
    let hdist = z.bits(5)? as usize + 1;
    let hclen = z.bits(4)? as usize + 4;
    if hlit > 286 || hdist > 30 { return Err(Error::Deflate); }
    const ORDER: [usize; 19] = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];
    let mut cl = [0u8; 19];
    for &o in &ORDER[..hclen] { cl[o] = z.bits(3)? as u8; }
    let clh = ClHuffman::new(&cl)?;
    let mut lengths = [0u8; 316];
    let mut i = 0;
    while i < hlit + hdist {
        let sym = clh.decode(z)?;
        let (value, repeat) = match sym {
            0..=15 => (sym as u8, 1),
            16 => { if i == 0 { return Err(Error::Deflate); } (lengths[i - 1], 3 + z.bits(2)? as usize) }
            17 => (0, 3 + z.bits(3)? as usize),
            18 => (0, 11 + z.bits(7)? as usize),
            _ => return Err(Error::Deflate),
        };
        if i + repeat > hlit + hdist { return Err(Error::Deflate); }
        for _ in 0..repeat { lengths[i] = value; i += 1; }
    }
    if lengths[256] == 0 { return Err(Error::Deflate); }
    Ok((LitHuffman::new(&lengths[..hlit])?, DistHuffman::new(&lengths[hlit..hlit + hdist])?))
}
