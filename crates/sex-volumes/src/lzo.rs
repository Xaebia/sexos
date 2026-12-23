// SPDX-License-Identifier: GPL-3.0-only
//! LZO1X decompression, and the framing btrfs wraps it in. Written from the LZO1X
//! stream format as Linux's lib/lzo/lzo1x_decompress_safe.c decodes it (classic LZO1X,
//! not the LZO-RLE variant zram uses), and fs/btrfs/lzo.c for the framing. Every read
//! and copy is bounds checked: corrupt input is an error, never a panic.
use crate::{Error, Result};
use alloc::vec::Vec;

fn byte(src: &[u8], ip: &mut usize) -> Result<usize> {
    let b = *src.get(*ip).ok_or(Error::Corrupt)? as usize;
    *ip += 1;
    Ok(b)
}
/// A length continued in zero bytes: each zero adds 255, the first non-zero ends it.
fn long(src: &[u8], ip: &mut usize, base: usize) -> Result<usize> {
    let mut n = 0usize;
    while *src.get(*ip).ok_or(Error::Corrupt)? == 0 {
        *ip += 1;
        n += 255;
        if n > 1 << 24 { return Err(Error::Corrupt); }
    }
    Ok(n + base + byte(src, ip)?)
}
fn literals(src: &[u8], ip: &mut usize, out: &mut Vec<u8>, n: usize, max: usize) -> Result<()> {
    let s = src.get(*ip..*ip + n).ok_or(Error::Corrupt)?;
    if out.len() + n > max { return Err(Error::Corrupt); }
    out.extend_from_slice(s);
    *ip += n;
    Ok(())
}
fn copy_match(out: &mut Vec<u8>, dist: usize, n: usize, max: usize) -> Result<()> {
    if dist == 0 || dist > out.len() || out.len() + n > max { return Err(Error::Corrupt); }
    let from = out.len() - dist;
    for k in 0..n { let b = out[from + k]; out.push(b); }
    Ok(())
}

/// One LZO1X stream, appended to `out`, which may not grow past `max` bytes.
pub fn decompress(src: &[u8], out: &mut Vec<u8>, max: usize) -> Result<()> {
    let mut ip = 0usize;
    // After a match: how many literals followed it (0-3), or 4 after a literal run.
    let mut state;
    let first = *src.first().ok_or(Error::Corrupt)? as usize;
    if first > 17 {
        ip = 1;
        let t = first - 17;
        literals(src, &mut ip, out, t, max)?;
        state = if t < 4 { t } else { 4 };
    } else {
        state = 0;
    }
    loop {
        let t = byte(src, &mut ip)?;
        let (dist, len);
        if t < 16 {
            if state == 0 {
                let n = if t == 0 { long(src, &mut ip, 15)? } else { t };
                literals(src, &mut ip, out, n + 3, max)?;
                state = 4;
                continue;
            } else if state != 4 {
                // A two-byte match close behind.
                dist = 1 + (t >> 2) + (byte(src, &mut ip)? << 2);
                len = 2;
            } else {
                // A three-byte match just past the M2 window.
                dist = 1 + 0x800 + (t >> 2) + (byte(src, &mut ip)? << 2);
                len = 3;
            }
            state = t & 3;
        } else if t >= 64 {
            dist = 1 + ((t >> 2) & 7) + (byte(src, &mut ip)? << 3);
            len = (t >> 5) + 1;
            state = t & 3;
        } else if t >= 32 {
            let mut n = t & 31;
            if n == 0 { n = long(src, &mut ip, 31)?; }
            let next = byte(src, &mut ip)? | byte(src, &mut ip)? << 8;
            dist = 1 + (next >> 2);
            len = n + 2;
            state = next & 3;
        } else {
            // 16..31: a far match, or the end of the stream.
            let mut n = t & 7;
            if n == 0 { n = long(src, &mut ip, 7)?; }
            let next = byte(src, &mut ip)? | byte(src, &mut ip)? << 8;
            let d = ((t & 8) << 11) + (next >> 2);
            if d == 0 { return Ok(()); }
            dist = d + 0x4000;
            len = n + 2;
            state = next & 3;
        }
        copy_match(out, dist, len, max)?;
        literals(src, &mut ip, out, state, max)?;
    }
}

/// A btrfs LZO extent: a 4-byte total length, then segments, each a 4-byte length and
/// one LZO1X stream of at most a sector's data. A segment's length never straddles a
/// sector boundary: when fewer than 4 bytes are left in a sector, the next length starts
/// at the next sector. Decompresses at most `ram` bytes.
pub fn btrfs(src: &[u8], ram: usize, sector: usize) -> Result<Vec<u8>> {
    let le = |at: usize| -> Result<usize> { Ok(u32::from_le_bytes(src.get(at..at + 4).ok_or(Error::Corrupt)?.try_into().unwrap()) as usize) };
    let total = le(0)?.min(src.len());
    let mut out = Vec::with_capacity(ram);
    let mut at = 4;
    while at + 4 <= total && out.len() < ram {
        let left = sector - at % sector;
        if left < 4 { at += left; continue; }
        let n = le(at)?;
        at += 4;
        let seg = src.get(at..at + n).ok_or(Error::Corrupt)?;
        let room = (out.len() + sector).min(ram);
        decompress(seg, &mut out, room)?;
        at += n;
    }
    Ok(out)
}
