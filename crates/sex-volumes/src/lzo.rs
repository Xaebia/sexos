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
fn long(src: &[u8], ip: &mut usize, base: usize, max: usize) -> Result<usize> {
    let mut n = 0usize;
    while *src.get(*ip).ok_or(Error::Corrupt)? == 0 {
        *ip += 1;
        n = n.checked_add(255).ok_or(Error::Corrupt)?;
        if n > max || n > 1 << 24 { return Err(Error::Corrupt); }
    }
    let tail = byte(src, ip)?;
    n.checked_add(base).and_then(|v| v.checked_add(tail)).ok_or(Error::Corrupt)
}
fn literals(src: &[u8], ip: &mut usize, out: &mut Vec<u8>, n: usize, max: usize) -> Result<()> {
    let end = ip.checked_add(n).ok_or(Error::Corrupt)?;
    let s = src.get(*ip..end).ok_or(Error::Corrupt)?;
    if out.len().checked_add(n).is_none_or(|e| e > max) { return Err(Error::Corrupt); }
    out.extend_from_slice(s);
    *ip = end;
    Ok(())
}
fn copy_match(out: &mut Vec<u8>, dist: usize, n: usize, max: usize) -> Result<()> {
    if dist == 0 || dist > out.len() || out.len().checked_add(n).is_none_or(|e| e > max) { return Err(Error::Corrupt); }
    if n == 0 { return Ok(()); }
    let from = out.len() - dist;
    if dist == 1 {
        let v = out[from];
        out.resize(out.len() + n, v);
        return Ok(());
    }
    // Exponential doubling via extend_from_within handles both non-overlapping copies
    // (one memcpy) and overlapping RLE copies (dist < n) safely in O(log(n / dist)) calls.
    let mut rem = n;
    let mut avail = dist;
    while rem > 0 {
        let take = avail.min(rem);
        out.extend_from_within(from..from + take);
        rem -= take;
        avail = avail.saturating_add(take);
    }
    Ok(())
}

/// One LZO1X stream, appended to `out`, which may not grow past `max` bytes.
pub fn decompress(src: &[u8], out: &mut Vec<u8>, max: usize) -> Result<()> {
    if out.len() > max { return Err(Error::Corrupt); }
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
                let n = if t == 0 { long(src, &mut ip, 15, max)? } else { t };
                let lit = n.checked_add(3).ok_or(Error::Corrupt)?;
                literals(src, &mut ip, out, lit, max)?;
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
            if n == 0 { n = long(src, &mut ip, 31, max)?; }
            let next = byte(src, &mut ip)? | byte(src, &mut ip)? << 8;
            dist = 1 + (next >> 2);
            len = n.checked_add(2).ok_or(Error::Corrupt)?;
            state = next & 3;
        } else {
            // 16..31: a far match, or the end of the stream.
            let mut n = t & 7;
            if n == 0 { n = long(src, &mut ip, 7, max)?; }
            let next = byte(src, &mut ip)? | byte(src, &mut ip)? << 8;
            let d = ((t & 8) << 11) + (next >> 2);
            if d == 0 { return if n == 1 { Ok(()) } else { Err(Error::Corrupt) }; }
            dist = d + 0x4000;
            len = n.checked_add(2).ok_or(Error::Corrupt)?;
            state = next & 3;
        }
        copy_match(out, dist, len, max)?;
        if state != 0 {
            literals(src, &mut ip, out, state, max)?;
        }
    }
}

/// A btrfs LZO extent: a 4-byte total length, then segments, each a 4-byte length and
/// one LZO1X stream of at most a sector's data. A segment's length never straddles a
/// sector boundary: when fewer than 4 bytes are left in a sector, the next length starts
/// at the next sector. Decompresses at most `ram` bytes.
pub fn btrfs(src: &[u8], ram: usize, sector: usize) -> Result<Vec<u8>> {
    if sector < 4 { return Err(Error::Corrupt); }
    if ram == 0 { return Ok(Vec::new()); }
    let le = |at: usize| -> Result<usize> {
        let end = at.checked_add(4).ok_or(Error::Corrupt)?;
        Ok(u32::from_le_bytes(src.get(at..end).ok_or(Error::Corrupt)?.try_into().unwrap()) as usize)
    };
    let total = le(0)?;
    if total < 4 || total > src.len() { return Err(Error::Corrupt); }
    let mut out = Vec::with_capacity(ram.min(src.len().saturating_mul(8)).min(1 << 20));
    let mut at = 4usize;
    while at.checked_add(4).is_some_and(|e| e <= total) && out.len() < ram {
        let left = sector - at % sector;
        if left < 4 { at += left; continue; }
        let n = le(at)?;
        at += 4;
        let end = at.checked_add(n).ok_or(Error::Corrupt)?;
        if end > total { return Err(Error::Corrupt); }
        let seg = src.get(at..end).ok_or(Error::Corrupt)?;
        let room = out.len().saturating_add(sector).min(ram);
        decompress(seg, &mut out, room)?;
        at = end;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    fn frame_btrfs(segs: &[&[u8]], sector: usize) -> Vec<u8> {
        let mut buf = vec![0u8; 4];
        for seg in segs {
            let left = sector - buf.len() % sector;
            if left < 4 { buf.resize(buf.len() + left, 0); }
            buf.extend_from_slice(&(seg.len() as u32).to_le_bytes());
            buf.extend_from_slice(seg);
        }
        let total = buf.len() as u32;
        buf[0..4].copy_from_slice(&total.to_le_bytes());
        buf
    }

    #[test]
    fn btrfs_rejects_zero_and_tiny_sector_without_panic() {
        let valid_seg = [17 + 4, b'a', b'b', b'c', b'd', 0x11, 0x00, 0x00];
        let framed = frame_btrfs(&[&valid_seg], 16);
        assert_eq!(btrfs(&framed, 64, 0), Err(Error::Corrupt));
        assert_eq!(btrfs(&framed, 64, 1), Err(Error::Corrupt));
        assert_eq!(btrfs(&framed, 64, 3), Err(Error::Corrupt));
    }

    #[test]
    fn btrfs_rejects_corrupt_framing_and_caps_alloc() {
        assert_eq!(btrfs(&[], 64, 4096), Err(Error::Corrupt));
        assert_eq!(btrfs(&[0, 0, 0, 0], 64, 4096), Err(Error::Corrupt));
        assert_eq!(btrfs(&[3, 0, 0, 0], 64, 4096), Err(Error::Corrupt));
        // Declared total exceeds src length.
        assert_eq!(btrfs(&[20, 0, 0, 0, 0, 0, 0, 0], 64, 4096), Err(Error::Corrupt));
        // Huge ram with tiny corrupt input must fail cleanly without OOM.
        assert_eq!(btrfs(&[8, 0, 0, 0, 0xFF, 0xFF, 0xFF, 0xFF], usize::MAX, 4096), Err(Error::Corrupt));
        // Segment length crosses declared total into trailing bytes.
        let mut buf = vec![12, 0, 0, 0];
        buf.extend_from_slice(&8u32.to_le_bytes());
        buf.extend_from_slice(&[17 + 4, b'a', b'b', b'c', b'd', 0x11, 0x00, 0x00]);
        assert_eq!(btrfs(&buf, 64, 4096), Err(Error::Corrupt));
    }

    #[test]
    fn decompress_rejects_corrupt_streams() {
        let mut out = Vec::new();
        assert_eq!(decompress(&[], &mut out, 64), Err(Error::Corrupt));
        // Bad EOF marker (n != 1 with d == 0).
        assert_eq!(decompress(&[0x12, 0x00, 0x00], &mut out, 64), Err(Error::Corrupt));
        // M2 match with dist > out.len() (empty output).
        assert_eq!(decompress(&[0x40, 0x00, 0x11, 0x00, 0x00], &mut out, 64), Err(Error::Corrupt));
        // Excessive long zero run exceeding max.
        let mut zeros = vec![0u8; 40];
        zeros.push(1);
        assert_eq!(decompress(&zeros, &mut out, 16), Err(Error::Corrupt));
        // Output cap enforcement.
        out.clear();
        assert_eq!(decompress(&[17 + 5, 1, 2, 3, 4, 5, 0x11, 0x00, 0x00], &mut out, 4), Err(Error::Corrupt));
        // Caller-supplied buffer already above max.
        out = vec![0; 10];
        assert_eq!(decompress(&[0x11, 0x00, 0x00], &mut out, 4), Err(Error::Corrupt));
    }

    #[test]
    fn decompress_roundtrip_all_match_kinds_and_overlap() {
        // 1. Literals (4 bytes, state = 4) + M2 (dist=4, len=3, trailing 0) + EOF.
        let s1 = [17 + 4, b'a', b'b', b'c', b'd', 0x40 | (3 << 2), 0x00, 0x11, 0x00, 0x00];
        let mut out = Vec::new();
        decompress(&s1, &mut out, 64).unwrap();
        assert_eq!(out, b"abcdabc");

        // 2. Overlapping RLE copy via M3: literal "XY" (state=2), M3 len=9 (n=7, dist=2), trailing 0, EOF.
        let s2 = [17 + 2, b'X', b'Y', 32 | 7, (1 << 2) as u8, 0x00, 0x11, 0x00, 0x00];
        out.clear();
        decompress(&s2, &mut out, 64).unwrap();
        assert_eq!(out, b"XYXYXYXYXYX");

        // 3. M1 after literal run (state=4) vs M1 after match (state=1..3).
        let mut src = vec![0u8; 0x802];
        src[0] = 0xAA;
        src[1] = 0xBB;
        src[2] = 0xCC;
        // state=0, t=0 -> long(15): emit 2050 (0x802) literals = 15 + 3 + (7*255 + 247).
        let rem = 0x802 - 18;
        let mut stream = vec![0u8];
        stream.extend(core::iter::repeat_n(0u8, rem / 255));
        stream.push((rem % 255) as u8);
        stream.extend_from_slice(&src);
        // state=4 -> M1 dist=0x801, len=3, trailing 1 literal (0xDD).
        // dist - 1 - 0x800 = 0 => t = 1 (state=1), next = 0.
        stream.extend_from_slice(&[0x01, 0x00, 0xDD]);
        // state=1 -> M1 dist=1, len=2, trailing 0.
        stream.extend_from_slice(&[0x00, 0x00, 0x11, 0x00, 0x00]);
        out.clear();
        decompress(&stream, &mut out, 4096).unwrap();
        let mut expected = src;
        expected.extend_from_slice(&[0xBB, 0xCC, 0x00, 0xDD, 0xDD, 0xDD]);
        assert_eq!(out, expected);

        // 4. Multi-segment btrfs LZO with sector-boundary padding (left < 4).
        let seg1 = [17 + 5, b'h', b'e', b'l', b'l', b'o', 0x11, 0x00, 0x00]; // 9 bytes; 4+4+9=17 -> left=3 in sector=20
        let seg2 = [17 + 6, b' ', b'w', b'o', b'r', b'l', b'd', 0x11, 0x00, 0x00];
        let framed = frame_btrfs(&[&seg1, &seg2], 20);
        assert_eq!(btrfs(&framed, 11, 20).unwrap(), b"hello world");
    }
}
