// SPDX-License-Identifier: GPL-3.0-only
//! Byte helpers shared by the format readers.

use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use crate::{ByteSource, Entry, Error, IoError, Node, Result};

/// A single extent in a multi-extent file, storing the cumulative logical end
/// offset so random-access seeks resolve in O(log N) via binary search.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Extent {
    pub end: u64,
    pub at: u64,
    pub len: u64,
}

/// Append a run to `runs` without coalescing, guarding against `u64` overflow.
#[inline]
pub(crate) fn push_extent(runs: &mut Vec<Extent>, at: u64, len: u64) -> Result<()> {
    let prev_end = runs.last().map_or(0, |e| e.end);
    let end = prev_end.checked_add(len).ok_or(Error::Corrupt("file size overflow"))?;
    runs.push(Extent { end, at, len });
    Ok(())
}

/// Append a run to `runs`, coalescing adjacent physical or sparse runs.
#[inline]
pub(crate) fn push_extent_coalesced(runs: &mut Vec<Extent>, at: u64, len: u64) -> Result<()> {
    if len == 0 {
        return Ok(());
    }
    let prev_end = runs.last().map_or(0, |e| e.end);
    let end = prev_end.checked_add(len).ok_or(Error::Corrupt("file size overflow"))?;
    if let Some(last) = runs.last_mut() {
        let contiguous_phys =
            last.at != u64::MAX && at != u64::MAX && last.at.checked_add(last.len) == Some(at);
        let contiguous_sparse = last.at == u64::MAX && at == u64::MAX;
        if contiguous_phys || contiguous_sparse {
            last.len = last.len.checked_add(len).ok_or(Error::Corrupt("file size overflow"))?;
            last.end = end;
            return Ok(());
        }
    }
    runs.push(Extent { end, at, len });
    Ok(())
}

/// Fill `buf` from `offset`, failing if the source ends first.
pub fn read_exact<S: ByteSource + ?Sized>(src: &S, offset: u64, buf: &mut [u8]) -> Result<()> {
    let end = offset.checked_add(buf.len() as u64).ok_or(Error::Corrupt("offset out of range"))?;
    if end > src.len() {
        return Err(Error::Corrupt("structure past the end of the image"));
    }
    let mut done = 0;
    while done < buf.len() {
        let n = src.read_at(offset + done as u64, &mut buf[done..])?;
        if n == 0 {
            return Err(Error::Corrupt("image ends early"));
        }
        done += n;
    }
    Ok(())
}

pub fn read_vec<S: ByteSource + ?Sized>(src: &S, offset: u64, len: usize) -> Result<Vec<u8>> {
    let mut v = vec![0u8; len];
    read_exact(src, offset, &mut v)?;
    Ok(v)
}

/// Read what is there at `offset` into `buf`, zero-filling past the end.
pub fn read_padded_into<S: ByteSource + ?Sized>(src: &S, offset: u64, buf: &mut [u8]) -> Result<()> {
    let avail = src.len().saturating_sub(offset).min(buf.len() as u64) as usize;
    if avail > 0 {
        read_exact(src, offset, &mut buf[..avail])?;
    }
    if avail < buf.len() {
        buf[avail..].fill(0);
    }
    Ok(())
}

pub fn io_err(e: Error) -> IoError {
    match e {
        Error::Io(e) => e,
        other => IoError(other.message()),
    }
}

macro_rules! num {
    ($name:ident, $t:ty, $n:expr, $conv:ident) => {
        #[inline]
        pub fn $name(b: &[u8], at: usize) -> $t {
            match b.get(at..at + $n) {
                Some(s) => <$t>::$conv(s.try_into().unwrap()),
                None => 0,
            }
        }
    };
}
num!(le16, u16, 2, from_le_bytes);
num!(le32, u32, 4, from_le_bytes);
num!(le64, u64, 8, from_le_bytes);
num!(be32, u32, 4, from_be_bytes);
num!(be64, u64, 8, from_be_bytes);

/// Days from 1970-01-01 to the given civil date (proleptic Gregorian).
pub fn days_from_civil(y: i64, m: u32, d: u32) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = y - era * 400;
    let m = m as i64;
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + d as i64 - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146097 + doe - 719468
}

/// Seconds since the epoch for a local time with `tz_minutes` east of UTC.
pub fn unix_time(y: i64, mo: u32, d: u32, h: u32, mi: u32, s: u32, tz_minutes: i64) -> Option<i64> {
    if !(1..=12).contains(&mo) || !(1..=31).contains(&d) || h > 23 || mi > 59 || s > 60 {
        return None;
    }
    Some(days_from_civil(y, mo, d) * 86400 + (h * 3600 + mi * 60 + s) as i64 - tz_minutes * 60)
}

/// True iff every byte in `b` is strictly 7-bit ASCII (`< 0x80`).
#[inline]
pub fn is_all_ascii(b: &[u8]) -> bool {
    let mut chunks = b.chunks_exact(8);
    for c in &mut chunks {
        let w = u64::from_ne_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]);
        if (w & 0x8080_8080_8080_8080) != 0 {
            return false;
        }
    }
    chunks.remainder().iter().all(|&x| x < 0x80)
}

#[inline]
fn flush_ascii(out: &mut String, buf: &[u8; 64], len: &mut usize) {
    if *len > 0 {
        if let Ok(s) = core::str::from_utf8(&buf[..*len]) {
            out.push_str(s);
        }
        *len = 0;
    }
}

/// UTF-16 big-endian bytes to a string (unpaired surrogates become U+FFFD).
pub fn utf16be(b: &[u8]) -> String {
    let mut out = String::with_capacity(b.len() / 2);
    utf16be_into(b, &mut out);
    out
}

/// Append UTF-16 big-endian bytes onto `out` (unpaired surrogates become U+FFFD).
pub fn utf16be_into(b: &[u8], out: &mut String) {
    let len = b.len() & !1;
    let b = &b[..len];
    let mut ascii = [0u8; 64];
    let mut alen = 0usize;
    let mut i = 0usize;
    while i < len {
        // SWAR fast path: 4 UTF-16BE units are all 7-bit ASCII (<= 0x007F) iff
        // no high byte or bit 7 of any low byte is set.
        while i + 8 <= len {
            let w = u64::from_be_bytes([
                b[i], b[i + 1], b[i + 2], b[i + 3], b[i + 4], b[i + 5], b[i + 6], b[i + 7],
            ]);
            if (w & 0xFF80_FF80_FF80_FF80) != 0 {
                break;
            }
            if alen + 4 > ascii.len() {
                flush_ascii(out, &ascii, &mut alen);
            }
            ascii[alen] = b[i + 1];
            ascii[alen + 1] = b[i + 3];
            ascii[alen + 2] = b[i + 5];
            ascii[alen + 3] = b[i + 7];
            alen += 4;
            i += 8;
        }
        if i >= len {
            break;
        }
        let u = u16::from_be_bytes([b[i], b[i + 1]]);
        if u < 0x80 {
            if alen == ascii.len() {
                flush_ascii(out, &ascii, &mut alen);
            }
            ascii[alen] = u as u8;
            alen += 1;
            i += 2;
            continue;
        }
        flush_ascii(out, &ascii, &mut alen);
        if (0xD800..=0xDBFF).contains(&u) {
            if i + 4 <= len {
                let lo = u16::from_be_bytes([b[i + 2], b[i + 3]]);
                if (0xDC00..=0xDFFF).contains(&lo) {
                    let cp = 0x10000 + (((u - 0xD800) as u32) << 10) + ((lo - 0xDC00) as u32);
                    if let Some(ch) = char::from_u32(cp) {
                        out.push(ch);
                    }
                    i += 4;
                    continue;
                }
            }
            out.push('\u{FFFD}');
            i += 2;
        } else if (0xDC00..=0xDFFF).contains(&u) {
            out.push('\u{FFFD}');
            i += 2;
        } else {
            if let Some(ch) = char::from_u32(u as u32) {
                out.push(ch);
            }
            i += 2;
        }
    }
    flush_ascii(out, &ascii, &mut alen);
}

/// NUL-terminated UTF-16 little-endian bytes to a string (unpaired surrogates become U+FFFD).
pub fn utf16le_z(b: &[u8]) -> String {
    let mut len = 0usize;
    while len + 2 <= b.len() && (b[len] != 0 || b[len + 1] != 0) {
        len += 2;
    }
    let b = &b[..len];
    let mut out = String::with_capacity(len / 2);
    let mut ascii = [0u8; 64];
    let mut alen = 0usize;
    let mut i = 0usize;
    while i < len {
        while i + 8 <= len {
            let w = u64::from_le_bytes([
                b[i], b[i + 1], b[i + 2], b[i + 3], b[i + 4], b[i + 5], b[i + 6], b[i + 7],
            ]);
            if (w & 0xFF80_FF80_FF80_FF80) != 0 {
                break;
            }
            if alen + 4 > ascii.len() {
                flush_ascii(&mut out, &ascii, &mut alen);
            }
            ascii[alen] = b[i];
            ascii[alen + 1] = b[i + 2];
            ascii[alen + 2] = b[i + 4];
            ascii[alen + 3] = b[i + 6];
            alen += 4;
            i += 8;
        }
        if i >= len {
            break;
        }
        let u = u16::from_le_bytes([b[i], b[i + 1]]);
        if u < 0x80 {
            if alen == ascii.len() {
                flush_ascii(&mut out, &ascii, &mut alen);
            }
            ascii[alen] = u as u8;
            alen += 1;
            i += 2;
            continue;
        }
        flush_ascii(&mut out, &ascii, &mut alen);
        if (0xD800..=0xDBFF).contains(&u) {
            if i + 4 <= len {
                let lo = u16::from_le_bytes([b[i + 2], b[i + 3]]);
                if (0xDC00..=0xDFFF).contains(&lo) {
                    let cp = 0x10000 + (((u - 0xD800) as u32) << 10) + ((lo - 0xDC00) as u32);
                    if let Some(ch) = char::from_u32(cp) {
                        out.push(ch);
                    }
                    i += 4;
                    continue;
                }
            }
            out.push('\u{FFFD}');
            i += 2;
        } else if (0xDC00..=0xDFFF).contains(&u) {
            out.push('\u{FFFD}');
            i += 2;
        } else {
            if let Some(ch) = char::from_u32(u as u32) {
                out.push(ch);
            }
            i += 2;
        }
    }
    flush_ascii(&mut out, &ascii, &mut alen);
    out
}

pub fn lossy(b: &[u8]) -> String {
    String::from_utf8_lossy(b).into_owned()
}

/// Append `bytes` as lossy UTF-8 onto `out` without allocating an intermediate `String`.
#[inline]
pub fn push_lossy(out: &mut String, bytes: &[u8]) {
    for chunk in bytes.utf8_chunks() {
        out.push_str(chunk.valid());
        if !chunk.invalid().is_empty() {
            out.push('\u{FFFD}');
        }
    }
}

pub const MAX_DEPTH: usize = 64;
pub const MAX_ENTRIES: usize = 1_000_000;

pub fn walk(root: Node, mut list: impl FnMut(&Node) -> Result<Vec<Entry>>) -> Result<Vec<(String, Entry)>> {
    let mut out: Vec<(String, Entry)> = Vec::new();
    // (path prefix, node, depth)
    let mut stack: Vec<(String, Node, usize)> = vec![(String::new(), root, 0)];
    let mut subdirs: Vec<(String, Node, usize)> = Vec::new();
    while let Some((prefix, node, depth)) = stack.pop() {
        let items = list(&node)?;
        subdirs.clear();
        for e in items {
            if out.len() >= MAX_ENTRIES {
                return Err(Error::Unsupported("too many files in the image"));
            }
            let sep = usize::from(!prefix.is_empty());
            let mut path = String::with_capacity(prefix.len() + sep + e.name.len());
            if !prefix.is_empty() {
                path.push_str(&prefix);
                path.push('/');
            }
            path.push_str(&e.name);
            if e.is_dir() && depth + 1 < MAX_DEPTH {
                subdirs.push((path.clone(), e.node.clone(), depth + 1));
            }
            out.push((path, e));
        }
        // Visit in name order: push reversed so the first pops first.
        stack.extend(subdirs.drain(..).rev());
    }
    Ok(out)
}

pub fn read_to_vec(len: u64, limit: u64, mut read: impl FnMut(u64, &mut [u8]) -> Result<usize>) -> Result<Vec<u8>> {
    if len > limit || len > usize::MAX as u64 {
        return Err(Error::Unsupported("file too large to load whole"));
    }
    let mut v = vec![0u8; len as usize];
    let mut done = 0;
    while done < v.len() {
        let n = read(done as u64, &mut v[done..])?;
        if n == 0 {
            return Err(Error::Corrupt("file ends early"));
        }
        done += n;
    }
    Ok(v)
}

/// Read from a file laid out as cumulative-end [`Extent`] runs. A run whose
/// `at` is `u64::MAX` reads as zeros (sparse). Resolves in O(log N).
pub(crate) fn read_runs<S: ByteSource + ?Sized>(src: &S, runs: &[Extent], offset: u64, buf: &mut [u8]) -> Result<usize> {
    let idx = runs.partition_point(|e| e.end <= offset);
    let Some(e) = runs.get(idx) else {
        return Ok(0);
    };
    let start = e.end - e.len;
    let within = offset - start;
    let n = (e.len - within).min(buf.len() as u64) as usize;
    if e.at == u64::MAX {
        buf[..n].fill(0);
    } else {
        let at = e.at.checked_add(within).ok_or(Error::Corrupt("offset out of range"))?;
        read_exact(src, at, &mut buf[..n])?;
    }
    Ok(n)
}
