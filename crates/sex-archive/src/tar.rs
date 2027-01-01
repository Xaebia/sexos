//! tar reading (v7, ustar, GNU long names, pax) and header writing.

use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use crate::io::{read_exact_at, ByteSource, Input};
use crate::path::find_byte;
use crate::{Counted, Entry, EntryKind, Error, Loc, Result};

const BLOCK: u64 = 512;
/// Largest GNU long name / pax header we accept.
const MAX_META: u64 = 1 << 20;

/// SWAR 8-bytes-at-a-time all-zero check over a 512-byte tar block.
#[inline]
pub(crate) fn is_all_zero_512(h: &[u8]) -> bool {
    let mut acc = 0u64;
    for chunk in h[..512].chunks_exact(8) {
        let w = u64::from_ne_bytes([
            chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
        ]);
        acc |= w;
    }
    acc == 0
}

/// Branchless auto-vectorizable unsigned byte sum of a 512-byte tar header
/// with bytes `148..156` treated as ASCII spaces (`0x20`).
#[inline]
pub(crate) fn header_sum_unsigned(h: &[u8]) -> u32 {
    let s1: u32 = h[..148].iter().map(|&b| b as u32).sum();
    let s2: u32 = h[156..512].iter().map(|&b| b as u32).sum();
    s1 + s2 + 8 * (b' ' as u32)
}

fn checksum_ok(h: &[u8]) -> bool {
    let field = &h[148..156];
    if !field.iter().any(|&b| matches!(b, b'0'..=b'7')) {
        return false;
    }
    let stored = match parse_octal(field) {
        Some(v) => v,
        None => return false,
    };
    let unsigned = header_sum_unsigned(h);
    if stored == unsigned as u64 {
        return true;
    }
    // Cold fallback: legacy signed tar checksum when bytes >= 0x80 are present.
    let s1: i64 = h[..148].iter().map(|&b| b as i8 as i64).sum();
    let s2: i64 = h[156..512].iter().map(|&b| b as i8 as i64).sum();
    let signed = s1 + s2 + 8 * (b' ' as i64);
    signed >= 0 && stored == signed as u64
}

/// A plausible tar header block.
pub(crate) fn is_header(h: &[u8]) -> bool {
    h.len() >= 512 && !is_all_zero_512(h) && checksum_ok(h)
}

/// An archive consisting only of end-of-archive zero blocks.
pub(crate) fn is_empty_tar<S: ByteSource + ?Sized>(src: &S) -> Result<bool> {
    let len = src.len();
    if len < 1024 || len % 512 != 0 || len > 64 * 1024 {
        return Ok(false);
    }
    let mut b = vec![0u8; len as usize];
    read_exact_at(src, 0, &mut b)?;
    Ok(b.iter().all(|&x| x == 0))
}

fn parse_octal(f: &[u8]) -> Option<u64> {
    let mut v: u64 = 0;
    let mut seen = false;
    for &b in f {
        match b {
            b'0'..=b'7' => {
                v = v.checked_mul(8)?.checked_add((b - b'0') as u64)?;
                seen = true;
            }
            b' ' if !seen => {}
            b' ' | 0 => break,
            _ => return None,
        }
    }
    Some(v)
}

/// Octal, or GNU base-256 when the high bit of the first byte is set.
fn parse_num(f: &[u8]) -> Option<u64> {
    if f[0] & 0x80 != 0 {
        if f[0] & 0x40 != 0 {
            return None; // negative two's complement
        }
        let mut v: u64 = (f[0] & 0x7f) as u64;
        for &b in &f[1..] {
            v = v.checked_mul(256)?.checked_add(b as u64)?;
        }
        return Some(v);
    }
    parse_octal(f)
}

fn cstr(f: &[u8]) -> &[u8] {
    let end = find_byte(f, 0).unwrap_or(f.len());
    &f[..end]
}

fn parse_ascii_u64(b: &[u8]) -> Option<u64> {
    if b.is_empty() {
        return None;
    }
    let mut v = 0u64;
    for &c in b {
        let d = c.wrapping_sub(b'0');
        if d > 9 {
            return None;
        }
        v = v.checked_mul(10)?.checked_add(d as u64)?;
    }
    Some(v)
}

fn text(b: &[u8]) -> String {
    match core::str::from_utf8(b) {
        Ok(s) => String::from(s),
        // Legacy archives: treat as Latin-1 so every byte stays visible.
        Err(_) => b.iter().map(|&c| c as char).collect(),
    }
}

#[derive(Default)]
struct Pax {
    path: Option<String>,
    linkpath: Option<String>,
    size: Option<u64>,
    mtime: Option<i64>,
}

fn parse_pax(data: &[u8], pax: &mut Pax) -> Result<()> {
    let mut rest = data;
    while !rest.is_empty() {
        if rest[0] == 0 && rest.iter().all(|&b| b == 0) {
            break;
        }
        let sp = find_byte(rest, b' ').ok_or(Error::Corrupt("bad pax record"))?;
        let len_bytes = &rest[..sp];
        let len = parse_ascii_u64(len_bytes)
            .and_then(|v| usize::try_from(v).ok())
            .ok_or(Error::Corrupt("bad pax record length"))?;
        if len <= sp + 1 || len > rest.len() {
            return Err(Error::Corrupt("bad pax record length"));
        }
        let rec = &rest[sp + 1..len];
        let rec = rec.strip_suffix(b"\n").unwrap_or(rec);
        if let Some(eq) = find_byte(rec, b'=') {
            let (k, v) = (&rec[..eq], &rec[eq + 1..]);
            match k {
                b"path" => pax.path = Some(text(v)),
                b"linkpath" => pax.linkpath = Some(text(v)),
                b"size" => {
                    let sz = parse_ascii_u64(v).ok_or(Error::Corrupt("bad pax size"))?;
                    pax.size = Some(sz);
                }
                b"mtime" => {
                    let int_part = match find_byte(v, b'.') {
                        Some(dot) => &v[..dot],
                        None => v,
                    };
                    pax.mtime = core::str::from_utf8(int_part).ok().and_then(|s| s.parse().ok());
                }
                _ => {}
            }
        }
        rest = &rest[len..];
    }
    Ok(())
}

fn checked_skip(r: &mut Counted<&mut dyn Input>, size: u64) -> Result<()> {
    let skip_len = size.checked_add(pad(size)).ok_or(Error::Corrupt("tar size overflow"))?;
    if r.pos.checked_add(skip_len).is_none() {
        return Err(Error::Corrupt("tar size overflow"));
    }
    r.skip(skip_len)
}

fn read_meta(input: &mut Counted<&mut dyn Input>, size: u64) -> Result<Vec<u8>> {
    if size > MAX_META {
        return Err(Error::TooLarge);
    }
    let mut v = vec![0u8; size as usize];
    input.read_exact(&mut v)?;
    let p = pad(size);
    if input.pos.checked_add(p).is_none() {
        return Err(Error::Corrupt("tar size overflow"));
    }
    input.skip(p)?;
    Ok(v)
}

fn pad(size: u64) -> u64 {
    (BLOCK - size % BLOCK) % BLOCK
}

/// Read all headers. Data offsets are positions in `input`'s stream.
pub(crate) fn scan(input: &mut dyn Input) -> Result<Vec<Entry>> {
    let mut r = Counted { inner: input, pos: 0 };
    let mut entries = Vec::new();
    let mut long_name: Option<String> = None;
    let mut long_link: Option<String> = None;
    let mut pax = Pax::default();
    let mut h = [0u8; 512];
    loop {
        let n = r.read_full(&mut h)?;
        if n == 0 {
            break; // missing end-of-archive blocks: tolerate
        }
        if n < 512 {
            return Err(Error::Corrupt("tar header is truncated"));
        }
        if is_all_zero_512(&h) {
            break;
        }
        if !checksum_ok(&h) {
            return Err(Error::Corrupt("tar header checksum"));
        }
        let typeflag = h[156];
        let hsize = parse_num(&h[124..136]).ok_or(Error::Corrupt("tar size field"))?;
        match typeflag {
            b'L' => {
                long_name = Some(text(cstr(&read_meta(&mut r, hsize)?)));
                continue;
            }
            b'K' => {
                long_link = Some(text(cstr(&read_meta(&mut r, hsize)?)));
                continue;
            }
            b'x' | b'X' => {
                let data = read_meta(&mut r, hsize)?;
                parse_pax(&data, &mut pax)?;
                continue;
            }
            b'g' => {
                // Global pax header: nothing in it changes our listing.
                checked_skip(&mut r, hsize)?;
                continue;
            }
            _ => {}
        }
        let ustar = &h[257..262] == b"ustar";
        let pax_path = pax.path.take();
        let gnu_name = long_name.take();
        let name = if let Some(p) = pax_path.or(gnu_name) {
            p
        } else {
            let base = cstr(&h[0..100]);
            let prefix = if ustar && h[262] == 0 && h[345] != 0 { cstr(&h[345..500]) } else { &[][..] };
            if prefix.is_empty() {
                text(base)
            } else {
                let pfx = text(prefix);
                let bname = text(base);
                let mut combined = String::with_capacity(pfx.len() + 1 + bname.len());
                combined.push_str(&pfx);
                combined.push('/');
                combined.push_str(&bname);
                combined
            }
        };
        let pax_link = pax.linkpath.take();
        let gnu_link = long_link.take();
        let size = pax.size.take().unwrap_or(hsize);
        let mtime = pax.mtime.take().or_else(|| parse_num(&h[136..148]).and_then(|v| i64::try_from(v).ok()));
        let mode = parse_num(&h[100..108]).map(|m| (m & 0o7777) as u32);
        let mut kind = match typeflag {
            b'0' | 0 | b'7' => EntryKind::File,
            b'5' => EntryKind::Dir,
            b'2' => EntryKind::Symlink,
            b'1' => EntryKind::Hardlink,
            _ => EntryKind::Other,
        };
        if kind == EntryKind::File && name.ends_with('/') {
            kind = EntryKind::Dir; // old tars mark folders by a slash
        }
        // Links and POSIX special entries (char/block/FIFO) carry no data.
        let data_size = match typeflag {
            b'1' | b'2' | b'3' | b'4' | b'6' => 0,
            _ => size,
        };
        let offset = r.pos;
        if offset.checked_add(size).is_none() {
            return Err(Error::Corrupt("tar size overflow"));
        }
        let mut e = Entry::new(name, kind, if matches!(kind, EntryKind::File) { size } else { 0 }, Loc::Tar { offset });
        e.mtime = mtime;
        e.mode = mode;
        e.compressed_size = None;
        if matches!(kind, EntryKind::Symlink | EntryKind::Hardlink) {
            let link = pax_link.or(gnu_link).unwrap_or_else(|| text(cstr(&h[157..257])));
            if e.safe && crate::tar_ustar_pax::validate_safe_symlink_target(&e.path, &link).is_err() {
                e.safe = false;
            }
            e.link_target = Some(link);
        }
        if !(e.path.is_empty() && kind == EntryKind::Dir) {
            entries.push(e);
        }
        checked_skip(&mut r, data_size)?;
    }
    Ok(entries)
}

// ---------------------------------------------------------------- writing

fn put_octal(f: &mut [u8], v: u64) -> bool {
    // width-1 digits then NUL.
    let digits = f.len() - 1;
    if digits < 22 && v >= 1u64 << (3 * digits) {
        return false;
    }
    let mut x = v;
    for i in (0..digits).rev() {
        f[i] = b'0' + (x & 7) as u8;
        x >>= 3;
    }
    f[digits] = 0;
    true
}

fn put_str(f: &mut [u8], s: &[u8]) {
    f[..s.len()].copy_from_slice(s);
}

/// Build a header block. `name` must fit (<=100 bytes, or split by caller).
fn header(name: &[u8], prefix: &[u8], typeflag: u8, size: u64, mtime: u64, mode: u32) -> [u8; 512] {
    let mut h = [0u8; 512];
    put_str(&mut h[0..100], name);
    put_octal(&mut h[100..108], mode as u64);
    put_octal(&mut h[108..116], 0);
    put_octal(&mut h[116..124], 0);
    if !put_octal(&mut h[124..136], size) {
        // Real size goes in a pax record; keep a placeholder.
        put_octal(&mut h[124..136], 0);
    }
    put_octal(&mut h[136..148], mtime.min(0o77777777777));
    h[156] = typeflag;
    put_str(&mut h[257..263], b"ustar\0");
    put_str(&mut h[263..265], b"00");
    put_str(&mut h[345..500], prefix);
    h[148..156].copy_from_slice(b"        ");
    let sum = header_sum_unsigned(&h);
    let mut c = [0u8; 8];
    put_octal(&mut c[..7], sum as u64);
    c[7] = b' ';
    h[148..156].copy_from_slice(&c);
    h
}

fn decimal_digits(mut n: usize) -> usize {
    let mut d = 1;
    while n >= 10 {
        n /= 10;
        d += 1;
    }
    d
}

fn push_decimal(out: &mut Vec<u8>, mut n: u64) {
    let mut buf = [0u8; 20];
    let mut i = buf.len();
    loop {
        i -= 1;
        buf[i] = b'0' + (n % 10) as u8;
        n /= 10;
        if n == 0 {
            break;
        }
    }
    out.extend_from_slice(&buf[i..]);
}

fn pax_record(out: &mut Vec<u8>, key: &[u8], value: &[u8]) {
    let base = key.len() + value.len() + 3; // ' ', '=', '\n'
    let mut len = base + 1;
    loop {
        let digits = decimal_digits(len);
        if base + digits == len {
            break;
        }
        len = base + digits;
    }
    push_decimal(out, len as u64);
    out.push(b' ');
    out.extend_from_slice(key);
    out.push(b'=');
    out.extend_from_slice(value);
    out.push(b'\n');
}

/// Split a path into ustar (prefix, name) if possible.
fn split_ustar(p: &[u8]) -> Option<(&[u8], &[u8])> {
    if p.len() <= 100 {
        return Some((&[], p));
    }
    if p.len() > 256 {
        return None;
    }
    let min_i = p.len().saturating_sub(101);
    let max_i = p.len().min(156);
    for (i, &b) in p[min_i..max_i].iter().enumerate() {
        let idx = min_i + i;
        if b == b'/' && idx <= 155 && p.len() - idx - 1 <= 100 && p.len() - idx > 1 {
            return Some((&p[..idx], &p[idx + 1..]));
        }
    }
    None
}

/// Append header block(s) for one member (pax extension when needed) directly
/// into `out` so streaming writers can reuse their pending buffer.
pub(crate) fn write_member_headers(
    out: &mut Vec<u8>,
    path: &str,
    kind: EntryKind,
    size: u64,
    mtime: i64,
    mode: u32,
) {
    let mut dir_buf = [0u8; 257];
    let mut owned_dir = Vec::new();
    let p: &[u8] = if kind == EntryKind::Dir {
        let pb = path.as_bytes();
        if pb.len() < dir_buf.len() {
            dir_buf[..pb.len()].copy_from_slice(pb);
            dir_buf[pb.len()] = b'/';
            &dir_buf[..pb.len() + 1]
        } else {
            owned_dir.reserve(pb.len() + 1);
            owned_dir.extend_from_slice(pb);
            owned_dir.push(b'/');
            &owned_dir
        }
    } else {
        path.as_bytes()
    };
    let mtime = mtime.max(0) as u64;
    let typeflag = if kind == EntryKind::Dir { b'5' } else { b'0' };
    let split = split_ustar(p);
    let need_pax_size = size >= 0o77777777777;
    if split.is_none() || need_pax_size {
        let mut pax = Vec::with_capacity(p.len() + 32);
        if split.is_none() {
            pax_record(&mut pax, b"path", p);
        }
        if need_pax_size {
            let mut sb = Vec::with_capacity(20);
            push_decimal(&mut sb, size);
            pax_record(&mut pax, b"size", &sb);
        }
        let n = pax.len() as u64;
        out.extend_from_slice(&header(b"././@PaxHeader", &[], b'x', n, mtime, 0o644));
        out.extend_from_slice(&pax);
        out.resize(out.len() + pad(n) as usize, 0);
    }
    let (prefix, name) = split.unwrap_or((&[], &p[p.len().saturating_sub(100)..]));
    out.extend_from_slice(&header(name, prefix, typeflag, size, mtime, mode));
}

pub(crate) fn padding(size: u64) -> usize {
    pad(size) as usize
}
