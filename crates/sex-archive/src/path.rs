//! Path sanitising and the virtual directory view.

use alloc::collections::BTreeMap;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use crate::{Entry, EntryKind, Error, Result};

const SWAR_LO: u64 = 0x0101_0101_0101_0101;
const SWAR_HI: u64 = 0x8080_8080_8080_8080;

#[inline(always)]
fn swar_has_zero(w: u64) -> u64 {
    w.wrapping_sub(SWAR_LO) & !w & SWAR_HI
}

/// SWAR 8-byte-at-a-time search for a single byte `needle`.
#[inline]
pub(crate) fn find_byte(haystack: &[u8], needle: u8) -> Option<usize> {
    let mask = (needle as u64) * SWAR_LO;
    let mut i = 0;
    let len = haystack.len();
    while i + 8 <= len {
        let w = u64::from_le_bytes([
            haystack[i],
            haystack[i + 1],
            haystack[i + 2],
            haystack[i + 3],
            haystack[i + 4],
            haystack[i + 5],
            haystack[i + 6],
            haystack[i + 7],
        ]);
        let m = swar_has_zero(w ^ mask);
        if m != 0 {
            return Some(i + ((m.trailing_zeros() as usize) >> 3));
        }
        i += 8;
    }
    while i < len {
        if haystack[i] == needle {
            return Some(i);
        }
        i += 1;
    }
    None
}

const fn make_path_lut() -> [u8; 256] {
    let mut t = [0u8; 256];
    t[0] = 1; // NUL
    t[b'/' as usize] = 2;
    t[b'\\' as usize] = 3;
    t
}

static PATH_LUT: [u8; 256] = make_path_lut();

#[inline]
fn is_dotdot_component(seg: &[u8]) -> bool {
    seg.len() >= 2 && seg[0] == b'.' && seg[1] == b'.' && seg[2..].iter().all(|&b| b == b'.' || b == b' ')
}

#[inline]
fn is_drive_prefix(seg: &[u8]) -> bool {
    seg.len() >= 2 && seg[1] == b':' && seg[0].is_ascii_alphabetic()
}

/// Slow path for paths that require normalisation (`\`, `//`, `.`, trailing `/`).
/// Caller guarantees bytes `..checked_prefix` contain no NUL byte.
#[cold]
fn sanitize_path_slow(raw: &str, checked_prefix: usize) -> Result<String> {
    if find_byte(&raw.as_bytes()[checked_prefix..], 0).is_some() {
        return Err(Error::UnsafePath(raw.to_string()));
    }
    let mut out = String::with_capacity(raw.len());
    let mut first = true;
    for c in raw.split(['/', '\\']) {
        if c.is_empty() || c == "." {
            continue;
        }
        let b = c.as_bytes();
        if b[0] == b'.' && is_dotdot_component(b) {
            return Err(Error::UnsafePath(raw.to_string()));
        }
        if first && is_drive_prefix(b) {
            return Err(Error::UnsafePath(raw.to_string()));
        }
        if !first {
            out.push('/');
        }
        out.push_str(c);
        first = false;
    }
    Ok(out)
}

/// Turn an archive member name into a safe relative path.
///
/// Both `/` and `\` are treated as separators and normalised to `/`; empty and
/// `.` components are dropped. Names with a `..` component (including Windows
/// trailing-dot/space variants such as `.. ` or `...`), an absolute or UNC
/// root (`/` or `\`), a drive prefix (`C:`) or a NUL byte are rejected with
/// [`Error::UnsafePath`]. An empty result (for example `./` or `.\`) is
/// returned as `""`.
pub fn sanitize_path(raw: &str) -> Result<String> {
    let bytes = raw.as_bytes();
    if bytes.is_empty() {
        return Ok(String::new());
    }
    if bytes[0] == b'/' || bytes[0] == b'\\' {
        return Err(Error::UnsafePath(raw.to_string()));
    }

    // Fast path for already-clean `/`-separated paths: single branch per byte
    // via LUT, zero intermediate allocations, one bulk `String::from(raw)`.
    let mut seg_start = 0usize;
    let mut first = true;
    for (i, &b) in bytes.iter().enumerate() {
        let cls = PATH_LUT[b as usize];
        if cls == 0 {
            continue;
        }
        if cls == 1 {
            return Err(Error::UnsafePath(raw.to_string()));
        }
        if cls == 3 {
            return sanitize_path_slow(raw, i + 1);
        }
        let seg = &bytes[seg_start..i];
        if seg.is_empty() || seg == b"." {
            return sanitize_path_slow(raw, i + 1);
        }
        if seg[0] == b'.' && is_dotdot_component(seg) {
            return Err(Error::UnsafePath(raw.to_string()));
        }
        if first && is_drive_prefix(seg) {
            return Err(Error::UnsafePath(raw.to_string()));
        }
        first = false;
        seg_start = i + 1;
    }
    let seg = &bytes[seg_start..];
    if seg.is_empty() || seg == b"." {
        return sanitize_path_slow(raw, bytes.len());
    }
    if seg[0] == b'.' && is_dotdot_component(seg) {
        return Err(Error::UnsafePath(raw.to_string()));
    }
    if first && is_drive_prefix(seg) {
        return Err(Error::UnsafePath(raw.to_string()));
    }
    Ok(String::from(raw))
}

/// Normalised display path and whether it is safe to extract.
pub(crate) fn normalize(raw: &str) -> (String, bool) {
    match sanitize_path(raw) {
        Ok(p) => (p, true),
        Err(_) => {
            let trimmed = raw.trim_end_matches(['/', '\\']);
            if find_byte(trimmed.as_bytes(), b'\\').is_some() {
                (trimmed.replace('\\', "/"), false)
            } else {
                (trimmed.to_string(), false)
            }
        }
    }
}

/// One child in a virtual directory listing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DirItem {
    /// Last path component.
    pub name: String,
    /// Full normalised path inside the archive.
    pub path: String,
    pub kind: EntryKind,
    /// Index into [`crate::Archive::entries`]; `None` for a folder that is
    /// only implied by deeper paths.
    pub entry: Option<usize>,
    pub size: u64,
    pub mtime: Option<i64>,
}

impl DirItem {
    pub fn is_dir(&self) -> bool {
        self.kind == EntryKind::Dir
    }
}

pub(crate) fn trim_dir(path: &str) -> &str {
    path.trim_matches('/')
}

enum ChildSlot {
    Implied { entry_idx: usize, path_end: usize },
    Explicit(usize),
}

/// List the children of `dir` ("" is the root), synthesising implied
/// folders. Folders sort first, then names in byte order.
pub(crate) fn list_dir(entries: &[Entry], dir: &str) -> Result<Vec<DirItem>> {
    let dir = trim_dir(dir);
    let dir_bytes = dir.as_bytes();
    let prefix_len = if dir.is_empty() { 0 } else { dir.len() + 1 };
    let mut found = dir.is_empty();
    let mut kids: BTreeMap<&str, ChildSlot> = BTreeMap::new();
    for (i, e) in entries.iter().enumerate() {
        if !e.safe || e.path.is_empty() {
            continue;
        }
        let p = e.path.as_str();
        if p == dir {
            if e.kind == EntryKind::Dir {
                found = true;
                continue;
            }
            return Err(Error::NotADirectory);
        }
        if !dir.is_empty()
            && !(p.len() > dir.len()
                && p.as_bytes()[dir.len()] == b'/'
                && &p.as_bytes()[..dir.len()] == dir_bytes)
        {
            continue;
        }
        found = true;
        let rest = &p[prefix_len..];
        match find_byte(rest.as_bytes(), b'/') {
            Some(slash) => {
                let name = &rest[..slash];
                kids.entry(name).or_insert(ChildSlot::Implied {
                    entry_idx: i,
                    path_end: prefix_len + slash,
                });
            }
            None => {
                // An implied folder is upgraded by its explicit entry;
                // a later duplicate member replaces an earlier one.
                kids.insert(rest, ChildSlot::Explicit(i));
            }
        }
    }
    if !found {
        return Err(Error::NoSuchEntry);
    }
    // `BTreeMap` already yields keys in byte order; emit dirs first, then
    // non-dirs, avoiding an O(K log K) sort and intermediate String clones.
    let mut v: Vec<DirItem> = Vec::with_capacity(kids.len());
    for (&name, slot) in &kids {
        match *slot {
            ChildSlot::Implied { entry_idx, path_end } => {
                v.push(DirItem {
                    name: String::from(name),
                    path: String::from(&entries[entry_idx].path[..path_end]),
                    kind: EntryKind::Dir,
                    entry: None,
                    size: 0,
                    mtime: None,
                });
            }
            ChildSlot::Explicit(i) if entries[i].kind == EntryKind::Dir => {
                let e = &entries[i];
                v.push(DirItem {
                    name: String::from(name),
                    path: e.path.clone(),
                    kind: e.kind,
                    entry: Some(i),
                    size: e.size,
                    mtime: e.mtime,
                });
            }
            _ => {}
        }
    }
    for (&name, slot) in &kids {
        if let ChildSlot::Explicit(i) = *slot {
            let e = &entries[i];
            if e.kind != EntryKind::Dir {
                v.push(DirItem {
                    name: String::from(name),
                    path: e.path.clone(),
                    kind: e.kind,
                    entry: Some(i),
                    size: e.size,
                    mtime: e.mtime,
                });
            }
        }
    }
    Ok(v)
}
