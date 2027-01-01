// SPDX-License-Identifier: GPL-3.0-only
//! Paths as a program writes them, turned into paths in its own folder.
//!
//! The program's folder is `/` to the program. A path without a leading `/` starts
//! from the working folder: the program's folder, unless the program that started this
//! run gave it another (`std::process::Command::current_dir`, handed on as a grant
//! `@/absolute/path`) or the program changed it (`std::env::set_current_dir`). `.` and
//! empty parts drop out; `..` goes up one part and never above the folder, nor out of
//! a granted path.

/// Why a path cannot name anything in the program's folder.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refused { AboveFolder, NotUtf8OrNul }

/// The working folder as [`resolve`] spells it: empty for the program's own folder.
static CWD: std::sync::Mutex<Vec<u8>> = std::sync::Mutex::new(Vec::new());

/// The working folder, as [`resolve`] spells paths: empty for the program's folder,
/// `notes/2026` inside it, or `@/abs/path` for a granted folder.
pub fn cwd() -> Vec<u8> { CWD.lock().map(|c| c.clone()).unwrap_or_default() }
/// The working folder becomes `path` (resolved from the one before); its spelling.
pub fn set_cwd(path: &[u8]) -> Result<Vec<u8>, Refused> {
    let mut c = CWD.lock().unwrap_or_else(|e| e.into_inner());
    let to = resolve_from(&c, path)?;
    *c = to.clone();
    Ok(to)
}
/// Sets the working folder directly from an already-resolved path.
#[cfg(target_os = "hermit")]
pub(crate) fn set_cwd_resolved(to: Vec<u8>) {
    let mut c = CWD.lock().unwrap_or_else(|e| e.into_inner());
    *c = to;
}
/// The working folder as the program sees it: `/` and the parts, or `@/abs/path`.
pub fn cwd_shown() -> Vec<u8> {
    let c = CWD.lock().unwrap_or_else(|e| e.into_inner());
    if c.starts_with(b"@") {
        c.clone()
    } else {
        let mut s = Vec::with_capacity(1 + c.len());
        s.push(b'/');
        s.extend_from_slice(&c);
        s
    }
}

#[inline]
fn is_absolute(path: &[u8]) -> bool {
    path.first() == Some(&b'/') || path.starts_with(b"@/") || path == b"@"
}

/// `path` as Files names it: parts joined by `/`, no leading `/`; empty for the folder.
/// A granted path keeps its `@` as its first part.
pub fn resolve(path: &[u8]) -> Result<Vec<u8>, Refused> {
    if path.contains(&0) { return Err(Refused::NotUtf8OrNul); }
    if is_absolute(path) {
        return resolve_from(&[], path);
    }
    let c = CWD.lock().unwrap_or_else(|e| e.into_inner());
    resolve_from(&c, path)
}

/// Stack-backed component buffer: avoids an intermediate heap `Vec<&[u8]>` and
/// avoids zero-initializing unused slots for paths up to 32 components deep,
/// spilling seamlessly to the heap if deeper.
struct Parts<'a> {
    inline: [core::mem::MaybeUninit<&'a [u8]>; 32],
    inline_len: usize,
    spill: Vec<&'a [u8]>,
}

impl<'a> Parts<'a> {
    #[inline]
    fn new() -> Self {
        Self { inline: [const { core::mem::MaybeUninit::uninit() }; 32], inline_len: 0, spill: Vec::new() }
    }
    #[inline]
    fn len(&self) -> usize {
        self.inline_len + self.spill.len()
    }
    #[inline]
    fn is_empty(&self) -> bool {
        self.inline_len == 0
    }
    #[inline]
    fn first(&self) -> Option<&'a [u8]> {
        if self.inline_len > 0 {
            // SAFETY: slots `0..self.inline_len` are initialized by `push`.
            Some(unsafe { self.inline[0].assume_init_read() })
        } else {
            None
        }
    }
    #[inline]
    fn push(&mut self, part: &'a [u8]) {
        if self.spill.is_empty() && self.inline_len < self.inline.len() {
            self.inline[self.inline_len] = core::mem::MaybeUninit::new(part);
            self.inline_len += 1;
        } else {
            self.spill.push(part);
        }
    }
    #[inline]
    fn pop(&mut self) -> bool {
        if !self.spill.is_empty() {
            self.spill.pop();
            true
        } else if self.inline_len > 0 {
            self.inline_len -= 1;
            true
        } else {
            false
        }
    }
    fn join_slash(&self) -> Vec<u8> {
        let total_parts = self.len();
        if total_parts == 0 {
            return Vec::new();
        }
        // SAFETY: slots `0..self.inline_len` are initialized by `push`.
        let inline_slice: &[&'a [u8]] = unsafe {
            core::slice::from_raw_parts(self.inline.as_ptr() as *const &'a [u8], self.inline_len)
        };
        let mut bytes = total_parts - 1;
        for p in inline_slice {
            bytes += p.len();
        }
        for p in &self.spill {
            bytes += p.len();
        }
        let mut out = Vec::with_capacity(bytes);
        let mut first = true;
        for p in inline_slice.iter().chain(self.spill.iter()) {
            if !first {
                out.push(b'/');
            }
            first = false;
            out.extend_from_slice(p);
        }
        out
    }
}

/// `path` from the working folder `base` (as [`resolve`] spells it).
pub fn resolve_from(base: &[u8], path: &[u8]) -> Result<Vec<u8>, Refused> {
    if path.contains(&0) { return Err(Refused::NotUtf8OrNul); }
    let absolute = is_absolute(path);
    let mut parts = Parts::new();
    if !absolute {
        for p in base.split(|b| *b == b'/') {
            if !p.is_empty() {
                parts.push(p);
            }
        }
    }
    let mut granted = parts.first() == Some(&b"@"[..]);
    for (i, part) in path.split(|b| *b == b'/').enumerate() {
        match part {
            b"" | b"." => {}
            b"@" if i == 0 => { parts.push(part); granted = true; }
            b".." => {
                // `@` alone is the granted path's mark, not a part to climb out of.
                if parts.is_empty() || granted && parts.len() == 1 { return Err(Refused::AboveFolder); }
                parts.pop();
            }
            p => parts.push(p),
        }
    }
    Ok(parts.join_slash())
}

/// Cleans `name` for a relative walk below an open directory handle (`openat` family):
/// `.` drops out, `x/..` cancels, and `..` above the folder is refused (`AboveFolder`).
pub fn resolve_below(name: &[u8]) -> Result<Vec<u8>, Refused> {
    if name.contains(&0) { return Err(Refused::NotUtf8OrNul); }
    let mut parts = Parts::new();
    for part in name.split(|b| *b == b'/') {
        match part {
            b"" | b"." => {}
            b".." => if !parts.pop() { return Err(Refused::AboveFolder); },
            p => parts.push(p),
        }
    }
    Ok(parts.join_slash())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn folder_is_root_and_dots_drop_out() {
        assert_eq!(resolve(b"/").unwrap(), b"");
        assert_eq!(resolve(b"").unwrap(), b"");
        assert_eq!(resolve(b"/notes/./a.txt").unwrap(), b"notes/a.txt");
        assert_eq!(resolve(b"notes//a.txt").unwrap(), b"notes/a.txt");
        assert_eq!(resolve(b"notes/x/../a.txt").unwrap(), b"notes/a.txt");
    }
    #[test]
    fn granted_paths_keep_their_mark() {
        assert_eq!(resolve_from(b"", b"@/data/a/x.txt").unwrap(), b"@/data/a/x.txt");
        assert_eq!(resolve_from(b"", b"@/data/a/../b").unwrap(), b"@/data/b");
        assert_eq!(resolve_from(b"@/data/a", b"../../..").err(), Some(Refused::AboveFolder));
    }
    #[test]
    fn relative_paths_start_at_the_working_folder() {
        assert_eq!(resolve_from(b"notes", b"a.txt").unwrap(), b"notes/a.txt");
        assert_eq!(resolve_from(b"notes", b"/a.txt").unwrap(), b"a.txt");
        assert_eq!(resolve_from(b"notes", b"../a.txt").unwrap(), b"a.txt");
        assert_eq!(resolve_from(b"@/data/a/work", b"out/x.txt").unwrap(), b"@/data/a/work/out/x.txt");
        assert_eq!(resolve_from(b"@/data/a/work", b"../x").unwrap(), b"@/data/a/x");
        assert_eq!(resolve_from(b"@/data/a/work", b"/x").unwrap(), b"x");
        assert_eq!(resolve_from(b"@/w", b".."), Ok(b"@".to_vec()));
        assert_eq!(resolve_from(b"@/w", b"../..").err(), Some(Refused::AboveFolder));
    }
    #[test]
    fn never_leaves_the_folder() {
        assert_eq!(resolve(b"../etc/passwd"), Err(Refused::AboveFolder));
        assert_eq!(resolve(b"/a/../../b"), Err(Refused::AboveFolder));
        assert_eq!(resolve(b"a\0b"), Err(Refused::NotUtf8OrNul));
    }
}
