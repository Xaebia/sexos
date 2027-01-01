// SPDX-License-Identifier: GPL-3.0-only
//! SFTP version 3 server (draft-ietf-secsh-filexfer-02, what OpenSSH's `sftp`, `scp`
//! (9.0+) and most GUI clients speak), without I/O.
//!
//! Every request is checked against the session's [`CapSet`] before [`Files`] sees it:
//! `r` to read, stat or list; `w`+`c` to upload a new file, `w`+`d` to replace one;
//! `c` for mkdir; `d` to remove; `d` on the source and `c` on the target to rename.
//! Folders above a granted one can be listed (showing only the way down), nothing
//! else outside the grants is visible.
//!
//! Writes never touch the target in place: an open-for-write starts an upload that is
//! committed atomically on CLOSE. Writes must come in order (OpenSSH sends them so);
//! a bounded window of early chunks is held while a gap fills.
use crate::caps::{clean_join_cow, CapSet, Ops};
use crate::files::{FsErr, Files, Meta};
use sex_ssh::wire::Reader;
use std::borrow::Cow;
use std::collections::BTreeMap;

const INIT: u8 = 1; const VERSION: u8 = 2; const OPEN: u8 = 3; const CLOSE: u8 = 4; const READ: u8 = 5; const WRITE: u8 = 6;
const LSTAT: u8 = 7; const FSTAT: u8 = 8; const SETSTAT: u8 = 9; const FSETSTAT: u8 = 10; const OPENDIR: u8 = 11; const READDIR: u8 = 12;
const REMOVE: u8 = 13; const MKDIR: u8 = 14; const RMDIR: u8 = 15; const REALPATH: u8 = 16; const STAT: u8 = 17; const RENAME: u8 = 18;
const EXTENDED: u8 = 200;
const STATUS: u8 = 101; const HANDLE: u8 = 102; const DATA: u8 = 103; const NAME: u8 = 104; const ATTRS: u8 = 105;

const OK: u32 = 0; const EOF: u32 = 1; const NO_SUCH_FILE: u32 = 2; const DENIED: u32 = 3; const FAILURE: u32 = 4; const BAD_MESSAGE: u32 = 5; const UNSUPPORTED: u32 = 8;
const F_READ: u32 = 1; const F_WRITE: u32 = 2; const F_APPEND: u32 = 4; const F_CREAT: u32 = 8; const F_TRUNC: u32 = 0x10; const F_EXCL: u32 = 0x20;

/// Largest packet accepted (OpenSSH sends 32 KiB writes + header).
const MAX_PACKET: usize = 256 << 10;
const MAX_READ: usize = 64 << 10;
/// Early (out-of-order) write bytes held per channel, over all its uploads, before giving up.
const MAX_EARLY: usize = 16 << 20;
/// Maximum number of out-of-order write chunks held per channel (prevents 0-byte/1-byte map bloat).
const MAX_EARLY_CHUNKS: usize = 1024;
const MAX_HANDLES: usize = 64;
const HANDLE_MASK: usize = MAX_HANDLES - 1;
const DIR_BATCH: usize = 100;

const _: () = assert!(MAX_HANDLES.is_power_of_two());

enum Handle {
    Read { path: String },
    Write { upload: u64, next: u64, early: BTreeMap<u64, Vec<u8>>, early_bytes: usize, replace: bool, failed: bool },
    Dir { entries: Vec<(String, Meta)>, at: usize },
}

pub struct Sftp {
    input: Vec<u8>,
    out: Vec<u8>,
    started: bool,
    /// Flat O(1) handle table (0 = empty; handle IDs are always >= 1).
    handle_ids: Vec<u32>,
    handle_vals: Vec<Option<Handle>>,
    open_handles: usize,
    next_handle: u32,
    /// O(1) channel-wide totals for out-of-order write chunks across all open uploads.
    total_early_bytes: usize,
    total_early_chunks: usize,
}

#[inline]
fn status_text(code: u32) -> &'static str {
    match code { OK => "ok", EOF => "end of file", NO_SUCH_FILE => "no such file", DENIED => "not allowed by this key's caps", BAD_MESSAGE => "bad message", UNSUPPORTED => "not supported", _ => "failed" }
}
#[inline]
fn fs_code(e: FsErr) -> u32 { match e { FsErr::NotFound => NO_SUCH_FILE, FsErr::Denied => DENIED, _ => FAILURE } }

#[inline]
fn put_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_be_bytes());
}

#[inline]
fn put_str(out: &mut Vec<u8>, s: &[u8]) {
    put_u32(out, s.len() as u32);
    out.extend_from_slice(s);
}

#[inline]
fn encode_attrs(m: &Meta) -> [u8; 24] {
    let perms: u32 = if m.dir { 0o040755 } else { 0o100644 };
    let mut b = [0u8; 24];
    b[0..4].copy_from_slice(&(1u32 | 4 | 8).to_be_bytes());
    b[4..8].copy_from_slice(&((m.size >> 32) as u32).to_be_bytes());
    b[8..12].copy_from_slice(&(m.size as u32).to_be_bytes());
    b[12..16].copy_from_slice(&perms.to_be_bytes());
    let mt = (m.mtime as u32).to_be_bytes();
    b[16..20].copy_from_slice(&mt);
    b[20..24].copy_from_slice(&mt);
    b
}

#[inline]
fn format_u64_dec(mut n: u64, buf: &mut [u8; 20]) -> &[u8] {
    let mut i = 20usize;
    loop {
        i -= 1;
        buf[i] = b'0' + (n % 10) as u8;
        n /= 10;
        if n == 0 {
            break;
        }
    }
    &buf[i..]
}

#[inline]
fn put_longname(out: &mut Vec<u8>, name: &str, m: &Meta) {
    let prefix: &[u8] = if m.dir { b"drwxr-xr-x 1 sex sex " } else { b"-rw-r--r-- 1 sex sex " };
    let mut size_buf = [0u8; 20];
    let size_s = format_u64_dec(m.size, &mut size_buf);
    let pad = 10usize.saturating_sub(size_s.len());
    let mut mtime_buf = [0u8; 20];
    let mtime_s = format_u64_dec(m.mtime, &mut mtime_buf);
    let head_len = prefix.len() + pad + size_s.len() + 1 + mtime_s.len() + 1;
    let total = head_len + name.len();
    let mut hdr = [0u8; 68];
    hdr[0..4].copy_from_slice(&(total as u32).to_be_bytes());
    let mut pos = 4;
    hdr[pos..pos + prefix.len()].copy_from_slice(prefix);
    pos += prefix.len();
    if pad > 0 {
        hdr[pos..pos + pad].fill(b' ');
        pos += pad;
    }
    hdr[pos..pos + size_s.len()].copy_from_slice(size_s);
    pos += size_s.len();
    hdr[pos] = b' ';
    pos += 1;
    hdr[pos..pos + mtime_s.len()].copy_from_slice(mtime_s);
    pos += mtime_s.len();
    hdr[pos] = b' ';
    pos += 1;
    out.extend_from_slice(&hdr[..pos]);
    out.extend_from_slice(name.as_bytes());
}

#[inline]
fn u64r(r: &mut Reader) -> Option<u64> { Some((r.u32().ok()? as u64) << 32 | r.u32().ok()? as u64) }
#[inline]
fn path_arg<'a>(r: &mut Reader<'a>, home: &str) -> Option<Cow<'a, str>> {
    let raw = core::str::from_utf8(r.string().ok()?).ok()?;
    clean_join_cow(home, raw)
}

impl Default for Sftp { fn default() -> Self { Self::new() } }

impl Sftp {
    pub fn new() -> Self {
        Self {
            input: Vec::new(),
            out: Vec::new(),
            started: false,
            handle_ids: Vec::new(),
            handle_vals: Vec::new(),
            open_handles: 0,
            next_handle: 1,
            total_early_bytes: 0,
            total_early_chunks: 0,
        }
    }

    /// Bytes for the client.
    pub fn output(&mut self) -> Vec<u8> { std::mem::take(&mut self.out) }

    /// Borrow pending output bytes without dropping the buffer's capacity.
    #[inline]
    pub fn output_slice(&self) -> &[u8] { &self.out }

    /// Clear pending output bytes while retaining buffer capacity.
    #[inline]
    pub fn clear_output(&mut self) { self.out.clear(); }

    /// Takes bytes from the client. `Err` means the stream is broken; close the channel.
    pub fn receive(&mut self, mut bytes: &[u8], files: &mut dyn Files, caps: &CapSet, now: u64) -> Result<(), ()> {
        if !self.input.is_empty() {
            if self.input.len() < 4 {
                let take = (4 - self.input.len()).min(bytes.len());
                self.input.extend_from_slice(&bytes[..take]);
                bytes = &bytes[take..];
                if self.input.len() < 4 { return Ok(()); }
            }
            let len = u32::from_be_bytes([self.input[0], self.input[1], self.input[2], self.input[3]]) as usize;
            if len == 0 || len > MAX_PACKET { self.input.clear(); return Err(()); }
            let total = 4usize.checked_add(len).ok_or_else(|| { self.input.clear(); })?;
            let need = total.saturating_sub(self.input.len());
            if bytes.len() < need {
                self.input.extend_from_slice(bytes);
                return Ok(());
            }
            self.input.extend_from_slice(&bytes[..need]);
            bytes = &bytes[need..];
            let mut pkt = std::mem::take(&mut self.input);
            let res = self.handle(&pkt[4..total], files, caps, now);
            if res.is_ok() {
                pkt.clear();
                self.input = pkt;
            }
            res?;
        }

        while !bytes.is_empty() {
            if bytes.len() < 4 {
                self.input.extend_from_slice(bytes);
                return Ok(());
            }
            let len = u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as usize;
            if len == 0 || len > MAX_PACKET { return Err(()); }
            let total = 4usize.checked_add(len).ok_or(())?;
            if bytes.len() < total {
                self.input.extend_from_slice(bytes);
                return Ok(());
            }
            self.handle(&bytes[4..total], files, caps, now)?;
            bytes = &bytes[total..];
        }
        Ok(())
    }

    /// The channel closed: abandon unfinished uploads.
    pub fn close(&mut self, files: &mut dyn Files) {
        for (id, val) in self.handle_ids.iter_mut().zip(self.handle_vals.iter_mut()) {
            if *id != 0 {
                *id = 0;
                if let Some(Handle::Write { upload, .. }) = val.take() {
                    files.upload_abort(upload);
                }
            }
        }
        self.open_handles = 0;
        self.total_early_bytes = 0;
        self.total_early_chunks = 0;
    }

    #[inline]
    fn find_handle(&self, h: u32) -> Option<usize> {
        if h == 0 || self.open_handles == 0 {
            return None;
        }
        let pref = (h.wrapping_sub(1) as usize) & HANDLE_MASK;
        if self.handle_ids.get(pref) == Some(&h) {
            return Some(pref);
        }
        self.handle_ids.iter().position(|&id| id == h)
    }

    #[inline]
    fn status(&mut self, id: u32, code: u32) {
        let text = status_text(code).as_bytes();
        let tlen = text.len();
        let pkt_len = (19 + tlen) as u32;
        let total = 23 + tlen;
        let mut pkt = [0u8; 64];
        pkt[0..4].copy_from_slice(&pkt_len.to_be_bytes());
        pkt[4] = STATUS;
        pkt[5..9].copy_from_slice(&id.to_be_bytes());
        pkt[9..13].copy_from_slice(&code.to_be_bytes());
        pkt[13..17].copy_from_slice(&(tlen as u32).to_be_bytes());
        pkt[17..17 + tlen].copy_from_slice(text);
        let tail = 17 + tlen;
        pkt[tail..tail + 4].copy_from_slice(&2u32.to_be_bytes());
        pkt[tail + 4] = b'e';
        pkt[tail + 5] = b'n';
        self.out.extend_from_slice(&pkt[..total]);
    }

    #[inline]
    fn send_attrs(&mut self, id: u32, m: &Meta) {
        let mut pkt = [0u8; 33];
        pkt[0..4].copy_from_slice(&29u32.to_be_bytes());
        pkt[4] = ATTRS;
        pkt[5..9].copy_from_slice(&id.to_be_bytes());
        pkt[9..33].copy_from_slice(&encode_attrs(m));
        self.out.extend_from_slice(&pkt);
    }

    fn new_handle(&mut self, id: u32, h: Handle) {
        if self.open_handles >= MAX_HANDLES { return self.status(id, FAILURE); }
        let mut n = self.next_handle;
        while self.find_handle(n).is_some() {
            n = n.wrapping_add(1).max(1);
        }
        self.next_handle = n.wrapping_add(1).max(1);
        let pref = (n.wrapping_sub(1) as usize) & HANDLE_MASK;
        if pref < self.handle_ids.len() && self.handle_ids[pref] == 0 {
            self.handle_ids[pref] = n;
            self.handle_vals[pref] = Some(h);
        } else if pref == self.handle_ids.len() && self.handle_ids.len() < MAX_HANDLES {
            self.handle_ids.push(n);
            self.handle_vals.push(Some(h));
        } else if let Some(empty) = self.handle_ids.iter().position(|&id| id == 0) {
            self.handle_ids[empty] = n;
            self.handle_vals[empty] = Some(h);
        } else {
            self.handle_ids.push(n);
            self.handle_vals.push(Some(h));
        }
        self.open_handles += 1;
        let mut pkt = [0u8; 17];
        pkt[0..4].copy_from_slice(&13u32.to_be_bytes());
        pkt[4] = HANDLE;
        pkt[5..9].copy_from_slice(&id.to_be_bytes());
        pkt[9..13].copy_from_slice(&4u32.to_be_bytes());
        pkt[13..17].copy_from_slice(&n.to_be_bytes());
        self.out.extend_from_slice(&pkt);
    }
    #[inline]
    fn handle_arg(r: &mut Reader) -> Option<u32> { r.string().ok().and_then(|h| h.try_into().ok()).map(u32::from_be_bytes) }

    fn handle(&mut self, p: &[u8], files: &mut dyn Files, caps: &CapSet, now: u64) -> Result<(), ()> {
        let kind = *p.first().ok_or(())?;
        let mut r = Reader::new(&p[1..]);
        if kind == INIT {
            self.started = true;
            const EXT_NAME: &[u8] = b"posix-rename@openssh.com";
            let pkt_len = (1 + 4 + 4 + EXT_NAME.len() + 4 + 1) as u32;
            self.out.reserve(4 + pkt_len as usize);
            put_u32(&mut self.out, pkt_len);
            self.out.push(VERSION);
            put_u32(&mut self.out, 3);
            put_str(&mut self.out, EXT_NAME);
            put_str(&mut self.out, b"1");
            return Ok(());
        }
        if !self.started { return Err(()); }
        let id = r.u32().map_err(|_| ())?;
        let home = caps.home_str();
        let can = |path: &str, need: Ops| caps.allows(path, need, now);
        macro_rules! path { () => { match path_arg(&mut r, home) { Some(p) => p, None => { self.status(id, BAD_MESSAGE); return Ok(()); } } } }
        macro_rules! need { ($p:expr, $o:expr) => { if !can(&$p, $o) { self.status(id, DENIED); return Ok(()); } } }
        match kind {
            REALPATH => {
                let p = path!();
                let pb = p.as_bytes();
                let pkt_len = (41 + pb.len() * 2) as u32;
                self.out.reserve(4 + pkt_len as usize);
                put_u32(&mut self.out, pkt_len);
                self.out.push(NAME);
                put_u32(&mut self.out, id);
                put_u32(&mut self.out, 1);
                put_str(&mut self.out, pb);
                put_str(&mut self.out, pb);
                self.out.extend_from_slice(&encode_attrs(&Meta { dir: true, ..Meta::default() }));
            }
            STAT | LSTAT => {
                let p = path!();
                if !can(&p, Ops::R) && !caps.leads_to_grant(&p, now) { self.status(id, DENIED); return Ok(()); }
                match files.stat(&p) {
                    Ok(m) => self.send_attrs(id, &m),
                    Err(e) => self.status(id, fs_code(e)),
                }
            }
            FSTAT => {
                let Some(h) = Self::handle_arg(&mut r) else { self.status(id, BAD_MESSAGE); return Ok(()) };
                let Some(slot) = self.find_handle(h) else { self.status(id, FAILURE); return Ok(()); };
                let m = match &self.handle_vals[slot] {
                    Some(Handle::Read { path }) => files.stat(path).ok(),
                    Some(Handle::Write { next, .. }) => Some(Meta { dir: false, size: *next, mtime: 0 }),
                    Some(Handle::Dir { .. }) => Some(Meta { dir: true, ..Meta::default() }),
                    None => { self.status(id, FAILURE); return Ok(()); }
                };
                match m { Some(m) => self.send_attrs(id, &m), None => self.status(id, NO_SUCH_FILE) }
            }
            // Ownership/permission bits mean nothing here; times are not kept yet.
            SETSTAT | FSETSTAT => self.status(id, OK),
            OPENDIR => {
                let p = path!();
                let full = can(&p, Ops::R);
                if !full && !caps.leads_to_grant(&p, now) { self.status(id, DENIED); return Ok(()); }
                match files.list(&p) {
                    Ok(mut entries) => {
                        // Above a grant: show only the way down.
                        if !full { entries.retain(|(n, _)| caps.leads_to_grant_child(&p, n, now)); }
                        self.new_handle(id, Handle::Dir { entries, at: 0 });
                    }
                    Err(e) => self.status(id, fs_code(e)),
                }
            }
            READDIR => {
                let Some(h) = Self::handle_arg(&mut r) else { self.status(id, BAD_MESSAGE); return Ok(()) };
                let Some(slot) = self.find_handle(h) else { self.status(id, FAILURE); return Ok(()); };
                let Some(Handle::Dir { entries, at }) = &mut self.handle_vals[slot] else { self.status(id, FAILURE); return Ok(()); };
                if *at >= entries.len() { self.status(id, EOF); return Ok(()); }
                let start = *at;
                let end = (start + DIR_BATCH).min(entries.len());
                *at = end;
                let count = (end - start) as u32;
                let pkt_pos = self.out.len();
                self.out.reserve(13 + (end - start) * 96);
                self.out.extend_from_slice(&[0u8; 4]);
                self.out.push(NAME);
                put_u32(&mut self.out, id);
                put_u32(&mut self.out, count);
                for (n, m) in &entries[start..end] {
                    put_str(&mut self.out, n.as_bytes());
                    put_longname(&mut self.out, n, m);
                    self.out.extend_from_slice(&encode_attrs(m));
                }
                let pkt_len = (self.out.len() - pkt_pos - 4) as u32;
                self.out[pkt_pos..pkt_pos + 4].copy_from_slice(&pkt_len.to_be_bytes());
            }
            OPEN => {
                let p = path!();
                let flags = r.u32().map_err(|_| ())?;
                if flags & F_WRITE == 0 {
                    need!(p, Ops::R);
                    match files.stat(&p) {
                        Ok(m) if !m.dir => self.new_handle(id, Handle::Read { path: p.into_owned() }),
                        Ok(_) => self.status(id, FAILURE),
                        Err(e) => self.status(id, fs_code(e)),
                    }
                    return Ok(());
                }
                // Files sees only paths the key may write (no existence probes outside it).
                need!(p, Ops::W);
                let exists = files.stat(&p).is_ok();
                if flags & F_READ != 0 || flags & F_APPEND != 0 || (exists && flags & F_TRUNC == 0) {
                    // Changing part of an existing file in place is exactly what the
                    // atomic model rules out.
                    self.status(id, UNSUPPORTED);
                    return Ok(());
                }
                if exists && flags & F_EXCL != 0 { self.status(id, FAILURE); return Ok(()); }
                if !exists && flags & F_CREAT == 0 { self.status(id, NO_SUCH_FILE); return Ok(()); }
                need!(p, Ops::W.union(if exists { Ops::D } else { Ops::C }));
                match files.upload_begin(&p) {
                    Ok(upload) => self.new_handle(id, Handle::Write { upload, next: 0, early: BTreeMap::new(), early_bytes: 0, replace: exists, failed: false }),
                    Err(e) => self.status(id, fs_code(e)),
                }
            }
            READ => {
                let (Some(h), Some(off), Ok(len)) = (Self::handle_arg(&mut r), u64r(&mut r), r.u32()) else { self.status(id, BAD_MESSAGE); return Ok(()) };
                let Some(slot) = self.find_handle(h) else { self.status(id, FAILURE); return Ok(()); };
                let Some(Handle::Read { path }) = &self.handle_vals[slot] else { self.status(id, FAILURE); return Ok(()); };
                if !can(path, Ops::R) { self.status(id, DENIED); return Ok(()); }
                let to_read = (len as usize).min(MAX_READ);
                self.out.reserve(13 + to_read);
                let hdr_pos = self.out.len();
                let mut hdr = [0u8; 13];
                hdr[4] = DATA;
                hdr[5..9].copy_from_slice(&id.to_be_bytes());
                self.out.extend_from_slice(&hdr);
                match files.read_into(path, off, to_read, &mut self.out) {
                    Ok(_) if self.out.len() == hdr_pos + 13 => {
                        self.out.truncate(hdr_pos);
                        self.status(id, EOF);
                    }
                    Ok(_) => {
                        let n = self.out.len() - (hdr_pos + 13);
                        let pkt_len = (9 + n) as u32;
                        self.out[hdr_pos..hdr_pos + 4].copy_from_slice(&pkt_len.to_be_bytes());
                        self.out[hdr_pos + 9..hdr_pos + 13].copy_from_slice(&(n as u32).to_be_bytes());
                    }
                    Err(e) => {
                        self.out.truncate(hdr_pos);
                        self.status(id, fs_code(e));
                    }
                }
            }
            WRITE => {
                let (Some(h), Some(off), Ok(data)) = (Self::handle_arg(&mut r), u64r(&mut r), r.string()) else { self.status(id, BAD_MESSAGE); return Ok(()) };
                let Some(slot) = self.find_handle(h) else { self.status(id, FAILURE); return Ok(()); };
                let held = self.total_early_bytes;
                let held_chunks = self.total_early_chunks;
                let Some(Handle::Write { upload, next, early, early_bytes, failed, .. }) = &mut self.handle_vals[slot] else { self.status(id, FAILURE); return Ok(()); };
                let code = if *failed {
                    FAILURE
                } else if off < *next {
                    UNSUPPORTED
                } else if off.checked_add(data.len() as u64).is_none() {
                    *failed = true;
                    FAILURE
                } else if off > *next {
                    let over_bytes = held.checked_add(data.len()).is_none_or(|n| n > MAX_EARLY);
                    if data.is_empty() || over_bytes || held_chunks >= MAX_EARLY_CHUNKS || early.contains_key(&off) {
                        *failed = true;
                        FAILURE
                    } else {
                        *early_bytes += data.len();
                        self.total_early_bytes += data.len();
                        self.total_early_chunks += 1;
                        early.insert(off, data.to_vec());
                        OK
                    }
                } else {
                    let mut ok = files.upload_append(*upload, data).is_ok();
                    if ok {
                        *next = off + data.len() as u64;
                    }
                    while ok {
                        let Some(d) = early.remove(next) else { break };
                        *early_bytes = early_bytes.saturating_sub(d.len());
                        self.total_early_bytes = self.total_early_bytes.saturating_sub(d.len());
                        self.total_early_chunks = self.total_early_chunks.saturating_sub(1);
                        let Some(new_next) = next.checked_add(d.len() as u64) else { ok = false; break };
                        ok = files.upload_append(*upload, &d).is_ok();
                        if ok {
                            *next = new_next;
                        }
                    }
                    if ok { OK } else { *failed = true; FAILURE }
                };
                self.status(id, code);
            }
            CLOSE => {
                let Some(h) = Self::handle_arg(&mut r) else { self.status(id, BAD_MESSAGE); return Ok(()) };
                let removed = self.find_handle(h).and_then(|slot| {
                    self.handle_ids[slot] = 0;
                    self.open_handles -= 1;
                    self.handle_vals[slot].take()
                });
                match removed {
                    Some(Handle::Write { upload, early, early_bytes, failed, replace, .. }) => {
                        self.total_early_bytes = self.total_early_bytes.saturating_sub(early_bytes);
                        self.total_early_chunks = self.total_early_chunks.saturating_sub(early.len());
                        if failed || !early.is_empty() { files.upload_abort(upload); self.status(id, FAILURE); }
                        else { let code = files.upload_commit(upload, replace).map_or_else(fs_code, |_| OK); self.status(id, code); }
                    }
                    Some(_) => self.status(id, OK),
                    None => self.status(id, FAILURE),
                }
            }
            REMOVE | RMDIR => {
                let p = path!();
                need!(p, Ops::D);
                let res = if kind == REMOVE { files.remove_file(&p) } else { files.remove_dir(&p) };
                self.status(id, res.map_or_else(fs_code, |_| OK));
            }
            MKDIR => {
                let p = path!();
                need!(p, Ops::C);
                self.status(id, files.mkdir(&p).map_or_else(fs_code, |_| OK));
            }
            RENAME => {
                let (from, to) = (path!(), path!());
                self.rename(id, &from, &to, false, files, caps, now);
            }
            EXTENDED => {
                let name = r.string().map_err(|_| ())?;
                if name == b"posix-rename@openssh.com" {
                    let (from, to) = (path!(), path!());
                    self.rename(id, &from, &to, true, files, caps, now);
                } else {
                    self.status(id, UNSUPPORTED);
                }
            }
            // READLINK, SYMLINK and anything else.
            _ => self.status(id, UNSUPPORTED),
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn rename(&mut self, id: u32, from: &str, to: &str, replace: bool, files: &mut dyn Files, caps: &CapSet, now: u64) {
        // Checked before Files sees either path.
        if !(caps.allows(from, Ops::D, now) && caps.allows(to, Ops::C, now)) { return self.status(id, DENIED); }
        if replace && !caps.allows(to, Ops::D, now) && files.stat(to).is_ok() { return self.status(id, DENIED); }
        // SFTP v3 RENAME must fail on an existing target; posix-rename replaces.
        let code = match files.rename(from, to, replace) { Ok(()) => OK, Err(FsErr::Exists) => FAILURE, Err(e) => fs_code(e) };
        self.status(id, code);
    }
}
