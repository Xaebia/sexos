// SPDX-License-Identifier: GPL-3.0-only
//! Parity, security confinement, and BEFORE->AFTER performance benchmarks for `sexgate-core`.

use sex_ssh::wire::{Reader, Writer};
use sexgate_core::caps::{
    clean, clean_cow, clean_join_cow, sign_cap_token_pq, validate_hsig, CapEnforcementMode,
    CapPolicy, CapSet, Ops,
};
use sexgate_core::files::{Files, FsErr, Meta, StdFiles};
use sexgate_core::sftp::Sftp;
use sexgate_core::shell::{CapHost, Next, Terminal};
use sexgate_core::x9files::{Clock, SharedFiles, X9RingServer, X9SlabPool, X9Stream, MAX_REQUEST, MAX_RESPONSE};
use sexgate_core::x9ring::{compute_pkru_for_domain, PkuArena, PkuArenaErr, PKU_AD_BIT, PKU_WD_BIT};
use sexgate_core::xsh::Identity;
use sexgate_core::xshd::{parse_authorized, XshConnection};
use std::borrow::Cow;
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::hint::black_box;
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::Arc;
use std::time::Instant;
use sxp_wire::{FrameView, FrameWriter, Opcode, Status};

// ============================================================================
// Verbatim BEFORE baselines (for bit-exact parity & BEFORE->AFTER benchmarks)
// ============================================================================

fn baseline_clean(path: &str) -> Option<String> {
    if path.contains('\0') {
        return None;
    }
    let mut out: Vec<&str> = Vec::new();
    for seg in path.split('/') {
        match seg {
            "" | "." => {}
            ".." => return None,
            s => out.push(s),
        }
    }
    Some(format!("/{}", out.join("/")))
}

fn baseline_within(path: &str, prefix: &str) -> bool {
    prefix == "/"
        || path == prefix
        || (path.starts_with(prefix) && path.as_bytes().get(prefix.len()) == Some(&b'/'))
}

fn baseline_join(dir: &str, name: &str) -> String {
    if dir == "/" {
        format!("/{name}")
    } else {
        format!("{dir}/{name}")
    }
}

fn baseline_ops_at(caps: &CapSet, path: &str, now: u64) -> Ops {
    caps.files
        .iter()
        .filter(|c| c.expires.is_none_or(|e| now <= e) && baseline_within(path, &c.prefix))
        .fold(Ops::NONE, |a, c| a.union(c.ops))
}

fn baseline_allows(caps: &CapSet, path: &str, need: Ops, now: u64) -> bool {
    baseline_ops_at(caps, path, now).contains(need)
}

fn baseline_leads_to_grant(caps: &CapSet, path: &str, now: u64) -> bool {
    caps.files
        .iter()
        .any(|c| c.expires.is_none_or(|e| now <= e) && baseline_within(&c.prefix, path))
}

fn baseline_capfiles_at(path: &str) -> Result<String, ()> {
    const MOUNT: &str = "/share";
    const STAGE_DIR: &str = ".x9-stage";
    let p = baseline_clean(path).ok_or(())?;
    let rest = if p == MOUNT {
        "/"
    } else {
        p.strip_prefix(MOUNT)
            .filter(|r| r.starts_with('/'))
            .ok_or(())?
    };
    if rest == format!("/{STAGE_DIR}") || rest.starts_with(&format!("/{STAGE_DIR}/")) {
        return Err(());
    }
    Ok(rest.to_string())
}

fn fast_capfiles_at(path: &str) -> Result<Cow<'_, str>, ()> {
    const MOUNT: &str = "/share";
    const STAGE_PREFIX: &str = "/.x9-stage";
    const STAGE_SUBPREFIX: &str = "/.x9-stage/";
    match clean_cow(path).ok_or(())? {
        Cow::Borrowed(p) => {
            let rest = if p == MOUNT {
                "/"
            } else {
                p.strip_prefix(MOUNT)
                    .filter(|r| r.starts_with('/'))
                    .ok_or(())?
            };
            if rest == STAGE_PREFIX || rest.starts_with(STAGE_SUBPREFIX) {
                return Err(());
            }
            Ok(Cow::Borrowed(rest))
        }
        Cow::Owned(mut p) => {
            if p == MOUNT {
                return Ok(Cow::Borrowed("/"));
            }
            if !p.starts_with(MOUNT) || p.as_bytes().get(MOUNT.len()) != Some(&b'/') {
                return Err(());
            }
            let rest = &p[MOUNT.len()..];
            if rest == STAGE_PREFIX || rest.starts_with(STAGE_SUBPREFIX) {
                return Err(());
            }
            p.replace_range(..MOUNT.len(), "");
            Ok(Cow::Owned(p))
        }
    }
}

fn baseline_compute_pkru_for_domain(owned_key: u8, shared_ro_mask: u16) -> Result<u32, PkuArenaErr> {
    if owned_key == 0 {
        return Err(PkuArenaErr::ReservedKeyZero);
    }
    if owned_key > 15 {
        return Err(PkuArenaErr::KeyOutOfRange);
    }
    let mut pkru: u32 = 0;
    let mut k: u8 = 0;
    while k < 16 {
        let bits = if k == owned_key {
            0b00
        } else if (shared_ro_mask & (1u16 << k)) != 0 {
            PKU_WD_BIT
        } else {
            PKU_AD_BIT | PKU_WD_BIT
        };
        pkru |= bits << (u32::from(k) * 2);
        k += 1;
    }
    Ok(pkru)
}

fn baseline_decode_hex(hex: &str) -> Option<Vec<u8>> {
    let raw = hex.as_bytes();
    if raw.is_empty() || raw.len() % 2 != 0 {
        return None;
    }
    let mut out = Vec::with_capacity(raw.len() / 2);
    for pair in raw.chunks_exact(2) {
        let hi = (pair[0] as char).to_digit(16)? as u8;
        let lo = (pair[1] as char).to_digit(16)? as u8;
        out.push((hi << 4) | lo);
    }
    Some(out)
}

const FAST_HEX_DECODE: [u8; 256] = {
    let mut t = [0xFFu8; 256];
    let mut i = 0usize;
    while i < 10 {
        t[b'0' as usize + i] = i as u8;
        i += 1;
    }
    let mut j = 0usize;
    while j < 6 {
        t[b'a' as usize + j] = (10 + j) as u8;
        t[b'A' as usize + j] = (10 + j) as u8;
        j += 1;
    }
    t
};

fn fast_decode_hex(hex: &str) -> Option<Vec<u8>> {
    let raw = hex.as_bytes();
    if raw.is_empty() || raw.len() % 2 != 0 {
        return None;
    }
    let mut out = Vec::with_capacity(raw.len() / 2);
    for pair in raw.chunks_exact(2) {
        let hi = FAST_HEX_DECODE[pair[0] as usize];
        let lo = FAST_HEX_DECODE[pair[1] as usize];
        if (hi | lo) >= 16 {
            return None;
        }
        out.push((hi << 4) | lo);
    }
    Some(out)
}

// Verbatim BEFORE Sftp server for wire-exact parity & BEFORE->AFTER benchmarks.
mod baseline_sftp {
    use super::*;

    const INIT: u8 = 1;
    const VERSION: u8 = 2;
    const OPEN: u8 = 3;
    const CLOSE: u8 = 4;
    const READ: u8 = 5;
    const WRITE: u8 = 6;
    const LSTAT: u8 = 7;
    const FSTAT: u8 = 8;
    const SETSTAT: u8 = 9;
    const FSETSTAT: u8 = 10;
    const OPENDIR: u8 = 11;
    const READDIR: u8 = 12;
    const REMOVE: u8 = 13;
    const MKDIR: u8 = 14;
    const RMDIR: u8 = 15;
    const REALPATH: u8 = 16;
    const STAT: u8 = 17;
    const RENAME: u8 = 18;
    const EXTENDED: u8 = 200;
    const STATUS: u8 = 101;
    const HANDLE: u8 = 102;
    const DATA: u8 = 103;
    const NAME: u8 = 104;
    const ATTRS: u8 = 105;

    const OK: u32 = 0;
    const EOF: u32 = 1;
    const NO_SUCH_FILE: u32 = 2;
    const DENIED: u32 = 3;
    const FAILURE: u32 = 4;
    const BAD_MESSAGE: u32 = 5;
    const UNSUPPORTED: u32 = 8;
    const F_READ: u32 = 1;
    const F_WRITE: u32 = 2;
    const F_APPEND: u32 = 4;
    const F_CREAT: u32 = 8;
    const F_TRUNC: u32 = 0x10;
    const F_EXCL: u32 = 0x20;

    const MAX_PACKET: usize = 256 << 10;
    const MAX_READ: usize = 64 << 10;
    const MAX_EARLY: usize = 16 << 20;
    const MAX_EARLY_CHUNKS: usize = 1024;
    const MAX_HANDLES: usize = 64;
    const DIR_BATCH: usize = 100;

    enum Handle {
        Read { path: String },
        Write {
            upload: u64,
            next: u64,
            early: BTreeMap<u64, Vec<u8>>,
            early_bytes: usize,
            replace: bool,
            failed: bool,
        },
        Dir { entries: Vec<(String, Meta)>, at: usize },
    }

    pub struct BaselineSftp {
        input: Vec<u8>,
        out: Vec<u8>,
        started: bool,
        handles: BTreeMap<u32, Handle>,
        next_handle: u32,
    }

    fn status_text(code: u32) -> &'static str {
        match code {
            OK => "ok",
            EOF => "end of file",
            NO_SUCH_FILE => "no such file",
            DENIED => "not allowed by this key's caps",
            BAD_MESSAGE => "bad message",
            UNSUPPORTED => "not supported",
            _ => "failed",
        }
    }
    fn fs_code(e: FsErr) -> u32 {
        match e {
            FsErr::NotFound => NO_SUCH_FILE,
            FsErr::Denied => DENIED,
            _ => FAILURE,
        }
    }
    fn attrs(w: &mut Writer, m: &Meta) {
        let perms = if m.dir { 0o040755 } else { 0o100644 };
        w.u32(1 | 4 | 8)
            .u32((m.size >> 32) as u32)
            .u32(m.size as u32)
            .u32(perms)
            .u32(m.mtime as u32)
            .u32(m.mtime as u32);
    }
    fn longname(name: &str, m: &Meta) -> String {
        format!(
            "{} 1 sex sex {:>10} {} {}",
            if m.dir { "drwxr-xr-x" } else { "-rw-r--r--" },
            m.size,
            m.mtime,
            name
        )
    }
    fn u64r(r: &mut Reader) -> Option<u64> {
        Some((r.u32().ok()? as u64) << 32 | r.u32().ok()? as u64)
    }
    fn path_arg(r: &mut Reader, home: &str) -> Option<String> {
        let raw = core::str::from_utf8(r.string().ok()?).ok()?;
        if raw.starts_with('/') {
            baseline_clean(raw)
        } else {
            baseline_clean(&format!("{home}/{raw}"))
        }
    }

    impl BaselineSftp {
        pub fn new() -> Self {
            Self {
                input: Vec::new(),
                out: Vec::new(),
                started: false,
                handles: BTreeMap::new(),
                next_handle: 1,
            }
        }
        pub fn output(&mut self) -> Vec<u8> {
            std::mem::take(&mut self.out)
        }
        pub fn receive(
            &mut self,
            mut bytes: &[u8],
            files: &mut dyn Files,
            caps: &CapSet,
            now: u64,
        ) -> Result<(), ()> {
            if !self.input.is_empty() {
                if self.input.len() < 4 {
                    let take = (4 - self.input.len()).min(bytes.len());
                    self.input.extend_from_slice(&bytes[..take]);
                    bytes = &bytes[take..];
                    if self.input.len() < 4 {
                        return Ok(());
                    }
                }
                let len = u32::from_be_bytes([
                    self.input[0],
                    self.input[1],
                    self.input[2],
                    self.input[3],
                ]) as usize;
                if len == 0 || len > MAX_PACKET {
                    self.input.clear();
                    return Err(());
                }
                let total = 4usize.checked_add(len).ok_or_else(|| {
                    self.input.clear();
                })?;
                let need = total.saturating_sub(self.input.len());
                if bytes.len() < need {
                    self.input.extend_from_slice(bytes);
                    return Ok(());
                }
                self.input.extend_from_slice(&bytes[..need]);
                bytes = &bytes[need..];
                let pkt = std::mem::take(&mut self.input);
                self.handle(&pkt[4..total], files, caps, now)?;
            }
            while !bytes.is_empty() {
                if bytes.len() < 4 {
                    self.input.extend_from_slice(bytes);
                    return Ok(());
                }
                let len = u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as usize;
                if len == 0 || len > MAX_PACKET {
                    return Err(());
                }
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
        pub fn close(&mut self, files: &mut dyn Files) {
            for (_, h) in std::mem::take(&mut self.handles) {
                if let Handle::Write { upload, .. } = h {
                    files.upload_abort(upload);
                }
            }
        }
        fn send(&mut self, mut w: Writer) {
            let body = w.finish();
            self.out.extend_from_slice(&(body.len() as u32).to_be_bytes());
            self.out.extend_from_slice(&body);
        }
        fn status(&mut self, id: u32, code: u32) {
            let mut w = Writer::new();
            w.byte(STATUS)
                .u32(id)
                .u32(code)
                .string(status_text(code).as_bytes())
                .string(b"en");
            self.send(w);
        }
        fn new_handle(&mut self, id: u32, h: Handle) {
            if self.handles.len() >= MAX_HANDLES {
                return self.status(id, FAILURE);
            }
            let mut n = self.next_handle;
            while self.handles.contains_key(&n) {
                n = n.wrapping_add(1).max(1);
            }
            self.next_handle = n.wrapping_add(1).max(1);
            self.handles.insert(n, h);
            let mut w = Writer::new();
            w.byte(HANDLE).u32(id).string(&n.to_be_bytes());
            self.send(w);
        }
        fn handle_arg(r: &mut Reader) -> Option<u32> {
            r.string()
                .ok()
                .and_then(|h| h.try_into().ok())
                .map(u32::from_be_bytes)
        }
        fn handle(
            &mut self,
            p: &[u8],
            files: &mut dyn Files,
            caps: &CapSet,
            now: u64,
        ) -> Result<(), ()> {
            let kind = *p.first().ok_or(())?;
            let mut r = Reader::new(&p[1..]);
            if kind == INIT {
                self.started = true;
                let mut w = Writer::new();
                w.byte(VERSION)
                    .u32(3)
                    .string(b"posix-rename@openssh.com")
                    .string(b"1");
                self.send(w);
                return Ok(());
            }
            if !self.started {
                return Err(());
            }
            let id = r.u32().map_err(|_| ())?;
            let home = caps.home();
            let can = |path: &str, need: Ops| baseline_allows(caps, path, need, now);
            macro_rules! path {
                () => {
                    match path_arg(&mut r, &home) {
                        Some(p) => p,
                        None => {
                            self.status(id, BAD_MESSAGE);
                            return Ok(());
                        }
                    }
                };
            }
            macro_rules! need {
                ($p:expr, $o:expr) => {
                    if !can(&$p, $o) {
                        self.status(id, DENIED);
                        return Ok(());
                    }
                };
            }
            match kind {
                REALPATH => {
                    let p = path!();
                    let mut w = Writer::new();
                    w.byte(NAME)
                        .u32(id)
                        .u32(1)
                        .string(p.as_bytes())
                        .string(p.as_bytes());
                    attrs(&mut w, &Meta { dir: true, ..Meta::default() });
                    self.send(w);
                }
                STAT | LSTAT => {
                    let p = path!();
                    if !can(&p, Ops::R) && !baseline_leads_to_grant(caps, &p, now) {
                        self.status(id, DENIED);
                        return Ok(());
                    }
                    match files.stat(&p) {
                        Ok(m) => {
                            let mut w = Writer::new();
                            w.byte(ATTRS).u32(id);
                            attrs(&mut w, &m);
                            self.send(w);
                        }
                        Err(e) => self.status(id, fs_code(e)),
                    }
                }
                FSTAT => {
                    let Some(h) = Self::handle_arg(&mut r) else {
                        self.status(id, BAD_MESSAGE);
                        return Ok(());
                    };
                    let m = match self.handles.get(&h) {
                        Some(Handle::Read { path }) => files.stat(path).ok(),
                        Some(Handle::Write { next, .. }) => Some(Meta {
                            dir: false,
                            size: *next,
                            mtime: 0,
                        }),
                        Some(Handle::Dir { .. }) => Some(Meta {
                            dir: true,
                            ..Meta::default()
                        }),
                        None => {
                            self.status(id, FAILURE);
                            return Ok(());
                        }
                    };
                    match m {
                        Some(m) => {
                            let mut w = Writer::new();
                            w.byte(ATTRS).u32(id);
                            attrs(&mut w, &m);
                            self.send(w);
                        }
                        None => self.status(id, NO_SUCH_FILE),
                    }
                }
                SETSTAT | FSETSTAT => self.status(id, OK),
                OPENDIR => {
                    let p = path!();
                    let full = can(&p, Ops::R);
                    if !full && !baseline_leads_to_grant(caps, &p, now) {
                        self.status(id, DENIED);
                        return Ok(());
                    }
                    match files.list(&p) {
                        Ok(mut entries) => {
                            if !full {
                                entries.retain(|(n, _)| {
                                    baseline_leads_to_grant(caps, &baseline_join(&p, n), now)
                                });
                            }
                            self.new_handle(id, Handle::Dir { entries, at: 0 });
                        }
                        Err(e) => self.status(id, fs_code(e)),
                    }
                }
                READDIR => {
                    let Some(h) = Self::handle_arg(&mut r) else {
                        self.status(id, BAD_MESSAGE);
                        return Ok(());
                    };
                    let Some(Handle::Dir { entries, at }) = self.handles.get_mut(&h) else {
                        self.status(id, FAILURE);
                        return Ok(());
                    };
                    if *at >= entries.len() {
                        self.status(id, EOF);
                        return Ok(());
                    }
                    let batch: Vec<(String, Meta)> =
                        entries[*at..].iter().take(DIR_BATCH).cloned().collect();
                    *at += batch.len();
                    let mut w = Writer::new();
                    w.byte(NAME).u32(id).u32(batch.len() as u32);
                    for (n, m) in &batch {
                        w.string(n.as_bytes()).string(longname(n, m).as_bytes());
                        attrs(&mut w, m);
                    }
                    self.send(w);
                }
                OPEN => {
                    let p = path!();
                    let flags = r.u32().map_err(|_| ())?;
                    if flags & F_WRITE == 0 {
                        need!(p, Ops::R);
                        match files.stat(&p) {
                            Ok(m) if !m.dir => self.new_handle(id, Handle::Read { path: p }),
                            Ok(_) => self.status(id, FAILURE),
                            Err(e) => self.status(id, fs_code(e)),
                        }
                        return Ok(());
                    }
                    need!(p, Ops::W);
                    let exists = files.stat(&p).is_ok();
                    if flags & F_READ != 0
                        || flags & F_APPEND != 0
                        || (exists && flags & F_TRUNC == 0)
                    {
                        self.status(id, UNSUPPORTED);
                        return Ok(());
                    }
                    if exists && flags & F_EXCL != 0 {
                        self.status(id, FAILURE);
                        return Ok(());
                    }
                    if !exists && flags & F_CREAT == 0 {
                        self.status(id, NO_SUCH_FILE);
                        return Ok(());
                    }
                    need!(p, Ops::W.union(if exists { Ops::D } else { Ops::C }));
                    match files.upload_begin(&p) {
                        Ok(upload) => self.new_handle(
                            id,
                            Handle::Write {
                                upload,
                                next: 0,
                                early: BTreeMap::new(),
                                early_bytes: 0,
                                replace: exists,
                                failed: false,
                            },
                        ),
                        Err(e) => self.status(id, fs_code(e)),
                    }
                }
                READ => {
                    let (Some(h), Some(off), Ok(len)) =
                        (Self::handle_arg(&mut r), u64r(&mut r), r.u32())
                    else {
                        self.status(id, BAD_MESSAGE);
                        return Ok(());
                    };
                    let Some(Handle::Read { path }) = self.handles.get(&h) else {
                        self.status(id, FAILURE);
                        return Ok(());
                    };
                    if !can(path, Ops::R) {
                        self.status(id, DENIED);
                        return Ok(());
                    }
                    match files.read(path, off, (len as usize).min(MAX_READ)) {
                        Ok(d) if d.is_empty() => self.status(id, EOF),
                        Ok(d) => {
                            let mut w = Writer::new();
                            w.byte(DATA).u32(id).string(&d);
                            self.send(w);
                        }
                        Err(e) => self.status(id, fs_code(e)),
                    }
                }
                WRITE => {
                    let (Some(h), Some(off), Ok(data)) =
                        (Self::handle_arg(&mut r), u64r(&mut r), r.string())
                    else {
                        self.status(id, BAD_MESSAGE);
                        return Ok(());
                    };
                    let (held, held_chunks): (usize, usize) =
                        self.handles.values().fold((0usize, 0usize), |(b, c), h| {
                            if let Handle::Write {
                                early, early_bytes, ..
                            } = h
                            {
                                (b.saturating_add(*early_bytes), c.saturating_add(early.len()))
                            } else {
                                (b, c)
                            }
                        });
                    let Some(Handle::Write {
                        upload,
                        next,
                        early,
                        early_bytes,
                        failed,
                        ..
                    }) = self.handles.get_mut(&h)
                    else {
                        self.status(id, FAILURE);
                        return Ok(());
                    };
                    let code = if *failed {
                        FAILURE
                    } else if off < *next {
                        UNSUPPORTED
                    } else if off.checked_add(data.len() as u64).is_none() {
                        *failed = true;
                        FAILURE
                    } else if off > *next {
                        let over_bytes = held.checked_add(data.len()).is_none_or(|n| n > MAX_EARLY);
                        if data.is_empty()
                            || over_bytes
                            || held_chunks >= MAX_EARLY_CHUNKS
                            || early.contains_key(&off)
                        {
                            *failed = true;
                            FAILURE
                        } else {
                            *early_bytes += data.len();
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
                            let Some(new_next) = next.checked_add(d.len() as u64) else {
                                ok = false;
                                break;
                            };
                            ok = files.upload_append(*upload, &d).is_ok();
                            if ok {
                                *next = new_next;
                            }
                        }
                        if ok {
                            OK
                        } else {
                            *failed = true;
                            FAILURE
                        }
                    };
                    self.status(id, code);
                }
                CLOSE => {
                    let Some(h) = Self::handle_arg(&mut r) else {
                        self.status(id, BAD_MESSAGE);
                        return Ok(());
                    };
                    match self.handles.remove(&h) {
                        Some(Handle::Write {
                            upload,
                            early,
                            failed,
                            replace,
                            ..
                        }) => {
                            if failed || !early.is_empty() {
                                files.upload_abort(upload);
                                self.status(id, FAILURE);
                            } else {
                                let code = files
                                    .upload_commit(upload, replace)
                                    .map_or_else(fs_code, |_| OK);
                                self.status(id, code);
                            }
                        }
                        Some(_) => self.status(id, OK),
                        None => self.status(id, FAILURE),
                    }
                }
                REMOVE | RMDIR => {
                    let p = path!();
                    need!(p, Ops::D);
                    let res = if kind == REMOVE {
                        files.remove_file(&p)
                    } else {
                        files.remove_dir(&p)
                    };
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
                    let name = r.string().map_err(|_| ())?.to_vec();
                    if name == b"posix-rename@openssh.com" {
                        let (from, to) = (path!(), path!());
                        self.rename(id, &from, &to, true, files, caps, now);
                    } else {
                        self.status(id, UNSUPPORTED);
                    }
                }
                _ => self.status(id, UNSUPPORTED),
            }
            Ok(())
        }
        #[allow(clippy::too_many_arguments)]
        fn rename(
            &mut self,
            id: u32,
            from: &str,
            to: &str,
            replace: bool,
            files: &mut dyn Files,
            caps: &CapSet,
            now: u64,
        ) {
            if !(baseline_allows(caps, from, Ops::D, now) && baseline_allows(caps, to, Ops::C, now))
            {
                return self.status(id, DENIED);
            }
            if replace && !baseline_allows(caps, to, Ops::D, now) && files.stat(to).is_ok() {
                return self.status(id, DENIED);
            }
            let code = match files.rename(from, to, replace) {
                Ok(()) => OK,
                Err(FsErr::Exists) => FAILURE,
                Err(e) => fs_code(e),
            };
            self.status(id, code);
        }
    }
}

// ============================================================================
// In-memory Files test fixture
// ============================================================================

#[derive(Clone)]
enum MemNode {
    Dir,
    File(Vec<u8>),
}

#[derive(Clone)]
struct MemFs {
    nodes: BTreeMap<String, MemNode>,
    uploads: BTreeMap<u64, (String, Vec<u8>)>,
    next_id: u64,
    mtime: u64,
}

impl MemFs {
    fn new_populated(num_dir_entries: usize) -> Self {
        let mut nodes = BTreeMap::new();
        for d in [
            "/",
            "/zima",
            "/zima/backups",
            "/zima/backups/many",
            "/zima/other",
            "/secret",
            "/pub",
        ] {
            nodes.insert(d.to_string(), MemNode::Dir);
        }
        let big: Vec<u8> = (0..128 * 1024u32)
            .map(|i| (i.wrapping_mul(2_654_435_761) >> 11) as u8)
            .collect();
        nodes.insert("/zima/backups/big.bin".into(), MemNode::File(big));
        nodes.insert("/zima/backups/old.txt".into(), MemNode::File(b"hello world".to_vec()));
        nodes.insert("/secret/diary".into(), MemNode::File(b"top secret".to_vec()));
        nodes.insert("/pub/readme".into(), MemNode::File(b"public".to_vec()));
        for i in 0..num_dir_entries {
            let name = format!("/zima/backups/many/item_{i:04}.dat");
            nodes.insert(name, MemNode::File(vec![(i & 0xFF) as u8; (i * 137) % 1024]));
        }
        Self {
            nodes,
            uploads: BTreeMap::new(),
            next_id: 1,
            mtime: 1_700_000_000,
        }
    }

    fn parent(p: &str) -> &str {
        match p.rfind('/') {
            Some(0) | None => "/",
            Some(i) => &p[..i],
        }
    }
}

impl Files for MemFs {
    fn stat(&self, path: &str) -> Result<Meta, FsErr> {
        match self.nodes.get(path) {
            Some(MemNode::Dir) => Ok(Meta {
                dir: true,
                size: 0,
                mtime: self.mtime,
            }),
            Some(MemNode::File(b)) => Ok(Meta {
                dir: false,
                size: b.len() as u64,
                mtime: self.mtime,
            }),
            None => Err(FsErr::NotFound),
        }
    }
    fn list(&self, path: &str) -> Result<Vec<(String, Meta)>, FsErr> {
        match self.nodes.get(path) {
            Some(MemNode::Dir) => {}
            Some(_) => return Err(FsErr::Failed),
            None => return Err(FsErr::NotFound),
        }
        let mut out = Vec::new();
        for (k, n) in &self.nodes {
            if k != "/" && Self::parent(k) == path {
                let name = k.rsplit('/').next().unwrap().to_string();
                let m = match n {
                    MemNode::Dir => Meta {
                        dir: true,
                        size: 0,
                        mtime: self.mtime,
                    },
                    MemNode::File(b) => Meta {
                        dir: false,
                        size: b.len() as u64,
                        mtime: self.mtime,
                    },
                };
                out.push((name, m));
            }
        }
        Ok(out)
    }
    fn read(&self, path: &str, offset: u64, len: usize) -> Result<Vec<u8>, FsErr> {
        match self.nodes.get(path) {
            Some(MemNode::File(b)) => {
                let o = (offset.min(b.len() as u64)) as usize;
                let end = o.saturating_add(len).min(b.len());
                Ok(b[o..end].to_vec())
            }
            Some(_) => Err(FsErr::Failed),
            None => Err(FsErr::NotFound),
        }
    }
    fn read_into(&self, path: &str, offset: u64, len: usize, out: &mut Vec<u8>) -> Result<usize, FsErr> {
        match self.nodes.get(path) {
            Some(MemNode::File(b)) => {
                let o = (offset.min(b.len() as u64)) as usize;
                let end = o.saturating_add(len).min(b.len());
                let slice = &b[o..end];
                out.extend_from_slice(slice);
                Ok(slice.len())
            }
            Some(_) => Err(FsErr::Failed),
            None => Err(FsErr::NotFound),
        }
    }
    fn mkdir(&mut self, path: &str) -> Result<(), FsErr> {
        if self.nodes.contains_key(path) {
            return Err(FsErr::Exists);
        }
        if !matches!(self.nodes.get(Self::parent(path)), Some(MemNode::Dir)) {
            return Err(FsErr::NotFound);
        }
        self.nodes.insert(path.to_string(), MemNode::Dir);
        Ok(())
    }
    fn remove_file(&mut self, path: &str) -> Result<(), FsErr> {
        match self.nodes.get(path) {
            Some(MemNode::File(_)) => {
                self.nodes.remove(path);
                Ok(())
            }
            Some(_) => Err(FsErr::Failed),
            None => Err(FsErr::NotFound),
        }
    }
    fn remove_dir(&mut self, path: &str) -> Result<(), FsErr> {
        if path == "/" {
            return Err(FsErr::Denied);
        }
        match self.nodes.get(path) {
            Some(MemNode::Dir) => {}
            Some(_) => return Err(FsErr::Failed),
            None => return Err(FsErr::NotFound),
        }
        if self
            .nodes
            .keys()
            .any(|k| k != path && k.starts_with(path) && k.as_bytes().get(path.len()) == Some(&b'/'))
        {
            return Err(FsErr::NotEmpty);
        }
        self.nodes.remove(path);
        Ok(())
    }
    fn rename(&mut self, from: &str, to: &str, replace: bool) -> Result<(), FsErr> {
        if !self.nodes.contains_key(from) {
            return Err(FsErr::NotFound);
        }
        if let Some(n) = self.nodes.get(to) {
            if !replace {
                return Err(FsErr::Exists);
            }
            if matches!(n, MemNode::Dir) {
                return Err(FsErr::Failed);
            }
        }
        let node = self.nodes.remove(from).unwrap();
        self.nodes.insert(to.to_string(), node);
        Ok(())
    }
    fn upload_begin(&mut self, path: &str) -> Result<u64, FsErr> {
        let id = self.next_id;
        self.next_id += 1;
        self.uploads.insert(id, (path.to_string(), Vec::new()));
        Ok(id)
    }
    fn upload_append(&mut self, id: u64, data: &[u8]) -> Result<(), FsErr> {
        let u = self.uploads.get_mut(&id).ok_or(FsErr::NotFound)?;
        u.1.extend_from_slice(data);
        Ok(())
    }
    fn upload_commit(&mut self, id: u64, replace: bool) -> Result<(), FsErr> {
        let (path, data) = self.uploads.remove(&id).ok_or(FsErr::NotFound)?;
        if !replace && self.nodes.contains_key(&path) {
            return Err(FsErr::Exists);
        }
        self.nodes.insert(path, MemNode::File(data));
        Ok(())
    }
    fn upload_abort(&mut self, id: u64) {
        self.uploads.remove(&id);
    }
}

// Packet builder helpers
fn pkt(body: &[u8]) -> Vec<u8> {
    let mut v = Vec::with_capacity(4 + body.len());
    v.extend_from_slice(&(body.len() as u32).to_be_bytes());
    v.extend_from_slice(body);
    v
}
fn push_str(v: &mut Vec<u8>, s: &[u8]) {
    v.extend_from_slice(&(s.len() as u32).to_be_bytes());
    v.extend_from_slice(s);
}
fn pkt_init() -> Vec<u8> {
    pkt(&[1, 0, 0, 0, 3])
}
fn pkt_path(kind: u8, id: u32, path: &str) -> Vec<u8> {
    let mut v = vec![kind];
    v.extend_from_slice(&id.to_be_bytes());
    push_str(&mut v, path.as_bytes());
    pkt(&v)
}
fn pkt_open(id: u32, path: &str, flags: u32) -> Vec<u8> {
    let mut v = vec![3];
    v.extend_from_slice(&id.to_be_bytes());
    push_str(&mut v, path.as_bytes());
    v.extend_from_slice(&flags.to_be_bytes());
    v.extend_from_slice(&0u32.to_be_bytes());
    pkt(&v)
}
fn pkt_read(id: u32, handle: u32, off: u64, len: u32) -> Vec<u8> {
    let mut v = vec![5];
    v.extend_from_slice(&id.to_be_bytes());
    push_str(&mut v, &handle.to_be_bytes());
    v.extend_from_slice(&off.to_be_bytes());
    v.extend_from_slice(&len.to_be_bytes());
    pkt(&v)
}
fn pkt_write(id: u32, handle: u32, off: u64, data: &[u8]) -> Vec<u8> {
    let mut v = vec![6];
    v.extend_from_slice(&id.to_be_bytes());
    push_str(&mut v, &handle.to_be_bytes());
    v.extend_from_slice(&off.to_be_bytes());
    push_str(&mut v, data);
    pkt(&v)
}
fn pkt_handle_only(kind: u8, id: u32, handle: u32) -> Vec<u8> {
    let mut v = vec![kind];
    v.extend_from_slice(&id.to_be_bytes());
    push_str(&mut v, &handle.to_be_bytes());
    pkt(&v)
}
fn pkt_rename(id: u32, from: &str, to: &str, posix: bool) -> Vec<u8> {
    let mut v = Vec::new();
    if posix {
        v.push(200);
        v.extend_from_slice(&id.to_be_bytes());
        push_str(&mut v, b"posix-rename@openssh.com");
    } else {
        v.push(18);
        v.extend_from_slice(&id.to_be_bytes());
    }
    push_str(&mut v, from.as_bytes());
    push_str(&mut v, to.as_bytes());
    pkt(&v)
}

fn parse_statuses(mut out: &[u8]) -> Vec<(u32, u32)> {
    let mut res = Vec::new();
    while out.len() >= 4 {
        let len = u32::from_be_bytes([out[0], out[1], out[2], out[3]]) as usize;
        let p = &out[4..4 + len];
        if p[0] == 101 && p.len() >= 9 {
            let id = u32::from_be_bytes([p[1], p[2], p[3], p[4]]);
            let code = u32::from_be_bytes([p[5], p[6], p[7], p[8]]);
            res.push((id, code));
        }
        out = &out[4 + len..];
    }
    res
}

fn det_rng(seed: u64) -> impl FnMut(&mut [u8]) {
    let mut s = seed | 1;
    move |buf: &mut [u8]| {
        for b in buf {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            *b = s as u8;
        }
    }
}

fn tmp_dir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("sexgate-perf-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

// ============================================================================
// 1. BIT-EXACT PARITY TESTS
// ============================================================================

#[test]
fn parity_clean_and_clean_join_bit_exact() {
    let cases = [
        "",
        "/",
        "//",
        "///",
        ".",
        "/.",
        "/./",
        "/a",
        "/a/",
        "/a/b/c",
        "/a/./b//c",
        "/a/b/.",
        "/a/..b",
        "/a/.hidden",
        "/a/...",
        "a",
        "a/b/c",
        "a/./b//c/",
        "..",
        "/..",
        "../a",
        "/a/..",
        "/a/../b",
        "a/b/../c",
        "/a/b\0c",
        "\0",
        "zima/backups/file.txt",
        "/zima/backups/big.bin",
        "/unicode/🚀/file",
    ];
    for p in cases {
        let expect = baseline_clean(p);
        assert_eq!(clean(p), expect, "clean({p:?}) mismatch");
        assert_eq!(clean_cow(p).map(Cow::into_owned), expect, "clean_cow({p:?}) mismatch");
        for base in ["/", "/zima/backups", "/a/b"] {
            let expect_join = if p.starts_with('/') {
                baseline_clean(p)
            } else {
                baseline_clean(&format!("{base}/{p}"))
            };
            assert_eq!(
                clean_join_cow(base, p).map(Cow::into_owned),
                expect_join,
                "clean_join_cow({base:?}, {p:?}) mismatch"
            );
        }
    }
    // Canonical paths borrow without heap allocation.
    assert!(matches!(clean_cow("/"), Some(Cow::Borrowed("/"))));
    assert!(matches!(
        clean_cow("/zima/backups/big.bin"),
        Some(Cow::Borrowed("/zima/backups/big.bin"))
    ));
    assert!(matches!(
        clean_join_cow("/zima/backups", "/zima/backups/big.bin"),
        Some(Cow::Borrowed("/zima/backups/big.bin"))
    ));
}

#[test]
fn parity_capset_allows_and_child_bit_exact() {
    let caps = CapSet::parse(&[
        "cap://sexfiles/zima/backups?ops=rw&exp=500".into(),
        "cap://sexfiles/zima/backups/sub?ops=cd".into(),
        "cap://sexfiles/pub?ops=r&exp=100".into(),
    ])
    .unwrap();

    let dirs = ["/", "/zima", "/zima/backups", "/zima/backups/sub", "/pub", "/secret"];
    let names = ["zima", "backups", "backups2", "sub", "sub2", "pub", "secret", "f.txt"];
    let ops = [
        Ops::NONE,
        Ops::R,
        Ops::W,
        Ops::C,
        Ops::D,
        Ops::R.union(Ops::W),
        Ops::W.union(Ops::C),
        Ops::W.union(Ops::D),
        Ops::R.union(Ops::W).union(Ops::C).union(Ops::D),
    ];

    for now in [0u64, 100, 101, 500, 501] {
        for &d in &dirs {
            for &op in &ops {
                assert_eq!(
                    caps.allows(d, op, now),
                    baseline_allows(&caps, d, op, now),
                    "allows({d}, {op:?}, {now})"
                );
            }
            assert_eq!(caps.ops_at(d, now), baseline_ops_at(&caps, d, now));
            assert_eq!(caps.leads_to_grant(d, now), baseline_leads_to_grant(&caps, d, now));
            for &n in &names {
                let full = baseline_join(d, n);
                for &op in &ops {
                    assert_eq!(
                        caps.allows_child(d, n, op, now),
                        baseline_allows(&caps, &full, op, now),
                        "allows_child({d}, {n}, {op:?}, {now})"
                    );
                }
                assert_eq!(
                    caps.leads_to_grant_child(d, n, now),
                    baseline_leads_to_grant(&caps, &full, now),
                    "leads_to_grant_child({d}, {n}, {now})"
                );
            }
        }
    }

    // Root grant case as well.
    let root_caps = CapSet::parse(&["cap://sexfiles/?ops=r".into()]).unwrap();
    for &d in &dirs {
        for &n in &names {
            let full = baseline_join(d, n);
            assert_eq!(
                root_caps.allows_child(d, n, Ops::R, 0),
                baseline_allows(&root_caps, &full, Ops::R, 0)
            );
            assert_eq!(
                root_caps.leads_to_grant_child(d, n, 0),
                baseline_leads_to_grant(&root_caps, &full, 0)
            );
        }
    }
}

#[test]
fn parity_pkru_exhaustive_all_valid_inputs() {
    assert_eq!(compute_pkru_for_domain(0, 0), Err(PkuArenaErr::ReservedKeyZero));
    for bad in 16..=255u8 {
        assert_eq!(compute_pkru_for_domain(bad, 0xFFFF), Err(PkuArenaErr::KeyOutOfRange));
    }
    for key in 1..=15u8 {
        for mask in 0..=u16::MAX {
            let got = compute_pkru_for_domain(key, mask);
            let expect = baseline_compute_pkru_for_domain(key, mask);
            assert_eq!(got, expect, "PKRU mismatch for key={key}, mask={mask:#06x}");
        }
    }
}

#[test]
fn parity_sftp_full_session_wire_bit_exact() {
    let caps = CapSet::parse(&[
        "cap://sexfiles/zima/backups?ops=rwcd".into(),
        "cap://sexfiles/pub?ops=r".into(),
    ])
    .unwrap();
    let now = 1_000u64;

    let mut stream = Vec::new();
    stream.extend_from_slice(&pkt_init());
    let mut id = 1u32;
    let mut next_id = || {
        let cur = id;
        id += 1;
        cur
    };

    // REALPATH (absolute, relative, unclean, climbing)
    for p in ["", ".", "old.txt", "/zima/backups/./old.txt", "../../etc/passwd"] {
        stream.extend_from_slice(&pkt_path(16, next_id(), p));
    }
    // STAT / LSTAT (granted, ancestor, denied, missing)
    for p in ["/zima/backups/big.bin", "/zima", "/secret/diary", "/zima/backups/missing"] {
        stream.extend_from_slice(&pkt_path(17, next_id(), p));
        stream.extend_from_slice(&pkt_path(7, next_id(), p));
    }
    // OPENDIR / READDIR above grant (handle 1) & inside grant with 250 files (handle 2)
    stream.extend_from_slice(&pkt_path(11, next_id(), "/"));
    stream.extend_from_slice(&pkt_handle_only(12, next_id(), 1)); // batch 1
    stream.extend_from_slice(&pkt_handle_only(12, next_id(), 1)); // EOF
    stream.extend_from_slice(&pkt_handle_only(8, next_id(), 1)); // FSTAT dir
    // Keep handle 1 open to test handle wraparound & collision!

    stream.extend_from_slice(&pkt_path(11, next_id(), "/zima/backups/many")); // handle 2
    for _ in 0..4 {
        stream.extend_from_slice(&pkt_handle_only(12, next_id(), 2)); // 100, 100, 50, EOF
    }
    stream.extend_from_slice(&pkt_handle_only(4, next_id(), 2)); // CLOSE

    // OPEN read (handle 3) + READ + FSTAT + CLOSE
    stream.extend_from_slice(&pkt_open(next_id(), "/zima/backups/big.bin", 1));
    stream.extend_from_slice(&pkt_handle_only(8, next_id(), 3)); // FSTAT read
    stream.extend_from_slice(&pkt_read(next_id(), 3, 0, 32768));
    stream.extend_from_slice(&pkt_read(next_id(), 3, 32768, 65536));
    stream.extend_from_slice(&pkt_read(next_id(), 3, 200_000, 4096)); // EOF
    stream.extend_from_slice(&pkt_handle_only(4, next_id(), 3));

    // OPEN write (handle 4) + out-of-order writes + in-order fill + FSTAT + CLOSE
    stream.extend_from_slice(&pkt_open(next_id(), "uploaded.bin", 0x02 | 0x08 | 0x10));
    stream.extend_from_slice(&pkt_write(next_id(), 4, 12, b"WORLD!"));
    stream.extend_from_slice(&pkt_write(next_id(), 4, 6, b"HELLO "));
    stream.extend_from_slice(&pkt_write(next_id(), 4, 0, b"012345"));
    stream.extend_from_slice(&pkt_handle_only(8, next_id(), 4)); // FSTAT write (size=18)
    stream.extend_from_slice(&pkt_handle_only(4, next_id(), 4)); // CLOSE commit

    // MKDIR, RENAME, EXTENDED posix-rename, SETSTAT, FSETSTAT, REMOVE, RMDIR, unknown ext
    stream.extend_from_slice(&pkt_path(14, next_id(), "fresh_dir"));
    stream.extend_from_slice(&pkt_rename(next_id(), "uploaded.bin", "renamed.bin", false));
    stream.extend_from_slice(&pkt_rename(next_id(), "renamed.bin", "old.txt", true));
    stream.extend_from_slice(&pkt_path(9, next_id(), "old.txt"));
    stream.extend_from_slice(&pkt_handle_only(10, next_id(), 1));
    stream.extend_from_slice(&pkt_path(13, next_id(), "old.txt"));
    stream.extend_from_slice(&pkt_path(15, next_id(), "fresh_dir"));
    // Unknown extended op
    let mut ext = vec![200u8];
    ext.extend_from_slice(&next_id().to_be_bytes());
    push_str(&mut ext, b"unknown-ext@example.com");
    stream.extend_from_slice(&pkt(&ext));

    // Open & close 70 handles while handle 1 remains pinned -> forces handle ID > 64 & slot wrap!
    for i in 0..70u32 {
        let expected_h = 5 + i;
        stream.extend_from_slice(&pkt_open(next_id(), "/zima/backups/big.bin", 1));
        stream.extend_from_slice(&pkt_read(next_id(), expected_h, (i as u64) * 64, 32));
        stream.extend_from_slice(&pkt_handle_only(4, next_id(), expected_h));
    }
    // Close pinned handle 1 at the end.
    stream.extend_from_slice(&pkt_handle_only(4, next_id(), 1));

    // Feed through BOTH BaselineSftp and optimized Sftp in irregular 13-byte chunks!
    let mut base_fs = MemFs::new_populated(250);
    let mut fast_fs = base_fs.clone();
    let mut base = baseline_sftp::BaselineSftp::new();
    let mut fast = Sftp::new();

    let mut base_wire = Vec::new();
    let mut fast_wire = Vec::new();

    for chunk in stream.chunks(13) {
        base.receive(chunk, &mut base_fs, &caps, now).unwrap();
        fast.receive(chunk, &mut fast_fs, &caps, now).unwrap();
        base_wire.extend_from_slice(&base.output());
        fast_wire.extend_from_slice(fast.output_slice());
        fast.clear_output();
    }

    base.close(&mut base_fs);
    fast.close(&mut fast_fs);

    assert_eq!(
        fast_wire, base_wire,
        "optimized Sftp wire bytes must be 100% bit-exact identical to BaselineSftp"
    );
    assert_eq!(fast_fs.nodes.len(), base_fs.nodes.len());
    assert!(fast_fs.uploads.is_empty() && base_fs.uploads.is_empty());
}

#[test]
fn parity_x9_ring_stage_and_terminal_roundtrip() {
    let dir = tmp_dir("x9_term");
    std::fs::create_dir_all(dir.join("assets")).unwrap();
    let payload = b"DIRECT_INTO_PKU_ARENA_PAYLOAD_0123456789";
    std::fs::write(dir.join("assets/file.bin"), payload).unwrap();

    let files: SharedFiles = Rc::new(RefCell::new(Box::new(StdFiles::new(&dir).unwrap())));
    let caps = Rc::new(CapSet::parse(&["cap://sexfiles/assets?ops=rwcd".into()]).unwrap());
    let clock: Clock = Rc::new(|| 1_000);

    // X9RingServer::stage_file_into_arena direct-into-arena read
    let srv = X9RingServer::new(files.clone(), caps.clone(), clock.clone(), 4).unwrap();
    let mut arena = PkuArena::new(4096, 4).unwrap();
    let h = srv
        .stage_file_into_arena("/share/assets/file.bin", 0, 256, &mut arena, 64)
        .unwrap();
    assert_eq!(arena.resolve_slice(&h, 4).unwrap(), payload);

    // Offset read
    let h2 = srv
        .stage_file_into_arena("/share/assets/file.bin", 7, 10, &mut arena, 256)
        .unwrap();
    assert_eq!(arena.resolve_slice(&h2, 4).unwrap(), &payload[7..17]);

    // Sealed arena refused cleanly
    arena.seal_read_only();
    assert_eq!(
        srv.stage_file_into_arena("/share/assets/file.bin", 0, 16, &mut arena, 0),
        Err(PkuArenaErr::ReadOnlyArena)
    );

    // Terminal greeting, command, CRLF, interrupt, exit
    let mut term = Terminal::new(CapHost::new(files, caps, clock), 80);
    let greet = String::from_utf8(term.greeting()).unwrap();
    assert!(greet.contains("/assets") && greet.ends_with("/assets > "));
    let (out, next) = term.receive(b"ls | get name\r");
    assert!(matches!(next, Next::Go));
    let out_s = String::from_utf8(out).unwrap();
    assert!(out_s.contains("file.bin") && out_s.contains("\r\n") && out_s.ends_with("/assets > "));
    let intr = String::from_utf8(term.interrupt()).unwrap();
    assert_eq!(intr, "^C\r\n/assets > ");
    let (_, next) = term.receive(b"exit\r");
    assert!(matches!(next, Next::Exit(0)));

    let _ = std::fs::remove_dir_all(&dir);
}

// ============================================================================
// 2. SECURITY & DOS CONFINEMENT TESTS
// ============================================================================

#[test]
fn security_path_traversal_cap_escalation_and_symlink_jail() {
    let dir = tmp_dir("sec_jail");
    let outside = tmp_dir("sec_outside");
    std::fs::create_dir_all(dir.join("zima/backups")).unwrap();
    std::fs::create_dir_all(dir.join("secret")).unwrap();
    std::fs::write(dir.join("zima/backups/ok.txt"), b"ok").unwrap();
    std::fs::write(dir.join("secret/key"), b"SECRET").unwrap();
    std::fs::write(outside.join("escape.txt"), b"ESCAPED").unwrap();

    #[cfg(unix)]
    {
        use std::os::unix::fs::symlink;
        let _ = symlink(outside.join("escape.txt"), dir.join("zima/backups/link_out"));
        let _ = symlink(&outside, dir.join("zima/backups/dir_out"));
    }

    let mut sf = StdFiles::new(&dir).unwrap();
    let ro_caps = CapSet::parse(&["cap://sexfiles/zima/backups?ops=r&exp=1000".into()]).unwrap();
    let wc_caps = CapSet::parse(&["cap://sexfiles/zima/backups?ops=wc&exp=1000".into()]).unwrap();

    // Symlink escape refused at StdFiles boundary even with valid cap.
    #[cfg(unix)]
    {
        assert_eq!(sf.stat("/zima/backups/link_out"), Err(FsErr::Denied));
        assert_eq!(sf.read("/zima/backups/link_out", 0, 64), Err(FsErr::Denied));
        assert_eq!(sf.read("/zima/backups/dir_out/escape.txt", 0, 64), Err(FsErr::Denied));
        assert_eq!(sf.upload_begin("/zima/backups/link_out"), Err(FsErr::Denied));
    }

    // SFTP path traversal & cap escalation
    let mut s = Sftp::new();
    s.receive(&pkt_init(), &mut sf, &ro_caps, 1_000).unwrap();
    let _ = s.output();

    // Path traversal -> BAD_MESSAGE (5)
    for evil in ["../../secret/key", "/zima/backups/../../secret/key", "/zima/backups/a\0b"] {
        s.receive(&pkt_open(10, evil, 1), &mut sf, &ro_caps, 1_000).unwrap();
        assert_eq!(parse_statuses(&s.output()), vec![(10, 5)], "traversal {evil:?}");
    }
    // Outside grant -> DENIED (3)
    s.receive(&pkt_open(11, "/secret/key", 1), &mut sf, &ro_caps, 1_000).unwrap();
    assert_eq!(parse_statuses(&s.output()), vec![(11, 3)]);

    // Read-only key cannot write, mkdir, remove, or rename
    s.receive(&pkt_open(12, "/zima/backups/new.txt", 0x02 | 0x08 | 0x10), &mut sf, &ro_caps, 1_000)
        .unwrap();
    assert_eq!(parse_statuses(&s.output()), vec![(12, 3)]);
    s.receive(&pkt_path(14, 13, "/zima/backups/d"), &mut sf, &ro_caps, 1_000).unwrap();
    assert_eq!(parse_statuses(&s.output()), vec![(13, 3)]);
    s.receive(&pkt_path(13, 14, "/zima/backups/ok.txt"), &mut sf, &ro_caps, 1_000).unwrap();
    assert_eq!(parse_statuses(&s.output()), vec![(14, 3)]);

    // Write+Create key WITHOUT Delete cannot overwrite existing file!
    s.receive(&pkt_open(15, "/zima/backups/ok.txt", 0x02 | 0x08 | 0x10), &mut sf, &wc_caps, 1_000)
        .unwrap();
    assert_eq!(parse_statuses(&s.output()), vec![(15, 3)]);

    // Expiry enforced on ALREADY-OPEN read handle on subsequent READ!
    s.receive(&pkt_open(16, "/zima/backups/ok.txt", 1), &mut sf, &ro_caps, 1_000).unwrap();
    let _ = s.output();
    s.receive(&pkt_read(17, 1, 0, 16), &mut sf, &ro_caps, 1_001).unwrap();
    assert_eq!(parse_statuses(&s.output()), vec![(17, 3)], "expired cap must deny open read handle");

    // PQ hybrid cap signature tamper & strict enforcement
    let issuer = Identity::from_seed(&[0x33; 64]);
    let mut rng = det_rng(0xDEAD_BEEF);
    let signed = sign_cap_token_pq("cap://sexfiles/zima/backups?ops=r", &issuer, &mut rng).unwrap();
    let trusted = [issuer.public().clone()];
    assert!(validate_hsig(&signed, &trusted).is_ok());
    let escalated = signed.replacen("ops=r", "ops=rwcd", 1);
    assert!(validate_hsig(&escalated, &trusted).is_err());
    assert!(CapSet::parse_with_policy(
        &["cap://sexfiles/zima/backups?ops=r".into()],
        CapPolicy::strict_pq(),
        CapEnforcementMode::Enforce,
        &trusted
    )
    .is_err());

    let _ = std::fs::remove_dir_all(&dir);
    let _ = std::fs::remove_dir_all(&outside);
}

#[test]
fn security_dos_guards_handles_early_cap_and_oversized_frames() {
    let caps = CapSet::parse(&["cap://sexfiles/zima/backups?ops=rwcd".into()]).unwrap();
    let mut fs = MemFs::new_populated(4);

    // 1. SFTP MAX_HANDLES (64): 65th handle rejected with FAILURE (4)
    let mut s = Sftp::new();
    s.receive(&pkt_init(), &mut fs, &caps, 0).unwrap();
    let _ = s.output();
    for i in 1..=64u32 {
        s.receive(&pkt_open(i, "/zima/backups/old.txt", 1), &mut fs, &caps, 0).unwrap();
        let out = s.output();
        assert_eq!(out[4], 102, "handle {i} should open");
    }
    s.receive(&pkt_open(65, "/zima/backups/old.txt", 1), &mut fs, &caps, 0).unwrap();
    assert_eq!(parse_statuses(&s.output()), vec![(65, 4)]);
    s.close(&mut fs);

    // 2. SFTP channel-wide MAX_EARLY (16 MiB) enforced across MULTIPLE write handles!
    let mut s = Sftp::new();
    s.receive(&pkt_init(), &mut fs, &caps, 0).unwrap();
    let _ = s.output();
    s.receive(&pkt_open(1, "/zima/backups/a.bin", 0x02 | 0x08 | 0x10), &mut fs, &caps, 0).unwrap();
    let _ = s.output(); // handle 1
    s.receive(&pkt_open(2, "/zima/backups/b.bin", 0x02 | 0x08 | 0x10), &mut fs, &caps, 0).unwrap();
    let _ = s.output(); // handle 2

    // Queue 8 MiB on handle 1 (64 * 128 KiB) + 8 MiB on handle 2 (64 * 128 KiB) = 16 MiB exact
    let chunk = vec![0xAAu8; 128 << 10];
    for i in 1..=64u64 {
        s.receive(&pkt_write(100 + i as u32, 1, i * (128 << 10), &chunk), &mut fs, &caps, 0)
            .unwrap();
        assert_eq!(parse_statuses(&s.output()), vec![(100 + i as u32, 0)]);
    }
    for i in 1..=64u64 {
        s.receive(&pkt_write(200 + i as u32, 2, i * (128 << 10), &chunk), &mut fs, &caps, 0)
            .unwrap();
        assert_eq!(parse_statuses(&s.output()), vec![(200 + i as u32, 0)]);
    }
    // One more 1-byte out-of-order chunk on handle 2 must fail (exceeds 16 MiB channel cap)!
    s.receive(&pkt_write(301, 2, 100_000_000, b"x"), &mut fs, &caps, 0).unwrap();
    assert_eq!(parse_statuses(&s.output()), vec![(301, 4)]);
    // Closing handle 1 frees its 8 MiB from the channel counter, allowing new handle 3!
    s.receive(&pkt_handle_only(4, 302, 1), &mut fs, &caps, 0).unwrap();
    assert_eq!(parse_statuses(&s.output()), vec![(302, 4)]); // had pending early -> aborted
    s.receive(&pkt_open(303, "/zima/backups/c.bin", 0x02 | 0x08 | 0x10), &mut fs, &caps, 0)
        .unwrap();
    let _ = s.output(); // handle 3
    s.receive(&pkt_write(304, 3, 1024, b"ok"), &mut fs, &caps, 0).unwrap();
    assert_eq!(parse_statuses(&s.output()), vec![(304, 0)]);
    s.close(&mut fs);

    // 3. Oversized packets rejected immediately on Sftp, X9Stream, and XshConnection
    let mut s = Sftp::new();
    assert!(s.receive(&((256u32 << 10) + 1).to_be_bytes(), &mut fs, &caps, 0).is_err());

    let shared: SharedFiles = Rc::new(RefCell::new(Box::new(MemFs::new_populated(0))));
    let pool = Rc::new(RefCell::new(X9SlabPool::new(MAX_RESPONSE, 2)));
    let mut x9 = X9Stream::new_with_slab_pool(shared.clone(), Rc::new(caps.clone()), Rc::new(|| 0), pool);
    assert!(x9.receive(&((MAX_REQUEST as u32) + 1).to_be_bytes()).is_err());

    // Disallowed X9 opcode (Attach) rejected cleanly
    let mut fbuf = [0u8; 256];
    let mut fw = FrameWriter::new(&mut fbuf, 1, 1, 0, 0).unwrap();
    fw.push_op(Opcode::Attach, 0, Status::Ok, &[0u8; 16]).unwrap();
    let flen = fw.finish().unwrap();
    assert!(x9.receive(&pkt(&fbuf[..flen])).is_err());

    // Oversized XshConnection Hello rejected
    let id = Arc::new(Identity::from_seed(&[0x11; 64]));
    let (keys, _) = parse_authorized("");
    let mut conn = XshConnection::new(id, Arc::new(keys), shared, Box::new(det_rng(9)), Rc::new(|| 0));
    assert!(conn.receive(&4097u32.to_be_bytes()).is_err());
    assert!(conn.closed());
}

// ============================================================================
// 3. BEFORE -> AFTER BENCHMARKS (run with `--release -- --nocapture`)
// ============================================================================

#[test]
fn bench_sexgate_before_vs_after() {
    let caps = CapSet::parse(&[
        "cap://sexfiles/zima/backups?ops=rwcd".into(),
        "cap://sexfiles/pub?ops=r&exp=5000".into(),
        "cap://sexfiles/archive/2026?ops=r".into(),
    ])
    .unwrap();
    let now = 1_000u64;

    // ------------------------------------------------------------------
    // Bench 1: SFTP 64-Handle Write + FSTAT + Direct Encoding
    // ------------------------------------------------------------------
    {
        let mut reqs = Vec::new();
        reqs.extend_from_slice(&pkt_init());
        let mut id = 1u32;
        for h in 1..=64u32 {
            reqs.extend_from_slice(&pkt_open(
                id,
                &format!("/zima/backups/w_{h}.bin"),
                0x02 | 0x08 | 0x10,
            ));
            id += 1;
        }
        let payload = [0x5Au8; 1024];
        let rounds = 40u64;
        for r in 0..rounds {
            for h in 1..=64u32 {
                reqs.extend_from_slice(&pkt_write(id, h, r * 1024, &payload));
                id += 1;
            }
        }
        for h in 1..=64u32 {
            reqs.extend_from_slice(&pkt_handle_only(4, id, h));
            id += 1;
        }
        let iters = 15usize;

        let t0 = Instant::now();
        let mut base_bytes = 0usize;
        for _ in 0..iters {
            let mut fs = MemFs::new_populated(0);
            let mut s = baseline_sftp::BaselineSftp::new();
            s.receive(black_box(&reqs), &mut fs, &caps, now).unwrap();
            base_bytes += black_box(s.output()).len();
        }
        let base_ns = t0.elapsed().as_nanos() as f64 / iters as f64;

        let t1 = Instant::now();
        let mut fast_bytes = 0usize;
        for _ in 0..iters {
            let mut fs = MemFs::new_populated(0);
            let mut s = Sftp::new();
            s.receive(black_box(&reqs), &mut fs, &caps, now).unwrap();
            fast_bytes += black_box(s.output_slice()).len();
            s.clear_output();
        }
        let fast_ns = t1.elapsed().as_nanos() as f64 / iters as f64;
        assert_eq!(fast_bytes, base_bytes);
        eprintln!(
            "[BENCH] SFTP 64-handle WRITE+CLOSE (2560 pkts): BEFORE={:.2} ms  AFTER={:.2} ms  speedup={:.2}x",
            base_ns / 1e6,
            fast_ns / 1e6,
            base_ns / fast_ns
        );
    }

    // ------------------------------------------------------------------
    // Bench 2: SFTP Steady-State Bulk READ (128x16K) + 256x(STAT+REALPATH)
    // ------------------------------------------------------------------
    {
        let mut reqs = Vec::new();
        let mut id = 10u32;
        for k in 0..128u64 {
            reqs.extend_from_slice(&pkt_read(id, 1, (k % 8) * 16384, 16384));
            id += 1;
        }
        for _ in 0..128 {
            reqs.extend_from_slice(&pkt_path(16, id, "/zima/backups/big.bin"));
            id += 1;
            reqs.extend_from_slice(&pkt_path(17, id, "/zima/backups/big.bin"));
            id += 1;
        }
        let mut setup = pkt_init();
        setup.extend_from_slice(&pkt_open(1, "/zima/backups/big.bin", 1)); // handle 1

        let iters = 80usize;
        let mut fs = MemFs::new_populated(250);

        let mut base = baseline_sftp::BaselineSftp::new();
        base.receive(&setup, &mut fs, &caps, now).unwrap();
        let _ = base.output();

        let mut fast = Sftp::new();
        fast.receive(&setup, &mut fs, &caps, now).unwrap();
        fast.clear_output();

        // Warmup
        base.receive(&reqs, &mut fs, &caps, now).unwrap();
        let _ = black_box(base.output());
        fast.receive(&reqs, &mut fs, &caps, now).unwrap();
        let _ = black_box(fast.output_slice());
        fast.clear_output();

        let t0 = Instant::now();
        let mut base_bytes = 0usize;
        for _ in 0..iters {
            base.receive(black_box(&reqs), &mut fs, &caps, now).unwrap();
            base_bytes += black_box(base.output()).len();
        }
        let base_ns = t0.elapsed().as_nanos() as f64 / iters as f64;

        let t1 = Instant::now();
        let mut fast_bytes = 0usize;
        for _ in 0..iters {
            fast.receive(black_box(&reqs), &mut fs, &caps, now).unwrap();
            fast_bytes += black_box(fast.output_slice()).len();
            fast.clear_output();
        }
        let fast_ns = t1.elapsed().as_nanos() as f64 / iters as f64;
        assert_eq!(fast_bytes, base_bytes);
        eprintln!(
            "[BENCH] SFTP READ(128x16K)+256x(STAT+REALPATH): BEFORE={:.3} ms  AFTER={:.3} ms  speedup={:.2}x",
            base_ns / 1e6,
            fast_ns / 1e6,
            base_ns / fast_ns
        );
    }

    // ------------------------------------------------------------------
    // Bench 2b: SFTP OPENDIR + READDIR (250 entries) + CLOSE + 512x(STAT+REALPATH)
    // ------------------------------------------------------------------
    {
        let mut init_and_reqs = pkt_init();
        let mut id = 1u32;
        init_and_reqs.extend_from_slice(&pkt_path(11, id, "/zima/backups/many")); // handle 1
        id += 1;
        for _ in 0..4 {
            init_and_reqs.extend_from_slice(&pkt_handle_only(12, id, 1));
            id += 1;
        }
        init_and_reqs.extend_from_slice(&pkt_handle_only(4, id, 1));
        id += 1;
        for _ in 0..256 {
            init_and_reqs.extend_from_slice(&pkt_path(16, id, "/zima/backups/big.bin"));
            id += 1;
            init_and_reqs.extend_from_slice(&pkt_path(17, id, "/zima/backups/big.bin"));
            id += 1;
        }
        let iters = 100usize;
        let mut fs = MemFs::new_populated(250);

        let t0 = Instant::now();
        let mut base_bytes = 0usize;
        for _ in 0..iters {
            let mut s = baseline_sftp::BaselineSftp::new();
            s.receive(black_box(&init_and_reqs), &mut fs, &caps, now).unwrap();
            base_bytes += black_box(s.output()).len();
        }
        let base_ns = t0.elapsed().as_nanos() as f64 / iters as f64;

        let t1 = Instant::now();
        let mut fast_bytes = 0usize;
        for _ in 0..iters {
            let mut s = Sftp::new();
            s.receive(black_box(&init_and_reqs), &mut fs, &caps, now).unwrap();
            fast_bytes += black_box(s.output_slice()).len();
        }
        let fast_ns = t1.elapsed().as_nanos() as f64 / iters as f64;
        assert_eq!(fast_bytes, base_bytes);
        eprintln!(
            "[BENCH] SFTP READDIR(250)+512x(STAT+REALPATH): BEFORE={:.3} ms  AFTER={:.3} ms  speedup={:.2}x",
            base_ns / 1e6,
            fast_ns / 1e6,
            base_ns / fast_ns
        );
    }

    // ------------------------------------------------------------------
    // Bench 3: Path-Jail Clean + Child Capability Check
    // ------------------------------------------------------------------
    {
        let paths = [
            "/zima/backups/photos/2026/img_0001.jpg",
            "/zima/backups/docs/report.pdf",
            "/pub/readme.txt",
            "/archive/2026/log.bin",
            "/secret/private/vault",
        ];
        let iters = 20_000usize;

        let t0 = Instant::now();
        let mut acc0 = 0usize;
        for _ in 0..iters {
            for &p in &paths {
                let c = baseline_clean(black_box(p)).unwrap();
                acc0 += usize::from(baseline_allows(&caps, &c, Ops::R, now));
                let child = baseline_join("/zima", "backups");
                acc0 += usize::from(baseline_leads_to_grant(&caps, &child, now));
            }
        }
        let base_ns = t0.elapsed().as_nanos() as f64;

        let t1 = Instant::now();
        let mut acc1 = 0usize;
        for _ in 0..iters {
            for &p in &paths {
                let c = clean_cow(black_box(p)).unwrap();
                acc1 += usize::from(caps.allows(&c, Ops::R, now));
                acc1 += usize::from(caps.leads_to_grant_child("/zima", "backups", now));
            }
        }
        let fast_ns = t1.elapsed().as_nanos() as f64;
        assert_eq!(acc0, acc1);
        eprintln!(
            "[BENCH] Path-Jail clean_cow + child cap check (100K ops): BEFORE={:.2} ms  AFTER={:.2} ms  speedup={:.2}x",
            base_ns / 1e6,
            fast_ns / 1e6,
            base_ns / fast_ns
        );
    }

    // ------------------------------------------------------------------
    // Bench 4: CapFiles::at X9 Path Resolution
    // ------------------------------------------------------------------
    {
        let x9_paths = [
            "/share/zima/backups/big.bin",
            "/share/zima/backups/many/item_0042.dat",
            "/share/pub/readme",
            "/share",
        ];
        let iters = 25_000usize;

        let t0 = Instant::now();
        let mut len0 = 0usize;
        for _ in 0..iters {
            for &p in &x9_paths {
                len0 += baseline_capfiles_at(black_box(p)).unwrap().len();
            }
        }
        let base_ns = t0.elapsed().as_nanos() as f64;

        let t1 = Instant::now();
        let mut len1 = 0usize;
        for _ in 0..iters {
            for &p in &x9_paths {
                len1 += fast_capfiles_at(black_box(p)).unwrap().len();
            }
        }
        let fast_ns = t1.elapsed().as_nanos() as f64;
        assert_eq!(len0, len1);
        eprintln!(
            "[BENCH] CapFiles::at X9 path validation (100K ops): BEFORE={:.2} ms  AFTER={:.2} ms  speedup={:.2}x",
            base_ns / 1e6,
            fast_ns / 1e6,
            base_ns / fast_ns
        );
    }

    // ------------------------------------------------------------------
    // Bench 5: PKRU Domain Computation (Morton-scatter vs 16-iter loop)
    // ------------------------------------------------------------------
    {
        let iters = 500_000u32;
        let t0 = Instant::now();
        let mut sum0 = 0u64;
        for i in 0..iters {
            let key = ((i % 15) + 1) as u8;
            let mask = (i as u16).wrapping_mul(0x9E37);
            sum0 = sum0.wrapping_add(u64::from(
                baseline_compute_pkru_for_domain(black_box(key), black_box(mask)).unwrap(),
            ));
        }
        let base_ns = t0.elapsed().as_nanos() as f64;

        let t1 = Instant::now();
        let mut sum1 = 0u64;
        for i in 0..iters {
            let key = ((i % 15) + 1) as u8;
            let mask = (i as u16).wrapping_mul(0x9E37);
            sum1 = sum1.wrapping_add(u64::from(
                compute_pkru_for_domain(black_box(key), black_box(mask)).unwrap(),
            ));
        }
        let fast_ns = t1.elapsed().as_nanos() as f64;
        assert_eq!(sum0, sum1);
        eprintln!(
            "[BENCH] compute_pkru_for_domain (500K ops): BEFORE={:.2} ms  AFTER={:.2} ms  speedup={:.2}x",
            base_ns / 1e6,
            fast_ns / 1e6,
            base_ns / fast_ns
        );
    }

    // ------------------------------------------------------------------
    // Bench 6: PQ Hybrid Signature Hex Decode (4691 B = 9382 hex chars)
    // ------------------------------------------------------------------
    {
        let hex: String = (0..4691usize).map(|i| format!("{:02x}", i & 0xFF)).collect();
        let iters = 1_000usize;

        let t0 = Instant::now();
        let mut s0 = 0usize;
        for _ in 0..iters {
            s0 += black_box(baseline_decode_hex(black_box(&hex)).unwrap()).len();
        }
        let base_ns = t0.elapsed().as_nanos() as f64;

        let t1 = Instant::now();
        let mut s1 = 0usize;
        for _ in 0..iters {
            s1 += black_box(fast_decode_hex(black_box(&hex)).unwrap()).len();
        }
        let fast_ns = t1.elapsed().as_nanos() as f64;
        assert_eq!(s0, s1);
        eprintln!(
            "[BENCH] PQ hsig hex decode (1000 x 9382 chars): BEFORE={:.2} ms  AFTER={:.2} ms  speedup={:.2}x",
            base_ns / 1e6,
            fast_ns / 1e6,
            base_ns / fast_ns
        );
    }

    // Sanity check FrameView import used in tests
    let mut fbuf = [0u8; 128];
    let mut fw = FrameWriter::new(&mut fbuf, 1, 1, 0, 0).unwrap();
    fw.push_op(Opcode::Stat, 0, Status::Ok, &[]).unwrap();
    let n = fw.finish().unwrap();
    assert_eq!(FrameView::parse_and_validate(&fbuf[..n]).unwrap().header.seq, 1);
}
