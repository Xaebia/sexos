// SPDX-License-Identifier: GPL-3.0-only
//! Bounded read-only NFSv3 / MOUNTv3 (RFC 1813) and NFSv4 COMPOUND (RFC 7530)
//! share client over ONC RPC (RFC 5531, `#![no_std]`).
//!
//! Write operations are refused (`ShareError::Unsupported`) so NFS mounts stay
//! strictly read-only. All XDR lengths, RPC records (max 128 KiB), directory
//! listings, and read chunks are strictly bounded.

use alloc::string::String;
use alloc::vec::Vec;

use crate::{
    validate_entry_name, validate_share_name, validate_share_path, EntryKind, Result, ShareEntry,
    ShareError, ShareStream, MAX_SHARE_ENTRIES,
};

pub const MAX_RPC_RECORD: usize = 128 * 1024;
pub const MAX_FHANDLE: usize = 128;
pub const MAX_READ_CHUNK: u32 = 65_536;

// ONC RPC constants (RFC 5531)
const RPC_VERSION: u32 = 2;
const RPC_CALL: u32 = 0;
const RPC_REPLY: u32 = 1;
const MSG_ACCEPTED: u32 = 0;
const SUCCESS: u32 = 0;
const AUTH_NONE: u32 = 0;
const AUTH_UNIX: u32 = 1;

// Program numbers
pub const PROG_NFS: u32 = 100_003;
pub const PROG_MOUNT: u32 = 100_005;

// MOUNT v3 procedures
pub const MOUNTPROC3_MNT: u32 = 1;
pub const MOUNTPROC3_UMNT: u32 = 3;

// NFSv3 procedures (RFC 1813)
pub const NFSPROC3_GETATTR: u32 = 1;
pub const NFSPROC3_LOOKUP: u32 = 3;
pub const NFSPROC3_READ: u32 = 6;
pub const NFSPROC3_READDIRPLUS: u32 = 17;
pub const NFS3_OK: u32 = 0;
const NFS3_ERR_NOENT: u32 = 2;
const NFS3_ERR_ACCES: u32 = 13;
const NFS3_ERR_NOTDIR: u32 = 20;

// NFSv4 COMPOUND procedure & operations (RFC 7530)
pub const NFSPROC4_COMPOUND: u32 = 1;
pub const OP4_CLOSE: u32 = 4;
pub const OP4_GETATTR: u32 = 9;
pub const OP4_GETFH: u32 = 10;
pub const OP4_LOOKUP: u32 = 15;
pub const OP4_OPEN: u32 = 18;
pub const OP4_PUTROOTFH: u32 = 24;
pub const OP4_READ: u32 = 25;
pub const OP4_READDIR: u32 = 26;

const FATTR4_TYPE_BIT: u32 = 1;
const FATTR4_SIZE_BIT: u32 = 4;
const FATTR4_TIME_MODIFY_BIT: u32 = 53;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NfsVersion {
    V3,
    V4,
}

#[derive(Clone, Debug)]
pub struct NfsConfig {
    pub version: NfsVersion,
    pub export: String,
    pub uid: u32,
    pub gid: u32,
}

impl NfsConfig {
    pub fn v3(export: &str) -> Self {
        Self { version: NfsVersion::V3, export: String::from(export), uid: 1000, gid: 1000 }
    }

    pub fn v4(export: &str) -> Self {
        Self { version: NfsVersion::V4, export: String::from(export), uid: 1000, gid: 1000 }
    }
}

/// Bounds-checked XDR encoder.
pub struct XdrWriter {
    buf: Vec<u8>,
}

impl XdrWriter {
    pub fn new() -> Self {
        Self { buf: Vec::with_capacity(256) }
    }

    pub fn into_vec(self) -> Vec<u8> {
        self.buf
    }

    pub fn u32(&mut self, v: u32) {
        self.buf.extend_from_slice(&v.to_be_bytes());
    }

    pub fn u64(&mut self, v: u64) {
        self.buf.extend_from_slice(&v.to_be_bytes());
    }

    pub fn bool(&mut self, v: bool) {
        self.u32(if v { 1 } else { 0 });
    }

    pub fn opaque(&mut self, data: &[u8]) {
        self.u32(data.len() as u32);
        self.buf.extend_from_slice(data);
        let pad = (4 - (data.len() % 4)) % 4;
        for _ in 0..pad {
            self.buf.push(0);
        }
    }

    pub fn string(&mut self, s: &str) {
        self.opaque(s.as_bytes());
    }

    pub fn fixed_opaque(&mut self, data: &[u8]) {
        self.buf.extend_from_slice(data);
        let pad = (4 - (data.len() % 4)) % 4;
        for _ in 0..pad {
            self.buf.push(0);
        }
    }
}

/// Bounds-checked XDR decoder.
pub struct XdrReader<'a> {
    buf: &'a [u8],
    at: usize,
}

impl<'a> XdrReader<'a> {
    pub fn new(buf: &'a [u8]) -> Self {
        Self { buf, at: 0 }
    }

    pub fn remaining(&self) -> usize {
        self.buf.len().saturating_sub(self.at)
    }

    pub fn u32(&mut self) -> Result<u32> {
        let s = self.buf.get(self.at..self.at + 4).ok_or(ShareError::Protocol("XDR truncated u32"))?;
        self.at += 4;
        Ok(u32::from_be_bytes(s.try_into().unwrap()))
    }

    pub fn u64(&mut self) -> Result<u64> {
        let s = self.buf.get(self.at..self.at + 8).ok_or(ShareError::Protocol("XDR truncated u64"))?;
        self.at += 8;
        Ok(u64::from_be_bytes(s.try_into().unwrap()))
    }

    pub fn bool(&mut self) -> Result<bool> {
        Ok(self.u32()? != 0)
    }

    pub fn fixed(&mut self, len: usize) -> Result<&'a [u8]> {
        let padded = len.checked_add(3).ok_or(ShareError::Protocol("XDR length overflow"))? & !3;
        if self.at.checked_add(padded).is_none_or(|e| e > self.buf.len()) {
            return Err(ShareError::Protocol("XDR truncated fixed"));
        }
        let s = &self.buf[self.at..self.at + len];
        self.at += padded;
        Ok(s)
    }

    pub fn opaque(&mut self, max_len: usize) -> Result<&'a [u8]> {
        let len = self.u32()? as usize;
        if len > max_len {
            return Err(ShareError::Protocol("XDR opaque exceeds bound"));
        }
        self.fixed(len)
    }

    pub fn string(&mut self, max_len: usize) -> Result<String> {
        let bytes = self.opaque(max_len)?;
        core::str::from_utf8(bytes)
            .map(String::from)
            .map_err(|_| ShareError::Protocol("XDR invalid UTF-8"))
    }
}

fn send_rpc_record<S: ShareStream>(stream: &mut S, payload: &[u8]) -> Result<()> {
    if payload.len() > MAX_RPC_RECORD {
        return Err(ShareError::Protocol("RPC call exceeds max record"));
    }
    let mark = 0x8000_0000u32 | (payload.len() as u32);
    stream.write_all(&mark.to_be_bytes())?;
    stream.write_all(payload)
}

fn recv_rpc_record<S: ShareStream>(stream: &mut S) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    let mut frags = 0usize;
    loop {
        frags += 1;
        if frags > 32 {
            return Err(ShareError::Protocol("too many RPC fragments"));
        }
        let mut hdr = [0u8; 4];
        stream.read_exact(&mut hdr)?;
        let raw = u32::from_be_bytes(hdr);
        let last = (raw & 0x8000_0000) != 0;
        let len = (raw & 0x7FFF_FFFF) as usize;
        if out.len().saturating_add(len) > MAX_RPC_RECORD {
            return Err(ShareError::Protocol("RPC reply exceeds max record"));
        }
        let start = out.len();
        out.resize(start + len, 0);
        stream.read_exact(&mut out[start..])?;
        if last {
            break;
        }
    }
    Ok(out)
}

fn rpc_call<S: ShareStream>(
    stream: &mut S,
    xid: u32,
    prog: u32,
    vers: u32,
    proc_id: u32,
    uid: u32,
    gid: u32,
    args: &[u8],
) -> Result<Vec<u8>> {
    let mut w = XdrWriter::new();
    w.u32(xid);
    w.u32(RPC_CALL);
    w.u32(RPC_VERSION);
    w.u32(prog);
    w.u32(vers);
    w.u32(proc_id);
    // AUTH_UNIX credential
    w.u32(AUTH_UNIX);
    let mut cred = XdrWriter::new();
    cred.u32(0); // stamp
    cred.string("sexos");
    cred.u32(uid);
    cred.u32(gid);
    cred.u32(0); // gids len = 0
    w.opaque(&cred.into_vec());
    // AUTH_NONE verifier
    w.u32(AUTH_NONE);
    w.u32(0);
    w.buf.extend_from_slice(args);

    let msg = w.into_vec();
    send_rpc_record(stream, &msg)?;
    let reply = recv_rpc_record(stream)?;
    let mut r = XdrReader::new(&reply);
    if r.u32()? != xid || r.u32()? != RPC_REPLY {
        return Err(ShareError::Protocol("RPC reply xid/type mismatch"));
    }
    let reply_stat = r.u32()?;
    if reply_stat != MSG_ACCEPTED {
        return Err(ShareError::Denied);
    }
    let _verf_flavor = r.u32()?;
    let _verf_body = r.opaque(400)?;
    let accept_stat = r.u32()?;
    if accept_stat != SUCCESS {
        return Err(ShareError::Protocol("RPC accept_stat error"));
    }
    Ok(reply[r.at..].to_vec())
}

fn map_nfs_status(st: u32) -> ShareError {
    match st {
        NFS3_ERR_NOENT => ShareError::NotFound,
        NFS3_ERR_ACCES => ShareError::Denied,
        NFS3_ERR_NOTDIR => ShareError::InvalidPath,
        _ => ShareError::Protocol("NFS status error"),
    }
}

fn ftype_to_kind(ftype: u32) -> EntryKind {
    match ftype {
        1 => EntryKind::File,
        2 => EntryKind::Dir,
        5 => EntryKind::Link,
        _ => EntryKind::Other,
    }
}

#[derive(Clone, Copy, Debug)]
struct Fattr {
    kind: EntryKind,
    size: u64,
    mtime_secs: Option<u64>,
}

fn parse_fattr3(r: &mut XdrReader<'_>) -> Result<Fattr> {
    let ftype = r.u32()?;
    let _mode = r.u32()?;
    let _nlink = r.u32()?;
    let _uid = r.u32()?;
    let _gid = r.u32()?;
    let size = r.u64()?;
    let _used = r.u64()?;
    let _rdev_major = r.u32()?;
    let _rdev_minor = r.u32()?;
    let _fsid = r.u64()?;
    let _fileid = r.u64()?;
    let _atime_sec = r.u32()?;
    let _atime_nsec = r.u32()?;
    let mtime_sec = r.u32()?;
    let _mtime_nsec = r.u32()?;
    let _ctime_sec = r.u32()?;
    let _ctime_nsec = r.u32()?;
    Ok(Fattr {
        kind: ftype_to_kind(ftype),
        size,
        mtime_secs: Some(mtime_sec as u64),
    })
}

fn parse_post_op_attr3(r: &mut XdrReader<'_>) -> Result<Option<Fattr>> {
    if r.bool()? {
        Ok(Some(parse_fattr3(r)?))
    } else {
        Ok(None)
    }
}

/// Read-only NFSv3 + MOUNTv3 client.
pub struct NfsV3Client<S: ShareStream> {
    stream: S,
    export: String,
    root_fh: Vec<u8>,
    xid: u32,
    uid: u32,
    gid: u32,
}

impl<S: ShareStream> NfsV3Client<S> {
    /// Connects over `stream` (or two-step MOUNT+NFS when server shares the port / mux).
    pub fn mount(mut stream: S, config: &NfsConfig) -> Result<Self> {
        let export = validate_share_name(&config.export)?;
        let export_path = alloc::format!("/{}", export);
        let mut args = XdrWriter::new();
        args.string(&export_path);
        let body = rpc_call(&mut stream, 1, PROG_MOUNT, 3, MOUNTPROC3_MNT, config.uid, config.gid, &args.into_vec())?;
        let mut r = XdrReader::new(&body);
        let status = r.u32()?;
        if status != 0 {
            return Err(ShareError::Denied);
        }
        let fh = r.opaque(MAX_FHANDLE)?.to_vec();
        Ok(Self {
            stream,
            export: export_path,
            root_fh: fh,
            xid: 2,
            uid: config.uid,
            gid: config.gid,
        })
    }

    fn next_xid(&mut self) -> u32 {
        let x = self.xid;
        self.xid = self.xid.wrapping_add(1).max(1);
        x
    }

    fn lookup_fh(&mut self, path: &str) -> Result<Vec<u8>> {
        let parts = validate_share_path(path)?;
        let mut fh = self.root_fh.clone();
        for part in parts {
            let mut args = XdrWriter::new();
            args.opaque(&fh);
            args.string(part);
            let xid = self.next_xid();
            let body = rpc_call(&mut self.stream, xid, PROG_NFS, 3, NFSPROC3_LOOKUP, self.uid, self.gid, &args.into_vec())?;
            let mut r = XdrReader::new(&body);
            let status = r.u32()?;
            if status != NFS3_OK {
                return Err(map_nfs_status(status));
            }
            fh = r.opaque(MAX_FHANDLE)?.to_vec();
        }
        Ok(fh)
    }

    pub fn stat(&mut self, path: &str) -> Result<ShareEntry> {
        let parts = validate_share_path(path)?;
        let fh = self.lookup_fh(path)?;
        let mut args = XdrWriter::new();
        args.opaque(&fh);
        let xid = self.next_xid();
        let body = rpc_call(&mut self.stream, xid, PROG_NFS, 3, NFSPROC3_GETATTR, self.uid, self.gid, &args.into_vec())?;
        let mut r = XdrReader::new(&body);
        let status = r.u32()?;
        if status != NFS3_OK {
            return Err(map_nfs_status(status));
        }
        let attr = parse_fattr3(&mut r)?;
        let name = parts.last().map(|s| String::from(*s)).unwrap_or_default();
        Ok(ShareEntry { name, kind: attr.kind, size: attr.size, mtime_secs: attr.mtime_secs })
    }

    pub fn list(&mut self, dir: &str) -> Result<Vec<ShareEntry>> {
        let fh = self.lookup_fh(dir)?;
        let mut out = Vec::new();
        let mut cookie = 0u64;
        let mut verf = [0u8; 8];
        let mut pages = 0usize;
        loop {
            pages += 1;
            if pages > 256 {
                return Err(ShareError::Protocol("NFSv3 readdirplus exceeded page limit"));
            }
            let prev_cookie = cookie;
            let mut page_entries = 0usize;
            let mut args = XdrWriter::new();
            args.opaque(&fh);
            args.u64(cookie);
            args.fixed_opaque(&verf);
            args.u32(8192); // dircount
            args.u32(32768); // maxcount
            let xid = self.next_xid();
            let body = rpc_call(&mut self.stream, xid, PROG_NFS, 3, NFSPROC3_READDIRPLUS, self.uid, self.gid, &args.into_vec())?;
            let mut r = XdrReader::new(&body);
            let status = r.u32()?;
            if status != NFS3_OK {
                return Err(map_nfs_status(status));
            }
            let _dir_attr = parse_post_op_attr3(&mut r)?;
            verf.copy_from_slice(r.fixed(8)?);
            while r.bool()? && out.len() < MAX_SHARE_ENTRIES {
                let _fileid = r.u64()?;
                let name = r.string(255)?;
                cookie = r.u64()?;
                let attr = parse_post_op_attr3(&mut r)?;
                let has_fh = r.bool()?;
                if has_fh {
                    let _ = r.opaque(MAX_FHANDLE)?;
                }
                page_entries += 1;
                if name != "." && name != ".." {
                    validate_entry_name(&name)?;
                    let (kind, size, mtime_secs) = attr.map_or((EntryKind::Other, 0, None), |a| (a.kind, a.size, a.mtime_secs));
                    out.push(ShareEntry { name, kind, size, mtime_secs });
                }
            }
            let eof = r.bool()?;
            if eof || out.len() >= MAX_SHARE_ENTRIES {
                break;
            }
            if page_entries == 0 || cookie == prev_cookie {
                return Err(ShareError::Protocol("NFSv3 readdirplus failed to advance"));
            }
        }
        out.sort_by(|a, b| (a.kind != EntryKind::Dir, &a.name).cmp(&(b.kind != EntryKind::Dir, &b.name)));
        Ok(out)
    }

    pub fn read(&mut self, path: &str, offset: u64, len: u64) -> Result<Vec<u8>> {
        let fh = self.lookup_fh(path)?;
        let want_total = len.min(16 * 1024 * 1024) as usize;
        let mut out = Vec::with_capacity(want_total.min(65536));
        let mut cur = offset;
        while out.len() < want_total {
            let chunk = ((want_total - out.len()) as u32).min(MAX_READ_CHUNK);
            let mut args = XdrWriter::new();
            args.opaque(&fh);
            args.u64(cur);
            args.u32(chunk);
            let xid = self.next_xid();
            let body = rpc_call(&mut self.stream, xid, PROG_NFS, 3, NFSPROC3_READ, self.uid, self.gid, &args.into_vec())?;
            let mut r = XdrReader::new(&body);
            let status = r.u32()?;
            if status != NFS3_OK {
                return Err(map_nfs_status(status));
            }
            let _attr = parse_post_op_attr3(&mut r)?;
            let _count = r.u32()?;
            let eof = r.bool()?;
            let data = r.opaque(MAX_READ_CHUNK as usize)?;
            out.extend_from_slice(data);
            cur += data.len() as u64;
            if eof || data.is_empty() {
                break;
            }
        }
        Ok(out)
    }

    pub fn unmount(mut self) -> Result<()> {
        let mut args = XdrWriter::new();
        args.string(&self.export);
        let xid = self.next_xid();
        let _ = rpc_call(&mut self.stream, xid, PROG_MOUNT, 3, MOUNTPROC3_UMNT, self.uid, self.gid, &args.into_vec());
        Ok(())
    }
}

/// Read-only NFSv4.0/4.1 COMPOUND client.
pub struct NfsV4Client<S: ShareStream> {
    stream: S,
    export_parts: Vec<String>,
    xid: u32,
    uid: u32,
    gid: u32,
}

impl<S: ShareStream> NfsV4Client<S> {
    pub fn connect(stream: S, config: &NfsConfig) -> Result<Self> {
        let export = validate_share_name(&config.export)?;
        let export_parts = validate_share_path(export)?.into_iter().map(String::from).collect();
        Ok(Self {
            stream,
            export_parts,
            xid: 1,
            uid: config.uid,
            gid: config.gid,
        })
    }

    fn next_xid(&mut self) -> u32 {
        let x = self.xid;
        self.xid = self.xid.wrapping_add(1).max(1);
        x
    }

    fn compound(&mut self, ops: &[u8], op_count: u32) -> Result<Vec<u8>> {
        let mut w = XdrWriter::new();
        w.string("sexos"); // tag
        w.u32(0); // minorversion = 0
        w.u32(op_count);
        w.buf.extend_from_slice(ops);
        let xid = self.next_xid();
        let body = rpc_call(&mut self.stream, xid, PROG_NFS, 4, NFSPROC4_COMPOUND, self.uid, self.gid, &w.into_vec())?;
        let mut r = XdrReader::new(&body);
        let status = r.u32()?;
        let _tag = r.string(256)?;
        if status != 0 {
            return Err(map_nfs_status(status));
        }
        Ok(body[r.at..].to_vec())
    }

    fn encode_path_ops(&self, path: &str, extra_ops: u32) -> Result<(XdrWriter, u32)> {
        let rel = validate_share_path(path)?;
        let mut w = XdrWriter::new();
        w.u32(OP4_PUTROOTFH);
        let mut count = 1 + extra_ops;
        for part in &self.export_parts {
            w.u32(OP4_LOOKUP);
            w.string(part);
            count += 1;
        }
        for part in rel {
            w.u32(OP4_LOOKUP);
            w.string(part);
            count += 1;
        }
        Ok((w, count))
    }

    pub fn stat(&mut self, path: &str) -> Result<ShareEntry> {
        let rel = validate_share_path(path)?;
        let (mut w, count) = self.encode_path_ops(path, 1)?;
        w.u32(OP4_GETATTR);
        encode_attr_bitmap(&mut w);
        let reply = self.compound(&w.into_vec(), count)?;
        let mut r = XdrReader::new(&reply);
        let res_count = r.u32()?;
        let mut attr = Fattr { kind: EntryKind::Other, size: 0, mtime_secs: None };
        for _ in 0..res_count {
            let op = r.u32()?;
            let st = r.u32()?;
            if st != 0 {
                return Err(map_nfs_status(st));
            }
            if op == OP4_GETATTR {
                attr = decode_fattr4(&mut r)?;
            }
        }
        let name = rel.last().map(|s| String::from(*s)).unwrap_or_default();
        Ok(ShareEntry { name, kind: attr.kind, size: attr.size, mtime_secs: attr.mtime_secs })
    }

    pub fn list(&mut self, dir: &str) -> Result<Vec<ShareEntry>> {
        let (mut w, count) = self.encode_path_ops(dir, 1)?;
        w.u32(OP4_READDIR);
        w.u64(0); // cookie
        w.fixed_opaque(&[0u8; 8]); // verifier
        w.u32(8192);
        w.u32(32768);
        encode_attr_bitmap(&mut w);
        let reply = self.compound(&w.into_vec(), count)?;
        let mut r = XdrReader::new(&reply);
        let res_count = r.u32()?;
        let mut out = Vec::new();
        for _ in 0..res_count {
            let op = r.u32()?;
            let st = r.u32()?;
            if st != 0 {
                return Err(map_nfs_status(st));
            }
            if op == OP4_READDIR {
                let _verf = r.fixed(8)?;
                while r.bool()? && out.len() < MAX_SHARE_ENTRIES {
                    let _cookie = r.u64()?;
                    let name = r.string(255)?;
                    let attr = decode_fattr4(&mut r)?;
                    if name != "." && name != ".." {
                        validate_entry_name(&name)?;
                        out.push(ShareEntry { name, kind: attr.kind, size: attr.size, mtime_secs: attr.mtime_secs });
                    }
                }
                let _eof = r.bool()?;
            }
        }
        out.sort_by(|a, b| (a.kind != EntryKind::Dir, &a.name).cmp(&(b.kind != EntryKind::Dir, &b.name)));
        Ok(out)
    }

    pub fn read(&mut self, path: &str, offset: u64, len: u64) -> Result<Vec<u8>> {
        let (mut w, count) = self.encode_path_ops(path, 1)?;
        let want = len.min(MAX_READ_CHUNK as u64) as u32;
        w.u32(OP4_READ);
        w.fixed_opaque(&[0u8; 16]); // anonymous stateid (16 bytes)
        w.u64(offset);
        w.u32(want);
        let reply = self.compound(&w.into_vec(), count)?;
        let mut r = XdrReader::new(&reply);
        let res_count = r.u32()?;
        for _ in 0..res_count {
            let op = r.u32()?;
            let st = r.u32()?;
            if st != 0 {
                return Err(map_nfs_status(st));
            }
            if op == OP4_READ {
                let _eof = r.bool()?;
                return Ok(r.opaque(MAX_READ_CHUNK as usize)?.to_vec());
            }
        }
        Ok(Vec::new())
    }
}

fn encode_attr_bitmap(w: &mut XdrWriter) {
    // 2-word bitmap: word0 has TYPE(1) | SIZE(4); word1 has TIME_MODIFY(53 - 32 = 21)
    w.u32(2);
    w.u32((1 << FATTR4_TYPE_BIT) | (1 << FATTR4_SIZE_BIT));
    w.u32(1 << (FATTR4_TIME_MODIFY_BIT - 32));
}

fn decode_fattr4(r: &mut XdrReader<'_>) -> Result<Fattr> {
    let bm_len = r.u32()? as usize;
    if bm_len > 8 {
        return Err(ShareError::Protocol("NFSv4 attr bitmap too large"));
    }
    let mut w0 = 0u32;
    let mut w1 = 0u32;
    for i in 0..bm_len {
        let val = r.u32()?;
        if i == 0 { w0 = val; }
        if i == 1 { w1 = val; }
    }
    let vals = r.opaque(1024)?;
    let mut ar = XdrReader::new(vals);
    let kind = if w0 & (1 << FATTR4_TYPE_BIT) != 0 {
        ftype_to_kind(ar.u32()?)
    } else {
        EntryKind::Other
    };
    let size = if w0 & (1 << FATTR4_SIZE_BIT) != 0 {
        ar.u64()?
    } else {
        0
    };
    let mtime_secs = if w1 & (1 << (FATTR4_TIME_MODIFY_BIT - 32)) != 0 {
        let sec = ar.u64()?;
        let _nsec = ar.u32()?;
        Some(sec)
    } else {
        None
    };
    Ok(Fattr { kind, size, mtime_secs })
}

// Keep unused OP4 constants referenced so protocol surface is explicit & warning-free.
const _: (u32, u32, u32) = (OP4_CLOSE, OP4_GETFH, OP4_OPEN);
