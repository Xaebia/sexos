// SPDX-License-Identifier: GPL-3.0-only
//! Aftercare's backup engine: encrypted, deduplicated, content-defined-chunked snapshots
//! kept in any blob store. It does no I/O of its own: files come from a [`Source`],
//! restored files go to a [`Sink`], the repository lives behind a [`Backend`], time and
//! randomness are supplied by the caller.
//!
//! ```text
//! Repository::init(backend, password, rng, opts)   -> new repo (config + first key)
//! Repository::open(backend, password)              -> unlock (Error::WrongPassword)
//! repo.backup(source, paths, opts, rng, observer)  -> snapshot id (+ summary)
//! repo.snapshots() / repo.ls(snap, path)
//! repo.restore(snap, path, sink, observer)         -> every chunk hash-verified
//! repo.forget(policy, dry_run) / repo.prune(opts, rng) / repo.check(read_data)
//! ```
//!
//! The on-disk format (version 1) is described in the crate's `README.md`, included
//! below.
#![doc = include_str!("../README.md")]
#![cfg_attr(not(any(feature = "std", test)), no_std)]
#![forbid(unsafe_op_in_unsafe_fn)]
extern crate alloc;

mod backend;
mod backup;
mod chunker;
mod codec;
mod crypto;
#[cfg(any(feature = "std", test))]
mod fs;
mod index;
mod maint;
mod model;
mod pack;
#[cfg(feature = "remote")]
mod remote;
mod repo;

pub use backend::{Backend, FileKind, MemBackend};
#[cfg(feature = "remote")]
pub use remote::PlaceBackend;
pub use backup::{BackupOptions, ParentChoice};
pub use chunker::{Chunker, ChunkerParams};
pub use crypto::{KdfParams, Rng};
#[cfg(any(feature = "std", test))]
pub use fs::{FsBackend, FsSink, FsSource};
pub use maint::{apply_keep_policy, CheckReport, ForgetPlan, KeepPolicy, PruneOptions, PruneSummary};
pub use model::{
    BackupSummary, Entry, Node, NodeKind, Observer, Progress, Quiet, Sink, Snapshot, Source, Timestamp, Tree,
};
pub use pack::{BlobKind, Config, Lock};
pub use repo::{InitOptions, Repository, RestoreSummary};

use alloc::string::String;
use alloc::vec::Vec;
use core::fmt;

/// A 32-byte identifier: a keyed blob hash, or the SHA-256 of a stored file.
#[derive(Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Id(pub [u8; 32]);

const HEX_DIGITS: &[u8; 16] = b"0123456789abcdef";

const HEX_DECODE_LUT: [u8; 256] = {
    let mut t = [0xFFu8; 256];
    let mut i = 0usize;
    while i < 10 {
        t[b'0' as usize + i] = i as u8;
        i += 1;
    }
    let mut j = 0usize;
    while j < 6 {
        t[b'a' as usize + j] = (10 + j) as u8;
        j += 1;
    }
    t
};

impl Id {
    /// Encodes this id as 64 lowercase ASCII hex bytes on the stack (zero heap allocation).
    #[inline]
    pub(crate) fn to_hex_buf(&self) -> [u8; 64] {
        let mut buf = [0u8; 64];
        for (i, &b) in self.0.iter().enumerate() {
            buf[2 * i] = HEX_DIGITS[(b >> 4) as usize];
            buf[2 * i + 1] = HEX_DIGITS[(b & 0x0f) as usize];
        }
        buf
    }

    #[inline]
    pub(crate) fn to_hex_str<'a>(&self, buf: &'a mut [u8; 64]) -> &'a str {
        *buf = self.to_hex_buf();
        core::str::from_utf8(buf).expect("hex digits are valid ASCII")
    }

    pub fn to_hex(&self) -> String {
        let mut buf = [0u8; 64];
        String::from(self.to_hex_str(&mut buf))
    }

    pub fn from_hex(s: &str) -> Option<Id> {
        let b = s.as_bytes();
        if b.len() != 64 {
            return None;
        }
        let mut out = [0u8; 32];
        let mut invalid = 0u8;
        for (pair, dst) in b.chunks_exact(2).zip(out.iter_mut()) {
            let hi = HEX_DECODE_LUT[pair[0] as usize];
            let lo = HEX_DECODE_LUT[pair[1] as usize];
            invalid |= hi | lo;
            *dst = (hi << 4) | lo;
        }
        if (invalid & 0x80) != 0 {
            return None;
        }
        Some(Id(out))
    }

    /// First 8 hex digits, for display.
    pub fn short(&self) -> String {
        let mut buf = [0u8; 8];
        for i in 0..4 {
            let b = self.0[i];
            buf[2 * i] = HEX_DIGITS[(b >> 4) as usize];
            buf[2 * i + 1] = HEX_DIGITS[(b & 0x0f) as usize];
        }
        String::from(core::str::from_utf8(&buf).expect("hex digits are valid ASCII"))
    }
}

impl fmt::Debug for Id {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        let mut buf = [0u8; 8];
        for i in 0..4 {
            let b = self.0[i];
            buf[2 * i] = HEX_DIGITS[(b >> 4) as usize];
            buf[2 * i + 1] = HEX_DIGITS[(b & 0x0f) as usize];
        }
        let s = core::str::from_utf8(&buf).expect("hex digits are valid ASCII");
        write!(f, "Id({s})")
    }
}
impl fmt::Display for Id {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        let mut buf = [0u8; 64];
        f.write_str(self.to_hex_str(&mut buf))
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    /// No key file opens with this password.
    WrongPassword,
    /// The store has no such file.
    NotFound(String),
    /// Data failed authentication, a hash check, or decoding.
    Corrupt(String),
    /// A newer format or feature this engine does not know.
    Unsupported(String),
    /// Bad arguments (parameters, empty keep policy, ...).
    Invalid(String),
    /// The store failed (I/O, network).
    Backend(String),
    /// The source failed.
    Source(String),
    /// The sink failed.
    Sink(String),
    /// No such path in the snapshot.
    NoSuchPath(String),
    /// No snapshot matches.
    NoSuchSnapshot(String),
    /// Another operation holds a conflicting lock.
    Locked(String),
    /// The observer asked to stop.
    Cancelled,
    /// `init` on a store that already has a config.
    AlreadyInitialized,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        match self {
            Error::WrongPassword => f.write_str("wrong password"),
            Error::NotFound(s) => write!(f, "not found: {s}"),
            Error::Corrupt(s) => write!(f, "corrupt repository data: {s}"),
            Error::Unsupported(s) => write!(f, "unsupported: {s}"),
            Error::Invalid(s) => write!(f, "invalid: {s}"),
            Error::Backend(s) => write!(f, "store error: {s}"),
            Error::Source(s) => write!(f, "source error: {s}"),
            Error::Sink(s) => write!(f, "restore target error: {s}"),
            Error::NoSuchPath(s) => write!(f, "no such path in snapshot: {s}"),
            Error::NoSuchSnapshot(s) => write!(f, "no such snapshot: {s}"),
            Error::Locked(s) => write!(f, "repository is locked: {s}"),
            Error::Cancelled => f.write_str("cancelled"),
            Error::AlreadyInitialized => f.write_str("repository already initialized"),
        }
    }
}

#[cfg(any(feature = "std", test))]
impl std::error::Error for Error {}

/// Normalizes an absolute path: `/a//b/./c/` -> `/a/b/c`. Rejects `..` and relative paths.
pub fn normalize_path(p: &str) -> Result<String, Error> {
    let comps = path_components(p)?;
    if comps.is_empty() {
        return Ok("/".into());
    }
    let total: usize = comps.iter().map(|c| 1 + c.len()).sum();
    let mut s = String::with_capacity(total);
    for c in comps {
        s.push('/');
        s.push_str(c);
    }
    Ok(s)
}

/// Validates a single directory entry or store file name: non-empty, not `.` or `..`,
/// and free of path separators (`/` or `\`), NUL bytes, and control characters (including
/// Unicode C1 controls `U+0080..=U+009F`).
pub(crate) fn is_valid_entry_name(name: &str) -> bool {
    let bytes = name.as_bytes();
    if bytes.is_empty() || bytes == b"." || bytes == b".." {
        return false;
    }
    let mut non_ascii = 0u8;
    for &b in bytes {
        if b < 0x20 || b == 0x7F || b == b'/' || b == b'\\' {
            return false;
        }
        non_ascii |= b;
    }
    if non_ascii >= 0x80 {
        return !name.chars().any(|c| c.is_control());
    }
    true
}

pub(crate) fn path_components(p: &str) -> Result<Vec<&str>, Error> {
    if !p.starts_with('/') {
        return Err(Error::Invalid(alloc::format!("path must be absolute: {p}")));
    }
    let mut v = Vec::new();
    for c in p.split('/') {
        match c {
            "" | "." => {}
            ".." => return Err(Error::Invalid(alloc::format!("path may not contain ..: {p}"))),
            c if !is_valid_entry_name(c) => {
                return Err(Error::Invalid(alloc::format!("invalid path component: {c:?}")));
            }
            c => v.push(c),
        }
    }
    Ok(v)
}

pub(crate) fn join(parent: &str, name: &str) -> String {
    let needs_sep = !parent.ends_with('/');
    let mut s = String::with_capacity(parent.len() + needs_sep as usize + name.len());
    s.push_str(parent);
    if needs_sep {
        s.push('/');
    }
    s.push_str(name);
    s
}
