// SPDX-License-Identifier: GPL-3.0-only
//! Bounded SMB2/3 and read-only NFSv3/v4 share clients for SexOS (`#![no_std]`).
//!
//! No ambient I/O: callers supply any connected ordered byte [`ShareStream`].
//! Both clients validate share paths against traversal (`..`, backslashes, NUL),
//! bound all wire frame sizes and directory listing counts, and reject guest/null
//! SMB sessions unless explicitly permitted.
#![cfg_attr(not(test), no_std)]
extern crate alloc;
#[cfg(test)]
extern crate std;

use alloc::string::String;
use alloc::vec::Vec;

pub mod nfs;
pub mod smb;

pub const MAX_SHARE_ENTRIES: usize = 4096;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ShareError {
    InvalidPath,
    CredentialsRequired,
    GuestRejected,
    KeychainDenied,
    AuthFailed,
    NotFound,
    Denied,
    Unsupported,
    Protocol(&'static str),
    Transport(String),
}

pub type Result<T> = core::result::Result<T, ShareError>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EntryKind {
    Dir,
    File,
    Link,
    Other,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ShareEntry {
    pub name: String,
    pub kind: EntryKind,
    pub size: u64,
    pub mtime_secs: Option<u64>,
}

/// Blocking ordered byte stream (TCP / TLS / pipe).
pub trait ShareStream {
    fn write_all(&mut self, bytes: &[u8]) -> Result<()>;
    fn read(&mut self, buf: &mut [u8]) -> Result<usize>;

    fn read_exact(&mut self, mut buf: &mut [u8]) -> Result<()> {
        while !buf.is_empty() {
            let n = self.read(buf)?;
            if n == 0 {
                return Err(ShareError::Transport(String::from("unexpected EOF")));
            }
            buf = &mut buf[n..];
        }
        Ok(())
    }
}

/// Validates a relative POSIX-style share path and returns its clean components.
/// Rejects `..`, `.`, backslashes, NUL bytes, control characters, and Windows
/// reserved filename characters (`: * ? < > |`).
pub fn validate_share_path(path: &str) -> Result<Vec<&str>> {
    if path.contains('\\') || path.contains('\0') {
        return Err(ShareError::InvalidPath);
    }
    let mut parts = Vec::new();
    for seg in path.split('/') {
        match seg {
            "" => {}
            "." | ".." => return Err(ShareError::InvalidPath),
            s => {
                if s.bytes().any(|b| b < 0x20 || matches!(b, b':' | b'*' | b'?' | b'<' | b'>' | b'|')) {
                    return Err(ShareError::InvalidPath);
                }
                parts.push(s);
            }
        }
    }
    Ok(parts)
}

/// Validates a share or export name (non-empty, no traversal, no NUL).
pub fn validate_share_name(name: &str) -> Result<&str> {
    let trimmed = name.trim_matches('/');
    if trimmed.is_empty()
        || trimmed.contains('\\')
        || trimmed.contains('\0')
        || trimmed.split('/').any(|s| s.is_empty() || s == "." || s == "..")
    {
        return Err(ShareError::InvalidPath);
    }
    Ok(trimmed)
}

/// Rejects remote directory entry names returned by a server that attempt path
/// traversal (`..`) or embed separators/NUL/control characters.
pub fn validate_entry_name(name: &str) -> Result<()> {
    if name.is_empty()
        || name == "."
        || name == ".."
        || name.contains('/')
        || name.contains('\\')
        || name.contains('\0')
        || name.bytes().any(|b| b < 0x20)
    {
        return Err(ShareError::InvalidPath);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn path_traversal_and_bad_chars_rejected() {
        assert_eq!(validate_share_path("").unwrap(), Vec::<&str>::new());
        assert_eq!(validate_share_path("docs/reports/q4.pdf").unwrap(), vec!["docs", "reports", "q4.pdf"]);
        assert_eq!(validate_share_path("../etc/passwd"), Err(ShareError::InvalidPath));
        assert_eq!(validate_share_path("a/../b"), Err(ShareError::InvalidPath));
        assert_eq!(validate_share_path("a/./b"), Err(ShareError::InvalidPath));
        assert_eq!(validate_share_path("a\\b"), Err(ShareError::InvalidPath));
        assert_eq!(validate_share_path("a\0b"), Err(ShareError::InvalidPath));
        assert_eq!(validate_share_path("a/bad:name"), Err(ShareError::InvalidPath));
        assert_eq!(validate_share_path("a/bad*glob"), Err(ShareError::InvalidPath));
    }
}
