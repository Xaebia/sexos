// SPDX-License-Identifier: GPL-3.0-only
//! Public read-only X9 SXP content server for serving Three.js games and
//! xmetaspace assets natively over the X9 protocol alongside HTTP/WebSockets.
//!
//! Uses `sxp-ns` + `sxp-wire` length-prefixed frames (4-byte big-endian length
//! + SXP frame), exposing the web root at `/site` with read-only rights
//! (`Walk`, `Read`, `Stat`, `Clunk`, `List` only).

use std::io::{Read, Write};
use sxp_cap::{CapToken, NodeId, Rights};
use sxp_ns::{DirListing, Namespace, NsError, Session};
use sxp_wire::payload::node_kind;
use sxp_wire::{node_mode, FrameView, MimeType, NodeStat, Opcode};

use crate::mime::sanitize_path;

pub const MOUNT: &str = "/site";
pub const MAX_X9_REQUEST: usize = 256 << 10;
pub const MAX_X9_RESPONSE: usize = 1 << 20;
const MAX_READ: usize = 256 << 10;

pub trait ReadOnlySite {
    fn stat(&self, rel_path: &str) -> Option<(u64, bool)>;
    fn list(&self, rel_path: &str) -> Option<Vec<(String, u64, bool)>>;
    fn read(&self, rel_path: &str) -> Option<Vec<u8>>;
}

pub struct PublicSiteNs<S: ReadOnlySite> {
    site: S,
}

impl<S: ReadOnlySite> PublicSiteNs<S> {
    pub fn new(site: S) -> Self {
        Self { site }
    }

    fn resolve_rel(path: &str) -> Result<String, NsError> {
        let trimmed = path.trim();
        if trimmed == "/" || trimmed == MOUNT || trimmed == "/share" {
            return Ok(String::new());
        }
        let stripped = if let Some(rest) = trimmed.strip_prefix("/site/") {
            format!("/{rest}")
        } else if let Some(rest) = trimmed.strip_prefix("/share/") {
            format!("/{rest}")
        } else {
            trimmed.to_string()
        };
        sanitize_path(&stripped).ok_or(NsError::PermissionDenied)
    }
}

impl<S: ReadOnlySite> Namespace for PublicSiteNs<S> {
    fn read(&self, path: &str, offset: usize, max_len: usize) -> Result<Vec<u8>, NsError> {
        let rel = Self::resolve_rel(path)?;
        let bytes = self.site.read(&rel).ok_or(NsError::NotFound)?;
        let start = offset.min(bytes.len());
        let want = max_len.min(MAX_READ);
        let end = start.saturating_add(want).min(bytes.len());
        Ok(bytes[start..end].to_vec())
    }

    fn write(&mut self, _: &str, _: &[u8]) -> Result<usize, NsError> {
        Err(NsError::PermissionDenied)
    }

    fn exists(&self, path: &str) -> bool {
        match Self::resolve_rel(path) {
            Ok(rel) if rel.is_empty() => true,
            Ok(rel) => self.site.stat(&rel).is_some(),
            Err(_) => false,
        }
    }

    fn list(&self, prefix: &str) -> Vec<String> {
        let base = prefix.trim_end_matches('/');
        self.list_dir(prefix)
            .map(|v| v.into_iter().map(|e| format!("{base}/{}", e.name)).collect())
            .unwrap_or_default()
    }

    fn stat(&self, path: &str) -> Result<NodeStat, NsError> {
        let rel = Self::resolve_rel(path)?;
        if rel.is_empty() {
            return Ok(NodeStat {
                size: 0,
                mtime: 0,
                etag: [0; 32],
                mime: MimeType::OctetStream as u16,
                mode: node_mode::READABLE,
                reserved: [0; 12],
            });
        }
        let (size, is_dir) = self.site.stat(&rel).ok_or(NsError::NotFound)?;
        Ok(NodeStat {
            size: if is_dir { 0 } else { size },
            mtime: 0,
            etag: [0; 32],
            mime: MimeType::OctetStream as u16,
            mode: node_mode::READABLE,
            reserved: [0; 12],
        })
    }

    fn create(&mut self, _: &str, _: bool) -> Result<(), NsError> {
        Err(NsError::PermissionDenied)
    }

    fn unlink(&mut self, _: &str) -> Result<(), NsError> {
        Err(NsError::PermissionDenied)
    }

    fn rename(&mut self, _: &str, _: &str, _: bool) -> Result<(), NsError> {
        Err(NsError::PermissionDenied)
    }

    fn list_dir(&self, path: &str) -> Result<Vec<DirListing>, NsError> {
        let rel = Self::resolve_rel(path)?;
        let entries = self.site.list(&rel).ok_or(NsError::NotFound)?;
        let mut out: Vec<DirListing> = entries
            .into_iter()
            .map(|(name, size, is_dir)| DirListing {
                name,
                kind: if is_dir { node_kind::DIR } else { node_kind::FILE },
                size: if is_dir { 0 } else { size },
                mtime: 0,
            })
            .collect();
        out.sort_by(|a, b| a.name.cmp(&b.name));
        Ok(out)
    }
}

fn offered_ro(op: Opcode) -> bool {
    matches!(op, Opcode::Walk | Opcode::Read | Opcode::Stat | Opcode::Clunk | Opcode::List)
}

/// Serve one length-prefixed X9 SXP read-only stream until EOF or protocol error.
pub fn serve_x9_stream<S: ReadOnlySite, IO: Read + Write>(site: S, mut io: IO) -> std::io::Result<()> {
    let token = CapToken::mint(NodeId::ANY, NodeId::ANY, Rights::READ, 0, 0, MOUNT)
        .expect("mount prefix is valid");
    let mut session = Session::new(token, PublicSiteNs::new(site));
    let mut response = vec![0u8; MAX_X9_RESPONSE];
    let mut len_buf = [0u8; 4];

    loop {
        if let Err(e) = io.read_exact(&mut len_buf) {
            if e.kind() == std::io::ErrorKind::UnexpectedEof {
                return Ok(());
            }
            return Err(e);
        }
        let len = u32::from_be_bytes(len_buf) as usize;
        if len == 0 || len > MAX_X9_REQUEST {
            return Ok(());
        }
        let mut req = vec![0u8; len];
        io.read_exact(&mut req)?;
        let Ok(view) = FrameView::parse_and_validate(&req) else {
            return Ok(());
        };
        if !view.ops().all(|op| op.header.opcode_enum().is_ok_and(offered_ro)) {
            return Ok(());
        }
        let Ok(n) = session.dispatch(&req, &mut response, 0) else {
            return Ok(());
        };
        io.write_all(&(n as u32).to_be_bytes())?;
        io.write_all(&response[..n])?;
        io.flush()?;
    }
}
