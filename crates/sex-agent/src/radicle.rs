// SPDX-License-Identifier: GPL-3.0-only
//! Native Rust Git/Radicle seed node protocol & repo index:
//! smart-HTTP git advertise/upload-pack framing + Radicle RID/delegate catalog
//! so `zima` can natively serve `sexos` repos.

use alloc::collections::{BTreeMap, BTreeSet};
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use crate::{push_bool, push_json_escaped, push_u64, push_usize};

/// Git smart-HTTP flush packet (`0000`).
pub const FLUSH_PKT: &[u8] = b"0000";
/// Git smart-HTTP delimiter packet (`0001`).
pub const DELIM_PKT: &[u8] = b"0001";

/// Git smart-HTTP service selector.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GitService {
    UploadPack,
    ReceivePack,
}

impl GitService {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::UploadPack => "git-upload-pack",
            Self::ReceivePack => "git-receive-pack",
        }
    }

    pub const fn content_type_advertisement(self) -> &'static str {
        match self {
            Self::UploadPack => "application/x-git-upload-pack-advertisement",
            Self::ReceivePack => "application/x-git-receive-pack-advertisement",
        }
    }

    pub const fn content_type_result(self) -> &'static str {
        match self {
            Self::UploadPack => "application/x-git-upload-pack-result",
            Self::ReceivePack => "application/x-git-receive-pack-result",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "git-upload-pack" => Some(Self::UploadPack),
            "git-receive-pack" => Some(Self::ReceivePack),
            _ => None,
        }
    }
}

/// Decoded Git pkt-line token.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PktLine {
    Flush,
    Delim,
    Data(Vec<u8>),
}

/// Errors in Radicle seed node or Git smart-HTTP framing.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RadicleError {
    InvalidRid,
    InvalidPktLine,
    RepoNotFound,
    UnknownObjectId(String),
    ReceivePackDisabled,
}

const HEX_LOWER: &[u8; 16] = b"0123456789abcdef";

const HEX_VAL: [u8; 256] = {
    let mut t = [0xFFu8; 256];
    let mut i = b'0';
    while i <= b'9' {
        t[i as usize] = i - b'0';
        i += 1;
    }
    let mut i = b'a';
    while i <= b'f' {
        t[i as usize] = 10 + (i - b'a');
        i += 1;
    }
    let mut i = b'A';
    while i <= b'F' {
        t[i as usize] = 10 + (i - b'A');
        i += 1;
    }
    t
};

const BASE58_LUT: [bool; 256] = {
    let mut t = [false; 256];
    let mut i = 0usize;
    while i < 128 {
        let b = i as u8;
        let is_alnum = (b >= b'0' && b <= b'9')
            || (b >= b'A' && b <= b'Z')
            || (b >= b'a' && b <= b'z');
        t[i] = is_alnum && b != b'0' && b != b'O' && b != b'I' && b != b'l';
        i += 1;
    }
    t
};

#[inline]
fn write_pkt_len_header(out: &mut Vec<u8>, total: usize) {
    if total <= 0xFFFF {
        out.extend_from_slice(&[
            HEX_LOWER[(total >> 12) & 0xF],
            HEX_LOWER[(total >> 8) & 0xF],
            HEX_LOWER[(total >> 4) & 0xF],
            HEX_LOWER[total & 0xF],
        ]);
    } else {
        // Non-truncating fallback matching `format!("{:04x}", total)` for oversized frames.
        let mut buf = [0u8; 16];
        let mut n = total;
        let mut idx = 16usize;
        while n > 0 {
            idx -= 1;
            buf[idx] = HEX_LOWER[n & 0xF];
            n >>= 4;
        }
        out.extend_from_slice(&buf[idx..]);
    }
}

#[inline]
fn write_pkt_line(out: &mut Vec<u8>, payload: &[u8]) {
    write_pkt_len_header(out, payload.len() + 4);
    out.extend_from_slice(payload);
}

#[inline]
fn write_pkt_line_parts(out: &mut Vec<u8>, parts: &[&[u8]]) {
    let payload_len: usize = parts.iter().map(|p| p.len()).sum();
    write_pkt_len_header(out, payload_len + 4);
    for p in parts {
        out.extend_from_slice(p);
    }
}

/// Encodes a single Git `pkt-line` with its 4-hex-digit length prefix (including the 4 bytes).
pub fn encode_pkt_line(payload: &[u8]) -> Vec<u8> {
    let total = payload.len() + 4;
    let mut out = Vec::with_capacity(total.max(payload.len() + 4));
    write_pkt_line(&mut out, payload);
    out
}

#[inline]
fn parse_hex4(h: [u8; 4]) -> Option<usize> {
    let a = HEX_VAL[h[0] as usize];
    let b = HEX_VAL[h[1] as usize];
    let c = HEX_VAL[h[2] as usize];
    let d = HEX_VAL[h[3] as usize];
    if (a | b | c | d) == 0xFF {
        return None;
    }
    Some(((a as usize) << 12) | ((b as usize) << 8) | ((c as usize) << 4) | (d as usize))
}

enum PktSlice<'a> {
    Flush,
    Delim,
    Data(&'a [u8]),
}

#[inline]
fn next_pkt_slice<'a>(input: &'a [u8], pos: &mut usize) -> Result<Option<PktSlice<'a>>, RadicleError> {
    if *pos >= input.len() {
        return Ok(None);
    }
    if input.len() - *pos < 4 {
        return Err(RadicleError::InvalidPktLine);
    }
    let len = parse_hex4([input[*pos], input[*pos + 1], input[*pos + 2], input[*pos + 3]])
        .ok_or(RadicleError::InvalidPktLine)?;
    *pos += 4;
    match len {
        0 => Ok(Some(PktSlice::Flush)),
        1 => Ok(Some(PktSlice::Delim)),
        2 | 3 => Err(RadicleError::InvalidPktLine),
        n => {
            let body_len = n - 4;
            if input.len() - *pos < body_len {
                return Err(RadicleError::InvalidPktLine);
            }
            let slice = &input[*pos..*pos + body_len];
            *pos += body_len;
            Ok(Some(PktSlice::Data(slice)))
        }
    }
}

/// Decodes a sequence of Git `pkt-line` records.
pub fn decode_pkt_lines(input: &[u8]) -> Result<Vec<PktLine>, RadicleError> {
    let mut out = Vec::new();
    let mut pos = 0;
    while let Some(pkt) = next_pkt_slice(input, &mut pos)? {
        match pkt {
            PktSlice::Flush => out.push(PktLine::Flush),
            PktSlice::Delim => out.push(PktLine::Delim),
            PktSlice::Data(slice) => out.push(PktLine::Data(slice.to_vec())),
        }
    }
    Ok(out)
}

/// Parsed `git-upload-pack` want/have negotiation request.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UploadPackRequest {
    pub wants: Vec<String>,
    pub haves: Vec<String>,
    pub done: bool,
}

/// Parses a smart-HTTP `git-upload-pack` request body without intermediate pkt-line copies.
pub fn parse_upload_pack_request(body: &[u8]) -> Result<UploadPackRequest, RadicleError> {
    let mut wants = Vec::new();
    let mut haves = Vec::new();
    let mut done = false;
    let mut pos = 0usize;

    while let Some(pkt) = next_pkt_slice(body, &mut pos)? {
        if let PktSlice::Data(bytes) = pkt {
            let line = core::str::from_utf8(bytes)
                .map_err(|_| RadicleError::InvalidPktLine)?
                .trim_end_matches('\n')
                .trim_end_matches('\r');
            if let Some(rest) = line.strip_prefix("want ") {
                if let Some(oid) = rest.split_whitespace().next() {
                    wants.push(oid.to_string());
                }
            } else if let Some(rest) = line.strip_prefix("have ") {
                if let Some(oid) = rest.split_whitespace().next() {
                    haves.push(oid.to_string());
                }
            } else if line == "done" {
                done = true;
            }
        }
    }

    Ok(UploadPackRequest { wants, haves, done })
}

/// Validates a Radicle repository identifier (`rad:z...`).
pub fn is_valid_rid(rid: &str) -> bool {
    let Some(suffix) = rid.strip_prefix("rad:z") else {
        return false;
    };
    suffix.len() >= 12 && suffix.bytes().all(|b| BASE58_LUT[b as usize])
}

/// Radicle repository delegate role.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DelegateRole {
    Maintainer,
    Seed,
    Contributor,
}

impl DelegateRole {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Maintainer => "maintainer",
            Self::Seed => "seed",
            Self::Contributor => "contributor",
        }
    }
}

/// Authorized Radicle delegate (`did:key:z6Mk...`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RadicleDelegate {
    pub did: String,
    pub alias: String,
    pub role: DelegateRole,
}

/// Git reference stored in a Radicle repository.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GitRef {
    pub name: String,
    pub oid: String,
}

/// Indexed repository hosted by the native Radicle seed node.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RadicleRepo {
    pub rid: String,
    pub name: String,
    pub description: String,
    pub default_branch: String,
    pub delegates: Vec<RadicleDelegate>,
    pub refs: Vec<GitRef>,
    pub public: bool,
    pub pack_bytes: u64,
    pub last_synced_ms: u64,
}

impl RadicleRepo {
    pub fn has_oid(&self, oid: &str) -> bool {
        self.refs.iter().any(|r| r.oid == oid)
    }

    pub fn is_delegate(&self, did: &str) -> bool {
        self.delegates.iter().any(|d| d.did == did)
    }
}

/// Native Rust Git/Radicle seed node serving repositories over smart-HTTP.
#[derive(Clone, Debug)]
pub struct RadicleSeedNode {
    pub node_did: String,
    pub alias: String,
    repos_by_name: BTreeMap<String, RadicleRepo>,
    name_by_rid: BTreeMap<String, String>,
    /// Per-repo OID index for O(log R) `want`/`have` verification in `handle_upload_pack`.
    oids_by_repo: BTreeMap<String, BTreeSet<String>>,
}

impl Default for RadicleSeedNode {
    fn default() -> Self {
        Self::new(
            "did:key:z6MkZimaSexOSSeedNode111111111111111111111111",
            "zima.sexos.local",
        )
    }
}

impl RadicleSeedNode {
    pub fn new(node_did: impl Into<String>, alias: impl Into<String>) -> Self {
        Self {
            node_did: node_did.into(),
            alias: alias.into(),
            repos_by_name: BTreeMap::new(),
            name_by_rid: BTreeMap::new(),
            oids_by_repo: BTreeMap::new(),
        }
    }

    /// Registers a repository in the Radicle seed catalog after validating its RID.
    pub fn register_repo(&mut self, repo: RadicleRepo) -> Result<(), RadicleError> {
        if !is_valid_rid(&repo.rid) {
            return Err(RadicleError::InvalidRid);
        }
        let mut oids = BTreeSet::new();
        for r in &repo.refs {
            oids.insert(r.oid.clone());
        }
        self.oids_by_repo.insert(repo.name.clone(), oids);
        self.name_by_rid.insert(repo.rid.clone(), repo.name.clone());
        self.repos_by_name.insert(repo.name.clone(), repo);
        Ok(())
    }

    /// Looks up a repository by short name (e.g. `sexos`, `sexos.git`) or `rad:z...` RID.
    pub fn find_repo(&self, key: &str) -> Option<&RadicleRepo> {
        let trimmed = key.strip_suffix(".git").unwrap_or(key);
        if let Some(r) = self.repos_by_name.get(trimmed) {
            return Some(r);
        }
        self.name_by_rid
            .get(trimmed)
            .and_then(|name| self.repos_by_name.get(name))
    }

    /// Builds a Git smart-HTTP `info/refs?service=...` ref advertisement response body.
    pub fn advertise_refs(&self, repo_key: &str, service: GitService) -> Result<Vec<u8>, RadicleError> {
        if service == GitService::ReceivePack {
            return Err(RadicleError::ReceivePackDisabled);
        }
        let repo = self.find_repo(repo_key).ok_or(RadicleError::RepoNotFound)?;
        let caps = b"multi_ack_detailed side-band-64k ofs-delta shallow agent=sex-agent/0.1";
        let est = 128 + repo.refs.len() * 64;
        let mut out = Vec::with_capacity(est);
        write_pkt_line_parts(&mut out, &[b"# service=", service.as_str().as_bytes(), b"\n"]);
        out.extend_from_slice(FLUSH_PKT);

        if repo.refs.is_empty() {
            write_pkt_line_parts(
                &mut out,
                &[
                    b"0000000000000000000000000000000000000000 capabilities^{}\0",
                    caps,
                    b"\n",
                ],
            );
        } else {
            for (idx, r) in repo.refs.iter().enumerate() {
                if idx == 0 {
                    write_pkt_line_parts(
                        &mut out,
                        &[r.oid.as_bytes(), b" ", r.name.as_bytes(), b"\0", caps, b"\n"],
                    );
                } else {
                    write_pkt_line_parts(
                        &mut out,
                        &[r.oid.as_bytes(), b" ", r.name.as_bytes(), b"\n"],
                    );
                }
            }
        }
        out.extend_from_slice(FLUSH_PKT);
        Ok(out)
    }

    /// Handles a smart-HTTP `git-upload-pack` negotiation request and returns a framed response.
    pub fn handle_upload_pack(&self, repo_key: &str, body: &[u8]) -> Result<Vec<u8>, RadicleError> {
        let repo = self.find_repo(repo_key).ok_or(RadicleError::RepoNotFound)?;
        let oid_index = self.oids_by_repo.get(&repo.name);
        let has_oid = |oid: &str| -> bool {
            match oid_index {
                Some(set) => set.contains(oid),
                None => repo.has_oid(oid),
            }
        };

        let req = parse_upload_pack_request(body)?;
        for want in &req.wants {
            if !has_oid(want) {
                return Err(RadicleError::UnknownObjectId(want.clone()));
            }
        }

        let mut out = Vec::with_capacity(128 + req.haves.len() * 56);
        let mut acked = false;
        for have in &req.haves {
            if has_oid(have) {
                write_pkt_line_parts(&mut out, &[b"ACK ", have.as_bytes(), b" common\n"]);
                acked = true;
            }
        }
        if !acked {
            write_pkt_line(&mut out, b"NAK\n");
        }
        if req.done {
            // Side-band-64k channel 2 progress message + minimal empty PACK header on channel 1.
            write_pkt_line_parts(
                &mut out,
                &[b"\x02sex-agent radicle seed: serving ", repo.rid.as_bytes(), b"\n"],
            );

            // Minimal valid Git PACK v2 header with 0 objects on side-band channel 1.
            let pack_frame: [u8; 13] = [
                0x01, b'P', b'A', b'C', b'K', 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x00,
            ];
            write_pkt_line(&mut out, &pack_frame);
            out.extend_from_slice(FLUSH_PKT);
        }
        Ok(out)
    }

    pub fn repo_count(&self) -> usize {
        self.repos_by_name.len()
    }

    pub(crate) fn estimated_json_len(&self) -> usize {
        64 + self.node_did.len() + self.alias.len() + self.repos_by_name.len() * 256
    }

    pub(crate) fn write_json(&self, out: &mut String) {
        out.push_str("{\"node_did\":\"");
        push_json_escaped(out, &self.node_did);
        out.push_str("\",\"alias\":\"");
        push_json_escaped(out, &self.alias);
        out.push_str("\",\"repos\":[");
        for (i, r) in self.repos_by_name.values().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push_str("{\"rid\":\"");
            push_json_escaped(out, &r.rid);
            out.push_str("\",\"name\":\"");
            push_json_escaped(out, &r.name);
            out.push_str("\",\"description\":\"");
            push_json_escaped(out, &r.description);
            out.push_str("\",\"default_branch\":\"");
            push_json_escaped(out, &r.default_branch);
            out.push_str("\",\"delegates\":");
            push_usize(out, r.delegates.len());
            out.push_str(",\"refs\":");
            push_usize(out, r.refs.len());
            out.push_str(",\"public\":");
            push_bool(out, r.public);
            out.push_str(",\"pack_bytes\":");
            push_u64(out, r.pack_bytes);
            out.push('}');
        }
        out.push_str("]}");
    }

    pub fn to_json(&self) -> String {
        let mut out = String::with_capacity(self.estimated_json_len());
        self.write_json(&mut out);
        out
    }
}
