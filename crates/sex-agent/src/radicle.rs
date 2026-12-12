// SPDX-License-Identifier: GPL-3.0-only
//! Native Rust Git/Radicle seed node protocol & repo index:
//! smart-HTTP git advertise/upload-pack framing + Radicle RID/delegate catalog
//! so `zima` can natively serve `sexos` repos.

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use crate::json_escape;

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

/// Encodes a single Git `pkt-line` with its 4-hex-digit length prefix (including the 4 bytes).
pub fn encode_pkt_line(payload: &[u8]) -> Vec<u8> {
    let total = payload.len() + 4;
    let mut out = Vec::with_capacity(total);
    let header = format!("{:04x}", total);
    out.extend_from_slice(header.as_bytes());
    out.extend_from_slice(payload);
    out
}

/// Decodes a sequence of Git `pkt-line` records.
pub fn decode_pkt_lines(input: &[u8]) -> Result<Vec<PktLine>, RadicleError> {
    let mut out = Vec::new();
    let mut pos = 0;
    while pos < input.len() {
        if input.len() - pos < 4 {
            return Err(RadicleError::InvalidPktLine);
        }
        let hdr = core::str::from_utf8(&input[pos..pos + 4])
            .map_err(|_| RadicleError::InvalidPktLine)?;
        let len = usize::from_str_radix(hdr, 16).map_err(|_| RadicleError::InvalidPktLine)?;
        pos += 4;
        match len {
            0 => out.push(PktLine::Flush),
            1 => out.push(PktLine::Delim),
            2 | 3 => return Err(RadicleError::InvalidPktLine),
            n => {
                let body_len = n - 4;
                if input.len() - pos < body_len {
                    return Err(RadicleError::InvalidPktLine);
                }
                out.push(PktLine::Data(input[pos..pos + body_len].to_vec()));
                pos += body_len;
            }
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

/// Parses a smart-HTTP `git-upload-pack` request body.
pub fn parse_upload_pack_request(body: &[u8]) -> Result<UploadPackRequest, RadicleError> {
    let lines = decode_pkt_lines(body)?;
    let mut wants = Vec::new();
    let mut haves = Vec::new();
    let mut done = false;

    for pkt in lines {
        if let PktLine::Data(bytes) = pkt {
            let line = core::str::from_utf8(&bytes)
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
    suffix.len() >= 12
        && suffix
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() && b != b'0' && b != b'O' && b != b'I' && b != b'l')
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
        }
    }

    /// Registers a repository in the Radicle seed catalog after validating its RID.
    pub fn register_repo(&mut self, repo: RadicleRepo) -> Result<(), RadicleError> {
        if !is_valid_rid(&repo.rid) {
            return Err(RadicleError::InvalidRid);
        }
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
        let mut out = Vec::new();
        let svc_line = format!("# service={}\n", service.as_str());
        out.extend_from_slice(&encode_pkt_line(svc_line.as_bytes()));
        out.extend_from_slice(FLUSH_PKT);

        let caps = "multi_ack_detailed side-band-64k ofs-delta shallow agent=sex-agent/0.1";
        if repo.refs.is_empty() {
            let line = format!(
                "0000000000000000000000000000000000000000 capabilities^{{}}\0{}\n",
                caps
            );
            out.extend_from_slice(&encode_pkt_line(line.as_bytes()));
        } else {
            for (idx, r) in repo.refs.iter().enumerate() {
                let line = if idx == 0 {
                    format!("{} {}\0{}\n", r.oid, r.name, caps)
                } else {
                    format!("{} {}\n", r.oid, r.name)
                };
                out.extend_from_slice(&encode_pkt_line(line.as_bytes()));
            }
        }
        out.extend_from_slice(FLUSH_PKT);
        Ok(out)
    }

    /// Handles a smart-HTTP `git-upload-pack` negotiation request and returns a framed response.
    pub fn handle_upload_pack(&self, repo_key: &str, body: &[u8]) -> Result<Vec<u8>, RadicleError> {
        let repo = self.find_repo(repo_key).ok_or(RadicleError::RepoNotFound)?;
        let req = parse_upload_pack_request(body)?;
        for want in &req.wants {
            if !repo.has_oid(want) {
                return Err(RadicleError::UnknownObjectId(want.clone()));
            }
        }

        let mut out = Vec::new();
        let mut acked = false;
        for have in &req.haves {
            if repo.has_oid(have) {
                let ack = format!("ACK {} common\n", have);
                out.extend_from_slice(&encode_pkt_line(ack.as_bytes()));
                acked = true;
            }
        }
        if !acked {
            out.extend_from_slice(&encode_pkt_line(b"NAK\n"));
        }
        if req.done {
            // Side-band-64k channel 2 progress message + minimal empty PACK header on channel 1.
            let mut progress = Vec::from(&b"\x02sex-agent radicle seed: serving "[..]);
            progress.extend_from_slice(repo.rid.as_bytes());
            progress.push(b'\n');
            out.extend_from_slice(&encode_pkt_line(&progress));

            // Minimal valid Git PACK v2 header with 0 objects on side-band channel 1.
            let mut pack_frame = Vec::with_capacity(13);
            pack_frame.push(0x01);
            pack_frame.extend_from_slice(b"PACK");
            pack_frame.extend_from_slice(&2u32.to_be_bytes());
            pack_frame.extend_from_slice(&0u32.to_be_bytes());
            out.extend_from_slice(&encode_pkt_line(&pack_frame));
            out.extend_from_slice(FLUSH_PKT);
        }
        Ok(out)
    }

    pub fn repo_count(&self) -> usize {
        self.repos_by_name.len()
    }

    pub fn to_json(&self) -> String {
        let mut out = format!(
            "{{\"node_did\":\"{}\",\"alias\":\"{}\",\"repos\":[",
            json_escape(&self.node_did),
            json_escape(&self.alias)
        );
        for (i, r) in self.repos_by_name.values().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push_str(&format!(
                "{{\"rid\":\"{}\",\"name\":\"{}\",\"description\":\"{}\",\"default_branch\":\"{}\",\"delegates\":{},\"refs\":{},\"public\":{},\"pack_bytes\":{}}}",
                json_escape(&r.rid),
                json_escape(&r.name),
                json_escape(&r.description),
                json_escape(&r.default_branch),
                r.delegates.len(),
                r.refs.len(),
                r.public,
                r.pack_bytes
            ));
        }
        out.push_str("]}");
        out
    }
}
