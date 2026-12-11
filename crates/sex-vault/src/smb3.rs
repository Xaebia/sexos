// SPDX-License-Identifier: GPL-3.0-only
//! SMB2 / SMB3 LAN File-Sharing Protocol Core (Samba Replacement) for SexOS `sex-vault`.
//!
//! Pure `#![no_std]` + `alloc` implementation of the SMB2/3 wire header, NetBIOS session
//! framing, dialect negotiation (up to SMB 3.1.1), Multipass/Shibari token-bound
//! `SessionSetup`, `TreeConnect` against `zima` NAS share exports (`/srv/media`,
//! `/srv/photos`, `/srv/cloud`), and `Create` / `Read` / `Write` / `QueryDirectory` / `Close`
//! mapped directly over [`crate::s3::ObjectStorage`].

use crate::s3::{ListObjectsV2Request, ObjectStorage};
use crate::util::{constant_time_eq, hex_encode, hmac_sha256, sha256};
use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

/// SMB2/SMB3 4-byte protocol identifier (`\xFESMB`).
pub const SMB2_PROTOCOL_ID: [u8; 4] = [0xFE, b'S', b'M', b'B'];
/// Fixed SMB2/3 wire header size in bytes.
pub const SMB2_HEADER_LEN: usize = 64;
/// Header flag: packet is a server-to-client response.
pub const SMB2_FLAGS_SERVER_TO_REDIR: u32 = 0x0000_0001;
/// Header flag: packet is signed with the session signing key.
pub const SMB2_FLAGS_SIGNED: u32 = 0x0000_0008;

/// Supported SMB2/SMB3 dialects.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
#[repr(u16)]
pub enum SmbDialect {
    Smb202 = 0x0202,
    Smb210 = 0x0210,
    Smb300 = 0x0300,
    Smb302 = 0x0302,
    Smb311 = 0x0311,
}

impl SmbDialect {
    pub fn from_u16(v: u16) -> Option<Self> {
        match v {
            0x0202 => Some(Self::Smb202),
            0x0210 => Some(Self::Smb210),
            0x0300 => Some(Self::Smb300),
            0x0302 => Some(Self::Smb302),
            0x0311 => Some(Self::Smb311),
            _ => None,
        }
    }
}

/// SMB2/SMB3 command opcodes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u16)]
pub enum SmbCommand {
    Negotiate = 0x0000,
    SessionSetup = 0x0001,
    Logoff = 0x0002,
    TreeConnect = 0x0003,
    TreeDisconnect = 0x0004,
    Create = 0x0005,
    Close = 0x0006,
    Read = 0x0008,
    Write = 0x0009,
    Echo = 0x000B,
    QueryDirectory = 0x000E,
}

impl SmbCommand {
    pub fn from_u16(v: u16) -> Option<Self> {
        match v {
            0x0000 => Some(Self::Negotiate),
            0x0001 => Some(Self::SessionSetup),
            0x0002 => Some(Self::Logoff),
            0x0003 => Some(Self::TreeConnect),
            0x0004 => Some(Self::TreeDisconnect),
            0x0005 => Some(Self::Create),
            0x0006 => Some(Self::Close),
            0x0008 => Some(Self::Read),
            0x0009 => Some(Self::Write),
            0x000B => Some(Self::Echo),
            0x000E => Some(Self::QueryDirectory),
            _ => None,
        }
    }
}

/// Subset of NTSTATUS codes returned in SMB2/3 headers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum NtStatus {
    Success = 0x0000_0000,
    NoMoreFiles = 0x8000_0006,
    InvalidParameter = 0xC000_000D,
    MoreProcessingRequired = 0xC000_0016,
    AccessDenied = 0xC000_0022,
    ObjectNameNotFound = 0xC000_0034,
    NotSupported = 0xC000_00BB,
    BadNetworkName = 0xC000_00CC,
    FileClosed = 0xC000_0128,
    UserSessionDeleted = 0xC000_0203,
}

impl NtStatus {
    pub fn from_u32(v: u32) -> Self {
        match v {
            0x0000_0000 => Self::Success,
            0x8000_0006 => Self::NoMoreFiles,
            0xC000_000D => Self::InvalidParameter,
            0xC000_0016 => Self::MoreProcessingRequired,
            0xC000_0022 => Self::AccessDenied,
            0xC000_0034 => Self::ObjectNameNotFound,
            0xC000_00BB => Self::NotSupported,
            0xC000_00CC => Self::BadNetworkName,
            0xC000_0128 => Self::FileClosed,
            0xC000_0203 => Self::UserSessionDeleted,
            _ => Self::InvalidParameter,
        }
    }
}

/// Wire-level 64-byte SMB2/SMB3 header.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Smb2Header {
    pub credit_charge: u16,
    pub status: u32,
    pub command: SmbCommand,
    pub credit_req_resp: u16,
    pub flags: u32,
    pub next_command: u32,
    pub message_id: u64,
    pub tree_id: u32,
    pub session_id: u64,
    pub signature: [u8; 16],
}

impl Smb2Header {
    pub fn new_request(command: SmbCommand, message_id: u64, session_id: u64, tree_id: u32) -> Self {
        Self {
            credit_charge: 1,
            status: NtStatus::Success as u32,
            command,
            credit_req_resp: 1,
            flags: 0,
            next_command: 0,
            message_id,
            tree_id,
            session_id,
            signature: [0u8; 16],
        }
    }

    pub fn serialize(&self) -> [u8; SMB2_HEADER_LEN] {
        let mut buf = [0u8; SMB2_HEADER_LEN];
        buf[0..4].copy_from_slice(&SMB2_PROTOCOL_ID);
        buf[4..6].copy_from_slice(&(SMB2_HEADER_LEN as u16).to_le_bytes());
        buf[6..8].copy_from_slice(&self.credit_charge.to_le_bytes());
        buf[8..12].copy_from_slice(&self.status.to_le_bytes());
        buf[12..14].copy_from_slice(&(self.command as u16).to_le_bytes());
        buf[14..16].copy_from_slice(&self.credit_req_resp.to_le_bytes());
        buf[16..20].copy_from_slice(&self.flags.to_le_bytes());
        buf[20..24].copy_from_slice(&self.next_command.to_le_bytes());
        buf[24..32].copy_from_slice(&self.message_id.to_le_bytes());
        buf[36..40].copy_from_slice(&self.tree_id.to_le_bytes());
        buf[40..48].copy_from_slice(&self.session_id.to_le_bytes());
        buf[48..64].copy_from_slice(&self.signature);
        buf
    }

    pub fn parse(raw: &[u8]) -> Option<Self> {
        if raw.len() < SMB2_HEADER_LEN || raw[0..4] != SMB2_PROTOCOL_ID {
            return None;
        }
        let struct_size = u16::from_le_bytes([raw[4], raw[5]]);
        if struct_size != SMB2_HEADER_LEN as u16 {
            return None;
        }
        let command = SmbCommand::from_u16(u16::from_le_bytes([raw[12], raw[13]]))?;
        let mut signature = [0u8; 16];
        signature.copy_from_slice(&raw[48..64]);
        Some(Self {
            credit_charge: u16::from_le_bytes([raw[6], raw[7]]),
            status: u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]),
            command,
            credit_req_resp: u16::from_le_bytes([raw[14], raw[15]]),
            flags: u32::from_le_bytes([raw[16], raw[17], raw[18], raw[19]]),
            next_command: u32::from_le_bytes([raw[20], raw[21], raw[22], raw[23]]),
            message_id: u64::from_le_bytes(raw[24..32].try_into().ok()?),
            tree_id: u32::from_le_bytes([raw[36], raw[37], raw[38], raw[39]]),
            session_id: u64::from_le_bytes(raw[40..48].try_into().ok()?),
            signature,
        })
    }
}

/// Complete SMB2/SMB3 message frame (64-byte header + command payload).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SmbFrame {
    pub header: Smb2Header,
    pub payload: Vec<u8>,
}

impl SmbFrame {
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(SMB2_HEADER_LEN + self.payload.len());
        out.extend_from_slice(&self.header.serialize());
        out.extend_from_slice(&self.payload);
        out
    }

    pub fn from_bytes(raw: &[u8]) -> Option<Self> {
        let header = Smb2Header::parse(raw)?;
        let payload = raw[SMB2_HEADER_LEN..].to_vec();
        Some(Self { header, payload })
    }
}

/// Wrap an SMB2/3 frame in a 4-byte NetBIOS Direct-TCP length prefix (port 445).
pub fn encode_netbios_frame(frame: &SmbFrame) -> Vec<u8> {
    let body = frame.to_bytes();
    let len = body.len() as u32;
    let mut out = Vec::with_capacity(4 + body.len());
    out.push(0x00);
    out.push(((len >> 16) & 0xFF) as u8);
    out.push(((len >> 8) & 0xFF) as u8);
    out.push((len & 0xFF) as u8);
    out.extend_from_slice(&body);
    out
}

/// Decode a NetBIOS Direct-TCP framed SMB2/3 packet.
pub fn decode_netbios_frame(raw: &[u8]) -> Option<SmbFrame> {
    if raw.len() < 4 + SMB2_HEADER_LEN || raw[0] != 0x00 {
        return None;
    }
    let len = ((raw[1] as usize) << 16) | ((raw[2] as usize) << 8) | (raw[3] as usize);
    if raw.len() < 4 + len {
        return None;
    }
    SmbFrame::from_bytes(&raw[4..4 + len])
}

// ---------------------------------------------------------------------------
// Share Export Table (`zima` LAN NAS Mounts)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ShareExport {
    pub name: String,
    pub mount_path: String,
    pub bucket_name: String,
    pub read_only: bool,
    pub browseable: bool,
    pub required_scope: String,
    pub comment: String,
}

#[derive(Clone, Debug, Default)]
pub struct ShareTable {
    exports: BTreeMap<String, ShareExport>,
}

impl ShareTable {
    pub fn new() -> Self {
        Self::default()
    }

    /// Standard `zima` LAN NAS share exports (`/srv/media`, `/srv/photos`, `/srv/cloud`).
    pub fn zima_defaults() -> Self {
        let mut t = Self::new();
        t.add_share(ShareExport {
            name: String::from("media"),
            mount_path: String::from("/srv/media"),
            bucket_name: String::from("media"),
            read_only: false,
            browseable: true,
            required_scope: String::from("smb:media"),
            comment: String::from("Zima Media Library (Movies, TV, Audio)"),
        });
        t.add_share(ShareExport {
            name: String::from("photos"),
            mount_path: String::from("/srv/photos"),
            bucket_name: String::from("photos"),
            read_only: false,
            browseable: true,
            required_scope: String::from("smb:photos"),
            comment: String::from("Gaze Photo & Video Archive"),
        });
        t.add_share(ShareExport {
            name: String::from("cloud"),
            mount_path: String::from("/srv/cloud"),
            bucket_name: String::from("cloud"),
            read_only: false,
            browseable: true,
            required_scope: String::from("smb:cloud"),
            comment: String::from("Quil Cloud & Personal Vault"),
        });
        t
    }

    pub fn add_share(&mut self, share: ShareExport) {
        self.exports.insert(share.name.to_ascii_lowercase(), share);
    }

    pub fn get(&self, name: &str) -> Option<&ShareExport> {
        self.exports.get(&name.to_ascii_lowercase())
    }

    pub fn list(&self) -> Vec<&ShareExport> {
        self.exports.values().collect()
    }
}

// ---------------------------------------------------------------------------
// Multipass / Shibari Token Binding
// ---------------------------------------------------------------------------

/// Mint a Shibari/Multipass SMB3 session token (`shibari:<principal>:<hmac_hex>`).
pub fn mint_shibari_token(secret: &[u8], principal: &str) -> String {
    let mac = hmac_sha256(secret, format!("smb3:shibari:{principal}").as_bytes());
    format!("shibari:{}:{}", principal, &hex_encode(&mac)[..32])
}

/// Verify a Shibari/Multipass SMB3 session token, returning the authenticated principal.
pub fn verify_shibari_token(secret: &[u8], token: &str) -> Option<String> {
    let rest = token.trim().strip_prefix("shibari:")?;
    let (principal, provided_hex) = rest.split_once(':')?;
    if principal.is_empty() || provided_hex.len() != 32 {
        return None;
    }
    let expected = hmac_sha256(secret, format!("smb3:shibari:{principal}").as_bytes());
    let expected_hex = &hex_encode(&expected)[..32];
    if constant_time_eq(provided_hex.as_bytes(), expected_hex.as_bytes()) {
        Some(String::from(principal))
    } else {
        None
    }
}

// ---------------------------------------------------------------------------
// SMB3 Server State Machine
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct SmbSession {
    pub session_id: u64,
    pub principal: String,
    pub dialect: SmbDialect,
    pub signing_key: [u8; 32],
    pub created_at_ms: u64,
}

#[derive(Clone, Debug)]
pub struct SmbTree {
    pub tree_id: u32,
    pub session_id: u64,
    pub share_name: String,
    pub bucket_name: String,
    pub read_only: bool,
}

#[derive(Clone, Debug)]
pub struct OpenHandle {
    pub file_id: [u8; 16],
    pub tree_id: u32,
    pub session_id: u64,
    pub bucket_name: String,
    pub key: String,
    pub is_dir: bool,
    pub writable: bool,
}

pub struct Smb3Server {
    pub server_guid: [u8; 16],
    pub shares: ShareTable,
    shibari_secret: Vec<u8>,
    negotiated_dialect: SmbDialect,
    sessions: BTreeMap<u64, SmbSession>,
    trees: BTreeMap<u32, SmbTree>,
    handles: BTreeMap<[u8; 16], OpenHandle>,
    next_session_id: u64,
    next_tree_id: u32,
    next_handle_seq: u64,
}

impl Default for Smb3Server {
    fn default() -> Self {
        Self::new(ShareTable::zima_defaults(), b"sex-vault-shibari-smb3-key")
    }
}

impl Smb3Server {
    pub fn new(shares: ShareTable, shibari_secret: &[u8]) -> Self {
        let digest = sha256(b"sex-vault-zima-smb3-guid");
        let mut guid = [0u8; 16];
        guid.copy_from_slice(&digest[..16]);
        Self {
            server_guid: guid,
            shares,
            shibari_secret: shibari_secret.to_vec(),
            negotiated_dialect: SmbDialect::Smb311,
            sessions: BTreeMap::new(),
            trees: BTreeMap::new(),
            handles: BTreeMap::new(),
            next_session_id: 0x0001_0000,
            next_tree_id: 1,
            next_handle_seq: 1,
        }
    }

    pub fn active_session_count(&self) -> usize {
        self.sessions.len()
    }

    pub fn active_tree_count(&self) -> usize {
        self.trees.len()
    }

    pub fn open_handle_count(&self) -> usize {
        self.handles.len()
    }

    pub fn negotiated_dialect(&self) -> SmbDialect {
        self.negotiated_dialect
    }

    /// Process a single decoded SMB2/SMB3 wire frame against the backing [`ObjectStorage`].
    pub fn handle_frame<S: ObjectStorage>(
        &mut self,
        req: &SmbFrame,
        storage: &mut S,
        now_ms: u64,
    ) -> SmbFrame {
        match req.header.command {
            SmbCommand::Negotiate => self.handle_negotiate(req),
            SmbCommand::SessionSetup => self.handle_session_setup(req, now_ms),
            SmbCommand::Logoff => self.handle_logoff(req),
            SmbCommand::TreeConnect => self.handle_tree_connect(req, storage, now_ms),
            SmbCommand::TreeDisconnect => self.handle_tree_disconnect(req),
            SmbCommand::Create => self.handle_create(req, storage, now_ms),
            SmbCommand::Read => self.handle_read(req, storage),
            SmbCommand::Write => self.handle_write(req, storage, now_ms),
            SmbCommand::QueryDirectory => self.handle_query_directory(req, storage),
            SmbCommand::Close => self.handle_close(req),
            SmbCommand::Echo => self.reply(req, NtStatus::Success, alloc::vec![4, 0, 0, 0]),
        }
    }

    fn reply(&self, req: &SmbFrame, status: NtStatus, payload: Vec<u8>) -> SmbFrame {
        let mut hdr = Smb2Header {
            credit_charge: req.header.credit_charge.max(1),
            status: status as u32,
            command: req.header.command,
            credit_req_resp: req.header.credit_req_resp.max(1),
            flags: SMB2_FLAGS_SERVER_TO_REDIR,
            next_command: 0,
            message_id: req.header.message_id,
            tree_id: req.header.tree_id,
            session_id: req.header.session_id,
            signature: [0u8; 16],
        };
        if let Some(sess) = self.sessions.get(&hdr.session_id) {
            hdr.flags |= SMB2_FLAGS_SIGNED;
            let mut msg = hdr.serialize().to_vec();
            msg.extend_from_slice(&payload);
            let mac = hmac_sha256(&sess.signing_key, &msg);
            hdr.signature.copy_from_slice(&mac[..16]);
        }
        SmbFrame {
            header: hdr,
            payload,
        }
    }

    fn handle_negotiate(&mut self, req: &SmbFrame) -> SmbFrame {
        if req.payload.len() < 4 {
            return self.reply(req, NtStatus::InvalidParameter, Vec::new());
        }
        let count = u16::from_le_bytes([req.payload[2], req.payload[3]]) as usize;
        let offset = if req.payload.len() >= 36 + count * 2 {
            36
        } else if req.payload.len() >= 4 + count * 2 {
            4
        } else {
            return self.reply(req, NtStatus::InvalidParameter, Vec::new());
        };
        let mut best: Option<SmbDialect> = None;
        for i in 0..count {
            let p = offset + i * 2;
            let raw = u16::from_le_bytes([req.payload[p], req.payload[p + 1]]);
            if let Some(d) = SmbDialect::from_u16(raw) {
                best = Some(match best {
                    Some(cur) if cur >= d => cur,
                    _ => d,
                });
            }
        }
        let Some(chosen) = best else {
            return self.reply(req, NtStatus::NotSupported, Vec::new());
        };
        self.negotiated_dialect = chosen;

        let mut body = alloc::vec![0u8; 64];
        body[0..2].copy_from_slice(&65u16.to_le_bytes());
        body[2..4].copy_from_slice(&0x0001u16.to_le_bytes());
        body[4..6].copy_from_slice(&(chosen as u16).to_le_bytes());
        body[8..24].copy_from_slice(&self.server_guid);
        let max_io: u32 = 1024 * 1024;
        body[28..32].copy_from_slice(&max_io.to_le_bytes());
        body[32..36].copy_from_slice(&max_io.to_le_bytes());
        body[36..40].copy_from_slice(&max_io.to_le_bytes());
        self.reply(req, NtStatus::Success, body)
    }

    fn handle_session_setup(&mut self, req: &SmbFrame, now_ms: u64) -> SmbFrame {
        let token = core::str::from_utf8(&req.payload).unwrap_or("").trim();
        let Some(principal) = verify_shibari_token(&self.shibari_secret, token) else {
            return self.reply(req, NtStatus::AccessDenied, Vec::new());
        };
        self.next_session_id += 1;
        let sid = self.next_session_id;
        let signing_key = hmac_sha256(
            &self.shibari_secret,
            format!("smb3-session-key:{sid}:{principal}").as_bytes(),
        );
        self.sessions.insert(
            sid,
            SmbSession {
                session_id: sid,
                principal,
                dialect: self.negotiated_dialect,
                signing_key,
                created_at_ms: now_ms,
            },
        );

        let mut resp_req = req.clone();
        resp_req.header.session_id = sid;
        let mut body = alloc::vec![0u8; 8];
        body[0..2].copy_from_slice(&9u16.to_le_bytes());
        self.reply(&resp_req, NtStatus::Success, body)
    }

    fn handle_logoff(&mut self, req: &SmbFrame) -> SmbFrame {
        let sid = req.header.session_id;
        if self.sessions.remove(&sid).is_none() {
            return self.reply(req, NtStatus::UserSessionDeleted, Vec::new());
        }
        self.trees.retain(|_, t| t.session_id != sid);
        self.handles.retain(|_, h| h.session_id != sid);
        self.reply(req, NtStatus::Success, alloc::vec![4, 0, 0, 0])
    }

    fn handle_tree_connect<S: ObjectStorage>(
        &mut self,
        req: &SmbFrame,
        storage: &mut S,
        now_ms: u64,
    ) -> SmbFrame {
        if !self.sessions.contains_key(&req.header.session_id) {
            return self.reply(req, NtStatus::UserSessionDeleted, Vec::new());
        }
        let raw_path = core::str::from_utf8(&req.payload).unwrap_or("").trim();
        let share_name = raw_path
            .rsplit(|c| c == '\\' || c == '/')
            .find(|seg| !seg.is_empty())
            .unwrap_or("");
        let Some(export) = self.shares.get(share_name).cloned() else {
            return self.reply(req, NtStatus::BadNetworkName, Vec::new());
        };
        if !storage.bucket_exists(&export.bucket_name) {
            let _ = storage.create_bucket(&export.bucket_name, now_ms);
        }
        let tid = self.next_tree_id;
        self.next_tree_id += 1;
        self.trees.insert(
            tid,
            SmbTree {
                tree_id: tid,
                session_id: req.header.session_id,
                share_name: export.name,
                bucket_name: export.bucket_name,
                read_only: export.read_only,
            },
        );

        let mut resp_req = req.clone();
        resp_req.header.tree_id = tid;
        let mut body = alloc::vec![0u8; 16];
        body[0..2].copy_from_slice(&16u16.to_le_bytes());
        body[2] = 0x01;
        self.reply(&resp_req, NtStatus::Success, body)
    }

    fn handle_tree_disconnect(&mut self, req: &SmbFrame) -> SmbFrame {
        let tid = req.header.tree_id;
        if self.trees.remove(&tid).is_none() {
            return self.reply(req, NtStatus::BadNetworkName, Vec::new());
        }
        self.handles.retain(|_, h| h.tree_id != tid);
        self.reply(req, NtStatus::Success, alloc::vec![4, 0, 0, 0])
    }

    fn handle_create<S: ObjectStorage>(
        &mut self,
        req: &SmbFrame,
        storage: &mut S,
        now_ms: u64,
    ) -> SmbFrame {
        let Some(tree) = self.trees.get(&req.header.tree_id).cloned() else {
            return self.reply(req, NtStatus::BadNetworkName, Vec::new());
        };
        if tree.session_id != req.header.session_id {
            return self.reply(req, NtStatus::AccessDenied, Vec::new());
        }
        if req.payload.is_empty() {
            return self.reply(req, NtStatus::InvalidParameter, Vec::new());
        }
        let flags = req.payload[0];
        let create_if_missing = (flags & 0x01) != 0;
        let is_dir = (flags & 0x02) != 0;
        let rel = core::str::from_utf8(&req.payload[1..])
            .unwrap_or("")
            .trim()
            .replace('\\', "/")
            .trim_start_matches('/')
            .to_string();

        if create_if_missing && tree.read_only {
            return self.reply(req, NtStatus::AccessDenied, Vec::new());
        }

        if !is_dir && !rel.is_empty() && storage.head_object(&tree.bucket_name, &rel).is_err() {
            if create_if_missing {
                let _ = storage.put_object(
                    &tree.bucket_name,
                    &rel,
                    "application/octet-stream",
                    BTreeMap::new(),
                    Vec::new(),
                    now_ms,
                );
            } else {
                return self.reply(req, NtStatus::ObjectNameNotFound, Vec::new());
            }
        }

        let seq = self.next_handle_seq;
        self.next_handle_seq += 1;
        let mut file_id = [0u8; 16];
        file_id[0..8].copy_from_slice(&seq.to_le_bytes());
        file_id[8..12].copy_from_slice(&tree.tree_id.to_le_bytes());

        self.handles.insert(
            file_id,
            OpenHandle {
                file_id,
                tree_id: tree.tree_id,
                session_id: tree.session_id,
                bucket_name: tree.bucket_name,
                key: rel,
                is_dir,
                writable: !tree.read_only,
            },
        );

        let mut body = Vec::with_capacity(18);
        body.extend_from_slice(&89u16.to_le_bytes());
        body.extend_from_slice(&file_id);
        self.reply(req, NtStatus::Success, body)
    }

    fn handle_read<S: ObjectStorage>(&mut self, req: &SmbFrame, storage: &S) -> SmbFrame {
        if req.payload.len() < 28 {
            return self.reply(req, NtStatus::InvalidParameter, Vec::new());
        }
        let mut file_id = [0u8; 16];
        file_id.copy_from_slice(&req.payload[0..16]);
        let offset = u64::from_le_bytes(req.payload[16..24].try_into().unwrap());
        let length = u32::from_le_bytes(req.payload[24..28].try_into().unwrap()) as usize;

        let Some(handle) = self.handles.get(&file_id) else {
            return self.reply(req, NtStatus::FileClosed, Vec::new());
        };
        if handle.session_id != req.header.session_id {
            return self.reply(req, NtStatus::AccessDenied, Vec::new());
        }
        let Ok(slice) = storage.get_object(&handle.bucket_name, &handle.key, None) else {
            return self.reply(req, NtStatus::ObjectNameNotFound, Vec::new());
        };
        let start = (offset as usize).min(slice.data.len());
        let end = start.saturating_add(length).min(slice.data.len());
        let chunk = &slice.data[start..end];

        let mut body = Vec::with_capacity(8 + chunk.len());
        body.extend_from_slice(&17u16.to_le_bytes());
        body.extend_from_slice(&(chunk.len() as u32).to_le_bytes());
        body.extend_from_slice(&0u16.to_le_bytes());
        body.extend_from_slice(chunk);
        self.reply(req, NtStatus::Success, body)
    }

    fn handle_write<S: ObjectStorage>(
        &mut self,
        req: &SmbFrame,
        storage: &mut S,
        now_ms: u64,
    ) -> SmbFrame {
        if req.payload.len() < 24 {
            return self.reply(req, NtStatus::InvalidParameter, Vec::new());
        }
        let mut file_id = [0u8; 16];
        file_id.copy_from_slice(&req.payload[0..16]);
        let offset = u64::from_le_bytes(req.payload[16..24].try_into().unwrap()) as usize;
        let data = &req.payload[24..];

        let Some(handle) = self.handles.get(&file_id).cloned() else {
            return self.reply(req, NtStatus::FileClosed, Vec::new());
        };
        if handle.session_id != req.header.session_id || !handle.writable {
            return self.reply(req, NtStatus::AccessDenied, Vec::new());
        }

        let mut buf = storage
            .get_object(&handle.bucket_name, &handle.key, None)
            .map(|s| s.data)
            .unwrap_or_default();
        let end = offset.saturating_add(data.len());
        if buf.len() < end {
            buf.resize(end, 0);
        }
        buf[offset..end].copy_from_slice(data);

        if storage
            .put_object(
                &handle.bucket_name,
                &handle.key,
                "application/octet-stream",
                BTreeMap::new(),
                buf,
                now_ms,
            )
            .is_err()
        {
            return self.reply(req, NtStatus::InvalidParameter, Vec::new());
        }

        let mut body = Vec::with_capacity(8);
        body.extend_from_slice(&17u16.to_le_bytes());
        body.extend_from_slice(&(data.len() as u32).to_le_bytes());
        body.extend_from_slice(&0u16.to_le_bytes());
        self.reply(req, NtStatus::Success, body)
    }

    fn handle_query_directory<S: ObjectStorage>(
        &mut self,
        req: &SmbFrame,
        storage: &S,
    ) -> SmbFrame {
        if req.payload.len() < 16 {
            return self.reply(req, NtStatus::InvalidParameter, Vec::new());
        }
        let mut file_id = [0u8; 16];
        file_id.copy_from_slice(&req.payload[0..16]);
        let Some(handle) = self.handles.get(&file_id) else {
            return self.reply(req, NtStatus::FileClosed, Vec::new());
        };
        if handle.session_id != req.header.session_id {
            return self.reply(req, NtStatus::AccessDenied, Vec::new());
        }
        let prefix = if handle.key.is_empty() {
            String::new()
        } else if handle.key.ends_with('/') {
            handle.key.clone()
        } else {
            format!("{}/", handle.key)
        };
        let Ok(list) = storage.list_objects_v2(&ListObjectsV2Request {
            bucket: handle.bucket_name.clone(),
            prefix,
            delimiter: Some(String::from("/")),
            continuation_token: None,
            max_keys: 1000,
        }) else {
            return self.reply(req, NtStatus::ObjectNameNotFound, Vec::new());
        };

        let mut listing = String::new();
        for p in &list.common_prefixes {
            listing.push_str("D:");
            listing.push_str(p);
            listing.push('\n');
        }
        for obj in &list.contents {
            listing.push_str(&format!("F:{}:{}\n", obj.key, obj.size));
        }
        if listing.is_empty() {
            return self.reply(req, NtStatus::NoMoreFiles, Vec::new());
        }
        self.reply(req, NtStatus::Success, listing.into_bytes())
    }

    fn handle_close(&mut self, req: &SmbFrame) -> SmbFrame {
        if req.payload.len() < 16 {
            return self.reply(req, NtStatus::InvalidParameter, Vec::new());
        }
        let mut file_id = [0u8; 16];
        file_id.copy_from_slice(&req.payload[0..16]);
        if self.handles.remove(&file_id).is_none() {
            return self.reply(req, NtStatus::FileClosed, Vec::new());
        }
        self.reply(req, NtStatus::Success, alloc::vec![60, 0, 0, 0])
    }
}

// ---------------------------------------------------------------------------
// Wire Request Builders
// ---------------------------------------------------------------------------

pub fn build_negotiate_req(message_id: u64, dialects: &[SmbDialect]) -> SmbFrame {
    let mut payload = Vec::with_capacity(4 + dialects.len() * 2);
    payload.extend_from_slice(&36u16.to_le_bytes());
    payload.extend_from_slice(&(dialects.len() as u16).to_le_bytes());
    for &d in dialects {
        payload.extend_from_slice(&(d as u16).to_le_bytes());
    }
    SmbFrame {
        header: Smb2Header::new_request(SmbCommand::Negotiate, message_id, 0, 0),
        payload,
    }
}

pub fn build_session_setup_req(message_id: u64, shibari_token: &str) -> SmbFrame {
    SmbFrame {
        header: Smb2Header::new_request(SmbCommand::SessionSetup, message_id, 0, 0),
        payload: shibari_token.as_bytes().to_vec(),
    }
}

pub fn build_tree_connect_req(message_id: u64, session_id: u64, unc_path: &str) -> SmbFrame {
    SmbFrame {
        header: Smb2Header::new_request(SmbCommand::TreeConnect, message_id, session_id, 0),
        payload: unc_path.as_bytes().to_vec(),
    }
}

pub fn build_create_req(
    message_id: u64,
    session_id: u64,
    tree_id: u32,
    rel_path: &str,
    create_if_missing: bool,
    is_dir: bool,
) -> SmbFrame {
    let mut flags = 0u8;
    if create_if_missing {
        flags |= 0x01;
    }
    if is_dir {
        flags |= 0x02;
    }
    let mut payload = Vec::with_capacity(1 + rel_path.len());
    payload.push(flags);
    payload.extend_from_slice(rel_path.as_bytes());
    SmbFrame {
        header: Smb2Header::new_request(SmbCommand::Create, message_id, session_id, tree_id),
        payload,
    }
}

pub fn build_write_req(
    message_id: u64,
    session_id: u64,
    tree_id: u32,
    file_id: [u8; 16],
    offset: u64,
    data: &[u8],
) -> SmbFrame {
    let mut payload = Vec::with_capacity(24 + data.len());
    payload.extend_from_slice(&file_id);
    payload.extend_from_slice(&offset.to_le_bytes());
    payload.extend_from_slice(data);
    SmbFrame {
        header: Smb2Header::new_request(SmbCommand::Write, message_id, session_id, tree_id),
        payload,
    }
}

pub fn build_read_req(
    message_id: u64,
    session_id: u64,
    tree_id: u32,
    file_id: [u8; 16],
    offset: u64,
    length: u32,
) -> SmbFrame {
    let mut payload = Vec::with_capacity(28);
    payload.extend_from_slice(&file_id);
    payload.extend_from_slice(&offset.to_le_bytes());
    payload.extend_from_slice(&length.to_le_bytes());
    SmbFrame {
        header: Smb2Header::new_request(SmbCommand::Read, message_id, session_id, tree_id),
        payload,
    }
}

pub fn build_query_dir_req(
    message_id: u64,
    session_id: u64,
    tree_id: u32,
    file_id: [u8; 16],
) -> SmbFrame {
    SmbFrame {
        header: Smb2Header::new_request(SmbCommand::QueryDirectory, message_id, session_id, tree_id),
        payload: file_id.to_vec(),
    }
}

pub fn build_close_req(
    message_id: u64,
    session_id: u64,
    tree_id: u32,
    file_id: [u8; 16],
) -> SmbFrame {
    SmbFrame {
        header: Smb2Header::new_request(SmbCommand::Close, message_id, session_id, tree_id),
        payload: file_id.to_vec(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::s3::MemoryStorage;

    #[test]
    fn smb3_full_session_lifecycle_over_zima_shares() {
        let secret = b"zima-shibari-test-secret";
        let mut srv = Smb3Server::new(ShareTable::zima_defaults(), secret);
        let mut store = MemoryStorage::new();

        let neg_req = build_negotiate_req(1, &[SmbDialect::Smb210, SmbDialect::Smb311]);
        let wire = encode_netbios_frame(&neg_req);
        let decoded = decode_netbios_frame(&wire).expect("netbios decode");
        let neg_resp = srv.handle_frame(&decoded, &mut store, 1_000);
        assert_eq!(neg_resp.header.status, NtStatus::Success as u32);
        assert_eq!(srv.negotiated_dialect(), SmbDialect::Smb311);

        let bad = srv.handle_frame(
            &build_session_setup_req(2, "shibari:eve:00000000000000000000000000000000"),
            &mut store,
            1_001,
        );
        assert_eq!(bad.header.status, NtStatus::AccessDenied as u32);

        let token = mint_shibari_token(secret, "alice");
        let setup_resp = srv.handle_frame(&build_session_setup_req(3, &token), &mut store, 1_002);
        assert_eq!(setup_resp.header.status, NtStatus::Success as u32);
        let sid = setup_resp.header.session_id;
        assert!(sid > 0);
        assert_ne!(setup_resp.header.flags & SMB2_FLAGS_SIGNED, 0);

        let tc_resp = srv.handle_frame(
            &build_tree_connect_req(4, sid, r"\\zima\photos"),
            &mut store,
            1_003,
        );
        assert_eq!(tc_resp.header.status, NtStatus::Success as u32);
        let tid = tc_resp.header.tree_id;

        let cr_resp = srv.handle_frame(
            &build_create_req(5, sid, tid, r"2026\vacation.txt", true, false),
            &mut store,
            1_004,
        );
        assert_eq!(cr_resp.header.status, NtStatus::Success as u32);
        let mut fid = [0u8; 16];
        fid.copy_from_slice(&cr_resp.payload[2..18]);

        let wr_resp = srv.handle_frame(
            &build_write_req(6, sid, tid, fid, 0, b"Hello Zima SMB3!"),
            &mut store,
            1_005,
        );
        assert_eq!(wr_resp.header.status, NtStatus::Success as u32);

        let rd_resp = srv.handle_frame(&build_read_req(7, sid, tid, fid, 6, 10), &mut store, 1_006);
        assert_eq!(rd_resp.header.status, NtStatus::Success as u32);
        assert_eq!(&rd_resp.payload[8..], b"Zima SMB3!");

        let cl_resp = srv.handle_frame(&build_close_req(8, sid, tid, fid), &mut store, 1_007);
        assert_eq!(cl_resp.header.status, NtStatus::Success as u32);

        let dir_resp = srv.handle_frame(
            &build_create_req(9, sid, tid, "2026", false, true),
            &mut store,
            1_008,
        );
        let mut dir_fid = [0u8; 16];
        dir_fid.copy_from_slice(&dir_resp.payload[2..18]);
        let qd_resp = srv.handle_frame(&build_query_dir_req(10, sid, tid, dir_fid), &mut store, 1_009);
        assert_eq!(qd_resp.header.status, NtStatus::Success as u32);
        let listing = core::str::from_utf8(&qd_resp.payload).unwrap();
        assert!(listing.contains("F:2026/vacation.txt:16"));
    }
}
