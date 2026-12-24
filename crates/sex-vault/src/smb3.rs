// SPDX-License-Identifier: GPL-3.0-only
//! SMB2 / SMB3 LAN File-Sharing Protocol Core (Samba Replacement) for SexOS `sex-vault`.
//!
//! Pure `#![no_std]` + `alloc` implementation of the SMB2/3 wire header, NetBIOS session
//! framing, dialect negotiation (up to SMB 3.1.1), Multipass/Shibari token-bound
//! `SessionSetup`, `TreeConnect` against `zima` NAS share exports (`/srv/media`,
//! `/srv/photos`, `/srv/cloud`), and `Create` / `Read` / `Write` / `QueryDirectory` / `Close`
//! mapped directly over [`crate::s3::ObjectStorage`].

use crate::s3::{ListObjectsV2Request, ObjectStorage, S3Error};
use crate::util::{constant_time_eq, hex_encode, hmac_sha256, sha256};
use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use hmac::{Hmac, Mac};
use sha2::Sha256;

type HmacSha256 = Hmac<Sha256>;

/// SMB2/SMB3 4-byte protocol identifier (`\xFESMB`).
pub const SMB2_PROTOCOL_ID: [u8; 4] = [0xFE, b'S', b'M', b'B'];
/// Fixed SMB2/3 wire header size in bytes.
pub const SMB2_HEADER_LEN: usize = 64;
/// Header flag: packet is a server-to-client response.
pub const SMB2_FLAGS_SERVER_TO_REDIR: u32 = 0x0000_0001;
/// Header flag: asynchronous command header layout (unsupported).
pub const SMB2_FLAGS_ASYNC_COMMAND: u32 = 0x0000_0002;
/// Header flag: packet is signed with the session signing key.
pub const SMB2_FLAGS_SIGNED: u32 = 0x0000_0008;
/// Negotiate security mode bit: signing is enabled.
pub const SMB2_NEGOTIATE_SIGNING_ENABLED: u16 = 0x0001;
/// Negotiate security mode bit: signing is required on authenticated sessions.
pub const SMB2_NEGOTIATE_SIGNING_REQUIRED: u16 = 0x0002;
/// Maximum single Read/Write payload size in bytes (1 MiB, matches negotiated `MaxReadSize`/`MaxWriteSize`).
pub const MAX_SMB_IO_BYTES: usize = 1024 * 1024;
/// Maximum file size permitted for SMB3 writes (16 MiB).
pub const MAX_SMB_FILE_BYTES: usize = 16 * 1024 * 1024;
/// Direct-TCP NetBIOS 24-bit payload length ceiling.
const NETBIOS_MAX_FRAME_LEN: usize = 0x00FF_FFFF;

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
    pub reserved: u32,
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
            reserved: 0,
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
        buf[32..36].copy_from_slice(&self.reserved.to_le_bytes());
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
            reserved: u32::from_le_bytes([raw[32], raw[33], raw[34], raw[35]]),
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

/// Fallibly wrap an SMB2/3 frame in a 4-byte NetBIOS Direct-TCP length prefix (port 445).
/// Returns `None` if the frame exceeds the 24-bit NetBIOS payload limit.
pub fn try_encode_netbios_frame(frame: &SmbFrame) -> Option<Vec<u8>> {
    let body_len = SMB2_HEADER_LEN.checked_add(frame.payload.len())?;
    if body_len > NETBIOS_MAX_FRAME_LEN {
        return None;
    }
    let body = frame.to_bytes();
    let len = body.len() as u32;
    let mut out = Vec::with_capacity(4 + body.len());
    out.push(0x00);
    out.push(((len >> 16) & 0xFF) as u8);
    out.push(((len >> 8) & 0xFF) as u8);
    out.push((len & 0xFF) as u8);
    out.extend_from_slice(&body);
    Some(out)
}

/// Wrap an SMB2/3 frame in a 4-byte NetBIOS Direct-TCP length prefix (port 445).
pub fn encode_netbios_frame(frame: &SmbFrame) -> Vec<u8> {
    try_encode_netbios_frame(frame).expect("SMB2/3 NetBIOS frame exceeds 24-bit length limit")
}

/// Decode a NetBIOS Direct-TCP framed SMB2/3 packet.
pub fn decode_netbios_frame(raw: &[u8]) -> Option<SmbFrame> {
    if raw.len() < 4 + SMB2_HEADER_LEN || raw[0] != 0x00 {
        return None;
    }
    let len = ((raw[1] as usize) << 16) | ((raw[2] as usize) << 8) | (raw[3] as usize);
    if len < SMB2_HEADER_LEN || len > NETBIOS_MAX_FRAME_LEN {
        return None;
    }
    match raw.len().checked_sub(4) {
        Some(rem) if rem >= len => SmbFrame::from_bytes(&raw[4..4 + len]),
        _ => None,
    }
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

/// Derive the 32-byte per-session HMAC-SHA256 signing key.
pub fn derive_session_signing_key(secret: &[u8], session_id: u64, principal: &str) -> [u8; 32] {
    hmac_sha256(
        secret,
        format!("smb3-session-key:{session_id}:{principal}").as_bytes(),
    )
}

fn init_frame_hmac(signing_key: &[u8], header: &Smb2Header, payload: &[u8]) -> Option<HmacSha256> {
    let mut raw_hdr = header.serialize();
    raw_hdr[48..64].fill(0);
    let Ok(mut mac) = HmacSha256::new_from_slice(signing_key) else {
        return None;
    };
    mac.update(&raw_hdr);
    mac.update(payload);
    Some(mac)
}

/// Compute the 16-byte SMB2/SMB3 HMAC-SHA256 frame signature without copying `payload`.
pub fn compute_frame_signature(
    signing_key: &[u8],
    header: &Smb2Header,
    payload: &[u8],
) -> [u8; 16] {
    let mut sig = [0u8; 16];
    if let Some(mac) = init_frame_hmac(signing_key, header, payload) {
        let out = mac.finalize().into_bytes();
        sig.copy_from_slice(&out[..16]);
    }
    sig
}

/// Set `SMB2_FLAGS_SIGNED` and populate `frame.header.signature` with `signing_key`.
pub fn sign_frame(frame: &mut SmbFrame, signing_key: &[u8]) {
    let orig_flags = frame.header.flags;
    frame.header.flags |= SMB2_FLAGS_SIGNED;
    if let Some(mac) = init_frame_hmac(signing_key, &frame.header, &frame.payload) {
        let out = mac.finalize().into_bytes();
        frame.header.signature.copy_from_slice(&out[..16]);
    } else {
        frame.header.flags = orig_flags;
    }
}

fn read_u32_le(bytes: &[u8]) -> Option<u32> {
    let arr: [u8; 4] = bytes.try_into().ok()?;
    Some(u32::from_le_bytes(arr))
}

fn read_u64_le(bytes: &[u8]) -> Option<u64> {
    let arr: [u8; 8] = bytes.try_into().ok()?;
    Some(u64::from_le_bytes(arr))
}

fn s3_err_to_nt_status(err: &S3Error) -> NtStatus {
    match err {
        S3Error::NoSuchBucket => NtStatus::BadNetworkName,
        S3Error::NoSuchKey => NtStatus::ObjectNameNotFound,
        S3Error::AccessDenied => NtStatus::AccessDenied,
        _ => NtStatus::InvalidParameter,
    }
}

fn is_invalid_smb_segment(seg: &str) -> bool {
    seg.is_empty() || seg.trim() != seg || seg == "." || seg == ".." || seg.ends_with('.')
}

/// Validate and normalize an SMB3 share-relative path into a canonical `/`-separated key.
fn validate_relative_path(raw_bytes: &[u8], is_dir: bool) -> Result<String, NtStatus> {
    let raw = core::str::from_utf8(raw_bytes).map_err(|_| NtStatus::InvalidParameter)?;
    if raw.chars().any(|c| c == '\0' || c.is_control()) || raw != raw.trim() {
        return Err(NtStatus::InvalidParameter);
    }
    let has_bs = raw.contains('\\');
    let has_fs = raw.contains('/');
    if (has_bs && has_fs) || raw.starts_with('/') || raw.starts_with('\\') || raw.contains(':') {
        return Err(NtStatus::InvalidParameter);
    }
    if raw.is_empty() {
        return if is_dir {
            Ok(String::new())
        } else {
            Err(NtStatus::InvalidParameter)
        };
    }

    let sep = if has_bs { '\\' } else { '/' };
    let body = if let Some(stripped) = raw.strip_suffix(sep) {
        if !is_dir {
            return Err(NtStatus::InvalidParameter);
        }
        stripped
    } else {
        raw
    };

    let mut normalized = String::with_capacity(body.len());
    for (i, seg) in body.split(sep).enumerate() {
        if is_invalid_smb_segment(seg) {
            return Err(NtStatus::InvalidParameter);
        }
        if i > 0 {
            normalized.push('/');
        }
        normalized.push_str(seg);
    }
    Ok(normalized)
}

/// Validate an SMB3 `TreeConnect` UNC target (`\\server\share` or `//server/share` or bare `share`).
fn validate_unc_share(raw_bytes: &[u8]) -> Result<&str, NtStatus> {
    let raw = core::str::from_utf8(raw_bytes).map_err(|_| NtStatus::InvalidParameter)?;
    if raw.chars().any(|c| c == '\0' || c.is_control()) || raw != raw.trim() {
        return Err(NtStatus::InvalidParameter);
    }
    if raw.is_empty() {
        return Err(NtStatus::BadNetworkName);
    }
    let has_bs = raw.contains('\\');
    let has_fs = raw.contains('/');
    if (has_bs && has_fs) || raw.contains(':') {
        return Err(NtStatus::InvalidParameter);
    }
    if !has_bs && !has_fs {
        return if is_invalid_smb_segment(raw) {
            Err(NtStatus::InvalidParameter)
        } else {
            Ok(raw)
        };
    }

    let (prefix, sep) = if has_bs { (r"\\", '\\') } else { ("//", '/') };
    let rest = raw.strip_prefix(prefix).ok_or(NtStatus::InvalidParameter)?;
    let rest = rest.strip_suffix(sep).unwrap_or(rest);
    let mut parts = rest.split(sep);
    let server = parts.next().ok_or(NtStatus::InvalidParameter)?;
    let share = parts.next().ok_or(NtStatus::InvalidParameter)?;
    if parts.next().is_some() || is_invalid_smb_segment(server) || is_invalid_smb_segment(share) {
        return Err(NtStatus::InvalidParameter);
    }
    Ok(share)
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
    has_negotiated: bool,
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
            has_negotiated: false,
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
        if let Err(status) = self.authorize_request(req) {
            return self.reply_unsigned(req, status, Vec::new());
        }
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

    fn authorize_request(&self, req: &SmbFrame) -> Result<(), NtStatus> {
        if (req.header.flags & SMB2_FLAGS_SERVER_TO_REDIR) != 0 {
            return Err(NtStatus::AccessDenied);
        }
        if (req.header.flags & SMB2_FLAGS_ASYNC_COMMAND) != 0 || req.header.next_command != 0 {
            return Err(NtStatus::NotSupported);
        }
        let sid = req.header.session_id;
        let signed = (req.header.flags & SMB2_FLAGS_SIGNED) != 0;
        let allows_preauth = matches!(
            req.header.command,
            SmbCommand::Negotiate | SmbCommand::SessionSetup | SmbCommand::Echo
        );

        if allows_preauth && sid == 0 {
            return if signed {
                Err(NtStatus::AccessDenied)
            } else {
                Ok(())
            };
        }

        let Some(sess) = self.sessions.get(&sid) else {
            return Err(NtStatus::UserSessionDeleted);
        };
        if !signed {
            return Err(NtStatus::AccessDenied);
        }
        let Some(mac) = init_frame_hmac(&sess.signing_key, &req.header, &req.payload) else {
            return Err(NtStatus::AccessDenied);
        };
        if mac.verify_truncated_left(&req.header.signature).is_err() {
            return Err(NtStatus::AccessDenied);
        }
        Ok(())
    }

    fn build_reply_header(
        req: &SmbFrame,
        session_id: u64,
        tree_id: u32,
        status: NtStatus,
    ) -> Smb2Header {
        Smb2Header {
            credit_charge: req.header.credit_charge.max(1),
            status: status as u32,
            command: req.header.command,
            credit_req_resp: req.header.credit_req_resp.max(1),
            flags: SMB2_FLAGS_SERVER_TO_REDIR,
            next_command: 0,
            message_id: req.header.message_id,
            reserved: 0,
            tree_id,
            session_id,
            signature: [0u8; 16],
        }
    }

    fn reply_unsigned(&self, req: &SmbFrame, status: NtStatus, payload: Vec<u8>) -> SmbFrame {
        SmbFrame {
            header: Self::build_reply_header(req, req.header.session_id, req.header.tree_id, status),
            payload,
        }
    }

    fn reply_with_signing_key(
        &self,
        req: &SmbFrame,
        session_id: u64,
        tree_id: u32,
        status: NtStatus,
        payload: Vec<u8>,
        signing_key: &[u8],
    ) -> SmbFrame {
        let mut hdr = Self::build_reply_header(req, session_id, tree_id, status);
        hdr.flags |= SMB2_FLAGS_SIGNED;
        if let Some(mac) = init_frame_hmac(signing_key, &hdr, &payload) {
            let out = mac.finalize().into_bytes();
            hdr.signature.copy_from_slice(&out[..16]);
        } else {
            hdr.flags &= !SMB2_FLAGS_SIGNED;
        }
        SmbFrame {
            header: hdr,
            payload,
        }
    }

    fn reply(&self, req: &SmbFrame, status: NtStatus, payload: Vec<u8>) -> SmbFrame {
        self.reply_with_ids(req, req.header.session_id, req.header.tree_id, status, payload)
    }

    fn reply_with_ids(
        &self,
        req: &SmbFrame,
        session_id: u64,
        tree_id: u32,
        status: NtStatus,
        payload: Vec<u8>,
    ) -> SmbFrame {
        if let Some(sess) = self.sessions.get(&session_id) {
            self.reply_with_signing_key(req, session_id, tree_id, status, payload, &sess.signing_key)
        } else {
            SmbFrame {
                header: Self::build_reply_header(req, session_id, tree_id, status),
                payload,
            }
        }
    }

    fn handle_negotiate(&mut self, req: &SmbFrame) -> SmbFrame {
        if req.payload.len() < 4 {
            return self.reply(req, NtStatus::InvalidParameter, Vec::new());
        }
        let struct_size = u16::from_le_bytes([req.payload[0], req.payload[1]]);
        if struct_size != 36 {
            return self.reply(req, NtStatus::InvalidParameter, Vec::new());
        }
        let count = u16::from_le_bytes([req.payload[2], req.payload[3]]) as usize;
        let Some(dialects_bytes) = count.checked_mul(2) else {
            return self.reply(req, NtStatus::InvalidParameter, Vec::new());
        };
        let offset = if dialects_bytes
            .checked_add(36)
            .is_some_and(|need| req.payload.len() >= need)
        {
            36
        } else if dialects_bytes
            .checked_add(4)
            .is_some_and(|need| req.payload.len() >= need)
        {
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
        if (self.has_negotiated || !self.sessions.is_empty()) && chosen < self.negotiated_dialect {
            return self.reply(req, NtStatus::NotSupported, Vec::new());
        }
        self.negotiated_dialect = chosen;
        self.has_negotiated = true;

        let mut body = alloc::vec![0u8; 64];
        body[0..2].copy_from_slice(&65u16.to_le_bytes());
        body[2..4].copy_from_slice(
            &(SMB2_NEGOTIATE_SIGNING_ENABLED | SMB2_NEGOTIATE_SIGNING_REQUIRED).to_le_bytes(),
        );
        body[4..6].copy_from_slice(&(chosen as u16).to_le_bytes());
        body[8..24].copy_from_slice(&self.server_guid);
        let max_io: u32 = MAX_SMB_IO_BYTES as u32;
        body[28..32].copy_from_slice(&max_io.to_le_bytes());
        body[32..36].copy_from_slice(&max_io.to_le_bytes());
        body[36..40].copy_from_slice(&max_io.to_le_bytes());
        self.reply(req, NtStatus::Success, body)
    }

    fn handle_session_setup(&mut self, req: &SmbFrame, now_ms: u64) -> SmbFrame {
        let Ok(raw_token) = core::str::from_utf8(&req.payload) else {
            return self.reply(req, NtStatus::AccessDenied, Vec::new());
        };
        let Some(principal) = verify_shibari_token(&self.shibari_secret, raw_token.trim()) else {
            return self.reply(req, NtStatus::AccessDenied, Vec::new());
        };
        let Some(sid) = self.next_session_id.checked_add(1) else {
            return self.reply(req, NtStatus::NotSupported, Vec::new());
        };
        self.next_session_id = sid;
        let signing_key = derive_session_signing_key(&self.shibari_secret, sid, &principal);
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

        let mut body = alloc::vec![0u8; 8];
        body[0..2].copy_from_slice(&9u16.to_le_bytes());
        self.reply_with_ids(req, sid, req.header.tree_id, NtStatus::Success, body)
    }

    fn handle_logoff(&mut self, req: &SmbFrame) -> SmbFrame {
        let sid = req.header.session_id;
        let Some(sess) = self.sessions.remove(&sid) else {
            return self.reply_unsigned(req, NtStatus::UserSessionDeleted, Vec::new());
        };
        self.trees.retain(|_, t| t.session_id != sid);
        self.handles.retain(|_, h| h.session_id != sid);
        self.reply_with_signing_key(
            req,
            sid,
            req.header.tree_id,
            NtStatus::Success,
            alloc::vec![4, 0, 0, 0],
            &sess.signing_key,
        )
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
        let share_name = match validate_unc_share(&req.payload) {
            Ok(name) => name,
            Err(status) => return self.reply(req, status, Vec::new()),
        };
        let Some(export) = self.shares.get(share_name).cloned() else {
            return self.reply(req, NtStatus::BadNetworkName, Vec::new());
        };
        if !storage.bucket_exists(&export.bucket_name) {
            if let Err(err) = storage.create_bucket(&export.bucket_name, now_ms) {
                return self.reply(req, s3_err_to_nt_status(&err), Vec::new());
            }
        }
        let tid = self.next_tree_id;
        let Some(next_tid) = self.next_tree_id.checked_add(1) else {
            return self.reply(req, NtStatus::NotSupported, Vec::new());
        };
        self.next_tree_id = next_tid;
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

        let mut body = alloc::vec![0u8; 16];
        body[0..2].copy_from_slice(&16u16.to_le_bytes());
        body[2] = 0x01;
        self.reply_with_ids(req, req.header.session_id, tid, NtStatus::Success, body)
    }

    fn handle_tree_disconnect(&mut self, req: &SmbFrame) -> SmbFrame {
        let tid = req.header.tree_id;
        let Some(tree) = self.trees.get(&tid) else {
            return self.reply(req, NtStatus::BadNetworkName, Vec::new());
        };
        if tree.session_id != req.header.session_id {
            return self.reply(req, NtStatus::AccessDenied, Vec::new());
        }
        self.trees.remove(&tid);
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
        let rel = match validate_relative_path(&req.payload[1..], is_dir) {
            Ok(p) => p,
            Err(status) => return self.reply(req, status, Vec::new()),
        };

        if create_if_missing && tree.read_only {
            return self.reply(req, NtStatus::AccessDenied, Vec::new());
        }

        if !is_dir {
            match storage.head_object(&tree.bucket_name, &rel) {
                Ok(_) => {}
                Err(S3Error::NoSuchKey) if create_if_missing => {
                    if let Err(err) = storage.put_object(
                        &tree.bucket_name,
                        &rel,
                        "application/octet-stream",
                        BTreeMap::new(),
                        Vec::new(),
                        now_ms,
                    ) {
                        return self.reply(req, s3_err_to_nt_status(&err), Vec::new());
                    }
                }
                Err(err) => return self.reply(req, s3_err_to_nt_status(&err), Vec::new()),
            }
        }

        let seq = self.next_handle_seq;
        let Some(next_seq) = self.next_handle_seq.checked_add(1) else {
            return self.reply(req, NtStatus::NotSupported, Vec::new());
        };
        self.next_handle_seq = next_seq;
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
                writable: !tree.read_only && !is_dir,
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
        let (Some(offset_u64), Some(length_u32)) =
            (read_u64_le(&req.payload[16..24]), read_u32_le(&req.payload[24..28]))
        else {
            return self.reply(req, NtStatus::InvalidParameter, Vec::new());
        };
        let Ok(length) = usize::try_from(length_u32) else {
            return self.reply(req, NtStatus::InvalidParameter, Vec::new());
        };
        if length > MAX_SMB_IO_BYTES {
            return self.reply(req, NtStatus::InvalidParameter, Vec::new());
        }

        let Some(handle) = self.handles.get(&file_id) else {
            return self.reply(req, NtStatus::FileClosed, Vec::new());
        };
        if handle.session_id != req.header.session_id || handle.tree_id != req.header.tree_id {
            return self.reply(req, NtStatus::AccessDenied, Vec::new());
        }
        if handle.is_dir {
            return self.reply(req, NtStatus::InvalidParameter, Vec::new());
        }
        let slice = match storage.get_object(&handle.bucket_name, &handle.key, None) {
            Ok(s) => s,
            Err(err) => return self.reply(req, s3_err_to_nt_status(&err), Vec::new()),
        };
        let start = usize::try_from(offset_u64)
            .unwrap_or(slice.data.len())
            .min(slice.data.len());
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
        let Some(offset_u64) = read_u64_le(&req.payload[16..24]) else {
            return self.reply(req, NtStatus::InvalidParameter, Vec::new());
        };
        let data = &req.payload[24..];

        let Some(handle) = self.handles.get(&file_id).cloned() else {
            return self.reply(req, NtStatus::FileClosed, Vec::new());
        };
        if handle.session_id != req.header.session_id
            || handle.tree_id != req.header.tree_id
            || !handle.writable
        {
            return self.reply(req, NtStatus::AccessDenied, Vec::new());
        }
        if data.len() > MAX_SMB_IO_BYTES {
            return self.reply(req, NtStatus::InvalidParameter, Vec::new());
        }
        let Ok(offset) = usize::try_from(offset_u64) else {
            return self.reply(req, NtStatus::InvalidParameter, Vec::new());
        };
        let Some(end) = offset.checked_add(data.len()) else {
            return self.reply(req, NtStatus::InvalidParameter, Vec::new());
        };
        if end > MAX_SMB_FILE_BYTES {
            return self.reply(req, NtStatus::InvalidParameter, Vec::new());
        }

        let (content_type, metadata, mut buf) =
            match storage.get_object(&handle.bucket_name, &handle.key, None) {
                Ok(slice) => (slice.meta.content_type, slice.meta.metadata, slice.data),
                Err(err) => return self.reply(req, s3_err_to_nt_status(&err), Vec::new()),
            };
        if !data.is_empty() {
            if buf.len() < end {
                if buf.try_reserve_exact(end - buf.len()).is_err() {
                    return self.reply(req, NtStatus::InvalidParameter, Vec::new());
                }
                buf.resize(end, 0);
            }
            buf[offset..end].copy_from_slice(data);

            if let Err(err) = storage.put_object(
                &handle.bucket_name,
                &handle.key,
                &content_type,
                metadata,
                buf,
                now_ms,
            ) {
                return self.reply(req, s3_err_to_nt_status(&err), Vec::new());
            }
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
        if handle.session_id != req.header.session_id || handle.tree_id != req.header.tree_id {
            return self.reply(req, NtStatus::AccessDenied, Vec::new());
        }
        if !handle.is_dir {
            return self.reply(req, NtStatus::InvalidParameter, Vec::new());
        }
        let prefix = if handle.key.is_empty() {
            String::new()
        } else if handle.key.ends_with('/') {
            handle.key.clone()
        } else {
            format!("{}/", handle.key)
        };
        let list = match storage.list_objects_v2(&ListObjectsV2Request {
            bucket: handle.bucket_name.clone(),
            prefix,
            delimiter: Some(String::from("/")),
            continuation_token: None,
            max_keys: 1000,
        }) {
            Ok(l) => l,
            Err(err) => return self.reply(req, s3_err_to_nt_status(&err), Vec::new()),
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
        let Some(handle) = self.handles.get(&file_id) else {
            return self.reply(req, NtStatus::FileClosed, Vec::new());
        };
        if handle.session_id != req.header.session_id || handle.tree_id != req.header.tree_id {
            return self.reply(req, NtStatus::AccessDenied, Vec::new());
        }
        self.handles.remove(&file_id);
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
        let signing_key = derive_session_signing_key(secret, sid, "alice");
        assert_eq!(
            setup_resp.header.signature,
            compute_frame_signature(&signing_key, &setup_resp.header, &setup_resp.payload)
        );

        let mut tc_req = build_tree_connect_req(4, sid, r"\\zima\photos");
        sign_frame(&mut tc_req, &signing_key);
        let tc_resp = srv.handle_frame(&tc_req, &mut store, 1_003);
        assert_eq!(tc_resp.header.status, NtStatus::Success as u32);
        let tid = tc_resp.header.tree_id;

        let mut cr_req = build_create_req(5, sid, tid, r"2026\vacation.txt", true, false);
        sign_frame(&mut cr_req, &signing_key);
        let cr_resp = srv.handle_frame(&cr_req, &mut store, 1_004);
        assert_eq!(cr_resp.header.status, NtStatus::Success as u32);
        let mut fid = [0u8; 16];
        fid.copy_from_slice(&cr_resp.payload[2..18]);

        let mut wr_req = build_write_req(6, sid, tid, fid, 0, b"Hello Zima SMB3!");
        sign_frame(&mut wr_req, &signing_key);
        let wr_resp = srv.handle_frame(&wr_req, &mut store, 1_005);
        assert_eq!(wr_resp.header.status, NtStatus::Success as u32);

        let mut rd_req = build_read_req(7, sid, tid, fid, 6, 10);
        sign_frame(&mut rd_req, &signing_key);
        let rd_resp = srv.handle_frame(&rd_req, &mut store, 1_006);
        assert_eq!(rd_resp.header.status, NtStatus::Success as u32);
        assert_eq!(&rd_resp.payload[8..], b"Zima SMB3!");

        let mut cl_req = build_close_req(8, sid, tid, fid);
        sign_frame(&mut cl_req, &signing_key);
        let cl_resp = srv.handle_frame(&cl_req, &mut store, 1_007);
        assert_eq!(cl_resp.header.status, NtStatus::Success as u32);

        let mut dir_req = build_create_req(9, sid, tid, "2026", false, true);
        sign_frame(&mut dir_req, &signing_key);
        let dir_resp = srv.handle_frame(&dir_req, &mut store, 1_008);
        assert_eq!(dir_resp.header.status, NtStatus::Success as u32);
        let mut dir_fid = [0u8; 16];
        dir_fid.copy_from_slice(&dir_resp.payload[2..18]);
        let mut qd_req = build_query_dir_req(10, sid, tid, dir_fid);
        sign_frame(&mut qd_req, &signing_key);
        let qd_resp = srv.handle_frame(&qd_req, &mut store, 1_009);
        assert_eq!(qd_resp.header.status, NtStatus::Success as u32);
        let listing = core::str::from_utf8(&qd_resp.payload).unwrap();
        assert!(listing.contains("F:2026/vacation.txt:16"));
    }
}
