// SPDX-License-Identifier: GPL-3.0-only
//! Bounded SMB2 / SMB3 client (`#![no_std]`):
//! - NetBIOS session framing (`0x00 || 24-bit BE length`, max 128 KiB)
//! - SMB2 Negotiate (dialects `2.0.2`, `2.1`, `3.0`, `3.0.2`, `3.1.1`)
//! - SMB2 Session Setup with NTLMv2 (Type 1/2/3) + strict Leeloo keychain /
//!   non-empty credential policy + guest/null fallback rejection by default
//! - Optional SMB2 HMAC-SHA256 / SMB3 AES-CMAC message signing
//! - SMB2 Tree Connect, Create, Query Directory (`FileIdBothDirectoryInformation`),
//!   Read, Close, and Tree Disconnect with strict path traversal validation.

use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use aes::cipher::{BlockEncrypt, KeyInit};
use aes::Aes128;
use hmac::{Hmac, Mac};
use sha2::Sha256;

use crate::{
    validate_entry_name, validate_share_name, validate_share_path, EntryKind, Result, ShareEntry,
    ShareError, ShareStream, MAX_SHARE_ENTRIES,
};

pub const MAX_SMB_MESSAGE: usize = 128 * 1024;
pub const MAX_READ_CHUNK: u32 = 65_536;
const SMB2_HEADER_LEN: usize = 64;
const SMB2_MAGIC: [u8; 4] = [0xFE, b'S', b'M', b'B'];

// SMB2 Commands
pub const CMD_NEGOTIATE: u16 = 0x0000;
pub const CMD_SESSION_SETUP: u16 = 0x0001;
pub const CMD_LOGOFF: u16 = 0x0002;
pub const CMD_TREE_CONNECT: u16 = 0x0003;
pub const CMD_TREE_DISCONNECT: u16 = 0x0004;
pub const CMD_CREATE: u16 = 0x0005;
pub const CMD_CLOSE: u16 = 0x0006;
pub const CMD_READ: u16 = 0x0008;
pub const CMD_QUERY_DIRECTORY: u16 = 0x000E;

// SMB2 Status codes
pub const STATUS_SUCCESS: u32 = 0x0000_0000;
pub const STATUS_MORE_PROCESSING_REQUIRED: u32 = 0xC000_0016;
pub const STATUS_NO_MORE_FILES: u32 = 0x8000_0006;
pub const STATUS_END_OF_FILE: u32 = 0xC000_0011;
pub const STATUS_OBJECT_NAME_NOT_FOUND: u32 = 0xC000_0034;
pub const STATUS_ACCESS_DENIED: u32 = 0xC000_0022;
pub const STATUS_LOGON_FAILURE: u32 = 0xC000_006D;

pub const DIALECT_202: u16 = 0x0202;
pub const DIALECT_210: u16 = 0x0210;
pub const DIALECT_300: u16 = 0x0300;
pub const DIALECT_302: u16 = 0x0302;
pub const DIALECT_311: u16 = 0x0311;

pub const SMB2_FLAGS_SIGNED: u32 = 0x0000_0008;
pub const SMB2_SESSION_FLAG_IS_GUEST: u16 = 0x0001;
pub const SMB2_SESSION_FLAG_IS_NULL: u16 = 0x0002;
pub const SMB2_NEGOTIATE_SIGNING_ENABLED: u16 = 0x0001;
pub const SMB2_NEGOTIATE_SIGNING_REQUIRED: u16 = 0x0002;

const FILE_ATTRIBUTE_DIRECTORY: u32 = 0x0000_0010;
const FILE_DIRECTORY_FILE: u32 = 0x0000_0001;
const FILE_NON_DIRECTORY_FILE: u32 = 0x0000_0040;
const FILE_ID_BOTH_DIR_INFO: u8 = 0x25;

/// Credentials for SMB2/3 authentication. Password bytes are wiped on drop.
#[derive(Clone)]
pub struct SmbCredentials {
    pub domain: String,
    pub username: String,
    password: Vec<u8>,
    /// Optional Leeloo keychain entry name binding this share to an allowed host.
    pub keychain_entry: Option<String>,
}

impl Drop for SmbCredentials {
    fn drop(&mut self) {
        leeloo_keychain::wipe(&mut self.password);
    }
}

impl core::fmt::Debug for SmbCredentials {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("SmbCredentials")
            .field("domain", &self.domain)
            .field("username", &self.username)
            .field("keychain_entry", &self.keychain_entry)
            .finish()
    }
}

impl SmbCredentials {
    pub fn new(domain: &str, username: &str, password: &[u8]) -> Self {
        Self {
            domain: String::from(domain),
            username: String::from(username),
            password: password.to_vec(),
            keychain_entry: None,
        }
    }

    pub fn with_keychain(mut self, entry_name: &str) -> Self {
        self.keychain_entry = Some(String::from(entry_name));
        self
    }

    pub fn is_guest_or_empty(&self) -> bool {
        self.username.is_empty()
            || self.password.is_empty()
            || self.username.eq_ignore_ascii_case("guest")
            || self.username.eq_ignore_ascii_case("anonymous")
    }
}

/// Security policy for SMB2/3 connections.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SmbPolicy {
    /// Rejects guest/anonymous fallback and empty credentials when false (default: false).
    pub allow_guest: bool,
    /// Requires a Leeloo keychain entry name whose host pattern matches the SMB server.
    pub require_keychain: bool,
    /// Requires SMB signing when negotiated.
    pub require_signing: bool,
}

impl Default for SmbPolicy {
    fn default() -> Self {
        Self {
            allow_guest: false,
            require_keychain: false,
            require_signing: false,
        }
    }
}

/// Validates SMB credentials and optional Leeloo keychain host binding before connecting.
pub fn validate_credentials(
    host: &str,
    creds: &SmbCredentials,
    policy: &SmbPolicy,
    keychain_hosts: Option<&str>,
) -> Result<()> {
    if !policy.allow_guest && creds.is_guest_or_empty() {
        return Err(ShareError::CredentialsRequired);
    }
    if policy.require_keychain {
        let Some(entry) = creds.keychain_entry.as_deref() else {
            return Err(ShareError::KeychainDenied);
        };
        if !leeloo_keychain::valid_name(entry.as_bytes()) {
            return Err(ShareError::KeychainDenied);
        }
        let hosts = keychain_hosts.ok_or(ShareError::KeychainDenied)?;
        if !leeloo_keychain::host_list_matches(hosts.as_bytes(), host.as_bytes()) {
            return Err(ShareError::KeychainDenied);
        }
    } else if let (Some(entry), Some(hosts)) = (creds.keychain_entry.as_deref(), keychain_hosts) {
        if !leeloo_keychain::valid_name(entry.as_bytes())
            || !leeloo_keychain::host_list_matches(hosts.as_bytes(), host.as_bytes())
        {
            return Err(ShareError::KeychainDenied);
        }
    }
    Ok(())
}

#[derive(Clone, Debug)]
pub struct SmbConfig {
    pub host: String,
    pub share: String,
    pub creds: SmbCredentials,
    pub policy: SmbPolicy,
    /// Optional comma-separated allowed hosts from Leeloo keychain (`Entry::host_list()`).
    pub keychain_hosts: Option<String>,
    /// Client challenge nonce (8 bytes) for NTLMv2.
    pub client_challenge: [u8; 8],
    /// Current time in Windows FILETIME (100ns ticks since 1601-01-01) or unix seconds.
    pub unix_time_secs: u64,
}

impl SmbConfig {
    pub fn new(host: &str, share: &str, creds: SmbCredentials) -> Self {
        Self {
            host: String::from(host),
            share: String::from(share),
            creds,
            policy: SmbPolicy::default(),
            keychain_hosts: None,
            client_challenge: [0x42, 0x19, 0x73, 0xA5, 0x5E, 0x01, 0x8C, 0xD2],
            unix_time_secs: 1_760_000_000,
        }
    }
}

pub struct SmbClient<S: ShareStream> {
    stream: S,
    config: SmbConfig,
    message_id: u64,
    session_id: u64,
    tree_id: u32,
    dialect: u16,
    max_read_size: u32,
    signing_required: bool,
    signing_key: Option<[u8; 16]>,
    connected: bool,
}

impl<S: ShareStream> SmbClient<S> {
    pub fn connect(stream: S, config: SmbConfig) -> Result<Self> {
        let share = validate_share_name(&config.share)?;
        if share.contains('/') {
            return Err(ShareError::InvalidPath);
        }
        validate_credentials(
            &config.host,
            &config.creds,
            &config.policy,
            config.keychain_hosts.as_deref(),
        )?;
        let mut client = Self {
            stream,
            config,
            message_id: 0,
            session_id: 0,
            tree_id: 0,
            dialect: 0,
            max_read_size: MAX_READ_CHUNK,
            signing_required: false,
            signing_key: None,
            connected: false,
        };
        client.negotiate()?;
        client.session_setup()?;
        client.tree_connect()?;
        client.connected = true;
        Ok(client)
    }

    pub fn dialect(&self) -> u16 {
        self.dialect
    }

    pub fn session_id(&self) -> u64 {
        self.session_id
    }

    pub fn tree_id(&self) -> u32 {
        self.tree_id
    }

    pub fn list(&mut self, dir: &str) -> Result<Vec<ShareEntry>> {
        let parts = validate_share_path(dir)?;
        let rel_win = parts.join("\\");
        let (fid, _) = self.smb_create(&rel_win, true)?;
        let mut out = Vec::new();
        let mut restart = true;
        let mut pages = 0usize;
        loop {
            pages += 1;
            if pages > 512 {
                let _ = self.smb_close(fid);
                return Err(ShareError::Protocol("SMB2 directory listing exceeded page limit"));
            }
            let (status, body) = self.smb_query_dir(fid, restart)?;
            restart = false;
            if status == STATUS_NO_MORE_FILES {
                break;
            }
            if status != STATUS_SUCCESS {
                let _ = self.smb_close(fid);
                return Err(map_status(status));
            }
            parse_dir_entries(&body, &mut out)?;
            if out.len() >= MAX_SHARE_ENTRIES {
                break;
            }
        }
        self.smb_close(fid)?;
        out.sort_by(|a, b| (a.kind != EntryKind::Dir, &a.name).cmp(&(b.kind != EntryKind::Dir, &b.name)));
        Ok(out)
    }

    pub fn stat(&mut self, path: &str) -> Result<ShareEntry> {
        let parts = validate_share_path(path)?;
        if parts.is_empty() {
            return Ok(ShareEntry {
                name: String::new(),
                kind: EntryKind::Dir,
                size: 0,
                mtime_secs: None,
            });
        }
        let rel_win = parts.join("\\");
        let (fid, info) = self.smb_create(&rel_win, false)?;
        let _ = self.smb_close(fid);
        let name = String::from(*parts.last().unwrap());
        Ok(ShareEntry {
            name,
            kind: if info.attrs & FILE_ATTRIBUTE_DIRECTORY != 0 {
                EntryKind::Dir
            } else {
                EntryKind::File
            },
            size: info.end_of_file,
            mtime_secs: filetime_to_unix(info.last_write_time),
        })
    }

    pub fn read(&mut self, path: &str, offset: u64, len: u64) -> Result<Vec<u8>> {
        let parts = validate_share_path(path)?;
        if parts.is_empty() {
            return Err(ShareError::InvalidPath);
        }
        let rel_win = parts.join("\\");
        let (fid, info) = self.smb_create(&rel_win, false)?;
        if info.attrs & FILE_ATTRIBUTE_DIRECTORY != 0 {
            let _ = self.smb_close(fid);
            return Err(ShareError::InvalidPath);
        }
        let want_total = (len.min(info.end_of_file.saturating_sub(offset))).min(16 * 1024 * 1024) as usize;
        let mut data = Vec::with_capacity(want_total.min(65536));
        let mut cur = offset;
        while data.len() < want_total {
            let chunk = ((want_total - data.len()) as u32).min(self.max_read_size.clamp(1024, MAX_READ_CHUNK));
            match self.smb_read(fid, cur, chunk)? {
                Some(bytes) if !bytes.is_empty() => {
                    cur += bytes.len() as u64;
                    data.extend_from_slice(&bytes);
                }
                _ => break,
            }
        }
        self.smb_close(fid)?;
        Ok(data)
    }

    pub fn disconnect(mut self) -> Result<()> {
        if self.connected {
            let mut req = vec![0u8; 4];
            req[0..2].copy_from_slice(&4u16.to_le_bytes());
            let _ = self.transact(CMD_TREE_DISCONNECT, 0, &req);
            self.connected = false;
        }
        Ok(())
    }

    fn next_msg_id(&mut self) -> u64 {
        let id = self.message_id;
        self.message_id += 1;
        id
    }

    fn transact(&mut self, cmd: u16, flags: u32, body: &[u8]) -> Result<(u32, u16, u64, u32, Vec<u8>)> {
        let msg_id = self.next_msg_id();
        let total = SMB2_HEADER_LEN + body.len();
        if total > MAX_SMB_MESSAGE {
            return Err(ShareError::Protocol("SMB message exceeds maximum size"));
        }
        let mut pkt = vec![0u8; 4 + total];
        pkt[0] = 0;
        pkt[1] = ((total >> 16) & 0xff) as u8;
        pkt[2] = ((total >> 8) & 0xff) as u8;
        pkt[3] = (total & 0xff) as u8;

        let hdr = &mut pkt[4..4 + SMB2_HEADER_LEN];
        hdr[0..4].copy_from_slice(&SMB2_MAGIC);
        hdr[4..6].copy_from_slice(&(SMB2_HEADER_LEN as u16).to_le_bytes());
        hdr[12..14].copy_from_slice(&cmd.to_le_bytes());
        hdr[14..16].copy_from_slice(&1u16.to_le_bytes()); // CreditRequest = 1
        let use_sig = self.signing_key.is_some() && cmd != CMD_NEGOTIATE && cmd != CMD_SESSION_SETUP;
        let eff_flags = flags | if use_sig { SMB2_FLAGS_SIGNED } else { 0 };
        hdr[16..20].copy_from_slice(&eff_flags.to_le_bytes());
        hdr[24..32].copy_from_slice(&msg_id.to_le_bytes());
        hdr[36..40].copy_from_slice(&self.tree_id.to_le_bytes());
        hdr[40..48].copy_from_slice(&self.session_id.to_le_bytes());
        pkt[4 + SMB2_HEADER_LEN..].copy_from_slice(body);

        if let Some(key) = self.signing_key.filter(|_| use_sig) {
            let sig = compute_smb_signature(self.dialect, &key, &pkt[4..]);
            pkt[4 + 48..4 + 64].copy_from_slice(&sig);
        }

        self.stream.write_all(&pkt)?;

        let mut nb = [0u8; 4];
        self.stream.read_exact(&mut nb)?;
        if nb[0] != 0 {
            return Err(ShareError::Protocol("unexpected NetBIOS packet type"));
        }
        let resp_len = ((nb[1] as usize) << 16) | ((nb[2] as usize) << 8) | (nb[3] as usize);
        if resp_len < SMB2_HEADER_LEN || resp_len > MAX_SMB_MESSAGE {
            return Err(ShareError::Protocol("invalid SMB2 response length"));
        }
        let mut resp = vec![0u8; resp_len];
        self.stream.read_exact(&mut resp)?;
        if resp[0..4] != SMB2_MAGIC || u16::from_le_bytes([resp[4], resp[5]]) != 64 {
            return Err(ShareError::Protocol("invalid SMB2 response header"));
        }
        let status = u32::from_le_bytes(resp[8..12].try_into().unwrap());
        let resp_flags = u32::from_le_bytes(resp[16..20].try_into().unwrap());
        let resp_tree = u32::from_le_bytes(resp[36..40].try_into().unwrap());
        let resp_sess = u64::from_le_bytes(resp[40..48].try_into().unwrap());
        let resp_sig: [u8; 16] = resp[48..64].try_into().unwrap();

        if use_sig {
            let key = self.signing_key.ok_or(ShareError::AuthFailed)?;
            if resp_flags & SMB2_FLAGS_SIGNED == 0 {
                return Err(ShareError::AuthFailed);
            }
            let mut verify_buf = resp.clone();
            verify_buf[48..64].fill(0);
            let expected = compute_smb_signature(self.dialect, &key, &verify_buf);
            if expected.iter().zip(resp_sig.iter()).fold(0u8, |a, (x, y)| a | (x ^ y)) != 0 {
                return Err(ShareError::AuthFailed);
            }
        }

        Ok((status, cmd, resp_sess, resp_tree, resp[SMB2_HEADER_LEN..].to_vec()))
    }

    fn negotiate(&mut self) -> Result<()> {
        let dialects = [DIALECT_202, DIALECT_210, DIALECT_300, DIALECT_302, DIALECT_311];
        let mut body = vec![0u8; 36 + dialects.len() * 2];
        body[0..2].copy_from_slice(&36u16.to_le_bytes());
        body[2..4].copy_from_slice(&(dialects.len() as u16).to_le_bytes());
        let sec_mode = SMB2_NEGOTIATE_SIGNING_ENABLED
            | if self.config.policy.require_signing { SMB2_NEGOTIATE_SIGNING_REQUIRED } else { 0 };
        body[4..6].copy_from_slice(&sec_mode.to_le_bytes());
        body[12..28].copy_from_slice(&[0x53, 0x45, 0x58, 0x4F, 0x53, 0x4C, 0x4F, 0x4F, 0x4D, 1, 0, 0, 0, 0, 0, 1]);
        for (idx, d) in dialects.iter().enumerate() {
            body[36 + idx * 2..36 + idx * 2 + 2].copy_from_slice(&d.to_le_bytes());
        }
        let (status, _, _, _, resp) = self.transact(CMD_NEGOTIATE, 0, &body)?;
        if status != STATUS_SUCCESS || resp.len() < 64 {
            return Err(ShareError::Protocol("SMB2 Negotiate failed"));
        }
        let dialect = u16::from_le_bytes([resp[4], resp[5]]);
        if !dialects.contains(&dialect) {
            return Err(ShareError::Unsupported);
        }
        let srv_sec_mode = u16::from_le_bytes([resp[2], resp[3]]);
        let max_read = u32::from_le_bytes([resp[32], resp[33], resp[34], resp[35]]);
        self.dialect = dialect;
        self.max_read_size = max_read.clamp(1024, MAX_READ_CHUNK);
        self.signing_required = self.config.policy.require_signing
            || (srv_sec_mode & SMB2_NEGOTIATE_SIGNING_REQUIRED != 0);
        Ok(())
    }

    fn session_setup(&mut self) -> Result<()> {
        let neg = build_ntlm_negotiate();
        let (status1, _, sess1, _, resp1) = self.send_session_setup(&neg)?;
        if status1 == STATUS_SUCCESS {
            // Unexpected single-round success without challenge — check guest flag!
            return Err(ShareError::AuthFailed);
        }
        if status1 != STATUS_MORE_PROCESSING_REQUIRED {
            return Err(map_status(status1));
        }
        self.session_id = sess1;
        let challenge_blob = parse_session_setup_secbuf(&resp1)?;
        let challenge = parse_ntlm_challenge(challenge_blob)?;

        let (auth_blob, base_key) = build_ntlm_authenticate(
            &self.config.creds,
            &challenge,
            &self.config.client_challenge,
            self.config.unix_time_secs,
        );
        let (status2, _, sess2, _, resp2) = self.send_session_setup(&auth_blob)?;
        if status2 != STATUS_SUCCESS {
            return Err(map_status(status2));
        }
        self.session_id = sess2;
        if resp2.len() < 8 {
            return Err(ShareError::Protocol("short SMB2 SessionSetup response"));
        }
        let session_flags = u16::from_le_bytes([resp2[2], resp2[3]]);
        if !self.config.policy.allow_guest
            && (session_flags & (SMB2_SESSION_FLAG_IS_GUEST | SMB2_SESSION_FLAG_IS_NULL) != 0)
        {
            return Err(ShareError::GuestRejected);
        }
        if self.signing_required {
            self.signing_key = Some(base_key);
        }
        Ok(())
    }

    fn send_session_setup(&mut self, sec_blob: &[u8]) -> Result<(u32, u16, u64, u32, Vec<u8>)> {
        if sec_blob.len() > u16::MAX as usize {
            return Err(ShareError::Protocol("SMB2 security blob exceeds u16::MAX"));
        }
        let sec_off = (SMB2_HEADER_LEN + 24) as u16;
        let mut body = vec![0u8; 24 + sec_blob.len()];
        body[0..2].copy_from_slice(&25u16.to_le_bytes()); // StructureSize = 25
        body[3] = 1; // SecurityMode: signing enabled
        body[12..14].copy_from_slice(&sec_off.to_le_bytes());
        body[14..16].copy_from_slice(&(sec_blob.len() as u16).to_le_bytes());
        body[24..].copy_from_slice(sec_blob);
        self.transact(CMD_SESSION_SETUP, 0, &body)
    }

    fn tree_connect(&mut self) -> Result<()> {
        let unc = format!("\\\\{}\\{}", self.config.host, self.config.share.trim_matches('/'));
        let unc16 = utf16le(&unc);
        if unc16.len() > u16::MAX as usize {
            return Err(ShareError::InvalidPath);
        }
        let path_off = (SMB2_HEADER_LEN + 8) as u16;
        let mut body = vec![0u8; 8 + unc16.len()];
        body[0..2].copy_from_slice(&9u16.to_le_bytes()); // StructureSize = 9
        body[4..6].copy_from_slice(&path_off.to_le_bytes());
        body[6..8].copy_from_slice(&(unc16.len() as u16).to_le_bytes());
        body[8..].copy_from_slice(&unc16);
        let (status, _, _, tree_id, _) = self.transact(CMD_TREE_CONNECT, 0, &body)?;
        if status != STATUS_SUCCESS || tree_id == 0 {
            return Err(map_status(status));
        }
        self.tree_id = tree_id;
        Ok(())
    }

    fn smb_create(&mut self, rel_win: &str, is_dir: bool) -> Result<([u8; 16], CreateFileInfo)> {
        let name16 = utf16le(rel_win);
        if name16.len() > u16::MAX as usize {
            return Err(ShareError::InvalidPath);
        }
        let name_off = (SMB2_HEADER_LEN + 56) as u16;
        let pad = if name16.is_empty() { 1 } else { 0 };
        let mut body = vec![0u8; 56 + name16.len() + pad];
        body[0..2].copy_from_slice(&57u16.to_le_bytes()); // StructureSize = 57
        body[24..28].copy_from_slice(&0x0012_0089u32.to_le_bytes()); // DesiredAccess: FILE_READ_DATA|READ_ATTRS|SYNCHRONIZE
        body[28..32].copy_from_slice(&0u32.to_le_bytes());
        body[32..36].copy_from_slice(&7u32.to_le_bytes()); // ShareAccess: R|W|D
        body[36..40].copy_from_slice(&1u32.to_le_bytes()); // CreateDisposition: FILE_OPEN
        let opts = if is_dir { FILE_DIRECTORY_FILE } else { 0 };
        let _ = FILE_NON_DIRECTORY_FILE;
        body[40..44].copy_from_slice(&opts.to_le_bytes());
        body[44..46].copy_from_slice(&name_off.to_le_bytes());
        body[46..48].copy_from_slice(&(name16.len() as u16).to_le_bytes());
        body[56..56 + name16.len()].copy_from_slice(&name16);

        let (status, _, _, _, resp) = self.transact(CMD_CREATE, 0, &body)?;
        if status != STATUS_SUCCESS {
            return Err(map_status(status));
        }
        if resp.len() < 88 {
            return Err(ShareError::Protocol("short SMB2 Create response"));
        }
        let last_write_time = u64::from_le_bytes(resp[20..28].try_into().unwrap());
        let end_of_file = u64::from_le_bytes(resp[48..56].try_into().unwrap());
        let attrs = u32::from_le_bytes(resp[56..60].try_into().unwrap());
        let fid: [u8; 16] = resp[64..80].try_into().unwrap();
        Ok((fid, CreateFileInfo { last_write_time, end_of_file, attrs }))
    }

    fn smb_query_dir(&mut self, fid: [u8; 16], restart: bool) -> Result<(u32, Vec<u8>)> {
        let pat16 = utf16le("*");
        let pat_off = (SMB2_HEADER_LEN + 32) as u16;
        let mut body = vec![0u8; 32 + pat16.len()];
        body[0..2].copy_from_slice(&33u16.to_le_bytes()); // StructureSize = 33
        body[2] = FILE_ID_BOTH_DIR_INFO;
        body[3] = if restart { 0x01 } else { 0x00 }; // SMB2_RESTART_SCANS
        body[8..24].copy_from_slice(&fid);
        body[24..26].copy_from_slice(&pat_off.to_le_bytes());
        body[26..28].copy_from_slice(&(pat16.len() as u16).to_le_bytes());
        body[28..32].copy_from_slice(&65536u32.to_le_bytes()); // OutputBufferLength
        body[32..].copy_from_slice(&pat16);

        let (status, _, _, _, resp) = self.transact(CMD_QUERY_DIRECTORY, 0, &body)?;
        if status == STATUS_NO_MORE_FILES {
            return Ok((status, Vec::new()));
        }
        if status != STATUS_SUCCESS {
            return Ok((status, Vec::new()));
        }
        if resp.len() < 8 {
            return Err(ShareError::Protocol("short SMB2 QueryDirectory response"));
        }
        let off = u16::from_le_bytes([resp[2], resp[3]]) as usize;
        let len = u32::from_le_bytes([resp[4], resp[5], resp[6], resp[7]]) as usize;
        let rel = off.checked_sub(SMB2_HEADER_LEN).ok_or(ShareError::Protocol("bad dir offset"))?;
        let slice = resp.get(rel..rel.saturating_add(len)).ok_or(ShareError::Protocol("dir out of bounds"))?;
        Ok((status, slice.to_vec()))
    }

    fn smb_read(&mut self, fid: [u8; 16], offset: u64, len: u32) -> Result<Option<Vec<u8>>> {
        let mut body = vec![0u8; 49];
        body[0..2].copy_from_slice(&49u16.to_le_bytes());
        body[4..8].copy_from_slice(&len.to_le_bytes());
        body[8..16].copy_from_slice(&offset.to_le_bytes());
        body[16..32].copy_from_slice(&fid);
        let (status, _, _, _, resp) = self.transact(CMD_READ, 0, &body)?;
        if status == STATUS_END_OF_FILE {
            return Ok(None);
        }
        if status != STATUS_SUCCESS {
            return Err(map_status(status));
        }
        if resp.len() < 16 {
            return Err(ShareError::Protocol("short SMB2 Read response"));
        }
        let data_off = resp[2] as usize;
        let data_len = u32::from_le_bytes([resp[4], resp[5], resp[6], resp[7]]) as usize;
        if data_len > len as usize {
            return Err(ShareError::Protocol("SMB2 Read exceeded requested length"));
        }
        let rel = data_off.checked_sub(SMB2_HEADER_LEN).ok_or(ShareError::Protocol("bad read offset"))?;
        let slice = resp.get(rel..rel.saturating_add(data_len)).ok_or(ShareError::Protocol("read out of bounds"))?;
        Ok(Some(slice.to_vec()))
    }

    fn smb_close(&mut self, fid: [u8; 16]) -> Result<()> {
        let mut body = vec![0u8; 24];
        body[0..2].copy_from_slice(&24u16.to_le_bytes());
        body[8..24].copy_from_slice(&fid);
        let (status, _, _, _, _) = self.transact(CMD_CLOSE, 0, &body)?;
        if status != STATUS_SUCCESS {
            return Err(map_status(status));
        }
        Ok(())
    }
}

struct CreateFileInfo {
    last_write_time: u64,
    end_of_file: u64,
    attrs: u32,
}

fn map_status(status: u32) -> ShareError {
    match status {
        STATUS_OBJECT_NAME_NOT_FOUND => ShareError::NotFound,
        STATUS_ACCESS_DENIED => ShareError::Denied,
        STATUS_LOGON_FAILURE => ShareError::AuthFailed,
        _ => ShareError::Protocol("SMB2 server returned error status"),
    }
}

fn parse_session_setup_secbuf(resp: &[u8]) -> Result<&[u8]> {
    if resp.len() < 8 {
        return Err(ShareError::Protocol("short SMB2 SessionSetup response"));
    }
    let off = u16::from_le_bytes([resp[4], resp[5]]) as usize;
    let len = u16::from_le_bytes([resp[6], resp[7]]) as usize;
    let rel = off.checked_sub(SMB2_HEADER_LEN).ok_or(ShareError::Protocol("bad security buffer offset"))?;
    resp.get(rel..rel.saturating_add(len)).ok_or(ShareError::Protocol("security buffer out of bounds"))
}

fn parse_dir_entries(buf: &[u8], out: &mut Vec<ShareEntry>) -> Result<()> {
    if buf.is_empty() {
        return Err(ShareError::Protocol("empty SMB2 directory buffer"));
    }
    let mut at = 0usize;
    while at.checked_add(104).is_some_and(|e| e <= buf.len()) && out.len() < MAX_SHARE_ENTRIES {
        let next_off = u32::from_le_bytes(buf[at..at + 4].try_into().unwrap()) as usize;
        let last_write = u64::from_le_bytes(buf[at + 24..at + 32].try_into().unwrap());
        let end_of_file = u64::from_le_bytes(buf[at + 40..at + 48].try_into().unwrap());
        let attrs = u32::from_le_bytes(buf[at + 56..at + 60].try_into().unwrap());
        let name_len = u32::from_le_bytes(buf[at + 60..at + 64].try_into().unwrap()) as usize;
        let name_end = at
            .checked_add(104)
            .and_then(|v| v.checked_add(name_len))
            .ok_or(ShareError::Protocol("dir entry name overflow"))?;
        let name_bytes = buf.get(at + 104..name_end).ok_or(ShareError::Protocol("dir entry name OOB"))?;
        let name = decode_utf16le(name_bytes)?;
        if name != "." && name != ".." && !name.is_empty() {
            validate_entry_name(&name)?;
            out.push(ShareEntry {
                name,
                kind: if attrs & FILE_ATTRIBUTE_DIRECTORY != 0 { EntryKind::Dir } else { EntryKind::File },
                size: end_of_file,
                mtime_secs: filetime_to_unix(last_write),
            });
        }
        if next_off == 0 {
            break;
        }
        let next_at = at.checked_add(next_off).ok_or(ShareError::Protocol("dir entry offset overflow"))?;
        if next_off < 104 || next_at > buf.len() {
            return Err(ShareError::Protocol("invalid NextEntryOffset"));
        }
        at = next_at;
    }
    Ok(())
}

fn filetime_to_unix(ft: u64) -> Option<u64> {
    const EPOCH_DIFF_100NS: u64 = 116_444_736_000_000_000;
    if ft < EPOCH_DIFF_100NS {
        None
    } else {
        Some((ft - EPOCH_DIFF_100NS) / 10_000_000)
    }
}

fn utf16le(s: &str) -> Vec<u8> {
    let mut out = Vec::with_capacity(s.len() * 2);
    for u in s.encode_utf16() {
        out.extend_from_slice(&u.to_le_bytes());
    }
    out
}

fn decode_utf16le(bytes: &[u8]) -> Result<String> {
    if bytes.len() % 2 != 0 {
        return Err(ShareError::Protocol("odd UTF-16LE length"));
    }
    let units: Vec<u16> = bytes.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
    String::from_utf16(&units).map_err(|_| ShareError::Protocol("invalid UTF-16LE string"))
}

// ============================================================================
// SMB2/3 Signing (HMAC-SHA256 for SMB 2.x, AES-128-CMAC for SMB 3.x)
// ============================================================================

fn compute_smb_signature(dialect: u16, key: &[u8; 16], msg: &[u8]) -> [u8; 16] {
    if dialect >= DIALECT_300 {
        aes_cmac_128(key, msg)
    } else {
        let mut mac = <Hmac<Sha256> as Mac>::new_from_slice(key).expect("hmac key");
        mac.update(msg);
        let full = mac.finalize().into_bytes();
        let mut out = [0u8; 16];
        out.copy_from_slice(&full[..16]);
        out
    }
}

fn aes_cmac_128(key: &[u8; 16], msg: &[u8]) -> [u8; 16] {
    let cipher = Aes128::new(key.into());
    let mut l = [0u8; 16];
    cipher.encrypt_block((&mut l).into());
    let dbl = |x: &[u8; 16]| -> [u8; 16] {
        let mut y = [0u8; 16];
        let mut carry = 0u8;
        for i in (0..16).rev() {
            y[i] = (x[i] << 1) | carry;
            carry = x[i] >> 7;
        }
        if x[0] & 0x80 != 0 {
            y[15] ^= 0x87;
        }
        y
    };
    let k1 = dbl(&l);
    let k2 = dbl(&k1);
    let n_blocks = if msg.is_empty() { 1 } else { (msg.len() + 15) / 16 };
    let complete = !msg.is_empty() && msg.len() % 16 == 0;
    let mut state = [0u8; 16];
    for idx in 0..n_blocks {
        let mut blk = [0u8; 16];
        let start = idx * 16;
        let end = (start + 16).min(msg.len());
        blk[..end - start].copy_from_slice(&msg[start..end]);
        if idx + 1 == n_blocks {
            let sub = if complete { &k1 } else { blk[end - start] = 0x80; &k2 };
            for i in 0..16 {
                blk[i] ^= sub[i];
            }
        }
        for i in 0..16 {
            state[i] ^= blk[i];
        }
        cipher.encrypt_block((&mut state).into());
    }
    state
}

// ============================================================================
// NTLMv2 Codec & Cryptography (MS-NLMP, pure safe Rust)
// ============================================================================

const NTLMSSP_SIG: &[u8; 8] = b"NTLMSSP\0";

struct NtlmChallenge<'a> {
    server_challenge: [u8; 8],
    flags: u32,
    target_info: &'a [u8],
}

fn build_ntlm_negotiate() -> Vec<u8> {
    let mut out = vec![0u8; 32];
    out[0..8].copy_from_slice(NTLMSSP_SIG);
    out[8..12].copy_from_slice(&1u32.to_le_bytes()); // Type 1
    let flags: u32 = 0x0000_0001 // UNICODE
        | 0x0000_0200 // NTLM
        | 0x0008_0000 // EXTENDED_SESSIONSECURITY
        | 0x0080_0000 // TARGET_INFO
        | 0x2000_0000; // 128
    out[12..16].copy_from_slice(&flags.to_le_bytes());
    out
}

fn parse_ntlm_challenge(blob: &[u8]) -> Result<NtlmChallenge<'_>> {
    if blob.len() < 32 || &blob[0..8] != NTLMSSP_SIG || u32::from_le_bytes(blob[8..12].try_into().unwrap()) != 2 {
        return Err(ShareError::Protocol("invalid NTLMSSP Type 2 challenge"));
    }
    let flags = u32::from_le_bytes(blob[20..24].try_into().unwrap());
    let server_challenge: [u8; 8] = blob[24..32].try_into().unwrap();
    let target_info = if blob.len() >= 48 {
        let len = u16::from_le_bytes([blob[40], blob[41]]) as usize;
        let off = u32::from_le_bytes(blob[44..48].try_into().unwrap()) as usize;
        if len > 0 {
            blob.get(off..off.saturating_add(len)).ok_or(ShareError::Protocol("TargetInfo OOB"))?
        } else {
            &[]
        }
    } else {
        &[]
    };
    Ok(NtlmChallenge { server_challenge, flags, target_info })
}

fn build_ntlm_authenticate(
    creds: &SmbCredentials,
    ch: &NtlmChallenge<'_>,
    client_challenge: &[u8; 8],
    unix_secs: u64,
) -> (Vec<u8>, [u8; 16]) {
    let pw_str = core::str::from_utf8(&creds.password).unwrap_or("");
    let nt_hash = md4(&utf16le(pw_str));
    let user_dom = format!("{}{}", creds.username.to_uppercase(), creds.domain);
    let ntowfv2 = hmac_md5(&nt_hash, &utf16le(&user_dom));

    let filetime = (unix_secs + 11_644_473_600) * 10_000_000;
    let mut blob = Vec::with_capacity(28 + ch.target_info.len() + 4);
    blob.extend_from_slice(&[0x01, 0x01, 0x00, 0x00]); // RespType=1, HiRespType=1
    blob.extend_from_slice(&0u32.to_le_bytes()); // Reserved
    blob.extend_from_slice(&filetime.to_le_bytes());
    blob.extend_from_slice(client_challenge);
    blob.extend_from_slice(&0u32.to_le_bytes()); // Reserved
    blob.extend_from_slice(ch.target_info);
    blob.extend_from_slice(&0u32.to_le_bytes());

    let mut proof_input = Vec::with_capacity(8 + blob.len());
    proof_input.extend_from_slice(&ch.server_challenge);
    proof_input.extend_from_slice(&blob);
    let nt_proof_str = hmac_md5(&ntowfv2, &proof_input);
    let session_base_key = hmac_md5(&ntowfv2, &nt_proof_str);

    let mut nt_resp = Vec::with_capacity(16 + blob.len());
    nt_resp.extend_from_slice(&nt_proof_str);
    nt_resp.extend_from_slice(&blob);

    let dom16 = utf16le(&creds.domain);
    let user16 = utf16le(&creds.username);
    let ws16 = utf16le("SEXOS");

    let hdr_len = 72usize;
    let dom_off = hdr_len;
    let user_off = dom_off + dom16.len();
    let ws_off = user_off + user16.len();
    let lm_off = ws_off + ws16.len();
    let nt_off = lm_off + 24;
    let total = nt_off + nt_resp.len();

    let mut out = vec![0u8; total];
    out[0..8].copy_from_slice(NTLMSSP_SIG);
    out[8..12].copy_from_slice(&3u32.to_le_bytes()); // Type 3

    let write_sec = |buf: &mut [u8], at: usize, len: usize, off: usize| {
        buf[at..at + 2].copy_from_slice(&(len as u16).to_le_bytes());
        buf[at + 2..at + 4].copy_from_slice(&(len as u16).to_le_bytes());
        buf[at + 4..at + 8].copy_from_slice(&(off as u32).to_le_bytes());
    };
    write_sec(&mut out, 12, 24, lm_off);
    write_sec(&mut out, 20, nt_resp.len(), nt_off);
    write_sec(&mut out, 28, dom16.len(), dom_off);
    write_sec(&mut out, 36, user16.len(), user_off);
    write_sec(&mut out, 44, ws16.len(), ws_off);
    write_sec(&mut out, 52, 0, total);
    out[60..64].copy_from_slice(&(ch.flags & 0x2088_0201).to_le_bytes());

    out[dom_off..user_off].copy_from_slice(&dom16);
    out[user_off..ws_off].copy_from_slice(&user16);
    out[ws_off..lm_off].copy_from_slice(&ws16);
    out[nt_off..total].copy_from_slice(&nt_resp);

    (out, session_base_key)
}

/// RFC 1320 MD4 (for NTLM NT password hash).
fn md4(msg: &[u8]) -> [u8; 16] {
    let bit_len = (msg.len() as u64) * 8;
    let mut buf = msg.to_vec();
    buf.push(0x80);
    while buf.len() % 64 != 56 {
        buf.push(0);
    }
    buf.extend_from_slice(&bit_len.to_le_bytes());
    let (mut a0, mut b0, mut c0, mut d0) = (0x6745_2301u32, 0xEFCD_AB89u32, 0x98BA_DCFEu32, 0x1032_5476u32);
    for chunk in buf.chunks_exact(64) {
        let mut x = [0u32; 16];
        for (i, c) in chunk.chunks_exact(4).enumerate() {
            x[i] = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
        }
        let (mut a, mut b, mut c, mut d) = (a0, b0, c0, d0);
        let r1 = |a: u32, b: u32, c: u32, d: u32, k: usize, s: u32| -> u32 {
            a.wrapping_add((b & c) | (!b & d)).wrapping_add(x[k]).rotate_left(s)
        };
        for i in [0, 4, 8, 12] {
            a = r1(a, b, c, d, i, 3);
            d = r1(d, a, b, c, i + 1, 7);
            c = r1(c, d, a, b, i + 2, 11);
            b = r1(b, c, d, a, i + 3, 19);
        }
        let r2 = |a: u32, b: u32, c: u32, d: u32, k: usize, s: u32| -> u32 {
            a.wrapping_add((b & c) | (b & d) | (c & d)).wrapping_add(x[k]).wrapping_add(0x5A82_7999).rotate_left(s)
        };
        for i in 0..4 {
            a = r2(a, b, c, d, i, 3);
            d = r2(d, a, b, c, i + 4, 5);
            c = r2(c, d, a, b, i + 8, 9);
            b = r2(b, c, d, a, i + 12, 13);
        }
        let r3 = |a: u32, b: u32, c: u32, d: u32, k: usize, s: u32| -> u32 {
            a.wrapping_add(b ^ c ^ d).wrapping_add(x[k]).wrapping_add(0x6ED9_EBA1).rotate_left(s)
        };
        for i in [0, 2, 1, 3] {
            a = r3(a, b, c, d, i, 3);
            d = r3(d, a, b, c, i + 8, 9);
            c = r3(c, d, a, b, i + 4, 11);
            b = r3(b, c, d, a, i + 12, 15);
        }
        a0 = a0.wrapping_add(a);
        b0 = b0.wrapping_add(b);
        c0 = c0.wrapping_add(c);
        d0 = d0.wrapping_add(d);
    }
    let mut out = [0u8; 16];
    out[0..4].copy_from_slice(&a0.to_le_bytes());
    out[4..8].copy_from_slice(&b0.to_le_bytes());
    out[8..12].copy_from_slice(&c0.to_le_bytes());
    out[12..16].copy_from_slice(&d0.to_le_bytes());
    out
}

/// RFC 1321 MD5 + HMAC-MD5 (for NTLMv2 NTOWFv2 / NTProofStr).
fn md5(msg: &[u8]) -> [u8; 16] {
    const S: [u32; 64] = [
        7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22,
        5, 9, 14, 20, 5, 9, 14, 20, 5, 9, 14, 20, 5, 9, 14, 20,
        4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23,
        6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21,
    ];
    const K: [u32; 64] = [
        0xd76aa478, 0xe8c7b756, 0x242070db, 0xc1bdceee, 0xf57c0faf, 0x4787c62a, 0xa8304613, 0xfd469501,
        0x698098d8, 0x8b44f7af, 0xffff5bb1, 0x895cd7be, 0x6b901122, 0xfd987193, 0xa679438e, 0x49b40821,
        0xf61e2562, 0xc040b340, 0x265e5a51, 0xe9b6c7aa, 0xd62f105d, 0x02441453, 0xd8a1e681, 0xe7d3fbc8,
        0x21e1cde6, 0xc33707d6, 0xf4d50d87, 0x455a14ed, 0xa9e3e905, 0xfcefa3f8, 0x676f02d9, 0x8d2a4c8a,
        0xfffa3942, 0x8771f681, 0x6d9d6122, 0xfde5380c, 0xa4beea44, 0x4bdecfa9, 0xf6bb4b60, 0xbebfbc70,
        0x289b7ec6, 0xeaa127fa, 0xd4ef3085, 0x04881d05, 0xd9d4d039, 0xe6db99e5, 0x1fa27cf8, 0xc4ac5665,
        0xf4292244, 0x432aff97, 0xab9423a7, 0xfc93a039, 0x655b59c3, 0x8f0ccc92, 0xffeff47d, 0x85845dd1,
        0x6fa87e4f, 0xfe2ce6e0, 0xa3014314, 0x4e0811a1, 0xf7537e82, 0xbd3af235, 0x2ad7d2bb, 0xeb86d391,
    ];
    let bit_len = (msg.len() as u64) * 8;
    let mut buf = msg.to_vec();
    buf.push(0x80);
    while buf.len() % 64 != 56 {
        buf.push(0);
    }
    buf.extend_from_slice(&bit_len.to_le_bytes());
    let (mut a0, mut b0, mut c0, mut d0) = (0x6745_2301u32, 0xefcd_ab89u32, 0x98ba_dcfeu32, 0x1032_5476u32);
    for chunk in buf.chunks_exact(64) {
        let mut m = [0u32; 16];
        for (i, c) in chunk.chunks_exact(4).enumerate() {
            m[i] = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
        }
        let (mut a, mut b, mut c, mut d) = (a0, b0, c0, d0);
        for i in 0..64 {
            let (f, g) = match i {
                0..=15 => ((b & c) | (!b & d), i),
                16..=31 => ((d & b) | (!d & c), (5 * i + 1) % 16),
                32..=47 => (b ^ c ^ d, (3 * i + 5) % 16),
                _ => (c ^ (b | !d), (7 * i) % 16),
            };
            let temp = d;
            d = c;
            c = b;
            b = b.wrapping_add(a.wrapping_add(f).wrapping_add(K[i]).wrapping_add(m[g]).rotate_left(S[i]));
            a = temp;
        }
        a0 = a0.wrapping_add(a);
        b0 = b0.wrapping_add(b);
        c0 = c0.wrapping_add(c);
        d0 = d0.wrapping_add(d);
    }
    let mut out = [0u8; 16];
    out[0..4].copy_from_slice(&a0.to_le_bytes());
    out[4..8].copy_from_slice(&b0.to_le_bytes());
    out[8..12].copy_from_slice(&c0.to_le_bytes());
    out[12..16].copy_from_slice(&d0.to_le_bytes());
    out
}

fn hmac_md5(key: &[u8], data: &[u8]) -> [u8; 16] {
    let mut k_pad = [0u8; 64];
    if key.len() > 64 {
        k_pad[..16].copy_from_slice(&md5(key));
    } else {
        k_pad[..key.len()].copy_from_slice(key);
    }
    let mut i_pad = [0x36u8; 64];
    let mut o_pad = [0x5cu8; 64];
    for i in 0..64 {
        i_pad[i] ^= k_pad[i];
        o_pad[i] ^= k_pad[i];
    }
    let mut inner = Vec::with_capacity(64 + data.len());
    inner.extend_from_slice(&i_pad);
    inner.extend_from_slice(data);
    let inner_hash = md5(&inner);
    let mut outer = Vec::with_capacity(80);
    outer.extend_from_slice(&o_pad);
    outer.extend_from_slice(&inner_hash);
    md5(&outer)
}
