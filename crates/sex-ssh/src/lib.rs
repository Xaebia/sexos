// SPDX-License-Identifier: GPL-3.0-only
//! An SSH client (RFC 4253, 4252, 4254) without I/O, for SexOS's `ssh` program, and
//! (in [`server`]) the server side for sexgate.
//! Key exchange mlkem768x25519-sha256 (hybrid post-quantum, preferred) or
//! curve25519-sha256 (RFC 8731) with strict KEX, AES-GCM packets
//! (RFC 5647, OpenSSH's names), host keys ssh-ed25519, ecdsa-sha2-nistp256 and
//! rsa-sha2-256/512, user keys ssh-ed25519 (OpenSSH private key files) or a password,
//! and session channels with exec, a PTY and a shell. The caller moves bytes
//! (`output`, `receive`), supplies randomness, and decides whether to trust a host key
//! (`Event::HostKey`, then `accept_host_key`).
#![no_std]
extern crate alloc;
#[cfg(test)]
extern crate std;

pub mod wire;
pub mod keys;
pub mod ssh_agent;
pub mod control_mux;
pub mod hybrid;
pub mod known_hosts;
pub mod authorized;
pub mod server;

use aes_gcm::aead::{AeadInPlace, KeyInit};
use aes_gcm::{Aes128Gcm, Aes256Gcm};
use alloc::collections::VecDeque;
use alloc::string::String;
use alloc::vec::Vec;
use sha2::{Digest, Sha256};
use wire::{Reader, Writer};

pub const VERSION: &[u8] = b"SSH-2.0-SexOS_1.0";
const KEX: &[&str] = &[hybrid::MLKEM, hybrid::CURVE, hybrid::CURVE_LIBSSH];
const KEX_FIRST_LIST: &[u8] = b"mlkem768x25519-sha256,curve25519-sha256,curve25519-sha256@libssh.org,ext-info-c,kex-strict-c-v00@openssh.com";
const KEX_RENEW_LIST: &[u8] = b"mlkem768x25519-sha256,curve25519-sha256,curve25519-sha256@libssh.org";
const HOST_KEYS: &[&str] = &["ssh-ed25519", "ecdsa-sha2-nistp256", "rsa-sha2-512", "rsa-sha2-256"];
const HOST_KEYS_LIST: &[u8] = b"ssh-ed25519,ecdsa-sha2-nistp256,rsa-sha2-512,rsa-sha2-256";
const CIPHERS: &[&str] = &["aes256-gcm@openssh.com", "aes128-gcm@openssh.com"];
const CIPHERS_LIST: &[u8] = b"aes256-gcm@openssh.com,aes128-gcm@openssh.com";
const WINDOW: u32 = 2 << 20;
const MAX_PACKET: u32 = 32768;
const MAX_INCOMING: usize = 256 * 1024;
/// Hard cap on unread/incomplete buffered RX bytes (strictly larger than the maximum valid
/// single SSH packet `4 + MAX_INCOMING + 16`, while bounding memory under slowloris or
/// paused-handshake DoS).
pub(crate) const MAX_RX_BUFFERED: usize = MAX_INCOMING + 4 + 16 + 64 * 1024;

/// Amortized O(1) cursor-based byte queue without O(N^2) `Vec::drain` front shifts.
#[derive(Clone, Debug, Default)]
pub(crate) struct ByteQueue {
    buf: Vec<u8>,
    head: usize,
}

impl ByteQueue {
    #[inline]
    pub fn new() -> Self {
        Self { buf: Vec::new(), head: 0 }
    }
    #[inline]
    pub fn len(&self) -> usize {
        self.buf.len() - self.head
    }
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.head == self.buf.len()
    }
    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        &self.buf[self.head..]
    }
    #[inline]
    pub fn push_slice(&mut self, data: &[u8]) {
        if data.is_empty() {
            return;
        }
        if self.head == self.buf.len() {
            self.buf.clear();
            self.head = 0;
        } else {
            let rem = self.buf.len() - self.head;
            if self.head >= rem && self.buf.capacity() - self.buf.len() < data.len() {
                self.buf.copy_within(self.head.., 0);
                self.buf.truncate(rem);
                self.head = 0;
            }
        }
        self.buf.extend_from_slice(data);
    }
    #[inline]
    pub fn consume(&mut self, n: usize) {
        debug_assert!(n <= self.len());
        self.head += n;
        if self.head == self.buf.len() {
            self.buf.clear();
            self.head = 0;
            if self.buf.capacity() > 512 * 1024 {
                self.buf.shrink_to(64 * 1024);
            }
        } else if self.head >= 64 * 1024 && self.head >= (self.buf.len() - self.head) {
            let rem = self.buf.len() - self.head;
            self.buf.copy_within(self.head.., 0);
            self.buf.truncate(rem);
            self.head = 0;
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FrameError {
    Integrity,
    BadPadding,
}

/// Frames and optionally seals one SSH packet directly into `out` with zero intermediate
/// heap allocations (supports a split `header + body_part` payload).
#[inline]
pub(crate) fn frame_packet_into(
    out: &mut Vec<u8>,
    send_keys: &mut Option<Keys>,
    rng: &mut dyn FnMut(&mut [u8]),
    header: &[u8],
    body_part: &[u8],
) {
    let payload_len = header.len() + body_part.len();
    let keyed = send_keys.is_some();
    let block = if keyed { 16 } else { 8 };
    let unpadded = if keyed { 1 + payload_len } else { 5 + payload_len };
    let mut pad = block - unpadded % block;
    if pad < 4 {
        pad += block;
    }
    let len = (1 + payload_len + pad) as u32;
    let lb = len.to_be_bytes();
    let tag_len = if keyed { 16 } else { 0 };

    out.reserve(4 + len as usize + tag_len);
    out.extend_from_slice(&lb);
    let body_start = out.len();
    out.push(pad as u8);
    out.extend_from_slice(header);
    out.extend_from_slice(body_part);
    let pad_start = out.len();
    out.resize(pad_start + pad, 0);
    rng(&mut out[pad_start..]);
    if let Some(k) = send_keys.as_mut() {
        let tag = k.seal_in_place(&lb, &mut out[body_start..]);
        out.extend_from_slice(&tag);
    }
}

/// Decrypts (if keyed) and validates padding for one complete SSH packet frame into `scratch`,
/// returning the payload range `1..len - pad` inside `scratch`.
#[inline]
pub(crate) fn decode_frame_into(
    frame: &[u8],
    len: usize,
    recv_keys: &mut Option<Keys>,
    scratch: &mut Vec<u8>,
) -> Result<core::ops::Range<usize>, FrameError> {
    if recv_keys.is_none() && (4 + len) % 8 != 0 {
        return Err(FrameError::BadPadding);
    }
    scratch.clear();
    scratch.extend_from_slice(&frame[4..4 + len]);
    if let Some(k) = recv_keys.as_mut() {
        let lb = &frame[..4];
        let tag = &frame[4 + len..4 + len + 16];
        k.open(lb, scratch, tag).map_err(|_| FrameError::Integrity)?;
    }
    let pad = scratch[0] as usize;
    if pad < 4 || pad + 1 > len {
        return Err(FrameError::BadPadding);
    }
    Ok(1..len - pad)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    /// The server speaks something else, or broke the protocol.
    Protocol,
    /// No algorithm in common.
    NoAlgorithm,
    /// The host key's signature over the exchange is wrong.
    HostKeySignature,
    /// A packet failed authentication (corrupted or tampered with).
    Integrity,
    /// The server closed the conversation (code from DISCONNECT).
    Disconnected(u32),
    /// Every way of logging in we have was refused.
    AuthFailed,
    /// The host key was not accepted.
    HostKeyRejected,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Event {
    /// The server's host key: check it (known hosts) and call `accept_host_key` or `reject_host_key`.
    HostKey { algorithm: String, blob: Vec<u8>, fingerprint: String },
    /// A banner the server shows before login.
    Banner(String),
    /// Logged in; a session channel is being opened.
    Authenticated,
    /// The session is ready for `exec` or `shell` (already sent if asked in `Client::new`).
    SessionOpen,
    /// Output of the command or shell (stderr when `stderr`).
    Data { bytes: Vec<u8>, stderr: bool },
    ExitStatus(u32),
    /// The session ended; the connection can be dropped.
    Closed,
}

pub enum Auth {
    Ed25519(keys::Ed25519),
    /// Delegates signing to an RFC `draft-miller-ssh-agent` backend without exposing
    /// plaintext private key material to `Client`.
    Agent {
        public_blob: Vec<u8>,
        sign: alloc::boxed::Box<dyn FnMut(&[u8]) -> Option<Vec<u8>>>,
    },
    Password(String),
}

/// What to run once the session is open. `Subsystem` names a server subsystem
/// such as `sftp` (RFC 4254 section 6.5); its bytes flow like a command's.
#[derive(Clone, Debug)]
pub enum Run { Exec(String), Shell { term: String, cols: u32, rows: u32 }, Subsystem(String) }

#[derive(PartialEq, Eq, Clone, Copy, Debug)]
enum Stage { Version, Kex, HostKey, Auth, Open, Session, Done }

struct Keys { cipher: Cipher, iv: [u8; 12] }
enum Cipher { A128(Aes128Gcm), A256(Aes256Gcm) }
impl Keys {
    #[inline]
    fn seal_in_place(&mut self, len: &[u8; 4], body: &mut [u8]) -> [u8; 16] {
        let tag = match &self.cipher {
            Cipher::A128(c) => c.encrypt_in_place_detached((&self.iv).into(), len, body),
            Cipher::A256(c) => c.encrypt_in_place_detached((&self.iv).into(), len, body),
        }
        .expect("size");
        self.bump();
        tag.into()
    }
    #[inline]
    fn open(&mut self, len: &[u8], body: &mut [u8], tag: &[u8]) -> Result<(), Error> {
        let r = match &self.cipher { Cipher::A128(c) => c.decrypt_in_place_detached((&self.iv).into(), len, body, tag.into()), Cipher::A256(c) => c.decrypt_in_place_detached((&self.iv).into(), len, body, tag.into()) };
        r.map_err(|_| Error::Integrity)?;
        self.bump();
        Ok(())
    }
    /// RFC 5647: the last 8 bytes of the nonce count packets.
    #[inline]
    fn bump(&mut self) { let c = u64::from_be_bytes(self.iv[4..].try_into().unwrap()).wrapping_add(1); self.iv[4..].copy_from_slice(&c.to_be_bytes()); }
}

struct Kex { ours: Vec<u8>, theirs: Vec<u8>, secret: Option<hybrid::ClientSecret>, q_c: Vec<u8>, cipher: &'static str, strict: bool, host_alg: &'static str }

pub struct Client {
    stage: Stage,
    out: Vec<u8>,
    input: ByteQueue,
    rx_scratch: Vec<u8>,
    events: VecDeque<Event>,
    server_version: Vec<u8>,
    send_keys: Option<Keys>,
    recv_keys: Option<Keys>,
    pending_send: Option<Keys>,
    pending_recv: Option<Keys>,
    session_id: Option<[u8; 32]>,
    kex: Option<Kex>,
    strict: bool,
    first_kex: bool,
    /// Packets the server has sent, for strict KEX's "KEXINIT comes first".
    received: u64,
    user: String,
    auth: Vec<Auth>,
    run: Option<Run>,
    rng: alloc::boxed::Box<dyn FnMut(&mut [u8])>,
    /// Channel numbers (ours is 0), window we give, window we may use, their max packet.
    remote_channel: u32,
    our_window: u32,
    their_window: u32,
    their_max: u32,
    held: ByteQueue,
    eof_sent: bool,
    /// EOF asked for while input was still held for the window: sent after it.
    eof_wanted: bool,
    host_key_ok: Option<bool>,
    last_pty_size: Option<(u32, u32)>,
}

fn hash(parts: &[&[u8]]) -> [u8; 32] { let mut h = Sha256::new(); for p in parts { h.update(p); } h.finalize().into() }
/// Whether message `kind` may arrive now, as far as key exchange goes. `exchange` is the
/// peer's own KEX message (30 from a client, 31 from a server).
///
/// Until the peer's first NEWKEYS its packets are neither encrypted nor authenticated
/// (`clear`), so anyone on the path can write them: only the transport's own messages
/// count, never a login or channel message. Once the new keys are `agreed`, NEWKEYS is
/// all that is left of the exchange. Strict KEX (the Terrapin fix) also refuses IGNORE,
/// UNIMPLEMENTED and DEBUG while in the clear.
fn allowed_during_kex(kind: u8, exchange: u8, clear: bool, agreed: bool, strict: bool) -> bool {
    match kind {
        1 | 21 => true,
        2..=4 => !(clear && strict),
        _ if agreed => false,
        _ if clear => kind == 20 || kind == exchange,
        _ => true,
    }
}
fn pick(ours: &[&'static str], theirs: &str) -> Option<&'static str> { ours.iter().copied().find(|a| theirs.split(',').any(|t| t == *a)) }

impl Client {
    /// A connection for `user`, trying `auth` methods in order, then running `run`.
    /// `rng` fills buffers with random bytes.
    pub fn new(user: &str, auth: Vec<Auth>, run: Option<Run>, rng: alloc::boxed::Box<dyn FnMut(&mut [u8])>) -> Self {
        let mut c = Self {
            stage: Stage::Version, out: Vec::new(), input: ByteQueue::new(), rx_scratch: Vec::new(), events: VecDeque::new(), server_version: Vec::new(),
            send_keys: None, recv_keys: None, pending_send: None, pending_recv: None, session_id: None, kex: None, strict: false, first_kex: true, received: 0,
            user: user.into(), auth, run, rng, remote_channel: 0, our_window: WINDOW, their_window: 0, their_max: 0, held: ByteQueue::new(), eof_sent: false, eof_wanted: false, host_key_ok: None, last_pty_size: None,
        };
        c.out.extend_from_slice(VERSION);
        c.out.extend_from_slice(b"\r\n");
        c.send_kexinit();
        c
    }
    pub fn output(&mut self) -> Vec<u8> { core::mem::take(&mut self.out) }
    pub fn event(&mut self) -> Option<Event> { self.events.pop_front() }
    pub fn server_version(&self) -> &[u8] { &self.server_version }

    fn send_kexinit(&mut self) {
        let mut cookie = [0u8; 16];
        (self.rng)(&mut cookie);
        let mut w = Writer::with_capacity(384);
        let kex = if self.first_kex { KEX_FIRST_LIST } else { KEX_RENEW_LIST };
        w.byte(20).raw(&cookie)
            .string(kex).string(HOST_KEYS_LIST).string(CIPHERS_LIST).string(CIPHERS_LIST)
            .string(b"hmac-sha2-256").string(b"hmac-sha2-256").string(b"none").string(b"none").string(b"").string(b"").byte(0).u32(0);
        let payload = w.finish();
        self.kex = Some(Kex { ours: payload.clone(), theirs: Vec::new(), secret: None, q_c: Vec::new(), cipher: "", strict: false, host_alg: "" });
        self.packet(&payload);
    }

    /// Frames one payload: padded and, once keys are set, sealed with AES-GCM.
    #[inline]
    fn packet(&mut self, payload: &[u8]) {
        frame_packet_into(&mut self.out, &mut self.send_keys, &mut *self.rng, payload, &[]);
    }

    /// Takes bytes from the server.
    pub fn receive(&mut self, mut bytes: &[u8]) -> Result<(), Error> {
        if self.host_key_ok == Some(false) { return Err(Error::HostKeyRejected); }
        while self.stage == Stage::Version {
            // Lines before the version line are allowed (RFC 4253 section 4.2).
            if self.input.is_empty() {
                let scan_len = bytes.len().min(8193);
                let Some(nl) = bytes[..scan_len].iter().position(|&b| b == b'\n') else {
                    if bytes.len() > 8192 { return Err(Error::Protocol); }
                    self.input.push_slice(bytes);
                    return Ok(());
                };
                let line_end = if nl > 0 && bytes[nl - 1] == b'\r' { nl - 1 } else { nl };
                let line = &bytes[..line_end];
                bytes = &bytes[nl + 1..];
                if line.starts_with(b"SSH-") {
                    if !(line.starts_with(b"SSH-2.0-") || line.starts_with(b"SSH-1.99-")) { return Err(Error::Protocol); }
                    self.server_version = line.to_vec();
                    self.stage = Stage::Kex;
                    break;
                }
            } else {
                let room = 8193usize.saturating_sub(self.input.len());
                let take = bytes.len().min(room);
                self.input.push_slice(&bytes[..take]);
                bytes = &bytes[take..];
                let slice = self.input.as_slice();
                let Some(nl) = slice.iter().position(|&b| b == b'\n') else {
                    if self.input.len() > 8192 { return Err(Error::Protocol); }
                    return Ok(());
                };
                let line_end = if nl > 0 && slice[nl - 1] == b'\r' { nl - 1 } else { nl };
                let is_ssh = slice[..line_end].starts_with(b"SSH-");
                if is_ssh {
                    let line = slice[..line_end].to_vec();
                    self.input.consume(nl + 1);
                    if !(line.starts_with(b"SSH-2.0-") || line.starts_with(b"SSH-1.99-")) { return Err(Error::Protocol); }
                    self.server_version = line;
                    self.stage = Stage::Kex;
                    break;
                }
                self.input.consume(nl + 1);
            }
        }

        let mut scratch = core::mem::take(&mut self.rx_scratch);
        let res = (|| -> Result<(), Error> {
            loop {
                if self.stage == Stage::HostKey && self.host_key_ok.is_none() {
                    if !bytes.is_empty() {
                        if self.input.len().saturating_add(bytes.len()) > MAX_RX_BUFFERED {
                            return Err(Error::Protocol);
                        }
                        self.input.push_slice(bytes);
                    }
                    return Ok(());
                }

                if !self.input.is_empty() {
                    if self.input.len() < 4 {
                        let need = (4 - self.input.len()).min(bytes.len());
                        self.input.push_slice(&bytes[..need]);
                        bytes = &bytes[need..];
                        if self.input.len() < 4 { return Ok(()); }
                    }
                    let slice = self.input.as_slice();
                    let len = u32::from_be_bytes([slice[0], slice[1], slice[2], slice[3]]) as usize;
                    if !(5..=MAX_INCOMING).contains(&len) { return Err(Error::Protocol); }
                    let tag = if self.recv_keys.is_some() { 16 } else { 0 };
                    let frame_len = 4 + len + tag;
                    if self.input.len() < frame_len {
                        let need = (frame_len - self.input.len()).min(bytes.len());
                        if self.input.len().saturating_add(need) > MAX_RX_BUFFERED {
                            return Err(Error::Protocol);
                        }
                        self.input.push_slice(&bytes[..need]);
                        bytes = &bytes[need..];
                        if self.input.len() < frame_len { return Ok(()); }
                    }
                    let frame = &self.input.as_slice()[..frame_len];
                    let range = decode_frame_into(frame, len, &mut self.recv_keys, &mut scratch)
                        .map_err(|e| match e {
                            FrameError::Integrity => Error::Integrity,
                            FrameError::BadPadding => Error::Protocol,
                        })?;
                    self.input.consume(frame_len);
                    self.handle(&scratch[range])?;
                    continue;
                }

                // Zero-copy direct-slice fast path when `self.input` is empty.
                if bytes.len() < 4 {
                    if !bytes.is_empty() { self.input.push_slice(bytes); }
                    return Ok(());
                }
                let len = u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as usize;
                if !(5..=MAX_INCOMING).contains(&len) { return Err(Error::Protocol); }
                let tag = if self.recv_keys.is_some() { 16 } else { 0 };
                let frame_len = 4 + len + tag;
                if bytes.len() < frame_len {
                    self.input.push_slice(bytes);
                    return Ok(());
                }
                let frame = &bytes[..frame_len];
                bytes = &bytes[frame_len..];
                let range = decode_frame_into(frame, len, &mut self.recv_keys, &mut scratch)
                    .map_err(|e| match e {
                        FrameError::Integrity => Error::Integrity,
                        FrameError::BadPadding => Error::Protocol,
                    })?;
                self.handle(&scratch[range])?;
            }
        })();
        if scratch.capacity() > 64 * 1024 {
            scratch.shrink_to(64 * 1024);
        }
        self.rx_scratch = scratch;
        res
    }

    fn handle(&mut self, p: &[u8]) -> Result<(), Error> {
        let kind = *p.first().ok_or(Error::Protocol)?;
        self.received += 1;
        if !allowed_during_kex(kind, 31, self.recv_keys.is_none(), self.pending_recv.is_some(), self.strict) { return Err(Error::Protocol); }
        // Login answers belong to the login, channel messages to an open channel.
        let in_place = match kind {
            6 | 51..=53 => self.stage == Stage::Auth,
            91 | 92 => self.stage == Stage::Open,
            93..=100 => matches!(self.stage, Stage::Session | Stage::Done),
            _ => true,
        };
        if !in_place { return Err(Error::Protocol); }
        let mut r = Reader::new(&p[1..]);
        match kind {
            1 => { let code = r.u32()?; return Err(Error::Disconnected(code)); }
            2 | 4 => {}
            3 => {}
            7 => {} // EXT_INFO: nothing we need (our user key is ed25519).
            20 => self.server_kexinit(p)?,
            31 => self.kex_reply(&mut r)?,
            21 => {
                self.recv_keys = self.pending_recv.take();
                if self.recv_keys.is_none() { return Err(Error::Protocol); }
                if self.stage == Stage::HostKey {
                    self.stage = Stage::Auth;
                    let mut w = Writer::new();
                    w.byte(5).string(b"ssh-userauth");
                    let m = w.finish();
                    self.packet(&m);
                }
            }
            6 => self.try_auth()?,
            51 => self.try_auth()?,
            52 => { self.stage = Stage::Open; self.events.push_back(Event::Authenticated); self.open_session(); }
            53 => { let msg = r.string()?; self.events.push_back(Event::Banner(String::from_utf8_lossy(msg).into())); }
            80 => {
                let _name = r.string()?;
                if r.bool()? { self.packet(&[82]); }
            }
            91 => {
                let _ours = r.u32()?;
                self.remote_channel = r.u32()?;
                self.their_window = r.u32()?;
                self.their_max = r.u32()?.max(1024);
                self.stage = Stage::Session;
                self.events.push_back(Event::SessionOpen);
                if let Some(run) = self.run.take() { self.start(run); }
            }
            92 => return Err(Error::Protocol),
            93 => { let _ = r.u32()?; self.their_window = self.their_window.saturating_add(r.u32()?); self.flush_held(); }
            94 | 95 => {
                let _ = r.u32()?;
                let stderr = kind == 95 && r.u32()? == 1;
                let data = r.string()?.to_vec();
                self.our_window = self.our_window.saturating_sub(data.len() as u32);
                if self.our_window < WINDOW / 2 {
                    let mut buf = [0u8; 9];
                    buf[0] = 93;
                    buf[1..5].copy_from_slice(&self.remote_channel.to_be_bytes());
                    buf[5..9].copy_from_slice(&(WINDOW - self.our_window).to_be_bytes());
                    self.packet(&buf);
                    self.our_window = WINDOW;
                }
                self.events.push_back(Event::Data { bytes: data, stderr });
            }
            96 => {}
            97 => {
                if self.stage != Stage::Done {
                    let mut buf = [0u8; 5];
                    buf[0] = 97;
                    buf[1..5].copy_from_slice(&self.remote_channel.to_be_bytes());
                    self.packet(&buf);
                }
                self.stage = Stage::Done;
                self.events.push_back(Event::Closed);
            }
            98 => {
                let _ = r.u32()?;
                let name = r.string()?;
                let want = r.bool()?;
                if name == b"exit-status" { let s = r.u32()?; self.events.push_back(Event::ExitStatus(s)); }
                if want {
                    let mut buf = [0u8; 5];
                    buf[0] = 100;
                    buf[1..5].copy_from_slice(&self.remote_channel.to_be_bytes());
                    self.packet(&buf);
                }
            }
            99 | 100 | 81 | 82 => {}
            _ => {
                self.packet(&[3, 0, 0, 0, 0]);
            }
        }
        Ok(())
    }

    fn server_kexinit(&mut self, p: &[u8]) -> Result<(), Error> {
        if self.kex.as_ref().is_some_and(|k| !k.theirs.is_empty()) { return Err(Error::Protocol); }
        // A KEXINIT after login is the server renewing keys: answer with ours.
        if self.kex.is_none() { self.send_kexinit(); }
        // Message number and 16-byte cookie first; a shorter KEXINIT is malformed.
        let mut r = Reader::new(p.get(17..).ok_or(Error::Protocol)?);
        let kex = core::str::from_utf8(r.string()?).map_err(|_| Error::Protocol)?;
        let hosts = core::str::from_utf8(r.string()?).map_err(|_| Error::Protocol)?;
        let c2s = core::str::from_utf8(r.string()?).map_err(|_| Error::Protocol)?;
        let s2c = core::str::from_utf8(r.string()?).map_err(|_| Error::Protocol)?;
        let _ = (r.string()?, r.string()?);
        let comp = (r.string()?, r.string()?);
        if !comp.0.split(|b| *b == b',').any(|a| a == b"none") || !comp.1.split(|b| *b == b',').any(|a| a == b"none") { return Err(Error::NoAlgorithm); }
        let method = pick(KEX, kex).and_then(hybrid::Method::from_name).ok_or(Error::NoAlgorithm)?;
        let host_alg = pick(HOST_KEYS, hosts).ok_or(Error::NoAlgorithm)?;
        let cipher = pick(CIPHERS, c2s).filter(|c| s2c.split(',').any(|s| s == *c)).ok_or(Error::NoAlgorithm)?;
        if self.first_kex && kex.split(',').any(|k| k == "kex-strict-s-v00@openssh.com") {
            // Strict KEX: anything slipped in before the KEXINIT ends the connection.
            if self.received != 1 { return Err(Error::Protocol); }
            self.strict = true;
        }
        let (secret, q_c) = hybrid::client_init(method, &mut *self.rng)?;
        let k = self.kex.as_mut().ok_or(Error::Protocol)?;
        k.theirs = p.to_vec();
        k.secret = Some(secret);
        k.q_c = q_c.clone();
        k.cipher = cipher;
        k.host_alg = host_alg;
        k.strict = self.strict;
        let mut w = Writer::new();
        w.byte(30).string(&q_c);
        let m = w.finish();
        self.packet(&m);
        Ok(())
    }

    fn kex_reply(&mut self, r: &mut Reader) -> Result<(), Error> {
        let host = r.string()?.to_vec();
        let q_s = r.string()?.to_vec();
        let sig = r.string()?.to_vec();
        let k = self.kex.take().ok_or(Error::Protocol)?;
        let secret = k.secret.as_ref().ok_or(Error::Protocol)?;
        let kbytes = hybrid::client_finish(secret, &q_s)?;
        let mut hw = Writer::new();
        hw.string(VERSION).string(&self.server_version).string(&k.ours).string(&k.theirs).string(&host).string(&k.q_c).string(&q_s).raw(&kbytes);
        let h = hash(&[&hw.finish()]);
        keys::verify_host(k.host_alg, &host, &sig, &h)?;
        let session_id = *self.session_id.get_or_insert(h);
        let aes256 = k.cipher.starts_with("aes256");
        let make = |iv_letter: u8, key_letter: u8| Keys {
            cipher: if aes256 {
                let key = hybrid::derive_fixed::<32>(&kbytes, &h, &session_id, key_letter);
                Cipher::A256(Aes256Gcm::new_from_slice(&key).unwrap())
            } else {
                let key = hybrid::derive_fixed::<16>(&kbytes, &h, &session_id, key_letter);
                Cipher::A128(Aes128Gcm::new_from_slice(&key).unwrap())
            },
            iv: hybrid::derive_fixed::<12>(&kbytes, &h, &session_id, iv_letter),
        };
        self.pending_send = Some(make(b'A', b'C'));
        self.pending_recv = Some(make(b'B', b'D'));
        self.packet(&[21]);
        self.send_keys = self.pending_send.take();
        if self.first_kex {
            self.first_kex = false;
            self.stage = Stage::HostKey;
            self.events.push_back(Event::HostKey { algorithm: k.host_alg.into(), fingerprint: keys::fingerprint(&host), blob: host });
        }
        Ok(())
    }

    /// The host key is known and trusted (or the person accepted it): carry on.
    pub fn accept_host_key(&mut self) -> Result<(), Error> {
        self.host_key_ok = Some(true);
        self.receive(&[])
    }
    pub fn reject_host_key(&mut self) -> Error {
        self.host_key_ok = Some(false);
        let mut w = Writer::new();
        w.byte(1).u32(9).string(b"host key not accepted").string(b"");
        let m = w.finish();
        self.packet(&m);
        self.stage = Stage::Done;
        Error::HostKeyRejected
    }

    fn try_auth(&mut self) -> Result<(), Error> {
        let Some(sid) = self.session_id else { return Err(Error::Protocol) };
        if self.auth.is_empty() { return Err(Error::AuthFailed); }
        let method = self.auth.remove(0);
        let mut w = Writer::new();
        w.byte(50).string(self.user.as_bytes()).string(b"ssh-connection");
        match method {
            Auth::Password(p) => { w.string(b"password").byte(0).string(p.as_bytes()); }
            Auth::Ed25519(key) => {
                let blob = key.public_blob();
                w.string(b"publickey").byte(1).string(b"ssh-ed25519").string(&blob);
                let mut signed = Writer::new();
                signed.string(&sid).raw(&w.clone_bytes());
                let sig = key.sign(&signed.finish());
                w.string(&sig);
            }
            Auth::Agent { public_blob, mut sign } => {
                w.string(b"publickey").byte(1).string(b"ssh-ed25519").string(&public_blob);
                let mut signed = Writer::new();
                signed.string(&sid).raw(&w.clone_bytes());
                let Some(sig) = sign(&signed.finish()) else { return self.try_auth() };
                w.string(&sig);
            }
        }
        let m = w.finish();
        self.packet(&m);
        Ok(())
    }

    fn open_session(&mut self) {
        let mut w = Writer::new();
        w.byte(90).string(b"session").u32(0).u32(WINDOW).u32(MAX_PACKET);
        let m = w.finish();
        self.packet(&m);
    }

    fn start(&mut self, run: Run) {
        let mut w = Writer::new();
        match run {
            Run::Exec(cmd) => { w.byte(98).u32(self.remote_channel).string(b"exec").byte(1).string(cmd.as_bytes()); }
            Run::Subsystem(name) => { w.byte(98).u32(self.remote_channel).string(b"subsystem").byte(1).string(name.as_bytes()); }
            Run::Shell { term, cols, rows } => {
                let (cols, rows) = (cols.clamp(1, 65535), rows.clamp(1, 65535));
                self.last_pty_size = Some((cols, rows));
                let mut pty = Writer::new();
                pty.byte(98).u32(self.remote_channel).string(b"pty-req").byte(0).string(term.as_bytes()).u32(cols).u32(rows).u32(0).u32(0).string(&[0]);
                let m = pty.finish();
                self.packet(&m);
                w.byte(98).u32(self.remote_channel).string(b"shell").byte(0);
            }
        }
        let m = w.finish();
        self.packet(&m);
    }

    /// Runs a command or shell on the open session (when not given to `new`).
    pub fn run(&mut self, run: Run) { if self.stage == Stage::Session { self.start(run); } else { self.run = Some(run); } }

    /// Input for the command or shell (keystrokes). Held while the server's window is full.
    pub fn send(&mut self, mut bytes: &[u8]) {
        if self.stage == Stage::Session && self.held.is_empty() && self.their_window > 0 && !bytes.is_empty() {
            let max_chunk = self.their_max as usize - 64;
            while !bytes.is_empty() && self.their_window > 0 {
                let n = bytes.len().min(self.their_window as usize).min(max_chunk);
                let mut hdr = [0u8; 9];
                hdr[0] = 94;
                hdr[1..5].copy_from_slice(&self.remote_channel.to_be_bytes());
                hdr[5..9].copy_from_slice(&(n as u32).to_be_bytes());
                frame_packet_into(&mut self.out, &mut self.send_keys, &mut *self.rng, &hdr, &bytes[..n]);
                self.their_window -= n as u32;
                bytes = &bytes[n..];
            }
            if !bytes.is_empty() {
                self.held.push_slice(bytes);
            }
            return;
        }
        self.held.push_slice(bytes);
        self.flush_held();
    }

    fn flush_held(&mut self) {
        if self.stage == Stage::Session && !self.held.is_empty() && self.their_window > 0 {
            let max_chunk = self.their_max as usize - 64;
            while !self.held.is_empty() && self.their_window > 0 {
                let n = self.held.len().min(self.their_window as usize).min(max_chunk);
                let mut hdr = [0u8; 9];
                hdr[0] = 94;
                hdr[1..5].copy_from_slice(&self.remote_channel.to_be_bytes());
                hdr[5..9].copy_from_slice(&(n as u32).to_be_bytes());
                frame_packet_into(
                    &mut self.out,
                    &mut self.send_keys,
                    &mut *self.rng,
                    &hdr,
                    &self.held.as_slice()[..n],
                );
                self.held.consume(n);
                self.their_window -= n as u32;
            }
        }
        if self.eof_wanted && self.held.is_empty() { self.eof(); }
    }

    /// The terminal changed size. Before the session is open there is no channel to tell:
    /// a shell still to be started takes the new size instead.
    pub fn resize(&mut self, cols: u32, rows: u32) {
        let (cols, rows) = (cols.clamp(1, 65535), rows.clamp(1, 65535));
        if self.stage != Stage::Session {
            if let Some(Run::Shell { cols: c, rows: r, .. }) = self.run.as_mut() { *c = cols; *r = rows; }
            return;
        }
        if self.last_pty_size == Some((cols, rows)) {
            return;
        }
        self.last_pty_size = Some((cols, rows));
        let mut w = Writer::with_capacity(40);
        w.byte(98).u32(self.remote_channel).string(b"window-change").byte(0).u32(cols).u32(rows).u32(0).u32(0);
        let m = w.finish();
        self.packet(&m);
    }
    /// No more input (like Ctrl-D on a pipe).
    pub fn eof(&mut self) {
        self.eof_wanted = true;
        // Input still waiting for the server's window goes first, or it would be cut off.
        if self.held.is_empty() && !self.eof_sent && self.stage == Stage::Session {
            self.eof_sent = true;
            let mut buf = [0u8; 5];
            buf[0] = 96;
            buf[1..5].copy_from_slice(&self.remote_channel.to_be_bytes());
            self.packet(&buf);
        }
    }
    pub fn closed(&self) -> bool { self.stage == Stage::Done }
}

#[cfg(test)]
mod tests;
