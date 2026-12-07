// SPDX-License-Identifier: GPL-3.0-only
//! Native `X9` Cross-Machine Capability Mesh & Remote Service Proxy (`sex-x9-mesh`, L47).
//!
//! Enables distributed SexOS microkernel nodes (such as an A14 laptop and an x17 RTX 3070
//! workstation) to establish mutually authenticated capability sessions and graft remote
//! services (`ZebraLlm`, `SexFilesDir`, `SexGpuCompute`, `SexDisplayWindow`, `SexPodControl`)
//! with strict monotonic attenuation, O(1) instant revocation, and compact `X9MS` v1 framing.
//!
//! Design invariants:
//! - `#![no_std]` + `alloc`, `#![forbid(unsafe_code)]`, zero external dependencies.
//! - Pure integer arithmetic only (`+soft-float` safe).
//! - FIPS 180-4 SHA-256, RFC 2104 HMAC-SHA256, and constant-time 32-byte tag comparison.
//! - 64-bit sliding anti-replay window updated only after authentication succeeds.

#![no_std]
#![forbid(unsafe_code)]

extern crate alloc;

use alloc::collections::BTreeMap;
use alloc::vec::Vec;
use core::hint::black_box;

// ---------------------------------------------------------------------------
// Wire & Protocol Constants
// ---------------------------------------------------------------------------

/// `X9MS` v1 wire frame magic prefix.
pub const X9MS_MAGIC: [u8; 4] = *b"X9MS";

/// `X9MS` protocol version 1.
pub const X9MS_VERSION: u8 = 1;

/// Fixed header length of an `X9MS` v1 frame in bytes.
pub const X9MS_HEADER_LEN: usize = 36;

/// Trailing HMAC-SHA256 authentication tag length in bytes.
pub const X9MS_TAG_LEN: usize = 32;

/// Minimum valid `X9MS` v1 frame length (header + tag, zero-byte payload).
pub const X9MS_MIN_FRAME_LEN: usize = X9MS_HEADER_LEN + X9MS_TAG_LEN;

/// Maximum payload length per `X9MS` v1 frame (64 KiB).
pub const X9MS_MAX_PAYLOAD_LEN: usize = 65_536;

/// 128-bit SexOS mesh node identifier.
pub type NodeId = [u8; 16];

/// 128-bit handshake nonce.
pub type Nonce = [u8; 16];

/// 256-bit pre-shared cluster key, derived session key, or HMAC-SHA256 tag.
pub type Key256 = [u8; 32];

// ---------------------------------------------------------------------------
// Capability Rights Bitmask Constants
// ---------------------------------------------------------------------------

/// Read access (e.g., `SexFilesDir` read, `ZebraLlm` metadata read).
pub const RIGHT_READ: u64 = 1 << 0;
/// Write access (e.g., `SexFilesDir` write).
pub const RIGHT_WRITE: u64 = 1 << 1;
/// Execute / invoke general RPC op.
pub const RIGHT_EXEC: u64 = 1 << 2;
/// `ZebraLlm` token generation / inference right.
pub const RIGHT_INFER: u64 = 1 << 3;
/// `SexGpuCompute` shader / tensor dispatch right.
pub const RIGHT_COMPUTE: u64 = 1 << 4;
/// `SexDisplayWindow` framebuffer blit / surface present right.
pub const RIGHT_DISPLAY_BLIT: u64 = 1 << 5;
/// `SexPodControl` canonical `graft` right.
pub const RIGHT_POD_GRAFT: u64 = 1 << 6;
/// `SexPodControl` canonical `prune` right.
pub const RIGHT_POD_PRUNE: u64 = 1 << 7;
/// `SexPodControl` canonical `hotswap` right.
pub const RIGHT_POD_HOTSWAP: u64 = 1 << 8;
/// `SexPodControl` canonical `Reboot` right.
pub const RIGHT_POD_REBOOT: u64 = 1 << 9;

// ---------------------------------------------------------------------------
// Error Taxonomy
// ---------------------------------------------------------------------------

/// Errors produced by `sex-x9-mesh` crypto, handshake, replay, wire, and proxy operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MeshError {
    /// Constant-time HMAC-SHA256 verification failed (forged or tampered message).
    AuthenticationFailed,
    /// Handshake message arrived in an invalid session state.
    InvalidSessionState,
    /// Handshake fields (node IDs, epoch, or nonces) did not match session binding.
    HandshakeMismatch,
    /// Session has been revoked or pruned; no further frames are accepted.
    SessionRevoked,
    /// Frame carries a stale session generation after revocation or hotswap.
    StaleGeneration,
    /// Packet sequence number is zero or overflowed `u64::MAX`.
    InvalidSequence,
    /// Packet sequence number was already observed in the 64-bit sliding window.
    ReplayDuplicate,
    /// Packet sequence number is older than the 64-bit sliding replay window.
    ReplayAncient,
    /// Wire buffer is shorter than `X9MS_MIN_FRAME_LEN`.
    FrameTooShort,
    /// Wire header magic did not match `b"X9MS"`.
    BadMagic,
    /// Wire version byte is not `X9MS_VERSION` (1).
    UnsupportedVersion,
    /// Wire frame kind byte is unrecognized.
    UnknownFrameKind,
    /// Wire payload exceeds `X9MS_MAX_PAYLOAD_LEN`.
    PayloadTooLarge,
    /// Declared `payload_len` does not match the actual wire buffer length.
    FrameLengthMismatch,
    /// Capability handle does not exist in this `RemoteCapProxy`.
    UnknownCapability,
    /// Capability handle was revoked (individual cap, root export, or peer).
    CapabilityRevoked,
    /// Capability handle has expired at the supplied Unix timestamp.
    CapabilityExpired,
    /// Caller attempted to attenuate with rights bits not present in the parent capability.
    RightsAmplification,
    /// Caller attempted to attenuate with an expiry later than the parent capability.
    ExpiryAmplification,
    /// Capability handle lacks one or more required rights for the requested operation.
    InsufficientRights,
    /// Capability handle fields (service, holder, or rights) do not match proxy registry.
    CapabilityMismatch,
    /// Required rights mask was empty (zero).
    EmptyRights,
}

// ---------------------------------------------------------------------------
// FIPS 180-4 SHA-256, RFC 2104 HMAC-SHA256, Constant-Time 32-Byte Compare
// ---------------------------------------------------------------------------

const SHA256_INIT: [u32; 8] = [
    0x6a09_e667,
    0xbb67_ae85,
    0x3c6e_f372,
    0xa54f_f53a,
    0x510e_527f,
    0x9b05_688c,
    0x1f83_d9ab,
    0x5be0_cd19,
];

const SHA256_K: [u32; 64] = [
    0x428a_2f98, 0x7137_4491, 0xb5c0_fbcf, 0xe9b5_dba5,
    0x3956_c25b, 0x59f1_11f1, 0x923f_82a4, 0xab1c_5ed5,
    0xd807_aa98, 0x1283_5b01, 0x2431_85be, 0x550c_7dc3,
    0x72be_5d74, 0x80de_b1fe, 0x9bdc_06a7, 0xc19b_f174,
    0xe49b_69c1, 0xefbe_4786, 0x0fc1_9dc6, 0x240c_a1cc,
    0x2de9_2c6f, 0x4a74_84aa, 0x5cb0_a9dc, 0x76f9_88da,
    0x983e_5152, 0xa831_c66d, 0xb003_27c8, 0xbf59_7fc7,
    0xc6e0_0bf3, 0xd5a7_9147, 0x06ca_6351, 0x1429_2967,
    0x27b7_0a85, 0x2e1b_2138, 0x4d2c_6dfc, 0x5338_0d13,
    0x650a_7354, 0x766a_0abb, 0x81c2_c92e, 0x9272_2c85,
    0xa2bf_e8a1, 0xa81a_664b, 0xc24b_8b70, 0xc76c_51a3,
    0xd192_e819, 0xd699_0624, 0xf40e_3585, 0x106a_a070,
    0x19a4_c116, 0x1e37_6c08, 0x2748_774c, 0x34b0_bcb5,
    0x391c_0cb3, 0x4ed8_aa4a, 0x5b9c_ca4f, 0x682e_6ff3,
    0x748f_82ee, 0x78a5_636f, 0x84c8_7814, 0x8cc7_0208,
    0x90be_fffa, 0xa450_6ceb, 0xbef9_a3f7, 0xc671_78f2,
];

/// Streaming FIPS 180-4 SHA-256 hasher (pure integer Rust, `#![no_std]`).
#[derive(Clone)]
pub struct Sha256 {
    state: [u32; 8],
    block: [u8; 64],
    block_len: usize,
    total_bytes: u64,
}

impl Sha256 {
    /// Creates a new SHA-256 context initialized with FIPS 180-4 IVs.
    pub fn new() -> Self {
        Self {
            state: SHA256_INIT,
            block: [0u8; 64],
            block_len: 0,
            total_bytes: 0,
        }
    }

    /// Absorbs `data` into the SHA-256 state.
    pub fn update(&mut self, data: &[u8]) {
        self.total_bytes = self.total_bytes.wrapping_add(data.len() as u64);
        let mut offset = 0usize;

        if self.block_len > 0 {
            let need = 64 - self.block_len;
            if data.len() < need {
                self.block[self.block_len..self.block_len + data.len()].copy_from_slice(data);
                self.block_len += data.len();
                return;
            }
            self.block[self.block_len..64].copy_from_slice(&data[..need]);
            let full = self.block;
            self.compress(&full);
            self.block_len = 0;
            offset = need;
        }

        while offset + 64 <= data.len() {
            let mut chunk = [0u8; 64];
            chunk.copy_from_slice(&data[offset..offset + 64]);
            self.compress(&chunk);
            offset += 64;
        }

        let rem = data.len() - offset;
        if rem > 0 {
            self.block[..rem].copy_from_slice(&data[offset..]);
            self.block_len = rem;
        }
    }

    /// Finalizes the digest and returns the 32-byte SHA-256 output.
    pub fn finalize(mut self) -> [u8; 32] {
        let bit_len = (self.total_bytes as u128).wrapping_mul(8) as u64;

        self.block[self.block_len] = 0x80;
        self.block_len += 1;

        if self.block_len > 56 {
            for b in &mut self.block[self.block_len..64] {
                *b = 0;
            }
            let full = self.block;
            self.compress(&full);
            self.block = [0u8; 64];
            self.block_len = 0;
        } else {
            for b in &mut self.block[self.block_len..56] {
                *b = 0;
            }
        }

        self.block[56..64].copy_from_slice(&bit_len.to_be_bytes());
        let final_block = self.block;
        self.compress(&final_block);

        let mut out = [0u8; 32];
        for (i, &word) in self.state.iter().enumerate() {
            out[i * 4..(i + 1) * 4].copy_from_slice(&word.to_be_bytes());
        }
        out
    }

    fn compress(&mut self, block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                block[i * 4],
                block[i * 4 + 1],
                block[i * 4 + 2],
                block[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = self.state;

        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA256_K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }

        self.state[0] = self.state[0].wrapping_add(a);
        self.state[1] = self.state[1].wrapping_add(b);
        self.state[2] = self.state[2].wrapping_add(c);
        self.state[3] = self.state[3].wrapping_add(d);
        self.state[4] = self.state[4].wrapping_add(e);
        self.state[5] = self.state[5].wrapping_add(f);
        self.state[6] = self.state[6].wrapping_add(g);
        self.state[7] = self.state[7].wrapping_add(h);
    }
}

impl Default for Sha256 {
    fn default() -> Self {
        Self::new()
    }
}

/// Computes the FIPS 180-4 SHA-256 digest of `data`.
pub fn sha256(data: &[u8]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(data);
    h.finalize()
}

/// Computes RFC 2104 HMAC-SHA256 over a slice of message chunks.
pub fn hmac_sha256_parts(key: &[u8], parts: &[&[u8]]) -> [u8; 32] {
    let mut key_block = [0u8; 64];
    if key.len() > 64 {
        let hashed = sha256(key);
        key_block[..32].copy_from_slice(&hashed);
    } else {
        key_block[..key.len()].copy_from_slice(key);
    }

    let mut ipad = [0x36u8; 64];
    let mut opad = [0x5cu8; 64];
    for i in 0..64 {
        ipad[i] ^= key_block[i];
        opad[i] ^= key_block[i];
    }

    let mut inner = Sha256::new();
    inner.update(&ipad);
    for part in parts {
        inner.update(part);
    }
    let inner_digest = inner.finalize();

    let mut outer = Sha256::new();
    outer.update(&opad);
    outer.update(&inner_digest);
    outer.finalize()
}

/// Computes RFC 2104 HMAC-SHA256 over `data` using `key`.
pub fn hmac_sha256(key: &[u8], data: &[u8]) -> [u8; 32] {
    hmac_sha256_parts(key, &[data])
}

/// Constant-time comparison of two 32-byte digests or authentication tags.
pub fn ct_eq_32(a: &[u8; 32], b: &[u8; 32]) -> bool {
    let mut diff = 0u8;
    for i in 0..32 {
        diff |= a[i] ^ b[i];
    }
    black_box(diff) == 0
}

// ---------------------------------------------------------------------------
// 64-Bit Sliding Anti-Replay Window
// ---------------------------------------------------------------------------

/// 64-bit sliding anti-replay window rejecting duplicate and ancient sequence numbers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReplayWindow {
    highest_seq: u64,
    bitmap: u64,
}

impl ReplayWindow {
    /// Creates an empty replay window (no packets accepted yet).
    pub const fn new() -> Self {
        Self {
            highest_seq: 0,
            bitmap: 0,
        }
    }

    /// Returns the highest authenticated packet sequence number observed so far.
    pub const fn highest_seq(&self) -> u64 {
        self.highest_seq
    }

    /// Validates `seq` against the 64-bit sliding window without mutating state.
    pub fn check(&self, seq: u64) -> Result<(), MeshError> {
        if seq == 0 {
            return Err(MeshError::InvalidSequence);
        }
        if self.highest_seq == 0 || seq > self.highest_seq {
            return Ok(());
        }
        let age = self.highest_seq - seq;
        if age >= 64 {
            return Err(MeshError::ReplayAncient);
        }
        if (self.bitmap & (1u64 << age)) != 0 {
            return Err(MeshError::ReplayDuplicate);
        }
        Ok(())
    }

    /// Validates `seq` and records it in the 64-bit sliding window on success.
    pub fn check_and_record(&mut self, seq: u64) -> Result<(), MeshError> {
        self.check(seq)?;
        if self.highest_seq == 0 {
            self.highest_seq = seq;
            self.bitmap = 1;
        } else if seq > self.highest_seq {
            let delta = seq - self.highest_seq;
            if delta >= 64 {
                self.bitmap = 1;
            } else {
                self.bitmap = (self.bitmap << delta) | 1;
            }
            self.highest_seq = seq;
        } else {
            let age = self.highest_seq - seq;
            self.bitmap |= 1u64 << age;
        }
        Ok(())
    }
}

impl Default for ReplayWindow {
    fn default() -> Self {
        Self::new()
    }
}

// ---------------------------------------------------------------------------
// Compact `X9MS` v1 Wire Frame Encode / Decode
// ---------------------------------------------------------------------------

/// Frame types carried by `X9MS` v1 wire frames.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum FrameKind {
    HandshakeHello = 1,
    HandshakeAck = 2,
    HandshakeConfirm = 3,
    CapInvoke = 4,
    CapResponse = 5,
    CapAttenuate = 6,
    CapRevoke = 7,
    Heartbeat = 8,
}

impl FrameKind {
    /// Decodes a wire discriminant into a `FrameKind`.
    pub fn from_u8(val: u8) -> Option<Self> {
        match val {
            1 => Some(Self::HandshakeHello),
            2 => Some(Self::HandshakeAck),
            3 => Some(Self::HandshakeConfirm),
            4 => Some(Self::CapInvoke),
            5 => Some(Self::CapResponse),
            6 => Some(Self::CapAttenuate),
            7 => Some(Self::CapRevoke),
            8 => Some(Self::Heartbeat),
            _ => None,
        }
    }
}

/// Decoded `X9MS` v1 authenticated frame.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct X9Frame {
    pub kind: FrameKind,
    pub flags: u16,
    pub session_generation: u32,
    pub seq: u64,
    pub cap_id: u64,
    pub cap_generation: u32,
    pub payload: Vec<u8>,
}

/// Encodes an `X9MS` v1 frame with an HMAC-SHA256 authentication tag over header + payload.
pub fn encode_x9ms_frame(frame: &X9Frame, auth_key: &Key256) -> Result<Vec<u8>, MeshError> {
    if frame.payload.len() > X9MS_MAX_PAYLOAD_LEN {
        return Err(MeshError::PayloadTooLarge);
    }
    let total_len = X9MS_HEADER_LEN + frame.payload.len() + X9MS_TAG_LEN;
    let mut buf = Vec::with_capacity(total_len);

    buf.extend_from_slice(&X9MS_MAGIC);
    buf.push(X9MS_VERSION);
    buf.push(frame.kind as u8);
    buf.extend_from_slice(&frame.flags.to_le_bytes());
    buf.extend_from_slice(&frame.session_generation.to_le_bytes());
    buf.extend_from_slice(&frame.seq.to_le_bytes());
    buf.extend_from_slice(&frame.cap_id.to_le_bytes());
    buf.extend_from_slice(&frame.cap_generation.to_le_bytes());
    buf.extend_from_slice(&(frame.payload.len() as u32).to_le_bytes());
    buf.extend_from_slice(&frame.payload);

    let tag = hmac_sha256(auth_key, &buf);
    buf.extend_from_slice(&tag);
    Ok(buf)
}

/// Decodes and authenticates an `X9MS` v1 wire frame with strict bounds checks.
pub fn decode_x9ms_frame(wire: &[u8], auth_key: &Key256) -> Result<X9Frame, MeshError> {
    if wire.len() < X9MS_MIN_FRAME_LEN {
        return Err(MeshError::FrameTooShort);
    }
    if wire[0..4] != X9MS_MAGIC {
        return Err(MeshError::BadMagic);
    }
    if wire[4] != X9MS_VERSION {
        return Err(MeshError::UnsupportedVersion);
    }
    let kind = FrameKind::from_u8(wire[5]).ok_or(MeshError::UnknownFrameKind)?;

    let flags = u16::from_le_bytes([wire[6], wire[7]]);
    let session_generation = u32::from_le_bytes([wire[8], wire[9], wire[10], wire[11]]);
    let seq = u64::from_le_bytes([
        wire[12], wire[13], wire[14], wire[15], wire[16], wire[17], wire[18], wire[19],
    ]);
    let cap_id = u64::from_le_bytes([
        wire[20], wire[21], wire[22], wire[23], wire[24], wire[25], wire[26], wire[27],
    ]);
    let cap_generation = u32::from_le_bytes([wire[28], wire[29], wire[30], wire[31]]);
    let payload_len = u32::from_le_bytes([wire[32], wire[33], wire[34], wire[35]]) as usize;

    if payload_len > X9MS_MAX_PAYLOAD_LEN {
        return Err(MeshError::PayloadTooLarge);
    }
    let body_end = X9MS_HEADER_LEN
        .checked_add(payload_len)
        .ok_or(MeshError::FrameLengthMismatch)?;
    let expected_total = body_end
        .checked_add(X9MS_TAG_LEN)
        .ok_or(MeshError::FrameLengthMismatch)?;
    if wire.len() != expected_total {
        return Err(MeshError::FrameLengthMismatch);
    }

    let mut wire_tag = [0u8; 32];
    wire_tag.copy_from_slice(&wire[body_end..expected_total]);
    let expected_tag = hmac_sha256(auth_key, &wire[..body_end]);
    if !ct_eq_32(&expected_tag, &wire_tag) {
        return Err(MeshError::AuthenticationFailed);
    }

    let payload = wire[X9MS_HEADER_LEN..body_end].to_vec();
    Ok(X9Frame {
        kind,
        flags,
        session_generation,
        seq,
        cap_id,
        cap_generation,
        payload,
    })
}

// ---------------------------------------------------------------------------
// Mutual Peer Handshake & Session (`X9MeshSession`)
// ---------------------------------------------------------------------------

/// Lifecycle state of an `X9MeshSession`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SessionState {
    /// Initiator sent `HandshakeHello` and awaits responder's `HandshakeAck`.
    AwaitingAck,
    /// Responder sent `HandshakeAck` and awaits initiator's `HandshakeConfirm`.
    AwaitingConfirm,
    /// Both peers mutually authenticated and derived the shared session key.
    Established,
    /// Session was revoked or pruned; all in-flight and future frames are refused.
    Revoked,
}

/// First handshake flight (Initiator -> Responder).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HandshakeHello {
    pub initiator_id: NodeId,
    pub responder_id: NodeId,
    pub epoch: u64,
    pub nonce_a: Nonce,
    pub tag: Key256,
}

/// Second handshake flight (Responder -> Initiator).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HandshakeAck {
    pub initiator_id: NodeId,
    pub responder_id: NodeId,
    pub epoch: u64,
    pub nonce_a: Nonce,
    pub nonce_b: Nonce,
    pub tag: Key256,
}

/// Third handshake flight (Initiator -> Responder), completing mutual authentication.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HandshakeConfirm {
    pub epoch: u64,
    pub nonce_a: Nonce,
    pub nonce_b: Nonce,
    pub tag: Key256,
}

fn compute_hello_tag(
    psk: &Key256,
    initiator_id: &NodeId,
    responder_id: &NodeId,
    epoch: u64,
    nonce_a: &Nonce,
) -> Key256 {
    let epoch_bytes = epoch.to_le_bytes();
    hmac_sha256_parts(
        psk,
        &[b"X9MS-v1-HELLO", initiator_id, responder_id, &epoch_bytes, nonce_a],
    )
}

fn compute_ack_tag(
    psk: &Key256,
    initiator_id: &NodeId,
    responder_id: &NodeId,
    epoch: u64,
    nonce_a: &Nonce,
    nonce_b: &Nonce,
) -> Key256 {
    let epoch_bytes = epoch.to_le_bytes();
    hmac_sha256_parts(
        psk,
        &[
            b"X9MS-v1-ACK",
            initiator_id,
            responder_id,
            &epoch_bytes,
            nonce_a,
            nonce_b,
        ],
    )
}

fn compute_confirm_tag(
    psk: &Key256,
    initiator_id: &NodeId,
    responder_id: &NodeId,
    epoch: u64,
    nonce_a: &Nonce,
    nonce_b: &Nonce,
) -> Key256 {
    let epoch_bytes = epoch.to_le_bytes();
    hmac_sha256_parts(
        psk,
        &[
            b"X9MS-v1-CONFIRM",
            initiator_id,
            responder_id,
            &epoch_bytes,
            nonce_a,
            nonce_b,
        ],
    )
}

fn derive_session_key(
    psk: &Key256,
    initiator_id: &NodeId,
    responder_id: &NodeId,
    epoch: u64,
    nonce_a: &Nonce,
    nonce_b: &Nonce,
) -> Key256 {
    let epoch_bytes = epoch.to_le_bytes();
    hmac_sha256_parts(
        psk,
        &[
            b"X9MS-v1-SESSION-KEY",
            initiator_id,
            responder_id,
            &epoch_bytes,
            nonce_a,
            nonce_b,
        ],
    )
}

/// Mutually authenticated `X9` peer session with 64-bit sliding anti-replay protection
/// and O(1) generation-bumped revocation.
#[derive(Debug, Clone)]
pub struct X9MeshSession {
    local_node_id: NodeId,
    peer_node_id: NodeId,
    epoch: u64,
    nonce_a: Nonce,
    nonce_b: Nonce,
    state: SessionState,
    session_key: Key256,
    session_generation: u32,
    tx_seq: u64,
    replay_window: ReplayWindow,
}

impl X9MeshSession {
    /// Initiates a mutual challenge-response handshake with `peer_node_id`.
    pub fn initiate(
        local_node_id: NodeId,
        peer_node_id: NodeId,
        epoch: u64,
        nonce_a: Nonce,
        cluster_psk: &Key256,
    ) -> (Self, HandshakeHello) {
        let tag = compute_hello_tag(cluster_psk, &local_node_id, &peer_node_id, epoch, &nonce_a);
        let hello = HandshakeHello {
            initiator_id: local_node_id,
            responder_id: peer_node_id,
            epoch,
            nonce_a,
            tag,
        };
        let session = Self {
            local_node_id,
            peer_node_id,
            epoch,
            nonce_a,
            nonce_b: [0u8; 16],
            state: SessionState::AwaitingAck,
            session_key: [0u8; 32],
            session_generation: 1,
            tx_seq: 0,
            replay_window: ReplayWindow::new(),
        };
        (session, hello)
    }

    /// Responds to an incoming `HandshakeHello`, verifying the initiator's tag and
    /// producing a bound `HandshakeAck`.
    pub fn respond(
        local_node_id: NodeId,
        hello: &HandshakeHello,
        nonce_b: Nonce,
        cluster_psk: &Key256,
    ) -> Result<(Self, HandshakeAck), MeshError> {
        if hello.responder_id != local_node_id {
            return Err(MeshError::HandshakeMismatch);
        }
        let expected_hello_tag = compute_hello_tag(
            cluster_psk,
            &hello.initiator_id,
            &hello.responder_id,
            hello.epoch,
            &hello.nonce_a,
        );
        if !ct_eq_32(&expected_hello_tag, &hello.tag) {
            return Err(MeshError::AuthenticationFailed);
        }

        let ack_tag = compute_ack_tag(
            cluster_psk,
            &hello.initiator_id,
            &hello.responder_id,
            hello.epoch,
            &hello.nonce_a,
            &nonce_b,
        );
        let session_key = derive_session_key(
            cluster_psk,
            &hello.initiator_id,
            &hello.responder_id,
            hello.epoch,
            &hello.nonce_a,
            &nonce_b,
        );

        let ack = HandshakeAck {
            initiator_id: hello.initiator_id,
            responder_id: hello.responder_id,
            epoch: hello.epoch,
            nonce_a: hello.nonce_a,
            nonce_b,
            tag: ack_tag,
        };
        let session = Self {
            local_node_id,
            peer_node_id: hello.initiator_id,
            epoch: hello.epoch,
            nonce_a: hello.nonce_a,
            nonce_b,
            state: SessionState::AwaitingConfirm,
            session_key,
            session_generation: 1,
            tx_seq: 0,
            replay_window: ReplayWindow::new(),
        };
        Ok((session, ack))
    }

    /// Initiator verifies `HandshakeAck`, derives the session key, transitions to
    /// `Established`, and returns `HandshakeConfirm` for the responder.
    pub fn complete_handshake(
        &mut self,
        ack: &HandshakeAck,
        cluster_psk: &Key256,
    ) -> Result<HandshakeConfirm, MeshError> {
        if self.state != SessionState::AwaitingAck {
            return Err(MeshError::InvalidSessionState);
        }
        if ack.initiator_id != self.local_node_id
            || ack.responder_id != self.peer_node_id
            || ack.epoch != self.epoch
            || ack.nonce_a != self.nonce_a
        {
            return Err(MeshError::HandshakeMismatch);
        }

        let expected_ack_tag = compute_ack_tag(
            cluster_psk,
            &self.local_node_id,
            &self.peer_node_id,
            self.epoch,
            &self.nonce_a,
            &ack.nonce_b,
        );
        if !ct_eq_32(&expected_ack_tag, &ack.tag) {
            return Err(MeshError::AuthenticationFailed);
        }

        self.nonce_b = ack.nonce_b;
        self.session_key = derive_session_key(
            cluster_psk,
            &self.local_node_id,
            &self.peer_node_id,
            self.epoch,
            &self.nonce_a,
            &self.nonce_b,
        );
        self.state = SessionState::Established;

        let confirm_tag = compute_confirm_tag(
            cluster_psk,
            &self.local_node_id,
            &self.peer_node_id,
            self.epoch,
            &self.nonce_a,
            &self.nonce_b,
        );
        Ok(HandshakeConfirm {
            epoch: self.epoch,
            nonce_a: self.nonce_a,
            nonce_b: self.nonce_b,
            tag: confirm_tag,
        })
    }

    /// Responder verifies `HandshakeConfirm` and transitions to `Established`.
    pub fn verify_confirm(
        &mut self,
        confirm: &HandshakeConfirm,
        cluster_psk: &Key256,
    ) -> Result<(), MeshError> {
        if self.state != SessionState::AwaitingConfirm {
            return Err(MeshError::InvalidSessionState);
        }
        if confirm.epoch != self.epoch
            || confirm.nonce_a != self.nonce_a
            || confirm.nonce_b != self.nonce_b
        {
            return Err(MeshError::HandshakeMismatch);
        }

        let expected_confirm_tag = compute_confirm_tag(
            cluster_psk,
            &self.peer_node_id,
            &self.local_node_id,
            self.epoch,
            &self.nonce_a,
            &self.nonce_b,
        );
        if !ct_eq_32(&expected_confirm_tag, &confirm.tag) {
            return Err(MeshError::AuthenticationFailed);
        }

        self.state = SessionState::Established;
        Ok(())
    }

    /// Returns the current lifecycle state of this session.
    pub const fn state(&self) -> SessionState {
        self.state
    }

    /// Returns the local node ID.
    pub const fn local_node_id(&self) -> NodeId {
        self.local_node_id
    }

    /// Returns the remote peer node ID.
    pub const fn peer_node_id(&self) -> NodeId {
        self.peer_node_id
    }

    /// Returns the handshake epoch.
    pub const fn epoch(&self) -> u64 {
        self.epoch
    }

    /// Returns the current session generation.
    pub const fn session_generation(&self) -> u32 {
        self.session_generation
    }

    /// Returns the derived session key (valid once `Established`).
    pub const fn session_key(&self) -> &Key256 {
        &self.session_key
    }

    /// Returns the current replay window state.
    pub const fn replay_window(&self) -> &ReplayWindow {
        &self.replay_window
    }

    /// O(1) instant session revocation (e.g., on peer prune or Reboot).
    /// Bumps `session_generation` and marks the session `Revoked`.
    pub fn revoke(&mut self) {
        self.session_generation = self.session_generation.wrapping_add(1);
        self.state = SessionState::Revoked;
        self.session_key = [0u8; 32];
    }

    /// Seals and authenticates an outgoing `X9MS` v1 frame with the next sequence number.
    pub fn seal_frame(
        &mut self,
        kind: FrameKind,
        flags: u16,
        cap_id: u64,
        cap_generation: u32,
        payload: Vec<u8>,
    ) -> Result<Vec<u8>, MeshError> {
        match self.state {
            SessionState::Established => {}
            SessionState::Revoked => return Err(MeshError::SessionRevoked),
            _ => return Err(MeshError::InvalidSessionState),
        }
        let next_seq = self.tx_seq.checked_add(1).ok_or(MeshError::InvalidSequence)?;
        let frame = X9Frame {
            kind,
            flags,
            session_generation: self.session_generation,
            seq: next_seq,
            cap_id,
            cap_generation,
            payload,
        };
        let wire = encode_x9ms_frame(&frame, &self.session_key)?;
        self.tx_seq = next_seq;
        Ok(wire)
    }

    /// Authenticates an incoming `X9MS` v1 frame, validates session generation, and updates
    /// the 64-bit sliding anti-replay window only after HMAC verification succeeds.
    pub fn open_frame(&mut self, wire: &[u8]) -> Result<X9Frame, MeshError> {
        match self.state {
            SessionState::Established => {}
            SessionState::Revoked => return Err(MeshError::SessionRevoked),
            _ => return Err(MeshError::InvalidSessionState),
        }
        let frame = decode_x9ms_frame(wire, &self.session_key)?;
        if frame.session_generation != self.session_generation {
            return Err(MeshError::StaleGeneration);
        }
        self.replay_window.check_and_record(frame.seq)?;
        Ok(frame)
    }
}

// ---------------------------------------------------------------------------
// Remote Capability Proxy (`RemoteCapProxy`)
// ---------------------------------------------------------------------------

/// Native SexOS services exportable across the `X9` capability mesh.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum RemoteServiceKind {
    /// Remote `sexfiles` directory grafted with capability attenuation.
    SexFilesDir = 1,
    /// Remote GPU compute queue (e.g., x17 RTX 3070).
    SexGpuCompute = 2,
    /// Remote `zebra` LLM inference service.
    ZebraLlm = 3,
    /// Remote `SexDisplay` compositor window surface.
    SexDisplayWindow = 4,
    /// Remote `SexPod` lifecycle control (`graft`, `prune`, `hotswap`, `Reboot`).
    SexPodControl = 5,
}

/// Generation-tagged remote capability handle exported across the `X9` mesh.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RemoteCapHandle {
    pub cap_id: u64,
    pub generation: u32,
    pub service: RemoteServiceKind,
    pub owner_node: NodeId,
    pub holder_node: NodeId,
    pub rights_mask: u64,
    pub expires_unix: u64,
    /// Parent capability ID (`0` for a root local service export).
    pub parent_cap_id: u64,
}

/// Target for O(1) instant remote revocation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RevokeTarget {
    /// Revoke a single capability (and, if it is a root export, all attenuated descendants).
    Cap(u64),
    /// Revoke all capabilities currently held by a remote peer node.
    Peer(NodeId),
}

/// Receipt returned when a remote capability invocation is authorized.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RemoteInvocationReceipt {
    pub cap_id: u64,
    pub service: RemoteServiceKind,
    pub holder_node: NodeId,
    pub op_code: u16,
    pub invocation_count: u64,
}

#[derive(Debug, Clone)]
struct CapEntry {
    handle: RemoteCapHandle,
    root_cap_id: u64,
    root_generation: u32,
    holder_peer_gen: u32,
    invocation_count: u64,
}

/// Local node's capability proxy for exporting services, monotonically attenuating
/// delegated handles, authorizing remote calls, and performing O(1) revocation.
#[derive(Debug, Clone)]
pub struct RemoteCapProxy {
    local_node_id: NodeId,
    /// Indexed by `(cap_id - 1)` for true O(1) lookup and revocation.
    caps: Vec<CapEntry>,
    /// Per-peer generation counter for instant O(1) peer-wide revocation.
    peer_generations: BTreeMap<NodeId, u32>,
}

impl RemoteCapProxy {
    /// Creates a new `RemoteCapProxy` owned by `local_node_id`.
    pub fn new(local_node_id: NodeId) -> Self {
        Self {
            local_node_id,
            caps: Vec::new(),
            peer_generations: BTreeMap::new(),
        }
    }

    /// Returns the local node ID that owns this proxy.
    pub const fn local_node_id(&self) -> NodeId {
        self.local_node_id
    }

    /// Returns the current generation counter for `peer` (defaults to `1`).
    pub fn peer_generation(&self, peer: &NodeId) -> u32 {
        self.peer_generations.get(peer).copied().unwrap_or(1)
    }

    /// Exports a local SexOS service to `holder_node` as a generation-tagged `RemoteCapHandle`.
    pub fn export_service(
        &mut self,
        service: RemoteServiceKind,
        holder_node: NodeId,
        rights_mask: u64,
        expires_unix: u64,
        now_unix: u64,
    ) -> Result<RemoteCapHandle, MeshError> {
        if rights_mask == 0 {
            return Err(MeshError::EmptyRights);
        }
        if expires_unix <= now_unix {
            return Err(MeshError::CapabilityExpired);
        }

        let cap_id = (self.caps.len() as u64) + 1;
        let holder_peer_gen = self.peer_generation(&holder_node);
        let handle = RemoteCapHandle {
            cap_id,
            generation: 1,
            service,
            owner_node: self.local_node_id,
            holder_node,
            rights_mask,
            expires_unix,
            parent_cap_id: 0,
        };

        self.caps.push(CapEntry {
            handle,
            root_cap_id: cap_id,
            root_generation: 1,
            holder_peer_gen,
            invocation_count: 0,
        });
        Ok(handle)
    }

    /// Strictly monotonically attenuates an existing capability handle for `new_holder_node`.
    ///
    /// Guarantees:
    /// - `(child_rights_mask & !parent.rights_mask) == 0` (never amplifies rights).
    /// - `child_expires_unix <= parent.expires_unix` (never extends expiry).
    /// - Inherits root revocation tracking so revoking the root invalidates all descendants.
    pub fn attenuate_remote_cap(
        &mut self,
        parent: &RemoteCapHandle,
        new_holder_node: NodeId,
        child_rights_mask: u64,
        child_expires_unix: u64,
        now_unix: u64,
    ) -> Result<RemoteCapHandle, MeshError> {
        if child_rights_mask == 0 {
            return Err(MeshError::EmptyRights);
        }
        let parent_entry = self.validate_entry(parent, now_unix)?;
        let parent_rights = parent_entry.handle.rights_mask;
        let parent_expires = parent_entry.handle.expires_unix;
        let root_cap_id = parent_entry.root_cap_id;
        let root_generation = parent_entry.root_generation;
        let service = parent_entry.handle.service;

        if (child_rights_mask & !parent_rights) != 0 {
            return Err(MeshError::RightsAmplification);
        }
        if child_expires_unix > parent_expires {
            return Err(MeshError::ExpiryAmplification);
        }
        if child_expires_unix <= now_unix {
            return Err(MeshError::CapabilityExpired);
        }

        let cap_id = (self.caps.len() as u64) + 1;
        let holder_peer_gen = self.peer_generation(&new_holder_node);
        let child = RemoteCapHandle {
            cap_id,
            generation: 1,
            service,
            owner_node: self.local_node_id,
            holder_node: new_holder_node,
            rights_mask: child_rights_mask,
            expires_unix: child_expires_unix,
            parent_cap_id: parent.cap_id,
        };

        self.caps.push(CapEntry {
            handle: child,
            root_cap_id,
            root_generation,
            holder_peer_gen,
            invocation_count: 0,
        });
        Ok(child)
    }

    /// Authorizes and records a remote invocation against `handle`.
    pub fn invoke_remote_cap(
        &mut self,
        handle: &RemoteCapHandle,
        required_rights: u64,
        op_code: u16,
        now_unix: u64,
    ) -> Result<RemoteInvocationReceipt, MeshError> {
        if required_rights == 0 {
            return Err(MeshError::EmptyRights);
        }
        let idx = self.validate_index(handle, now_unix)?;
        let entry = &mut self.caps[idx];
        if (required_rights & !entry.handle.rights_mask) != 0 {
            return Err(MeshError::InsufficientRights);
        }
        entry.invocation_count = entry.invocation_count.saturating_add(1);
        Ok(RemoteInvocationReceipt {
            cap_id: entry.handle.cap_id,
            service: entry.handle.service,
            holder_node: entry.handle.holder_node,
            op_code,
            invocation_count: entry.invocation_count,
        })
    }

    /// O(1) instant remote revocation of a single capability (cascading to attenuated
    /// children when revoking a root export) or of all capabilities held by a peer node.
    pub fn revoke_peer_or_cap(&mut self, target: RevokeTarget) -> Result<u32, MeshError> {
        match target {
            RevokeTarget::Cap(cap_id) => {
                let idx = cap_id
                    .checked_sub(1)
                    .map(|v| v as usize)
                    .ok_or(MeshError::UnknownCapability)?;
                let entry = self.caps.get_mut(idx).ok_or(MeshError::UnknownCapability)?;
                entry.handle.generation = entry.handle.generation.wrapping_add(1);
                Ok(entry.handle.generation)
            }
            RevokeTarget::Peer(node_id) => {
                let gen = self.peer_generations.entry(node_id).or_insert(1);
                *gen = gen.wrapping_add(1);
                Ok(*gen)
            }
        }
    }

    fn validate_entry(
        &self,
        handle: &RemoteCapHandle,
        now_unix: u64,
    ) -> Result<&CapEntry, MeshError> {
        let idx = self.validate_index(handle, now_unix)?;
        Ok(&self.caps[idx])
    }

    fn validate_index(
        &self,
        handle: &RemoteCapHandle,
        now_unix: u64,
    ) -> Result<usize, MeshError> {
        let idx = handle
            .cap_id
            .checked_sub(1)
            .map(|v| v as usize)
            .ok_or(MeshError::UnknownCapability)?;
        let entry = self.caps.get(idx).ok_or(MeshError::UnknownCapability)?;

        if entry.handle.generation != handle.generation {
            return Err(MeshError::CapabilityRevoked);
        }

        let root_idx = entry
            .root_cap_id
            .checked_sub(1)
            .map(|v| v as usize)
            .ok_or(MeshError::UnknownCapability)?;
        let root_entry = self.caps.get(root_idx).ok_or(MeshError::UnknownCapability)?;
        if root_entry.handle.generation != entry.root_generation {
            return Err(MeshError::CapabilityRevoked);
        }

        let current_peer_gen = self.peer_generation(&entry.handle.holder_node);
        if current_peer_gen != entry.holder_peer_gen {
            return Err(MeshError::CapabilityRevoked);
        }

        if entry.handle.service != handle.service
            || entry.handle.owner_node != handle.owner_node
            || entry.handle.holder_node != handle.holder_node
            || entry.handle.rights_mask != handle.rights_mask
            || entry.handle.expires_unix != handle.expires_unix
            || entry.handle.parent_cap_id != handle.parent_cap_id
        {
            return Err(MeshError::CapabilityMismatch);
        }

        if now_unix >= entry.handle.expires_unix {
            return Err(MeshError::CapabilityExpired);
        }

        Ok(idx)
    }
}

// ---------------------------------------------------------------------------
// Unit Tests (18 tests)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    fn node(tag: u8) -> NodeId {
        [tag; 16]
    }

    fn nonce(tag: u8) -> Nonce {
        let mut out = [0u8; 16];
        for (i, b) in out.iter_mut().enumerate() {
            *b = tag.wrapping_add(i as u8);
        }
        out
    }

    fn psk() -> Key256 {
        let mut k = [0u8; 32];
        for (i, b) in k.iter_mut().enumerate() {
            *b = 0xA5u8 ^ (i as u8).wrapping_mul(7);
        }
        k
    }

    fn established_pair() -> (X9MeshSession, X9MeshSession) {
        let key = psk();
        let a14 = node(0x14);
        let x17 = node(0x17);
        let (mut init, hello) = X9MeshSession::initiate(a14, x17, 42, nonce(0x11), &key);
        let (mut resp, ack) = X9MeshSession::respond(x17, &hello, nonce(0x22), &key)
            .expect("responder must accept valid hello");
        let confirm = init
            .complete_handshake(&ack, &key)
            .expect("initiator must accept valid ack");
        resp.verify_confirm(&confirm, &key)
            .expect("responder must accept valid confirm");
        (init, resp)
    }

    #[test]
    fn test_sha256_fips_180_4_vectors() {
        // FIPS 180-4 empty input
        let empty = sha256(b"");
        assert_eq!(
            empty,
            [
                0xe3, 0xb0, 0xc4, 0x42, 0x98, 0xfc, 0x1c, 0x14,
                0x9a, 0xfb, 0xf4, 0xc8, 0x99, 0x6f, 0xb9, 0x24,
                0x27, 0xae, 0x41, 0xe4, 0x64, 0x9b, 0x93, 0x4c,
                0xa4, 0x95, 0x99, 0x1b, 0x78, 0x52, 0xb8, 0x55,
            ]
        );

        // FIPS 180-4 "abc"
        let abc = sha256(b"abc");
        assert_eq!(
            abc,
            [
                0xba, 0x78, 0x16, 0xbf, 0x8f, 0x01, 0xcf, 0xea,
                0x41, 0x41, 0x40, 0xde, 0x5d, 0xae, 0x22, 0x23,
                0xb0, 0x03, 0x61, 0xa3, 0x96, 0x17, 0x7a, 0x9c,
                0xb4, 0x10, 0xff, 0x61, 0xf2, 0x00, 0x15, 0xad,
            ]
        );

        // FIPS 180-4 448-bit multi-block padding boundary
        let multi = sha256(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq");
        assert_eq!(
            multi,
            [
                0x24, 0x8d, 0x6a, 0x61, 0xd2, 0x06, 0x38, 0xb8,
                0xe5, 0xc0, 0x26, 0x93, 0x0c, 0x3e, 0x60, 0x39,
                0xa3, 0x3c, 0xe4, 0x59, 0x64, 0xff, 0x21, 0x67,
                0xf6, 0xec, 0xed, 0xd4, 0x19, 0xdb, 0x06, 0xc1,
            ]
        );
    }

    #[test]
    fn test_hmac_sha256_rfc4231_vectors() {
        // RFC 4231 Test Case 1
        let mac1 = hmac_sha256(&[0x0bu8; 20], b"Hi There");
        assert_eq!(
            mac1,
            [
                0xb0, 0x34, 0x4c, 0x61, 0xd8, 0xdb, 0x38, 0x53,
                0x5c, 0xa8, 0xaf, 0xce, 0xaf, 0x0b, 0xf1, 0x2b,
                0x88, 0x1d, 0xc2, 0x00, 0xc9, 0x83, 0x3d, 0xa7,
                0x26, 0xe9, 0x37, 0x6c, 0x2e, 0x32, 0xcf, 0xf7,
            ]
        );

        // RFC 4231 Test Case 2
        let mac2 = hmac_sha256(b"Jefe", b"what do ya want for nothing?");
        assert_eq!(
            mac2,
            [
                0x5b, 0xdc, 0xc1, 0x46, 0xbf, 0x60, 0x75, 0x4e,
                0x6a, 0x04, 0x24, 0x26, 0x08, 0x95, 0x75, 0xc7,
                0x5a, 0x00, 0x3f, 0x08, 0x9d, 0x27, 0x39, 0x83,
                0x9d, 0xec, 0x58, 0xb9, 0x64, 0xec, 0x38, 0x43,
            ]
        );

        // RFC 4231 Test Case 6 (key > 64 bytes -> hashed first)
        let mac6 = hmac_sha256(
            &[0xaau8; 131],
            b"Test Using Larger Than Block-Size Key - Hash Key First",
        );
        assert_eq!(
            mac6,
            [
                0x60, 0xe4, 0x31, 0x59, 0x1e, 0xe0, 0xb6, 0x7f,
                0x0d, 0x8a, 0x26, 0xaa, 0xcb, 0xf5, 0xb7, 0x7f,
                0x8e, 0x0b, 0xc6, 0x21, 0x37, 0x28, 0xc5, 0x14,
                0x05, 0x46, 0x04, 0x0f, 0x0e, 0xe3, 0x7f, 0x54,
            ]
        );
    }

    #[test]
    fn test_constant_time_compare() {
        let a = [0x5Au8; 32];
        let mut b = [0x5Au8; 32];
        assert!(ct_eq_32(&a, &b));

        b[0] ^= 0x01;
        assert!(!ct_eq_32(&a, &b));

        b[0] ^= 0x01;
        b[15] ^= 0x80;
        assert!(!ct_eq_32(&a, &b));

        b[15] ^= 0x80;
        b[31] ^= 0x04;
        assert!(!ct_eq_32(&a, &b));
    }

    #[test]
    fn test_mutual_handshake_succeeds_and_derives_matching_keys() {
        let (init, resp) = established_pair();
        assert_eq!(init.state(), SessionState::Established);
        assert_eq!(resp.state(), SessionState::Established);
        assert_eq!(init.session_key(), resp.session_key());
        assert_ne!(init.session_key(), &[0u8; 32]);
        assert_eq!(init.epoch(), 42);
        assert_eq!(resp.epoch(), 42);
        assert_eq!(init.local_node_id(), resp.peer_node_id());
        assert_eq!(init.peer_node_id(), resp.local_node_id());
    }

    #[test]
    fn test_handshake_forged_hello_tag_refused() {
        let key = psk();
        let (_, mut hello) = X9MeshSession::initiate(node(0x14), node(0x17), 7, nonce(1), &key);
        hello.tag[0] ^= 0xFF;

        let err = X9MeshSession::respond(node(0x17), &hello, nonce(2), &key).unwrap_err();
        assert_eq!(err, MeshError::AuthenticationFailed);
    }

    #[test]
    fn test_handshake_forged_ack_and_confirm_refused() {
        let key = psk();
        let (mut init, hello) =
            X9MeshSession::initiate(node(0x14), node(0x17), 9, nonce(3), &key);
        let (mut resp, mut ack) = X9MeshSession::respond(node(0x17), &hello, nonce(4), &key)
            .expect("valid hello");

        // Forged ack tag
        ack.tag[31] ^= 0x01;
        assert_eq!(
            init.complete_handshake(&ack, &key).unwrap_err(),
            MeshError::AuthenticationFailed
        );

        // Restore ack tag, forge confirm tag
        ack.tag[31] ^= 0x01;
        let mut confirm = init.complete_handshake(&ack, &key).expect("valid ack");
        confirm.tag[12] ^= 0x10;
        assert_eq!(
            resp.verify_confirm(&confirm, &key).unwrap_err(),
            MeshError::AuthenticationFailed
        );
        assert_eq!(resp.state(), SessionState::AwaitingConfirm);
    }

    #[test]
    fn test_replay_window_in_order_and_out_of_order() {
        let mut win = ReplayWindow::new();
        assert_eq!(win.check_and_record(1), Ok(()));
        assert_eq!(win.check_and_record(2), Ok(()));
        assert_eq!(win.check_and_record(5), Ok(()));
        assert_eq!(win.check_and_record(3), Ok(()));
        assert_eq!(win.check_and_record(4), Ok(()));
        assert_eq!(win.highest_seq(), 5);

        // Advance to 66 so window covers [3..=66]; seq 2 is now age 64 (ancient)
        assert_eq!(win.check_and_record(66), Ok(()));
        assert_eq!(win.check_and_record(2), Err(MeshError::ReplayAncient));
        // seq 6 is within window [3..=66] and not yet seen -> accepted
        assert_eq!(win.check_and_record(6), Ok(()));
        // seq 6 again -> duplicate
        assert_eq!(win.check_and_record(6), Err(MeshError::ReplayDuplicate));
    }

    #[test]
    fn test_replay_window_rejects_duplicates_and_zero() {
        let mut win = ReplayWindow::new();
        assert_eq!(win.check_and_record(0), Err(MeshError::InvalidSequence));
        assert_eq!(win.check_and_record(10), Ok(()));
        assert_eq!(win.check_and_record(10), Err(MeshError::ReplayDuplicate));
        assert_eq!(win.check_and_record(7), Ok(()));
        assert_eq!(win.check_and_record(7), Err(MeshError::ReplayDuplicate));
    }

    #[test]
    fn test_replay_window_large_jump_shifts_correctly() {
        let mut win = ReplayWindow::new();
        assert_eq!(win.check_and_record(5), Ok(()));
        assert_eq!(win.check_and_record(200), Ok(()));
        // Window is now [137..=200]
        assert_eq!(win.check_and_record(137), Ok(()));
        assert_eq!(win.check_and_record(136), Err(MeshError::ReplayAncient));
        assert_eq!(win.check_and_record(5), Err(MeshError::ReplayAncient));
        assert_eq!(win.check_and_record(137), Err(MeshError::ReplayDuplicate));
    }

    #[test]
    fn test_remote_cap_export_and_invoke_zebra_llm() {
        let x17 = node(0x17);
        let a14 = node(0x14);
        let mut proxy = RemoteCapProxy::new(x17);

        let cap = proxy
            .export_service(
                RemoteServiceKind::ZebraLlm,
                a14,
                RIGHT_INFER | RIGHT_READ,
                2_000_000,
                1_000_000,
            )
            .expect("export ZebraLlm");

        let receipt1 = proxy
            .invoke_remote_cap(&cap, RIGHT_INFER, 0x0001, 1_500_000)
            .expect("invoke ZebraLlm inference");
        assert_eq!(receipt1.service, RemoteServiceKind::ZebraLlm);
        assert_eq!(receipt1.holder_node, a14);
        assert_eq!(receipt1.invocation_count, 1);

        let receipt2 = proxy
            .invoke_remote_cap(&cap, RIGHT_INFER | RIGHT_READ, 0x0002, 1_500_001)
            .expect("second ZebraLlm inference");
        assert_eq!(receipt2.invocation_count, 2);
    }

    #[test]
    fn test_remote_cap_export_and_invoke_sexfiles_gpu_display_pod() {
        let x17 = node(0x17);
        let a14 = node(0x14);
        let mut proxy = RemoteCapProxy::new(x17);

        let files_cap = proxy
            .export_service(
                RemoteServiceKind::SexFilesDir,
                a14,
                RIGHT_READ | RIGHT_WRITE,
                5_000,
                1_000,
            )
            .expect("export SexFilesDir");
        let gpu_cap = proxy
            .export_service(
                RemoteServiceKind::SexGpuCompute,
                a14,
                RIGHT_COMPUTE,
                5_000,
                1_000,
            )
            .expect("export SexGpuCompute");
        let disp_cap = proxy
            .export_service(
                RemoteServiceKind::SexDisplayWindow,
                a14,
                RIGHT_DISPLAY_BLIT,
                5_000,
                1_000,
            )
            .expect("export SexDisplayWindow");
        let pod_cap = proxy
            .export_service(
                RemoteServiceKind::SexPodControl,
                a14,
                RIGHT_POD_GRAFT | RIGHT_POD_PRUNE | RIGHT_POD_HOTSWAP,
                5_000,
                1_000,
            )
            .expect("export SexPodControl");

        assert!(proxy.invoke_remote_cap(&files_cap, RIGHT_READ, 1, 2_000).is_ok());
        assert!(proxy.invoke_remote_cap(&gpu_cap, RIGHT_COMPUTE, 2, 2_000).is_ok());
        assert!(proxy.invoke_remote_cap(&disp_cap, RIGHT_DISPLAY_BLIT, 3, 2_000).is_ok());
        assert!(proxy.invoke_remote_cap(&pod_cap, RIGHT_POD_HOTSWAP, 4, 2_000).is_ok());

        // Missing right is refused
        assert_eq!(
            proxy.invoke_remote_cap(&pod_cap, RIGHT_POD_REBOOT, 5, 2_000),
            Err(MeshError::InsufficientRights)
        );
    }

    #[test]
    fn test_monotonic_attenuation_succeeds() {
        let x17 = node(0x17);
        let a14 = node(0x14);
        let peer_c = node(0xC0);
        let mut proxy = RemoteCapProxy::new(x17);

        let parent = proxy
            .export_service(
                RemoteServiceKind::SexFilesDir,
                a14,
                RIGHT_READ | RIGHT_WRITE,
                10_000,
                1_000,
            )
            .expect("export parent");

        let child = proxy
            .attenuate_remote_cap(&parent, peer_c, RIGHT_READ, 8_000, 2_000)
            .expect("attenuate to read-only");

        assert_eq!(child.parent_cap_id, parent.cap_id);
        assert_eq!(child.holder_node, peer_c);
        assert_eq!(child.rights_mask, RIGHT_READ);
        assert_eq!(child.expires_unix, 8_000);

        assert!(proxy.invoke_remote_cap(&child, RIGHT_READ, 1, 3_000).is_ok());
        assert_eq!(
            proxy.invoke_remote_cap(&child, RIGHT_WRITE, 2, 3_000),
            Err(MeshError::InsufficientRights)
        );
    }

    #[test]
    fn test_attenuation_refuses_rights_amplification() {
        let mut proxy = RemoteCapProxy::new(node(0x17));
        let parent = proxy
            .export_service(RemoteServiceKind::SexFilesDir, node(0x14), RIGHT_READ, 10_000, 1_000)
            .expect("export read-only");

        let err = proxy
            .attenuate_remote_cap(
                &parent,
                node(0xC0),
                RIGHT_READ | RIGHT_WRITE,
                9_000,
                2_000,
            )
            .unwrap_err();
        assert_eq!(err, MeshError::RightsAmplification);
    }

    #[test]
    fn test_attenuation_refuses_expiry_amplification() {
        let mut proxy = RemoteCapProxy::new(node(0x17));
        let parent = proxy
            .export_service(
                RemoteServiceKind::SexGpuCompute,
                node(0x14),
                RIGHT_COMPUTE,
                5_000,
                1_000,
            )
            .expect("export compute");

        let err = proxy
            .attenuate_remote_cap(&parent, node(0xC0), RIGHT_COMPUTE, 5_001, 2_000)
            .unwrap_err();
        assert_eq!(err, MeshError::ExpiryAmplification);
    }

    #[test]
    fn test_remote_cap_expiry_refused() {
        let mut proxy = RemoteCapProxy::new(node(0x17));
        let cap = proxy
            .export_service(RemoteServiceKind::ZebraLlm, node(0x14), RIGHT_INFER, 5_000, 1_000)
            .expect("export");

        assert!(proxy.invoke_remote_cap(&cap, RIGHT_INFER, 1, 4_999).is_ok());
        assert_eq!(
            proxy.invoke_remote_cap(&cap, RIGHT_INFER, 1, 5_000),
            Err(MeshError::CapabilityExpired)
        );
        assert_eq!(
            proxy.invoke_remote_cap(&cap, RIGHT_INFER, 1, 9_999),
            Err(MeshError::CapabilityExpired)
        );
    }

    #[test]
    fn test_instant_o1_cap_revocation_cascades_to_attenuated() {
        let mut proxy = RemoteCapProxy::new(node(0x17));
        let root = proxy
            .export_service(
                RemoteServiceKind::SexFilesDir,
                node(0x14),
                RIGHT_READ | RIGHT_WRITE,
                10_000,
                1_000,
            )
            .expect("export root");
        let child = proxy
            .attenuate_remote_cap(&root, node(0xC0), RIGHT_READ, 9_000, 1_500)
            .expect("attenuate child");
        let grandchild = proxy
            .attenuate_remote_cap(&child, node(0xD0), RIGHT_READ, 8_000, 1_600)
            .expect("attenuate grandchild");

        assert!(proxy.invoke_remote_cap(&grandchild, RIGHT_READ, 1, 2_000).is_ok());

        // Single O(1) generation bump on root invalidates root, child, and grandchild
        let new_gen = proxy
            .revoke_peer_or_cap(RevokeTarget::Cap(root.cap_id))
            .expect("revoke root");
        assert_eq!(new_gen, 2);

        assert_eq!(
            proxy.invoke_remote_cap(&root, RIGHT_READ, 1, 2_001),
            Err(MeshError::CapabilityRevoked)
        );
        assert_eq!(
            proxy.invoke_remote_cap(&child, RIGHT_READ, 1, 2_001),
            Err(MeshError::CapabilityRevoked)
        );
        assert_eq!(
            proxy.invoke_remote_cap(&grandchild, RIGHT_READ, 1, 2_001),
            Err(MeshError::CapabilityRevoked)
        );
    }

    #[test]
    fn test_instant_o1_peer_revocation_and_session_revoke() {
        let a14 = node(0x14);
        let b22 = node(0x22);
        let mut proxy = RemoteCapProxy::new(node(0x17));

        let cap_a1 = proxy
            .export_service(RemoteServiceKind::ZebraLlm, a14, RIGHT_INFER, 10_000, 1_000)
            .expect("cap_a1");
        let cap_a2 = proxy
            .export_service(RemoteServiceKind::SexGpuCompute, a14, RIGHT_COMPUTE, 10_000, 1_000)
            .expect("cap_a2");
        let cap_b1 = proxy
            .export_service(RemoteServiceKind::SexFilesDir, b22, RIGHT_READ, 10_000, 1_000)
            .expect("cap_b1");

        // O(1) peer revocation invalidates all caps held by a14 without affecting b22
        let peer_gen = proxy
            .revoke_peer_or_cap(RevokeTarget::Peer(a14))
            .expect("revoke peer a14");
        assert_eq!(peer_gen, 2);

        assert_eq!(
            proxy.invoke_remote_cap(&cap_a1, RIGHT_INFER, 1, 2_000),
            Err(MeshError::CapabilityRevoked)
        );
        assert_eq!(
            proxy.invoke_remote_cap(&cap_a2, RIGHT_COMPUTE, 1, 2_000),
            Err(MeshError::CapabilityRevoked)
        );
        assert!(proxy.invoke_remote_cap(&cap_b1, RIGHT_READ, 1, 2_000).is_ok());

        // Session revocation immediately invalidates in-flight and future wire frames
        let (mut init, mut resp) = established_pair();
        let in_flight = init
            .seal_frame(FrameKind::CapInvoke, 0, cap_a1.cap_id, cap_a1.generation, vec![1, 2, 3])
            .expect("seal in-flight");
        resp.revoke();
        assert_eq!(resp.state(), SessionState::Revoked);
        assert_eq!(resp.open_frame(&in_flight), Err(MeshError::SessionRevoked));
        assert_eq!(
            resp.seal_frame(FrameKind::Heartbeat, 0, 0, 0, Vec::new()),
            Err(MeshError::SessionRevoked)
        );
    }

    #[test]
    fn test_x9ms_v1_wire_roundtrip_and_tamper_refusal() {
        let (mut init, mut resp) = established_pair();
        let payload = b"zebra-8b:prompt=hello-sexos".to_vec();

        let wire = init
            .seal_frame(FrameKind::CapInvoke, 0x0003, 7, 1, payload.clone())
            .expect("seal X9MS v1 frame");

        assert_eq!(&wire[0..4], b"X9MS");
        assert_eq!(wire[4], X9MS_VERSION);
        assert_eq!(wire.len(), X9MS_HEADER_LEN + payload.len() + X9MS_TAG_LEN);

        // Tamper payload byte -> AuthenticationFailed (and does NOT advance replay window!)
        let mut bad_payload = wire.clone();
        bad_payload[X9MS_HEADER_LEN] ^= 0x01;
        assert_eq!(
            resp.open_frame(&bad_payload),
            Err(MeshError::AuthenticationFailed)
        );

        // Tamper header flags byte -> AuthenticationFailed
        let mut bad_header = wire.clone();
        bad_header[6] ^= 0x80;
        assert_eq!(
            resp.open_frame(&bad_header),
            Err(MeshError::AuthenticationFailed)
        );

        // Tamper trailing tag byte -> AuthenticationFailed
        let mut bad_tag = wire.clone();
        let last = bad_tag.len() - 1;
        bad_tag[last] ^= 0x40;
        assert_eq!(
            resp.open_frame(&bad_tag),
            Err(MeshError::AuthenticationFailed)
        );

        // Bounds & header checks
        assert_eq!(resp.open_frame(&wire[..10]), Err(MeshError::FrameTooShort));

        let mut bad_magic = wire.clone();
        bad_magic[0] = b'Z';
        assert_eq!(resp.open_frame(&bad_magic), Err(MeshError::BadMagic));

        let mut bad_ver = wire.clone();
        bad_ver[4] = 2;
        assert_eq!(resp.open_frame(&bad_ver), Err(MeshError::UnsupportedVersion));

        let mut trailing = wire.clone();
        trailing.push(0x99);
        assert_eq!(
            resp.open_frame(&trailing),
            Err(MeshError::FrameLengthMismatch)
        );

        // Original untampered frame still succeeds because forged packets did not shift replay window
        let decoded = resp.open_frame(&wire).expect("valid X9MS frame");
        assert_eq!(decoded.kind, FrameKind::CapInvoke);
        assert_eq!(decoded.flags, 0x0003);
        assert_eq!(decoded.session_generation, 1);
        assert_eq!(decoded.seq, 1);
        assert_eq!(decoded.cap_id, 7);
        assert_eq!(decoded.cap_generation, 1);
        assert_eq!(decoded.payload, payload);

        // Replaying the exact same valid wire frame is rejected by the 64-bit sliding window
        assert_eq!(resp.open_frame(&wire), Err(MeshError::ReplayDuplicate));
    }
}
