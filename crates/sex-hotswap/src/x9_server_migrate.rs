// SPDX-License-Identifier: GPL-3.0-only
//! Live Cross-Machine Server Session Migration (`X9` + `SXSX`).
//!
//! Pure-Rust `#![no_std]` + `alloc`, `#![forbid(unsafe_code)]`, zero-dependency,
//! integer-only (`+soft-float` safe) state machine and wire codec for teleporting
//! a running SexOS server's `SXSX` session state across two machines over `X9`:
//!
//! - **Deterministic State Machine (`MigrationSession`, `MigrationState`):**
//!   `Idle -> MutualAttestation -> PreCopyRounds -> QuiesceStopAndCopy -> TargetHydrate -> CutoverCommit`
//!   with atomic fail-safe transition to `AbortedSourceLive` from any pre-commit
//!   stage on network drop, attestation failure, target hydration failure, or
//!   cutover budget overrun — leaving the source server running uninterrupted
//!   with zero data loss.
//! - **Mutual Collar Attestation (`AttestationProof`):**
//!   Verifies both source and target proofs with constant-time pure-Rust
//!   RFC 2104 HMAC-SHA256 (`hmac_sha256`) and policy digest matching before any
//!   state byte leaves the source node.
//! - **Anti-Replay Nonce Tracking (`ReplayTracker`):**
//!   Tracks seen 64-bit nonces across attestation proofs and migration wire
//!   frames, rejecting any replayed nonce immediately.
//! - **Iterative Pre-Copy & Dirty-Delta Convergence (`submit_precopy_round`):**
//!   Transfers dirty page deltas across iterative rounds until remaining dirty
//!   bytes `<= cutover_threshold_bytes` (or `max_precopy_rounds` is reached),
//!   then executes final stop-and-copy and target hydration within
//!   `max_cutover_us` (default `15_000 us` = 15 ms), re-binding local IPC
//!   endpoints to remote `X9` proxy handles (`X9ProxyHandle`).
//! - **Integrity-Protected Wire Framing (`MigrationFrame`, `SXMG` v1):**
//!   Fixed 48-byte little-endian header (`SXMG` magic, version 1) + bounded
//!   payload + 32-byte FIPS 180-4 SHA-256 trailer with constant-time integrity
//!   verification and strict trailing-bytes rejection.

#![forbid(unsafe_code)]

extern crate alloc;

use alloc::collections::BTreeSet;
use alloc::vec::Vec;
use core::fmt;

/// Four-byte magic prefix for `X9` live server migration wire frames.
pub const SXMG_MAGIC: [u8; 4] = *b"SXMG";

/// Wire format version 1 of the `SXMG` migration protocol.
pub const SXMG_VERSION_V1: u16 = 1;

/// Fixed byte length of the serialized `SXMG` frame header.
pub const SXMG_HEADER_LEN: usize = 48;

/// Byte length of a FIPS 180-4 SHA-256 digest / trailer.
pub const SHA256_DIGEST_LEN: usize = 32;

/// Fixed byte length of a serialized `AttestationProof` payload.
pub const ATTESTATION_PROOF_PAYLOAD_LEN: usize = 80;

/// Maximum permitted payload bytes in a single `SXMG` wire frame (4 MiB).
pub const MAX_FRAME_PAYLOAD_BYTES: usize = 4 * 1024 * 1024;

/// Default dirty-byte convergence threshold before entering stop-and-copy (64 KiB).
pub const DEFAULT_CUTOVER_THRESHOLD_BYTES: u64 = 64 * 1024;

/// Default maximum iterative pre-copy rounds before forcing stop-and-copy.
pub const DEFAULT_MAX_PRECOPY_ROUNDS: u32 = 16;

/// Default maximum cutover window in microseconds (`15_000 us` = 15 ms).
pub const DEFAULT_MAX_CUTOVER_US: u64 = 15_000;

/// Default memory page size in bytes (`4 KiB`).
pub const DEFAULT_PAGE_SIZE_BYTES: u64 = 4_096;

/// Default maximum dirty page deltas accepted in a single pre-copy round.
pub const DEFAULT_MAX_DIRTY_DELTAS_PER_ROUND: usize = 16_384;

/// Maximum tracked nonces in a session's anti-replay window.
pub const MAX_TRACKED_NONCES: usize = 4_096;

/// Domain separation prefix for Collar mutual attestation HMAC transcripts.
const COLLAR_ATTEST_DOMAIN: &[u8] = b"SXMG-COLLAR-ATTEST-V1\0";

// ============================================================================
// Pure-Rust FIPS 180-4 SHA-256 & RFC 2104 HMAC-SHA256 (no_std, integer-only)
// ============================================================================

const SHA256_H0: [u32; 8] = [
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

/// Incremental pure-Rust FIPS 180-4 SHA-256 hasher.
#[derive(Clone)]
pub struct Sha256 {
    state: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total_bytes: u64,
}

impl Sha256 {
    /// Creates a new SHA-256 hasher initialized to the FIPS 180-4 IV.
    pub const fn new() -> Self {
        Self {
            state: SHA256_H0,
            buf: [0u8; 64],
            buf_len: 0,
            total_bytes: 0,
        }
    }

    /// Absorbs `data` into the running SHA-256 state.
    pub fn update(&mut self, data: &[u8]) {
        self.total_bytes = self.total_bytes.wrapping_add(data.len() as u64);
        let mut offset = 0;

        if self.buf_len > 0 {
            let need = 64 - self.buf_len;
            if data.len() < need {
                self.buf[self.buf_len..self.buf_len + data.len()].copy_from_slice(data);
                self.buf_len += data.len();
                return;
            }
            self.buf[self.buf_len..64].copy_from_slice(&data[..need]);
            let block = self.buf;
            self.compress(&block);
            self.buf_len = 0;
            offset = need;
        }

        while offset + 64 <= data.len() {
            let mut block = [0u8; 64];
            block.copy_from_slice(&data[offset..offset + 64]);
            self.compress(&block);
            offset += 64;
        }

        if offset < data.len() {
            let rem = data.len() - offset;
            self.buf[..rem].copy_from_slice(&data[offset..]);
            self.buf_len = rem;
        }
    }

    /// Finalizes the digest and returns the 32-byte SHA-256 output.
    pub fn finalize(mut self) -> [u8; SHA256_DIGEST_LEN] {
        let bit_len = self.total_bytes.wrapping_mul(8);
        self.buf[self.buf_len] = 0x80;
        self.buf_len += 1;

        if self.buf_len > 56 {
            for b in &mut self.buf[self.buf_len..64] {
                *b = 0;
            }
            let block = self.buf;
            self.compress(&block);
            self.buf_len = 0;
        }

        for b in &mut self.buf[self.buf_len..56] {
            *b = 0;
        }
        self.buf[56..64].copy_from_slice(&bit_len.to_be_bytes());
        let block = self.buf;
        self.compress(&block);

        let mut out = [0u8; SHA256_DIGEST_LEN];
        for (i, word) in self.state.iter().enumerate() {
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

/// Computes the one-shot FIPS 180-4 SHA-256 digest of `data`.
pub fn sha256(data: &[u8]) -> [u8; SHA256_DIGEST_LEN] {
    let mut h = Sha256::new();
    h.update(data);
    h.finalize()
}

/// Computes the RFC 2104 HMAC-SHA256 authentication tag over `message` using `key`.
pub fn hmac_sha256(key: &[u8], message: &[u8]) -> [u8; SHA256_DIGEST_LEN] {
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
    inner.update(message);
    let inner_digest = inner.finalize();

    let mut outer = Sha256::new();
    outer.update(&opad);
    outer.update(&inner_digest);
    outer.finalize()
}

/// Constant-time 32-byte equality check (no early exit on mismatch).
#[inline]
pub fn ct_eq_32(a: &[u8; 32], b: &[u8; 32]) -> bool {
    let mut diff = 0u8;
    for i in 0..32 {
        diff |= a[i] ^ b[i];
    }
    diff == 0
}

// ============================================================================
// Mutual Collar Attestation & Anti-Replay Nonce Tracker
// ============================================================================

/// Role of the node issuing a Collar attestation proof.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum AttestationRole {
    /// Source machine currently hosting the live server.
    Source = 0,
    /// Target machine receiving the migrated server.
    Target = 1,
}

/// Mutual Collar attestation proof exchanged before any `SXSX` state byte leaves
/// the source machine.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttestationProof {
    /// Unique identifier of the node asserting this proof.
    pub peer_node_id: u64,
    /// 256-bit digest of the active Collar security policy.
    pub policy_digest: [u8; 32],
    /// Single-use anti-replay nonce chosen for this proof.
    pub nonce: u64,
    /// HMAC-SHA256 authentication tag over the canonical attestation transcript.
    pub mac_tag: [u8; 32],
}

impl AttestationProof {
    /// Computes the canonical HMAC-SHA256 tag for a Collar attestation proof.
    pub fn compute_mac(
        shared_secret: &[u8],
        session_id: u64,
        peer_node_id: u64,
        counterparty_node_id: u64,
        policy_digest: &[u8; 32],
        nonce: u64,
        role: AttestationRole,
    ) -> [u8; 32] {
        let mut transcript = [0u8; 22 + 8 + 8 + 8 + 32 + 8 + 1];
        let mut pos = 0;
        transcript[pos..pos + COLLAR_ATTEST_DOMAIN.len()].copy_from_slice(COLLAR_ATTEST_DOMAIN);
        pos += COLLAR_ATTEST_DOMAIN.len();
        transcript[pos..pos + 8].copy_from_slice(&session_id.to_le_bytes());
        pos += 8;
        transcript[pos..pos + 8].copy_from_slice(&peer_node_id.to_le_bytes());
        pos += 8;
        transcript[pos..pos + 8].copy_from_slice(&counterparty_node_id.to_le_bytes());
        pos += 8;
        transcript[pos..pos + 32].copy_from_slice(policy_digest);
        pos += 32;
        transcript[pos..pos + 8].copy_from_slice(&nonce.to_le_bytes());
        pos += 8;
        transcript[pos] = role as u8;

        hmac_sha256(shared_secret, &transcript)
    }

    /// Constructs and signs an [`AttestationProof`] using `shared_secret`.
    pub fn sign(
        shared_secret: &[u8],
        session_id: u64,
        peer_node_id: u64,
        counterparty_node_id: u64,
        policy_digest: [u8; 32],
        nonce: u64,
        role: AttestationRole,
    ) -> Self {
        let mac_tag = Self::compute_mac(
            shared_secret,
            session_id,
            peer_node_id,
            counterparty_node_id,
            &policy_digest,
            nonce,
            role,
        );
        Self {
            peer_node_id,
            policy_digest,
            nonce,
            mac_tag,
        }
    }

    /// Verifies `self` against the expected peer ID, policy digest, and shared secret
    /// using constant-time 32-byte comparisons.
    pub fn verify(
        &self,
        shared_secret: &[u8],
        session_id: u64,
        expected_peer_node_id: u64,
        counterparty_node_id: u64,
        expected_policy_digest: &[u8; 32],
        role: AttestationRole,
    ) -> Result<(), MigrationError> {
        if self.peer_node_id != expected_peer_node_id {
            return Err(MigrationError::AttestationPeerMismatch {
                expected: expected_peer_node_id,
                actual: self.peer_node_id,
            });
        }
        if !ct_eq_32(&self.policy_digest, expected_policy_digest) {
            return Err(MigrationError::AttestationPolicyMismatch);
        }
        let expected_mac = Self::compute_mac(
            shared_secret,
            session_id,
            self.peer_node_id,
            counterparty_node_id,
            &self.policy_digest,
            self.nonce,
            role,
        );
        if !ct_eq_32(&self.mac_tag, &expected_mac) {
            return Err(MigrationError::AttestationMacInvalid);
        }
        Ok(())
    }

    /// Serializes this proof into an 80-byte little-endian wire payload.
    pub fn encode_payload(&self) -> [u8; ATTESTATION_PROOF_PAYLOAD_LEN] {
        let mut out = [0u8; ATTESTATION_PROOF_PAYLOAD_LEN];
        out[0..8].copy_from_slice(&self.peer_node_id.to_le_bytes());
        out[8..40].copy_from_slice(&self.policy_digest);
        out[40..48].copy_from_slice(&self.nonce.to_le_bytes());
        out[48..80].copy_from_slice(&self.mac_tag);
        out
    }

    /// Deserializes an [`AttestationProof`] from an 80-byte little-endian payload.
    pub fn decode_payload(bytes: &[u8]) -> Result<Self, FrameError> {
        if bytes.len() != ATTESTATION_PROOF_PAYLOAD_LEN {
            return Err(FrameError::InvalidPayloadLength {
                expected: ATTESTATION_PROOF_PAYLOAD_LEN,
                actual: bytes.len(),
            });
        }
        let mut peer_bytes = [0u8; 8];
        peer_bytes.copy_from_slice(&bytes[0..8]);
        let mut policy_digest = [0u8; 32];
        policy_digest.copy_from_slice(&bytes[8..40]);
        let mut nonce_bytes = [0u8; 8];
        nonce_bytes.copy_from_slice(&bytes[40..48]);
        let mut mac_tag = [0u8; 32];
        mac_tag.copy_from_slice(&bytes[48..80]);

        Ok(Self {
            peer_node_id: u64::from_le_bytes(peer_bytes),
            policy_digest,
            nonce: u64::from_le_bytes(nonce_bytes),
            mac_tag,
        })
    }
}

/// Bounded anti-replay nonce tracker rejecting any duplicate 64-bit nonce.
#[derive(Clone, Debug)]
pub struct ReplayTracker {
    seen: BTreeSet<u64>,
    capacity: usize,
}

impl ReplayTracker {
    /// Creates a new anti-replay tracker with the given maximum entry capacity.
    pub fn new(capacity: usize) -> Self {
        Self {
            seen: BTreeSet::new(),
            capacity: capacity.max(1),
        }
    }

    /// Records `nonce` if never seen before; returns [`MigrationError::ReplayedNonce`]
    /// if already observed, or [`MigrationError::ReplayWindowExhausted`] if full.
    pub fn check_and_record(&mut self, nonce: u64) -> Result<(), MigrationError> {
        if self.seen.contains(&nonce) {
            return Err(MigrationError::ReplayedNonce(nonce));
        }
        if self.seen.len() >= self.capacity {
            return Err(MigrationError::ReplayWindowExhausted);
        }
        self.seen.insert(nonce);
        Ok(())
    }

    /// Returns the number of distinct nonces recorded so far.
    pub fn len(&self) -> usize {
        self.seen.len()
    }

    /// Returns `true` if no nonces have been recorded.
    pub fn is_empty(&self) -> bool {
        self.seen.is_empty()
    }
}

// ============================================================================
// Wire Frame Codec (`SXMG` v1 + SHA-256 Integrity Trailer)
// ============================================================================

/// Kind discriminator for `SXMG` v1 migration wire frames.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u16)]
pub enum FrameKind {
    /// Source-to-target Collar attestation request.
    AttestRequest = 1,
    /// Target-to-source Collar attestation response.
    AttestResponse = 2,
    /// Iterative pre-copy dirty-page delta batch.
    PreCopyDelta = 3,
    /// Final stop-and-copy `SXSX` capsule delta.
    StopAndCopyFinal = 4,
    /// Target hydration acknowledgement with hydrated digest.
    TargetHydrateAck = 5,
    /// Cutover commit acknowledgement and `X9` proxy rebind confirmation.
    CutoverCommitAck = 6,
    /// Abort notification instructing peer to release staged state.
    AbortNotice = 7,
}

impl FrameKind {
    /// Parses a `u16` wire discriminator into a [`FrameKind`].
    pub fn from_u16(raw: u16) -> Option<Self> {
        match raw {
            1 => Some(Self::AttestRequest),
            2 => Some(Self::AttestResponse),
            3 => Some(Self::PreCopyDelta),
            4 => Some(Self::StopAndCopyFinal),
            5 => Some(Self::TargetHydrateAck),
            6 => Some(Self::CutoverCommitAck),
            7 => Some(Self::AbortNotice),
            _ => None,
        }
    }
}

/// Errors returned while encoding or decoding `SXMG` v1 wire frames.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrameError {
    /// Input buffer is shorter than `SXMG_HEADER_LEN + SHA256_DIGEST_LEN`.
    TruncatedFrame { actual: usize, min_required: usize },
    /// Frame does not start with `SXMG_MAGIC`.
    InvalidMagic([u8; 4]),
    /// Unsupported wire format version.
    UnsupportedVersion(u16),
    /// Unknown `FrameKind` discriminator.
    UnknownFrameKind(u16),
    /// Payload length exceeds [`MAX_FRAME_PAYLOAD_BYTES`].
    PayloadTooLarge { len: usize, max: usize },
    /// Wire buffer length does not match `header + payload_len + trailer`.
    LengthMismatch { expected: usize, actual: usize },
    /// SHA-256 integrity trailer verification failed (tampered or corrupted frame).
    IntegrityCheckFailed,
    /// Structured payload length did not match expected fixed size.
    InvalidPayloadLength { expected: usize, actual: usize },
}

impl fmt::Display for FrameError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TruncatedFrame {
                actual,
                min_required,
            } => write!(
                f,
                "SXMG frame truncated: {} bytes (minimum {})",
                actual, min_required
            ),
            Self::InvalidMagic(m) => write!(f, "SXMG invalid magic: {:02x?}", m),
            Self::UnsupportedVersion(v) => write!(f, "SXMG unsupported version: {}", v),
            Self::UnknownFrameKind(k) => write!(f, "SXMG unknown frame kind: {}", k),
            Self::PayloadTooLarge { len, max } => {
                write!(f, "SXMG payload too large: {} > {}", len, max)
            }
            Self::LengthMismatch { expected, actual } => {
                write!(f, "SXMG frame length mismatch: expected {}, got {}", expected, actual)
            }
            Self::IntegrityCheckFailed => {
                f.write_str("SXMG SHA-256 integrity verification failed")
            }
            Self::InvalidPayloadLength { expected, actual } => {
                write!(
                    f,
                    "SXMG structured payload length mismatch: expected {}, got {}",
                    expected, actual
                )
            }
        }
    }
}

/// Integrity-protected `SXMG` v1 wire frame for `X9` live server migration.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MigrationFrame {
    /// Protocol message kind.
    pub kind: FrameKind,
    /// Migration session identifier.
    pub session_id: u64,
    /// Originating node identifier.
    pub src_node_id: u64,
    /// Destination node identifier.
    pub dst_node_id: u64,
    /// Anti-replay frame nonce.
    pub nonce: u64,
    /// Monotonic per-session sequence number.
    pub sequence: u32,
    /// Frame payload bytes.
    pub payload: Vec<u8>,
}

impl MigrationFrame {
    /// Encodes this frame into `SXMG` v1 wire bytes with a trailing SHA-256 digest.
    pub fn encode(&self) -> Result<Vec<u8>, FrameError> {
        if self.payload.len() > MAX_FRAME_PAYLOAD_BYTES {
            return Err(FrameError::PayloadTooLarge {
                len: self.payload.len(),
                max: MAX_FRAME_PAYLOAD_BYTES,
            });
        }

        let total_len = SXMG_HEADER_LEN + self.payload.len() + SHA256_DIGEST_LEN;
        let mut out = Vec::with_capacity(total_len);

        out.extend_from_slice(&SXMG_MAGIC);
        out.extend_from_slice(&SXMG_VERSION_V1.to_le_bytes());
        out.extend_from_slice(&(self.kind as u16).to_le_bytes());
        out.extend_from_slice(&self.session_id.to_le_bytes());
        out.extend_from_slice(&self.src_node_id.to_le_bytes());
        out.extend_from_slice(&self.dst_node_id.to_le_bytes());
        out.extend_from_slice(&self.nonce.to_le_bytes());
        out.extend_from_slice(&self.sequence.to_le_bytes());
        out.extend_from_slice(&(self.payload.len() as u32).to_le_bytes());
        out.extend_from_slice(&self.payload);

        let digest = sha256(&out);
        out.extend_from_slice(&digest);
        Ok(out)
    }

    /// Decodes and SHA-256-verifies an `SXMG` v1 wire frame.
    pub fn decode(bytes: &[u8]) -> Result<Self, FrameError> {
        let min_len = SXMG_HEADER_LEN + SHA256_DIGEST_LEN;
        if bytes.len() < min_len {
            return Err(FrameError::TruncatedFrame {
                actual: bytes.len(),
                min_required: min_len,
            });
        }

        let mut magic = [0u8; 4];
        magic.copy_from_slice(&bytes[0..4]);
        if magic != SXMG_MAGIC {
            return Err(FrameError::InvalidMagic(magic));
        }

        let version = u16::from_le_bytes([bytes[4], bytes[5]]);
        if version != SXMG_VERSION_V1 {
            return Err(FrameError::UnsupportedVersion(version));
        }

        let raw_kind = u16::from_le_bytes([bytes[6], bytes[7]]);
        let kind = FrameKind::from_u16(raw_kind).ok_or(FrameError::UnknownFrameKind(raw_kind))?;

        let session_id = read_u64_le(bytes, 8);
        let src_node_id = read_u64_le(bytes, 16);
        let dst_node_id = read_u64_le(bytes, 24);
        let nonce = read_u64_le(bytes, 32);
        let sequence = read_u32_le(bytes, 40);
        let payload_len = read_u32_le(bytes, 44) as usize;

        if payload_len > MAX_FRAME_PAYLOAD_BYTES {
            return Err(FrameError::PayloadTooLarge {
                len: payload_len,
                max: MAX_FRAME_PAYLOAD_BYTES,
            });
        }

        let expected_len = SXMG_HEADER_LEN
            .checked_add(payload_len)
            .and_then(|v| v.checked_add(SHA256_DIGEST_LEN))
            .ok_or(FrameError::PayloadTooLarge {
                len: payload_len,
                max: MAX_FRAME_PAYLOAD_BYTES,
            })?;

        if bytes.len() != expected_len {
            return Err(FrameError::LengthMismatch {
                expected: expected_len,
                actual: bytes.len(),
            });
        }

        let body_end = SXMG_HEADER_LEN + payload_len;
        let computed = sha256(&bytes[..body_end]);
        let mut trailer = [0u8; SHA256_DIGEST_LEN];
        trailer.copy_from_slice(&bytes[body_end..expected_len]);
        if !ct_eq_32(&computed, &trailer) {
            return Err(FrameError::IntegrityCheckFailed);
        }

        let payload = bytes[SXMG_HEADER_LEN..body_end].to_vec();
        Ok(Self {
            kind,
            session_id,
            src_node_id,
            dst_node_id,
            nonce,
            sequence,
            payload,
        })
    }
}

#[inline]
fn read_u64_le(bytes: &[u8], offset: usize) -> u64 {
    u64::from_le_bytes([
        bytes[offset],
        bytes[offset + 1],
        bytes[offset + 2],
        bytes[offset + 3],
        bytes[offset + 4],
        bytes[offset + 5],
        bytes[offset + 6],
        bytes[offset + 7],
    ])
}

#[inline]
fn read_u32_le(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes([
        bytes[offset],
        bytes[offset + 1],
        bytes[offset + 2],
        bytes[offset + 3],
    ])
}

// ============================================================================
// Migration Session State Machine, Pre-Copy Convergence & X9 Proxy Rebinding
// ============================================================================

/// Lifecycle states of a live cross-machine server migration session.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MigrationState {
    /// Session constructed; no network traffic or state transfer has started.
    Idle,
    /// Exchanging and verifying mutual Collar attestation proofs.
    MutualAttestation,
    /// Iteratively shipping dirty `SXSX` page deltas while source stays live.
    PreCopyRounds,
    /// Source server briefly quiesced; shipping final dirty delta & `SXSX` capsule.
    QuiesceStopAndCopy,
    /// Target node hydrating `SXSX` state and preparing remote `X9` endpoints.
    TargetHydrate,
    /// Atomic cutover completed; local endpoints are rebound to remote `X9` proxies.
    CutoverCommit,
    /// Migration aborted prior to commit; source server resumed live with zero data loss.
    AbortedSourceLive,
}

/// Reason a migration session transitioned to [`MigrationState::AbortedSourceLive`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AbortReason {
    /// Mutual Collar attestation failed (invalid MAC, peer mismatch, or policy mismatch).
    AttestationFailed,
    /// Replayed nonce detected on an attestation proof or migration frame.
    ReplayDetected,
    /// Transport link dropped before atomic commit.
    NetworkDrop,
    /// Stop-and-copy + hydration exceeded `max_cutover_us`.
    CutoverBudgetExceeded,
    /// Target node failed to hydrate the `SXSX` state capsule or digest mismatched.
    TargetHydrationFailed,
    /// Remote `X9` endpoint re-binding set was incomplete or invalid.
    EndpointRebindFailed,
    /// Caller explicitly cancelled the migration before commit.
    OperatorCancelled,
}

/// Errors returned by [`MigrationSession`] operations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MigrationError {
    /// Configuration parameter is invalid.
    InvalidConfig(&'static str),
    /// Operation is not valid in the current [`MigrationState`].
    InvalidState {
        expected: MigrationState,
        actual: MigrationState,
    },
    /// Session was already aborted to [`MigrationState::AbortedSourceLive`].
    SessionAborted(AbortReason),
    /// Session has already atomically committed and cannot be aborted or mutated.
    AlreadyCommitted,
    /// Source and target node IDs must be distinct.
    SameSourceAndTargetNode(u64),
    /// Peer node ID in attestation proof did not match expected peer.
    AttestationPeerMismatch { expected: u64, actual: u64 },
    /// Collar policy digest in attestation proof did not match local policy.
    AttestationPolicyMismatch,
    /// HMAC-SHA256 tag in attestation proof failed constant-time verification.
    AttestationMacInvalid,
    /// Duplicate nonce detected by anti-replay tracker.
    ReplayedNonce(u64),
    /// Anti-replay tracker reached its bounded capacity.
    ReplayWindowExhausted,
    /// Pre-copy round exceeded maximum dirty delta count or overflowed byte counter.
    PreCopyDeltaBoundsExceeded,
    /// Pre-copy has not yet converged (`remaining_dirty_bytes > threshold` and rounds remain).
    PreCopyNotConverged {
        remaining_dirty_bytes: u64,
        threshold_bytes: u64,
        rounds_completed: u32,
        max_rounds: u32,
    },
    /// Elapsed stop-and-copy / hydration time exceeded `max_cutover_us`.
    CutoverBudgetExceeded { elapsed_us: u64, budget_us: u64 },
    /// Target hydrated capsule digest did not match the shipped `SXSX` capsule digest.
    HydratedDigestMismatch,
    /// Remote `X9` endpoint mapping was missing, duplicated, or referenced an unknown endpoint.
    EndpointRebindInvalid,
    /// Duplicate local endpoint ID registered before migration.
    DuplicateLocalEndpoint(u64),
}

impl fmt::Display for MigrationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfig(msg) => write!(f, "invalid migration config: {}", msg),
            Self::InvalidState { expected, actual } => {
                write!(f, "invalid migration state: expected {:?}, got {:?}", expected, actual)
            }
            Self::SessionAborted(r) => write!(f, "migration session aborted: {:?}", r),
            Self::AlreadyCommitted => f.write_str("migration already atomically committed"),
            Self::SameSourceAndTargetNode(id) => {
                write!(f, "source and target node IDs must differ (both {})", id)
            }
            Self::AttestationPeerMismatch { expected, actual } => {
                write!(f, "attestation peer mismatch: expected {}, got {}", expected, actual)
            }
            Self::AttestationPolicyMismatch => {
                f.write_str("attestation Collar policy digest mismatch")
            }
            Self::AttestationMacInvalid => f.write_str("attestation HMAC-SHA256 verification failed"),
            Self::ReplayedNonce(n) => write!(f, "replayed migration nonce detected: {}", n),
            Self::ReplayWindowExhausted => f.write_str("anti-replay nonce window exhausted"),
            Self::PreCopyDeltaBoundsExceeded => {
                f.write_str("pre-copy dirty delta batch exceeded bounds")
            }
            Self::PreCopyNotConverged {
                remaining_dirty_bytes,
                threshold_bytes,
                rounds_completed,
                max_rounds,
            } => write!(
                f,
                "pre-copy not converged: {} B remaining (threshold {} B), round {}/{}",
                remaining_dirty_bytes, threshold_bytes, rounds_completed, max_rounds
            ),
            Self::CutoverBudgetExceeded {
                elapsed_us,
                budget_us,
            } => write!(
                f,
                "cutover budget exceeded: {} us > {} us",
                elapsed_us, budget_us
            ),
            Self::HydratedDigestMismatch => {
                f.write_str("target hydrated SXSX capsule digest mismatch")
            }
            Self::EndpointRebindInvalid => {
                f.write_str("remote X9 endpoint re-binding set is incomplete or invalid")
            }
            Self::DuplicateLocalEndpoint(id) => {
                write!(f, "duplicate local endpoint binding: {}", id)
            }
        }
    }
}

/// Configurable bounds for a live cross-machine server migration session.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MigrationConfig {
    /// Target remaining dirty-byte threshold at which pre-copy converges.
    pub cutover_threshold_bytes: u64,
    /// Maximum iterative pre-copy rounds before entering stop-and-copy.
    pub max_precopy_rounds: u32,
    /// Hard upper bound for stop-and-copy + target hydration in microseconds (`15_000 us` default).
    pub max_cutover_us: u64,
    /// Memory page size in bytes (`4_096` default).
    pub page_size_bytes: u64,
    /// Maximum dirty page delta entries accepted in a single pre-copy round.
    pub max_dirty_deltas_per_round: usize,
}

impl Default for MigrationConfig {
    fn default() -> Self {
        Self {
            cutover_threshold_bytes: DEFAULT_CUTOVER_THRESHOLD_BYTES,
            max_precopy_rounds: DEFAULT_MAX_PRECOPY_ROUNDS,
            max_cutover_us: DEFAULT_MAX_CUTOVER_US,
            page_size_bytes: DEFAULT_PAGE_SIZE_BYTES,
            max_dirty_deltas_per_round: DEFAULT_MAX_DIRTY_DELTAS_PER_ROUND,
        }
    }
}

impl MigrationConfig {
    /// Validates all configuration bounds.
    pub fn validate(&self) -> Result<(), MigrationError> {
        if self.max_precopy_rounds == 0 {
            return Err(MigrationError::InvalidConfig(
                "max_precopy_rounds must be >= 1",
            ));
        }
        if self.max_cutover_us == 0 {
            return Err(MigrationError::InvalidConfig(
                "max_cutover_us must be >= 1",
            ));
        }
        if self.page_size_bytes == 0 {
            return Err(MigrationError::InvalidConfig(
                "page_size_bytes must be >= 1",
            ));
        }
        if self.max_dirty_deltas_per_round == 0 {
            return Err(MigrationError::InvalidConfig(
                "max_dirty_deltas_per_round must be >= 1",
            ));
        }
        Ok(())
    }
}

/// A single dirty page delta shipped during an iterative pre-copy round.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DirtyPageDelta {
    /// Logical page index within the server's `SXSX` state image.
    pub page_index: u64,
    /// Dirty byte length transferred for this page.
    pub byte_len: u32,
    /// SHA-256 digest of the dirty delta payload.
    pub delta_digest: [u8; 32],
}

/// Why iterative pre-copy reached convergence.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConvergenceReason {
    /// Remaining dirty bytes dropped to or below `cutover_threshold_bytes`.
    BelowThreshold,
    /// Reached `max_precopy_rounds`; ready to enter stop-and-copy.
    MaxRoundsReached,
}

/// Summary returned after each iterative pre-copy round.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PreCopyRoundReport {
    /// 1-based pre-copy round index.
    pub round_number: u32,
    /// Number of dirty page deltas shipped in this round.
    pub dirty_pages_transferred: u32,
    /// Total dirty bytes shipped in this round.
    pub dirty_bytes_transferred: u64,
    /// Remaining dirty bytes reported on the source after this round.
    pub remaining_dirty_bytes: u64,
    /// Cumulative bytes shipped across all rounds so far.
    pub cumulative_bytes_transferred: u64,
    /// Whether the session is ready to enter `QuiesceStopAndCopy`.
    pub converged: bool,
    /// Convergence reason when `converged` is `true`.
    pub convergence_reason: Option<ConvergenceReason>,
    /// Anti-replay nonce consumed for this round's frame.
    pub frame_nonce: u64,
}

/// A local IPC endpoint owned by the migrating server on the source machine.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LocalEndpointBinding {
    /// Local endpoint identifier on the source machine.
    pub local_endpoint_id: u64,
    /// SexOS service identifier.
    pub service_id: u64,
    /// Canonical capability-mask digest (must remain invariant across migration).
    pub capability_digest: [u8; 32],
}

/// Target-side mapping supplied during hydration for re-binding a local endpoint.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RemoteEndpointMapping {
    /// Original local endpoint identifier on the source machine.
    pub local_endpoint_id: u64,
    /// Newly hydrated endpoint identifier on the target machine.
    pub remote_endpoint_id: u64,
    /// Allocated `X9` transport channel ID forwarding calls to the remote endpoint.
    pub x9_channel_id: u64,
}

/// Transparent remote `X9` proxy handle installed on the source machine at cutover.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct X9ProxyHandle {
    /// Local endpoint identifier now proxied over `X9`.
    pub local_endpoint_id: u64,
    /// SexOS service identifier preserved across migration.
    pub service_id: u64,
    /// Destination node identifier now hosting the live server.
    pub remote_node_id: u64,
    /// Remote endpoint identifier on `remote_node_id`.
    pub remote_endpoint_id: u64,
    /// `X9` transport channel identifier.
    pub x9_channel_id: u64,
    /// Canonical capability-mask digest preserved identically (zero inflation).
    pub capability_digest: [u8; 32],
    /// Monotonically incremented generation epoch after cutover.
    pub generation_epoch: u64,
}

/// Receipt proving the source server resumed live with zero data loss on abort.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SourceResumeReceipt {
    /// Migration session identifier.
    pub session_id: u64,
    /// State from which the session aborted.
    pub aborted_from: MigrationState,
    /// Cause of the abort.
    pub reason: AbortReason,
    /// Always `true`: the source server remains live and authoritative.
    pub source_live: bool,
    /// Always `0`: zero state bytes lost on the source server.
    pub data_loss_bytes: u64,
    /// Number of local endpoints preserved intact on the source machine.
    pub preserved_local_endpoints: usize,
}

/// Receipt produced upon atomic [`MigrationState::CutoverCommit`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CutoverReceipt {
    /// Migration session identifier.
    pub session_id: u64,
    /// Target node now hosting the migrated server.
    pub target_node_id: u64,
    /// New generation epoch of the migrated server.
    pub new_generation_epoch: u64,
    /// Total stop-and-copy + target hydration cutover duration in microseconds.
    pub cutover_duration_us: u64,
    /// Total state bytes transferred across all pre-copy rounds + final delta.
    pub total_bytes_transferred: u64,
    /// Number of pre-copy rounds executed prior to stop-and-copy.
    pub precopy_rounds_completed: u32,
    /// SHA-256 digest of the final hydrated `SXSX` capsule.
    pub final_sxsx_digest: [u8; 32],
    /// Installed `X9` proxy handles re-binding every local endpoint to the target.
    pub proxy_handles: Vec<X9ProxyHandle>,
}

/// Live cross-machine server session migration coordinator (`X9` + `SXSX`).
#[derive(Clone, Debug)]
pub struct MigrationSession {
    session_id: u64,
    source_node_id: u64,
    target_node_id: u64,
    service_id: u64,
    generation_epoch: u64,
    policy_digest: [u8; 32],
    config: MigrationConfig,
    state: MigrationState,
    replay_tracker: ReplayTracker,
    local_endpoints: Vec<LocalEndpointBinding>,
    rebound_proxies: Vec<X9ProxyHandle>,
    precopy_rounds_completed: u32,
    total_bytes_transferred: u64,
    last_remaining_dirty_bytes: u64,
    unique_dirty_pages_seen: BTreeSet<u64>,
    converged: bool,
    convergence_reason: Option<ConvergenceReason>,
    quiesce_start_us: Option<u64>,
    cutover_duration_us: Option<u64>,
    final_sxsx_digest: Option<[u8; 32]>,
    abort_reason: Option<AbortReason>,
    aborted_from: Option<MigrationState>,
    attestation_verified: bool,
}

impl MigrationSession {
    /// Creates a new migration session in [`MigrationState::Idle`].
    pub fn new(
        session_id: u64,
        source_node_id: u64,
        target_node_id: u64,
        service_id: u64,
        generation_epoch: u64,
        policy_digest: [u8; 32],
        config: MigrationConfig,
    ) -> Result<Self, MigrationError> {
        config.validate()?;
        if source_node_id == target_node_id {
            return Err(MigrationError::SameSourceAndTargetNode(source_node_id));
        }
        Ok(Self {
            session_id,
            source_node_id,
            target_node_id,
            service_id,
            generation_epoch,
            policy_digest,
            config,
            state: MigrationState::Idle,
            replay_tracker: ReplayTracker::new(MAX_TRACKED_NONCES),
            local_endpoints: Vec::new(),
            rebound_proxies: Vec::new(),
            precopy_rounds_completed: 0,
            total_bytes_transferred: 0,
            last_remaining_dirty_bytes: 0,
            unique_dirty_pages_seen: BTreeSet::new(),
            converged: false,
            convergence_reason: None,
            quiesce_start_us: None,
            cutover_duration_us: None,
            final_sxsx_digest: None,
            abort_reason: None,
            aborted_from: None,
            attestation_verified: false,
        })
    }

    /// Returns the current state of the migration state machine.
    pub fn state(&self) -> MigrationState {
        self.state
    }

    /// Returns `true` if the source server is currently authoritative and live.
    ///
    /// This is guaranteed to be `true` in every state prior to
    /// [`MigrationState::CutoverCommit`], including [`MigrationState::AbortedSourceLive`].
    pub fn source_is_live(&self) -> bool {
        self.state != MigrationState::CutoverCommit
    }

    /// Returns `true` if mutual Collar attestation succeeded.
    pub fn attestation_verified(&self) -> bool {
        self.attestation_verified
    }

    /// Returns the session identifier.
    pub fn session_id(&self) -> u64 {
        self.session_id
    }

    /// Returns the source node identifier.
    pub fn source_node_id(&self) -> u64 {
        self.source_node_id
    }

    /// Returns the target node identifier.
    pub fn target_node_id(&self) -> u64 {
        self.target_node_id
    }

    /// Returns the service identifier being migrated.
    pub fn service_id(&self) -> u64 {
        self.service_id
    }

    /// Returns the migration configuration.
    pub fn config(&self) -> MigrationConfig {
        self.config
    }

    /// Returns cumulative state bytes shipped so far.
    pub fn total_bytes_transferred(&self) -> u64 {
        self.total_bytes_transferred
    }

    /// Returns the number of completed pre-copy rounds.
    pub fn precopy_rounds_completed(&self) -> u32 {
        self.precopy_rounds_completed
    }

    /// Returns the number of distinct dirty pages observed across pre-copy rounds.
    pub fn unique_dirty_pages_count(&self) -> usize {
        self.unique_dirty_pages_seen.len()
    }

    /// Returns the recorded cutover duration in microseconds after commit.
    pub fn cutover_duration_us(&self) -> Option<u64> {
        self.cutover_duration_us
    }

    /// Returns the abort reason if the session transitioned to `AbortedSourceLive`.
    pub fn abort_reason(&self) -> Option<AbortReason> {
        self.abort_reason
    }

    /// Returns the registered local endpoints on the source node.
    pub fn local_endpoints(&self) -> &[LocalEndpointBinding] {
        &self.local_endpoints
    }

    /// Returns the installed remote `X9` proxy handles (non-empty only after `CutoverCommit`).
    pub fn rebound_proxies(&self) -> &[X9ProxyHandle] {
        &self.rebound_proxies
    }

    /// Registers a local endpoint owned by the migrating server while in [`MigrationState::Idle`].
    pub fn register_local_endpoint(
        &mut self,
        binding: LocalEndpointBinding,
    ) -> Result<(), MigrationError> {
        self.expect_state(MigrationState::Idle)?;
        if self
            .local_endpoints
            .iter()
            .any(|e| e.local_endpoint_id == binding.local_endpoint_id)
        {
            return Err(MigrationError::DuplicateLocalEndpoint(
                binding.local_endpoint_id,
            ));
        }
        self.local_endpoints.push(binding);
        Ok(())
    }

    /// Transitions `Idle -> MutualAttestation`.
    pub fn begin_attestation(&mut self) -> Result<(), MigrationError> {
        self.expect_state(MigrationState::Idle)?;
        self.state = MigrationState::MutualAttestation;
        Ok(())
    }

    /// Verifies both source and target Collar attestation proofs using constant-time
    /// HMAC-SHA256 and anti-replay nonce tracking.
    ///
    /// On success, transitions `MutualAttestation -> PreCopyRounds`.
    /// On any verification or replay failure, atomically transitions to
    /// `AbortedSourceLive` before a single state byte leaves the source node.
    pub fn verify_mutual_attestation(
        &mut self,
        source_proof: &AttestationProof,
        target_proof: &AttestationProof,
        shared_secret: &[u8],
    ) -> Result<(), MigrationError> {
        self.expect_state(MigrationState::MutualAttestation)?;

        if let Err(err) = self.replay_tracker.check_and_record(source_proof.nonce) {
            self.transition_to_aborted(AbortReason::ReplayDetected);
            return Err(err);
        }
        if let Err(err) = self.replay_tracker.check_and_record(target_proof.nonce) {
            self.transition_to_aborted(AbortReason::ReplayDetected);
            return Err(err);
        }

        if let Err(err) = source_proof.verify(
            shared_secret,
            self.session_id,
            self.source_node_id,
            self.target_node_id,
            &self.policy_digest,
            AttestationRole::Source,
        ) {
            self.transition_to_aborted(AbortReason::AttestationFailed);
            return Err(err);
        }

        if let Err(err) = target_proof.verify(
            shared_secret,
            self.session_id,
            self.target_node_id,
            self.source_node_id,
            &self.policy_digest,
            AttestationRole::Target,
        ) {
            self.transition_to_aborted(AbortReason::AttestationFailed);
            return Err(err);
        }

        self.attestation_verified = true;
        self.state = MigrationState::PreCopyRounds;
        Ok(())
    }

    /// Executes one iterative pre-copy round, tracking dirty page deltas and
    /// convergence against `cutover_threshold_bytes` and `max_precopy_rounds`.
    ///
    /// Requires [`MigrationState::PreCopyRounds`] (mutual attestation completed)
    /// and a fresh anti-replay `frame_nonce`.
    pub fn submit_precopy_round(
        &mut self,
        frame_nonce: u64,
        deltas: &[DirtyPageDelta],
        remaining_dirty_bytes: u64,
    ) -> Result<PreCopyRoundReport, MigrationError> {
        self.expect_state(MigrationState::PreCopyRounds)?;

        if let Err(err) = self.replay_tracker.check_and_record(frame_nonce) {
            self.transition_to_aborted(AbortReason::ReplayDetected);
            return Err(err);
        }

        if deltas.len() > self.config.max_dirty_deltas_per_round {
            return Err(MigrationError::PreCopyDeltaBoundsExceeded);
        }

        let mut round_bytes = 0u64;
        for delta in deltas {
            round_bytes = round_bytes
                .checked_add(u64::from(delta.byte_len))
                .ok_or(MigrationError::PreCopyDeltaBoundsExceeded)?;
            self.unique_dirty_pages_seen.insert(delta.page_index);
        }

        let next_total = self
            .total_bytes_transferred
            .checked_add(round_bytes)
            .ok_or(MigrationError::PreCopyDeltaBoundsExceeded)?;

        self.precopy_rounds_completed = self.precopy_rounds_completed.saturating_add(1);
        self.total_bytes_transferred = next_total;
        self.last_remaining_dirty_bytes = remaining_dirty_bytes;

        let reason = if remaining_dirty_bytes <= self.config.cutover_threshold_bytes {
            Some(ConvergenceReason::BelowThreshold)
        } else if self.precopy_rounds_completed >= self.config.max_precopy_rounds {
            Some(ConvergenceReason::MaxRoundsReached)
        } else {
            None
        };

        if let Some(r) = reason {
            self.converged = true;
            self.convergence_reason = Some(r);
        }

        Ok(PreCopyRoundReport {
            round_number: self.precopy_rounds_completed,
            dirty_pages_transferred: deltas.len() as u32,
            dirty_bytes_transferred: round_bytes,
            remaining_dirty_bytes,
            cumulative_bytes_transferred: self.total_bytes_transferred,
            converged: self.converged,
            convergence_reason: self.convergence_reason,
            frame_nonce,
        })
    }

    /// Transitions `PreCopyRounds -> QuiesceStopAndCopy` once dirty-delta pre-copy
    /// has converged, anchoring the cutover deadline clock at `quiesce_start_us`.
    pub fn begin_quiesce_stop_and_copy(
        &mut self,
        quiesce_start_us: u64,
    ) -> Result<(), MigrationError> {
        self.expect_state(MigrationState::PreCopyRounds)?;
        if !self.converged {
            return Err(MigrationError::PreCopyNotConverged {
                remaining_dirty_bytes: self.last_remaining_dirty_bytes,
                threshold_bytes: self.config.cutover_threshold_bytes,
                rounds_completed: self.precopy_rounds_completed,
                max_rounds: self.config.max_precopy_rounds,
            });
        }
        self.quiesce_start_us = Some(quiesce_start_us);
        self.state = MigrationState::QuiesceStopAndCopy;
        Ok(())
    }

    /// Completes final stop-and-copy of the quiesced `SXSX` capsule and transitions
    /// `QuiesceStopAndCopy -> TargetHydrate`.
    ///
    /// If `now_us - quiesce_start_us > max_cutover_us`, immediately aborts to
    /// [`MigrationState::AbortedSourceLive`] so the source resumes uninterrupted.
    pub fn complete_stop_and_copy(
        &mut self,
        frame_nonce: u64,
        final_sxsx_digest: [u8; 32],
        final_delta_bytes: u64,
        now_us: u64,
    ) -> Result<(), MigrationError> {
        self.expect_state(MigrationState::QuiesceStopAndCopy)?;

        if let Err(err) = self.replay_tracker.check_and_record(frame_nonce) {
            self.transition_to_aborted(AbortReason::ReplayDetected);
            return Err(err);
        }

        let start_us = self.quiesce_start_us.unwrap_or(now_us);
        let elapsed_us = now_us.saturating_sub(start_us);
        if elapsed_us > self.config.max_cutover_us {
            self.transition_to_aborted(AbortReason::CutoverBudgetExceeded);
            return Err(MigrationError::CutoverBudgetExceeded {
                elapsed_us,
                budget_us: self.config.max_cutover_us,
            });
        }

        self.total_bytes_transferred = self
            .total_bytes_transferred
            .saturating_add(final_delta_bytes);
        self.final_sxsx_digest = Some(final_sxsx_digest);
        self.state = MigrationState::TargetHydrate;
        Ok(())
    }

    /// Verifies target `SXSX` hydration, enforces the `max_cutover_us` budget,
    /// re-binds all local IPC endpoints to remote `X9` proxy handles, and
    /// atomically commits `TargetHydrate -> CutoverCommit`.
    ///
    /// Any failure (replayed nonce, budget overrun, digest mismatch, or incomplete
    /// endpoint mapping) aborts atomically to [`MigrationState::AbortedSourceLive`]
    /// with zero proxy handles installed and the source server live.
    pub fn commit_cutover(
        &mut self,
        frame_nonce: u64,
        hydrated_capsule_digest: [u8; 32],
        remote_mappings: &[RemoteEndpointMapping],
        now_us: u64,
    ) -> Result<CutoverReceipt, MigrationError> {
        self.expect_state(MigrationState::TargetHydrate)?;

        if let Err(err) = self.replay_tracker.check_and_record(frame_nonce) {
            self.transition_to_aborted(AbortReason::ReplayDetected);
            return Err(err);
        }

        let start_us = self.quiesce_start_us.unwrap_or(now_us);
        let elapsed_us = now_us.saturating_sub(start_us);
        if elapsed_us > self.config.max_cutover_us {
            self.transition_to_aborted(AbortReason::CutoverBudgetExceeded);
            return Err(MigrationError::CutoverBudgetExceeded {
                elapsed_us,
                budget_us: self.config.max_cutover_us,
            });
        }

        let expected_digest = match self.final_sxsx_digest {
            Some(d) => d,
            None => {
                self.transition_to_aborted(AbortReason::TargetHydrationFailed);
                return Err(MigrationError::HydratedDigestMismatch);
            }
        };

        if !ct_eq_32(&hydrated_capsule_digest, &expected_digest) {
            self.transition_to_aborted(AbortReason::TargetHydrationFailed);
            return Err(MigrationError::HydratedDigestMismatch);
        }

        if remote_mappings.len() != self.local_endpoints.len() {
            self.transition_to_aborted(AbortReason::EndpointRebindFailed);
            return Err(MigrationError::EndpointRebindInvalid);
        }

        let next_epoch = self.generation_epoch.saturating_add(1);
        let mut proxies = Vec::with_capacity(self.local_endpoints.len());
        let mut seen_local_ids = BTreeSet::new();

        for mapping in remote_mappings {
            if !seen_local_ids.insert(mapping.local_endpoint_id) {
                self.transition_to_aborted(AbortReason::EndpointRebindFailed);
                return Err(MigrationError::EndpointRebindInvalid);
            }
            let local = match self
                .local_endpoints
                .iter()
                .find(|e| e.local_endpoint_id == mapping.local_endpoint_id)
            {
                Some(binding) => binding,
                None => {
                    self.transition_to_aborted(AbortReason::EndpointRebindFailed);
                    return Err(MigrationError::EndpointRebindInvalid);
                }
            };
            proxies.push(X9ProxyHandle {
                local_endpoint_id: local.local_endpoint_id,
                service_id: local.service_id,
                remote_node_id: self.target_node_id,
                remote_endpoint_id: mapping.remote_endpoint_id,
                x9_channel_id: mapping.x9_channel_id,
                capability_digest: local.capability_digest,
                generation_epoch: next_epoch,
            });
        }

        self.generation_epoch = next_epoch;
        self.cutover_duration_us = Some(elapsed_us);
        self.rebound_proxies = proxies.clone();
        self.state = MigrationState::CutoverCommit;

        Ok(CutoverReceipt {
            session_id: self.session_id,
            target_node_id: self.target_node_id,
            new_generation_epoch: next_epoch,
            cutover_duration_us: elapsed_us,
            total_bytes_transferred: self.total_bytes_transferred,
            precopy_rounds_completed: self.precopy_rounds_completed,
            final_sxsx_digest: expected_digest,
            proxy_handles: proxies,
        })
    }

    /// Handles a transport/network drop at any stage prior to [`MigrationState::CutoverCommit`],
    /// atomically transitioning to [`MigrationState::AbortedSourceLive`].
    pub fn on_network_drop(&mut self) -> Result<SourceResumeReceipt, MigrationError> {
        self.abort(AbortReason::NetworkDrop)
    }

    /// Handles a target-side hydration failure reported prior to [`MigrationState::CutoverCommit`],
    /// atomically transitioning to [`MigrationState::AbortedSourceLive`].
    pub fn on_target_hydrate_failure(&mut self) -> Result<SourceResumeReceipt, MigrationError> {
        self.abort(AbortReason::TargetHydrationFailed)
    }

    /// Atomically aborts the migration from any non-committed state, transitioning
    /// to [`MigrationState::AbortedSourceLive`] with zero data loss on the source.
    pub fn abort(&mut self, reason: AbortReason) -> Result<SourceResumeReceipt, MigrationError> {
        match self.state {
            MigrationState::CutoverCommit => Err(MigrationError::AlreadyCommitted),
            MigrationState::AbortedSourceLive => Err(MigrationError::SessionAborted(
                self.abort_reason.unwrap_or(reason),
            )),
            prev => {
                self.transition_to_aborted(reason);
                Ok(SourceResumeReceipt {
                    session_id: self.session_id,
                    aborted_from: prev,
                    reason,
                    source_live: true,
                    data_loss_bytes: 0,
                    preserved_local_endpoints: self.local_endpoints.len(),
                })
            }
        }
    }

    fn expect_state(&self, expected: MigrationState) -> Result<(), MigrationError> {
        if self.state == expected {
            return Ok(());
        }
        match self.state {
            MigrationState::CutoverCommit => Err(MigrationError::AlreadyCommitted),
            MigrationState::AbortedSourceLive => Err(MigrationError::SessionAborted(
                self.abort_reason.unwrap_or(AbortReason::OperatorCancelled),
            )),
            actual => Err(MigrationError::InvalidState { expected, actual }),
        }
    }

    fn transition_to_aborted(&mut self, reason: AbortReason) {
        self.aborted_from = Some(self.state);
        self.abort_reason = Some(reason);
        self.rebound_proxies.clear();
        self.state = MigrationState::AbortedSourceLive;
    }
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    const SHARED_SECRET: &[u8] = b"sexos-collar-x9-migration-test-key-v1";
    const POLICY_DIGEST: [u8; 32] = [0xA5u8; 32];
    const CAP_DIGEST_A: [u8; 32] = [0x11u8; 32];
    const CAP_DIGEST_B: [u8; 32] = [0x22u8; 32];

    fn make_session(config: MigrationConfig) -> MigrationSession {
        let mut s = MigrationSession::new(
            42,
            1001,
            2002,
            7,
            10,
            POLICY_DIGEST,
            config,
        )
        .expect("valid session");
        s.register_local_endpoint(LocalEndpointBinding {
            local_endpoint_id: 101,
            service_id: 7,
            capability_digest: CAP_DIGEST_A,
        })
        .expect("register ep 101");
        s.register_local_endpoint(LocalEndpointBinding {
            local_endpoint_id: 102,
            service_id: 7,
            capability_digest: CAP_DIGEST_B,
        })
        .expect("register ep 102");
        s
    }

    fn attest_session(s: &mut MigrationSession, src_nonce: u64, dst_nonce: u64) {
        s.begin_attestation().expect("begin attestation");
        let src_proof = AttestationProof::sign(
            SHARED_SECRET,
            s.session_id(),
            s.source_node_id(),
            s.target_node_id(),
            POLICY_DIGEST,
            src_nonce,
            AttestationRole::Source,
        );
        let dst_proof = AttestationProof::sign(
            SHARED_SECRET,
            s.session_id(),
            s.target_node_id(),
            s.source_node_id(),
            POLICY_DIGEST,
            dst_nonce,
            AttestationRole::Target,
        );
        s.verify_mutual_attestation(&src_proof, &dst_proof, SHARED_SECRET)
            .expect("mutual attestation");
    }

    #[test]
    fn test_full_happy_path_precopy_and_cutover_migration() {
        let mut session = make_session(MigrationConfig::default());
        assert_eq!(session.state(), MigrationState::Idle);
        assert!(session.source_is_live());

        attest_session(&mut session, 1, 2);
        assert_eq!(session.state(), MigrationState::PreCopyRounds);
        assert!(session.attestation_verified());
        assert!(session.source_is_live());

        let r1 = session
            .submit_precopy_round(
                10,
                &[
                    DirtyPageDelta {
                        page_index: 0,
                        byte_len: 4_096,
                        delta_digest: sha256(b"page-0"),
                    },
                    DirtyPageDelta {
                        page_index: 1,
                        byte_len: 4_096,
                        delta_digest: sha256(b"page-1"),
                    },
                ],
                128 * 1024,
            )
            .expect("round 1");
        assert!(!r1.converged);
        assert_eq!(r1.round_number, 1);
        assert_eq!(r1.dirty_bytes_transferred, 8_192);

        let r2 = session
            .submit_precopy_round(
                11,
                &[DirtyPageDelta {
                    page_index: 1,
                    byte_len: 4_096,
                    delta_digest: sha256(b"page-1-v2"),
                }],
                32 * 1024,
            )
            .expect("round 2");
        assert!(r2.converged);
        assert_eq!(r2.convergence_reason, Some(ConvergenceReason::BelowThreshold));
        assert_eq!(session.unique_dirty_pages_count(), 2);

        session
            .begin_quiesce_stop_and_copy(1_000_000)
            .expect("begin quiesce");
        assert_eq!(session.state(), MigrationState::QuiesceStopAndCopy);
        assert!(session.source_is_live());

        let capsule_digest = sha256(b"final-sxsx-capsule-v1");
        session
            .complete_stop_and_copy(12, capsule_digest, 32 * 1024, 1_006_500)
            .expect("stop and copy within budget");
        assert_eq!(session.state(), MigrationState::TargetHydrate);
        assert!(session.source_is_live());

        let receipt = session
            .commit_cutover(
                13,
                capsule_digest,
                &[
                    RemoteEndpointMapping {
                        local_endpoint_id: 101,
                        remote_endpoint_id: 9101,
                        x9_channel_id: 7001,
                    },
                    RemoteEndpointMapping {
                        local_endpoint_id: 102,
                        remote_endpoint_id: 9102,
                        x9_channel_id: 7002,
                    },
                ],
                1_011_200,
            )
            .expect("atomic cutover commit");

        assert_eq!(session.state(), MigrationState::CutoverCommit);
        assert!(!session.source_is_live());
        assert_eq!(receipt.new_generation_epoch, 11);
        assert_eq!(receipt.cutover_duration_us, 11_200);
        assert!(receipt.cutover_duration_us <= DEFAULT_MAX_CUTOVER_US);
        assert_eq!(receipt.total_bytes_transferred, 8_192 + 4_096 + 32 * 1024);
        assert_eq!(receipt.proxy_handles.len(), 2);
        assert_eq!(receipt.proxy_handles[0].remote_node_id, 2002);
        assert_eq!(receipt.proxy_handles[0].capability_digest, CAP_DIGEST_A);
        assert_eq!(receipt.proxy_handles[1].x9_channel_id, 7002);
        assert_eq!(receipt.proxy_handles[1].capability_digest, CAP_DIGEST_B);
    }

    #[test]
    fn test_mutual_attestation_forged_mac_refused() {
        let mut session = make_session(MigrationConfig::default());
        session.begin_attestation().unwrap();

        let src_proof = AttestationProof::sign(
            SHARED_SECRET,
            42,
            1001,
            2002,
            POLICY_DIGEST,
            100,
            AttestationRole::Source,
        );
        let mut forged_dst = AttestationProof::sign(
            SHARED_SECRET,
            42,
            2002,
            1001,
            POLICY_DIGEST,
            101,
            AttestationRole::Target,
        );
        forged_dst.mac_tag[0] ^= 0x01;

        let err = session
            .verify_mutual_attestation(&src_proof, &forged_dst, SHARED_SECRET)
            .unwrap_err();
        assert_eq!(err, MigrationError::AttestationMacInvalid);
        assert_eq!(session.state(), MigrationState::AbortedSourceLive);
        assert_eq!(session.abort_reason(), Some(AbortReason::AttestationFailed));
        assert!(session.source_is_live());
        assert_eq!(session.total_bytes_transferred(), 0);
        assert!(!session.attestation_verified());
    }

    #[test]
    fn test_mutual_attestation_policy_digest_mismatch_refused() {
        let mut session = make_session(MigrationConfig::default());
        session.begin_attestation().unwrap();

        let src_proof = AttestationProof::sign(
            SHARED_SECRET,
            42,
            1001,
            2002,
            POLICY_DIGEST,
            200,
            AttestationRole::Source,
        );
        let wrong_policy = [0x5Au8; 32];
        let dst_proof = AttestationProof::sign(
            SHARED_SECRET,
            42,
            2002,
            1001,
            wrong_policy,
            201,
            AttestationRole::Target,
        );

        let err = session
            .verify_mutual_attestation(&src_proof, &dst_proof, SHARED_SECRET)
            .unwrap_err();
        assert_eq!(err, MigrationError::AttestationPolicyMismatch);
        assert_eq!(session.state(), MigrationState::AbortedSourceLive);
        assert!(session.source_is_live());
        assert_eq!(session.total_bytes_transferred(), 0);
    }

    #[test]
    fn test_mutual_attestation_wrong_peer_node_refused() {
        let mut session = make_session(MigrationConfig::default());
        session.begin_attestation().unwrap();

        let src_proof = AttestationProof::sign(
            SHARED_SECRET,
            42,
            1001,
            2002,
            POLICY_DIGEST,
            300,
            AttestationRole::Source,
        );
        let imposter_dst = AttestationProof::sign(
            SHARED_SECRET,
            42,
            9999,
            1001,
            POLICY_DIGEST,
            301,
            AttestationRole::Target,
        );

        let err = session
            .verify_mutual_attestation(&src_proof, &imposter_dst, SHARED_SECRET)
            .unwrap_err();
        assert_eq!(
            err,
            MigrationError::AttestationPeerMismatch {
                expected: 2002,
                actual: 9999
            }
        );
        assert_eq!(session.state(), MigrationState::AbortedSourceLive);
        assert!(session.source_is_live());
    }

    #[test]
    fn test_replay_nonce_refused_in_attestation_and_precopy() {
        // Case 1: Replayed nonce between source and target attestation proofs
        let mut s1 = make_session(MigrationConfig::default());
        s1.begin_attestation().unwrap();
        let p_src = AttestationProof::sign(
            SHARED_SECRET,
            42,
            1001,
            2002,
            POLICY_DIGEST,
            777,
            AttestationRole::Source,
        );
        let p_dst = AttestationProof::sign(
            SHARED_SECRET,
            42,
            2002,
            1001,
            POLICY_DIGEST,
            777,
            AttestationRole::Target,
        );
        assert_eq!(
            s1.verify_mutual_attestation(&p_src, &p_dst, SHARED_SECRET),
            Err(MigrationError::ReplayedNonce(777))
        );
        assert_eq!(s1.state(), MigrationState::AbortedSourceLive);
        assert_eq!(s1.abort_reason(), Some(AbortReason::ReplayDetected));

        // Case 2: Replayed frame nonce during pre-copy
        let mut s2 = make_session(MigrationConfig::default());
        attest_session(&mut s2, 500, 501);
        s2.submit_precopy_round(600, &[], 128 * 1024).unwrap();
        assert_eq!(
            s2.submit_precopy_round(600, &[], 64 * 1024),
            Err(MigrationError::ReplayedNonce(600))
        );
        assert_eq!(s2.state(), MigrationState::AbortedSourceLive);
        assert!(s2.source_is_live());
    }

    #[test]
    fn test_network_drop_during_precopy_leaves_source_live() {
        let mut session = make_session(MigrationConfig::default());
        attest_session(&mut session, 1, 2);
        session
            .submit_precopy_round(
                3,
                &[DirtyPageDelta {
                    page_index: 4,
                    byte_len: 4_096,
                    delta_digest: sha256(b"p4"),
                }],
                96 * 1024,
            )
            .unwrap();

        let receipt = session.on_network_drop().expect("network drop abort");
        assert_eq!(receipt.aborted_from, MigrationState::PreCopyRounds);
        assert_eq!(receipt.reason, AbortReason::NetworkDrop);
        assert!(receipt.source_live);
        assert_eq!(receipt.data_loss_bytes, 0);
        assert_eq!(receipt.preserved_local_endpoints, 2);
        assert_eq!(session.state(), MigrationState::AbortedSourceLive);
        assert!(session.source_is_live());
        assert!(session.rebound_proxies().is_empty());
    }

    #[test]
    fn test_network_drop_during_quiesce_and_hydrate_leaves_source_live() {
        // Drop during QuiesceStopAndCopy
        let mut s1 = make_session(MigrationConfig::default());
        attest_session(&mut s1, 1, 2);
        s1.submit_precopy_round(3, &[], 16 * 1024).unwrap();
        s1.begin_quiesce_stop_and_copy(10_000).unwrap();
        let r1 = s1.on_network_drop().unwrap();
        assert_eq!(r1.aborted_from, MigrationState::QuiesceStopAndCopy);
        assert!(r1.source_live);
        assert_eq!(r1.data_loss_bytes, 0);
        assert!(s1.source_is_live());

        // Drop during TargetHydrate
        let mut s2 = make_session(MigrationConfig::default());
        attest_session(&mut s2, 1, 2);
        s2.submit_precopy_round(3, &[], 16 * 1024).unwrap();
        s2.begin_quiesce_stop_and_copy(10_000).unwrap();
        s2.complete_stop_and_copy(4, sha256(b"cap"), 16 * 1024, 15_000)
            .unwrap();
        let r2 = s2.on_target_hydrate_failure().unwrap();
        assert_eq!(r2.aborted_from, MigrationState::TargetHydrate);
        assert_eq!(r2.reason, AbortReason::TargetHydrationFailed);
        assert!(r2.source_live);
        assert_eq!(r2.data_loss_bytes, 0);
        assert!(s2.source_is_live());
        assert!(s2.rebound_proxies().is_empty());
    }

    #[test]
    fn test_target_hydrate_digest_mismatch_aborts_source_live() {
        let mut session = make_session(MigrationConfig::default());
        attest_session(&mut session, 1, 2);
        session.submit_precopy_round(3, &[], 4_096).unwrap();
        session.begin_quiesce_stop_and_copy(50_000).unwrap();
        session
            .complete_stop_and_copy(4, sha256(b"expected-capsule"), 4_096, 52_000)
            .unwrap();

        let err = session
            .commit_cutover(
                5,
                sha256(b"corrupted-capsule"),
                &[
                    RemoteEndpointMapping {
                        local_endpoint_id: 101,
                        remote_endpoint_id: 9101,
                        x9_channel_id: 7001,
                    },
                    RemoteEndpointMapping {
                        local_endpoint_id: 102,
                        remote_endpoint_id: 9102,
                        x9_channel_id: 7002,
                    },
                ],
                54_000,
            )
            .unwrap_err();
        assert_eq!(err, MigrationError::HydratedDigestMismatch);
        assert_eq!(session.state(), MigrationState::AbortedSourceLive);
        assert_eq!(
            session.abort_reason(),
            Some(AbortReason::TargetHydrationFailed)
        );
        assert!(session.source_is_live());
        assert!(session.rebound_proxies().is_empty());
    }

    #[test]
    fn test_cutover_budget_overrun_aborts_stop_and_copy() {
        let mut session = make_session(MigrationConfig::default());
        attest_session(&mut session, 1, 2);
        session.submit_precopy_round(3, &[], 8_192).unwrap();
        session.begin_quiesce_stop_and_copy(100_000).unwrap();

        // 15_001 us exceeds default 15_000 us cutover budget
        let err = session
            .complete_stop_and_copy(4, sha256(b"cap"), 8_192, 115_001)
            .unwrap_err();
        assert_eq!(
            err,
            MigrationError::CutoverBudgetExceeded {
                elapsed_us: 15_001,
                budget_us: DEFAULT_MAX_CUTOVER_US,
            }
        );
        assert_eq!(session.state(), MigrationState::AbortedSourceLive);
        assert_eq!(
            session.abort_reason(),
            Some(AbortReason::CutoverBudgetExceeded)
        );
        assert!(session.source_is_live());
    }

    #[test]
    fn test_cutover_budget_overrun_aborts_commit() {
        let mut session = make_session(MigrationConfig::default());
        attest_session(&mut session, 1, 2);
        session.submit_precopy_round(3, &[], 8_192).unwrap();
        session.begin_quiesce_stop_and_copy(200_000).unwrap();
        let digest = sha256(b"cap-ok");
        session
            .complete_stop_and_copy(4, digest, 8_192, 208_000)
            .unwrap();

        // Total elapsed = 216_500 - 200_000 = 16_500 us > 15_000 us
        let err = session
            .commit_cutover(
                5,
                digest,
                &[
                    RemoteEndpointMapping {
                        local_endpoint_id: 101,
                        remote_endpoint_id: 9101,
                        x9_channel_id: 7001,
                    },
                    RemoteEndpointMapping {
                        local_endpoint_id: 102,
                        remote_endpoint_id: 9102,
                        x9_channel_id: 7002,
                    },
                ],
                216_500,
            )
            .unwrap_err();
        assert_eq!(
            err,
            MigrationError::CutoverBudgetExceeded {
                elapsed_us: 16_500,
                budget_us: DEFAULT_MAX_CUTOVER_US,
            }
        );
        assert_eq!(session.state(), MigrationState::AbortedSourceLive);
        assert!(session.source_is_live());
        assert!(session.rebound_proxies().is_empty());
    }

    #[test]
    fn test_dirty_delta_convergence_and_max_rounds_cap() {
        let cfg = MigrationConfig {
            cutover_threshold_bytes: 16 * 1024,
            max_precopy_rounds: 3,
            ..MigrationConfig::default()
        };
        let mut session = make_session(cfg);
        attest_session(&mut session, 1, 2);

        // Round 1: still above threshold -> cannot enter quiesce yet
        let r1 = session
            .submit_precopy_round(
                10,
                &[DirtyPageDelta {
                    page_index: 10,
                    byte_len: 4_096,
                    delta_digest: [1u8; 32],
                }],
                100 * 1024,
            )
            .unwrap();
        assert!(!r1.converged);
        assert!(matches!(
            session.begin_quiesce_stop_and_copy(1_000),
            Err(MigrationError::PreCopyNotConverged { .. })
        ));

        // Round 2: still above threshold
        let r2 = session
            .submit_precopy_round(
                11,
                &[DirtyPageDelta {
                    page_index: 11,
                    byte_len: 4_096,
                    delta_digest: [2u8; 32],
                }],
                80 * 1024,
            )
            .unwrap();
        assert!(!r2.converged);

        // Round 3: hits max_precopy_rounds -> converges via MaxRoundsReached
        let r3 = session
            .submit_precopy_round(
                12,
                &[DirtyPageDelta {
                    page_index: 12,
                    byte_len: 4_096,
                    delta_digest: [3u8; 32],
                }],
                60 * 1024,
            )
            .unwrap();
        assert!(r3.converged);
        assert_eq!(r3.convergence_reason, Some(ConvergenceReason::MaxRoundsReached));
        assert_eq!(session.precopy_rounds_completed(), 3);
        assert_eq!(session.unique_dirty_pages_count(), 3);
        assert_eq!(session.total_bytes_transferred(), 12_288);

        session.begin_quiesce_stop_and_copy(1_000).unwrap();
        assert_eq!(session.state(), MigrationState::QuiesceStopAndCopy);
    }

    #[test]
    fn test_wire_frame_sxmg_roundtrip_and_tamper_refusal() {
        let proof = AttestationProof::sign(
            SHARED_SECRET,
            42,
            1001,
            2002,
            POLICY_DIGEST,
            999,
            AttestationRole::Source,
        );
        let frame = MigrationFrame {
            kind: FrameKind::AttestRequest,
            session_id: 42,
            src_node_id: 1001,
            dst_node_id: 2002,
            nonce: 999,
            sequence: 1,
            payload: proof.encode_payload().to_vec(),
        };

        let wire = frame.encode().expect("encode SXMG frame");
        assert_eq!(&wire[0..4], &SXMG_MAGIC);
        assert_eq!(
            wire.len(),
            SXMG_HEADER_LEN + ATTESTATION_PROOF_PAYLOAD_LEN + SHA256_DIGEST_LEN
        );

        let decoded = MigrationFrame::decode(&wire).expect("decode SXMG frame");
        assert_eq!(decoded, frame);
        let decoded_proof =
            AttestationProof::decode_payload(&decoded.payload).expect("decode proof payload");
        assert_eq!(decoded_proof, proof);

        // Tamper payload byte -> SHA-256 trailer rejects
        let mut tampered_payload = wire.clone();
        tampered_payload[SXMG_HEADER_LEN + 5] ^= 0x80;
        assert_eq!(
            MigrationFrame::decode(&tampered_payload),
            Err(FrameError::IntegrityCheckFailed)
        );

        // Tamper header nonce byte -> SHA-256 trailer rejects
        let mut tampered_header = wire.clone();
        tampered_header[33] ^= 0x01;
        assert_eq!(
            MigrationFrame::decode(&tampered_header),
            Err(FrameError::IntegrityCheckFailed)
        );

        // Tamper magic -> InvalidMagic
        let mut bad_magic = wire.clone();
        bad_magic[0] = b'X';
        assert_eq!(
            MigrationFrame::decode(&bad_magic),
            Err(FrameError::InvalidMagic(*b"XXMG"))
        );

        // Trailing garbage byte -> LengthMismatch
        let mut trailing = wire.clone();
        trailing.push(0xFF);
        assert!(matches!(
            MigrationFrame::decode(&trailing),
            Err(FrameError::LengthMismatch { .. })
        ));
    }

    #[test]
    fn test_rfc_4231_hmac_sha256_and_fips_sha256_vectors() {
        // FIPS 180-4 SHA-256("abc")
        let expected_abc: [u8; 32] = [
            0xba, 0x78, 0x16, 0xbf, 0x8f, 0x01, 0xcf, 0xea,
            0x41, 0x41, 0x40, 0xde, 0x5d, 0xae, 0x22, 0x23,
            0xb0, 0x03, 0x61, 0xa3, 0x96, 0x17, 0x7a, 0x9c,
            0xb4, 0x10, 0xff, 0x61, 0xf2, 0x00, 0x15, 0xad,
        ];
        assert_eq!(sha256(b"abc"), expected_abc);

        // RFC 4231 Test Case 1
        let key1 = [0x0bu8; 20];
        let data1 = b"Hi There";
        let expected_hmac1: [u8; 32] = [
            0xb0, 0x34, 0x4c, 0x61, 0xd8, 0xdb, 0x38, 0x53,
            0x5c, 0xa8, 0xaf, 0xce, 0xaf, 0x0b, 0xf1, 0x2b,
            0x88, 0x1d, 0xc2, 0x00, 0xc9, 0x83, 0x3d, 0xa7,
            0x26, 0xe9, 0x37, 0x6c, 0x2e, 0x32, 0xcf, 0xf7,
        ];
        assert_eq!(hmac_sha256(&key1, data1), expected_hmac1);

        // RFC 4231 Test Case 2
        let key2 = b"Jefe";
        let data2 = b"what do ya want for nothing?";
        let expected_hmac2: [u8; 32] = [
            0x5b, 0xdc, 0xc1, 0x46, 0xbf, 0x60, 0x75, 0x4e,
            0x6a, 0x04, 0x24, 0x26, 0x08, 0x95, 0x75, 0xc7,
            0x5a, 0x00, 0x3f, 0x08, 0x9d, 0x27, 0x39, 0x83,
            0x9d, 0xec, 0x58, 0xb9, 0x64, 0xec, 0x38, 0x43,
        ];
        assert_eq!(hmac_sha256(key2, data2), expected_hmac2);
    }

    #[test]
    fn test_state_guards_pre_attestation_and_post_commit_immutability() {
        let mut session = make_session(MigrationConfig::default());

        // Cannot transfer state before mutual attestation
        assert_eq!(
            session.submit_precopy_round(1, &[], 0),
            Err(MigrationError::InvalidState {
                expected: MigrationState::PreCopyRounds,
                actual: MigrationState::Idle,
            })
        );

        attest_session(&mut session, 1, 2);
        session.submit_precopy_round(3, &[], 0).unwrap();
        session.begin_quiesce_stop_and_copy(1_000).unwrap();
        let digest = sha256(b"committed");
        session
            .complete_stop_and_copy(4, digest, 0, 2_000)
            .unwrap();
        session
            .commit_cutover(
                5,
                digest,
                &[
                    RemoteEndpointMapping {
                        local_endpoint_id: 101,
                        remote_endpoint_id: 8101,
                        x9_channel_id: 6001,
                    },
                    RemoteEndpointMapping {
                        local_endpoint_id: 102,
                        remote_endpoint_id: 8102,
                        x9_channel_id: 6002,
                    },
                ],
                3_000,
            )
            .unwrap();

        // Once committed, abort/network drop cannot roll back
        assert_eq!(session.on_network_drop(), Err(MigrationError::AlreadyCommitted));
        assert_eq!(
            session.abort(AbortReason::OperatorCancelled),
            Err(MigrationError::AlreadyCommitted)
        );
        assert_eq!(session.state(), MigrationState::CutoverCommit);
        assert!(!session.source_is_live());

        // Incomplete endpoint mapping on a separate session aborts safely
        let mut s_bad_map = make_session(MigrationConfig::default());
        attest_session(&mut s_bad_map, 10, 11);
        s_bad_map.submit_precopy_round(12, &[], 0).unwrap();
        s_bad_map.begin_quiesce_stop_and_copy(1_000).unwrap();
        s_bad_map
            .complete_stop_and_copy(13, digest, 0, 2_000)
            .unwrap();
        assert_eq!(
            s_bad_map.commit_cutover(
                14,
                digest,
                &vec![RemoteEndpointMapping {
                    local_endpoint_id: 101,
                    remote_endpoint_id: 8101,
                    x9_channel_id: 6001,
                }],
                3_000,
            ),
            Err(MigrationError::EndpointRebindInvalid)
        );
        assert_eq!(s_bad_map.state(), MigrationState::AbortedSourceLive);
        assert!(s_bad_map.source_is_live());
    }
}
