// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Pure-Rust FIPS 180-4 SHA-256, RFC 2104 HMAC-SHA256, constant-time comparison,
//! TUF-style M-of-N supply-chain verifier, root-signed key rotation/revocation,
//! and binary `SXOT` v1 manifest wire codec.

use alloc::string::String;
use alloc::vec::Vec;
use core::hint::black_box;

/// Length in bytes of a SHA-256 digest or HMAC-SHA256 tag.
pub const SHA256_LEN: usize = 32;

/// Binary magic header for SexOS OTA Trust manifests (`SXOT`).
pub const SXOT_MAGIC: [u8; 4] = *b"SXOT";

/// Supported `SXOT` wire format version.
pub const SXOT_VERSION: u16 = 1;

/// Maximum permitted byte length of an artifact name in an `SXOT` manifest.
pub const MAX_ARTIFACT_NAME_LEN: usize = 256;

/// Maximum permitted number of signatures attached to a single manifest or rotation.
pub const MAX_SIGNATURES: usize = 64;

/// Maximum permitted number of actions in a single root rotation payload.
pub const MAX_ROTATION_ACTIONS: usize = 64;

/// Domain separation prefix for `SXOT` v1 manifest signatures.
const MANIFEST_DOMAIN_SEP: &[u8] = b"SXOT-v1-manifest:";

/// Domain separation prefix for `SXOT` v1 root rotation signatures.
const ROTATION_DOMAIN_SEP: &[u8] = b"SXOT-v1-root-rotation:";

/// FIPS 180-4 SHA-256 initial hash values.
const SHA256_IV: [u32; 8] = [
    0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
    0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
];

/// FIPS 180-4 SHA-256 round constants.
const SHA256_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

/// Streaming FIPS 180-4 SHA-256 hasher.
#[derive(Debug, Clone)]
pub struct Sha256 {
    state: [u32; 8],
    buffer: [u8; 64],
    buf_len: usize,
    total_len: u64,
}

impl Sha256 {
    /// Creates a new SHA-256 hasher initialized to the NIST IV.
    pub const fn new() -> Self {
        Self {
            state: SHA256_IV,
            buffer: [0u8; 64],
            buf_len: 0,
            total_len: 0,
        }
    }

    /// Absorbs `data` into the SHA-256 state.
    pub fn update(&mut self, data: &[u8]) {
        self.total_len = self.total_len.wrapping_add(data.len() as u64);
        let mut offset = 0;

        if self.buf_len > 0 {
            let needed = 64 - self.buf_len;
            if data.len() < needed {
                self.buffer[self.buf_len..self.buf_len + data.len()].copy_from_slice(data);
                self.buf_len += data.len();
                return;
            }
            self.buffer[self.buf_len..64].copy_from_slice(&data[..needed]);
            let block = self.buffer;
            Self::compress(&mut self.state, &block);
            self.buf_len = 0;
            offset = needed;
        }

        while offset + 64 <= data.len() {
            let mut block = [0u8; 64];
            block.copy_from_slice(&data[offset..offset + 64]);
            Self::compress(&mut self.state, &block);
            offset += 64;
        }

        let rem = data.len() - offset;
        if rem > 0 {
            self.buffer[..rem].copy_from_slice(&data[offset..]);
            self.buf_len = rem;
        }
    }

    /// Finalizes the hash and returns the 32-byte digest.
    pub fn finalize(mut self) -> [u8; SHA256_LEN] {
        let bit_len = self.total_len.wrapping_mul(8);
        self.buffer[self.buf_len] = 0x80;
        self.buf_len += 1;

        if self.buf_len > 56 {
            for b in &mut self.buffer[self.buf_len..64] {
                *b = 0;
            }
            let block = self.buffer;
            Self::compress(&mut self.state, &block);
            self.buf_len = 0;
        }

        for b in &mut self.buffer[self.buf_len..56] {
            *b = 0;
        }
        self.buffer[56..64].copy_from_slice(&bit_len.to_be_bytes());
        let block = self.buffer;
        Self::compress(&mut self.state, &block);

        let mut out = [0u8; SHA256_LEN];
        for (i, word) in self.state.iter().enumerate() {
            out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
        }
        out
    }

    fn compress(state: &mut [u32; 8], block: &[u8; 64]) {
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

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;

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

        state[0] = state[0].wrapping_add(a);
        state[1] = state[1].wrapping_add(b);
        state[2] = state[2].wrapping_add(c);
        state[3] = state[3].wrapping_add(d);
        state[4] = state[4].wrapping_add(e);
        state[5] = state[5].wrapping_add(f);
        state[6] = state[6].wrapping_add(g);
        state[7] = state[7].wrapping_add(h);
    }
}

impl Default for Sha256 {
    fn default() -> Self {
        Self::new()
    }
}

/// Computes the FIPS 180-4 SHA-256 digest of `data`.
pub fn sha256(data: &[u8]) -> [u8; SHA256_LEN] {
    let mut hasher = Sha256::new();
    hasher.update(data);
    hasher.finalize()
}

/// Computes RFC 2104 HMAC-SHA256 over `data` using `key`.
pub fn hmac_sha256(key: &[u8], data: &[u8]) -> [u8; SHA256_LEN] {
    let mut key_block = [0u8; 64];
    if key.len() > 64 {
        let hashed = sha256(key);
        key_block[..SHA256_LEN].copy_from_slice(&hashed);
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
    inner.update(data);
    let inner_digest = inner.finalize();

    let mut outer = Sha256::new();
    outer.update(&opad);
    outer.update(&inner_digest);
    outer.finalize()
}

/// Constant-time 32-byte equality check.
pub fn ct_eq_32(a: &[u8; SHA256_LEN], b: &[u8; SHA256_LEN]) -> bool {
    let mut diff = 0u8;
    for i in 0..SHA256_LEN {
        diff |= black_box(a[i]) ^ black_box(b[i]);
    }
    black_box(diff) == 0
}

/// TUF role separation for signing keys.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
#[repr(u8)]
pub enum KeyRole {
    /// Root role: authorizes key additions, rotations, revocations, and threshold updates.
    Root = 0,
    /// Targets role: signs OTA release and Graft Store target manifests.
    Targets = 1,
    /// Timestamp role: signs freshness metadata and short-lived release heartbeats.
    Timestamp = 2,
}

impl KeyRole {
    /// Converts a wire byte into a `KeyRole`.
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Root),
            1 => Some(Self::Targets),
            2 => Some(Self::Timestamp),
            _ => None,
        }
    }

    /// Returns the wire representation of the role.
    pub const fn as_u8(self) -> u8 {
        self as u8
    }
}

/// A trusted signing key entry stored in a `TrustStore`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TrustedKey {
    pub key_id: u32,
    pub role: KeyRole,
    pub secret: [u8; SHA256_LEN],
    pub revoked: bool,
}

impl TrustedKey {
    /// Constructs a new active (non-revoked) trusted key.
    pub const fn new(key_id: u32, role: KeyRole, secret: [u8; SHA256_LEN]) -> Self {
        Self {
            key_id,
            role,
            secret,
            revoked: false,
        }
    }
}

/// A single key-tagged HMAC-SHA256 signature.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Signature {
    pub key_id: u32,
    pub mac: [u8; SHA256_LEN],
}

/// Errors produced by `SXOT` manifest decoding, verification, or key rotation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TufError {
    /// Threshold must be at least 1.
    InvalidThreshold,
    /// Attempted to register a key with an already-existing key ID.
    DuplicateKeyId(u32),
    /// Wire buffer is truncated or shorter than required.
    TruncatedWire,
    /// Trailing unparsed bytes present in wire buffer.
    TrailingBytes,
    /// Magic bytes did not match `SXOT`.
    InvalidMagic,
    /// Unsupported wire format version.
    UnsupportedVersion(u16),
    /// Non-zero reserved header byte.
    InvalidReservedByte(u8),
    /// Unknown role tag on wire.
    InvalidRole(u8),
    /// Artifact name exceeds `MAX_ARTIFACT_NAME_LEN` or is invalid UTF-8.
    InvalidArtifactName,
    /// Signature count exceeds `MAX_SIGNATURES`.
    TooManySignatures(usize),
    /// Rotation action count exceeds `MAX_ROTATION_ACTIONS`.
    TooManyActions(usize),
    /// Manifest or rotation has expired (`now_unix > expires_unix`).
    ManifestExpired { now_unix: u64, expires_unix: u64 },
    /// Anti-rollback violation (`manifest_version <= current_version`).
    RollbackDetected {
        manifest_version: u64,
        current_version: u64,
    },
    /// Same signer `key_id` appeared more than once in the signature list.
    DuplicateSigner(u32),
    /// Signature references a key ID not present in the trust store.
    UnknownKey(u32),
    /// Signature references a revoked key.
    RevokedKey(u32),
    /// Signature was produced by a key with the wrong role.
    WrongKeyRole {
        key_id: u32,
        expected: KeyRole,
        actual: KeyRole,
    },
    /// Cryptographic HMAC-SHA256 verification failed for this signer.
    InvalidSignature(u32),
    /// Fewer than the required M valid unique signatures were verified.
    InsufficientSignatures { valid: usize, required: usize },
}

/// Signed `SXOT` v1 OTA / Graft Store release manifest.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OtaManifest {
    pub role: KeyRole,
    pub version: u64,
    pub expires_unix: u64,
    pub target_version: u64,
    pub artifact_name: String,
    pub source_sha256: [u8; SHA256_LEN],
    pub target_sha256: [u8; SHA256_LEN],
    pub delta_sha256: [u8; SHA256_LEN],
    pub delta_size: u64,
    pub target_size: u64,
    pub signatures: Vec<Signature>,
}

/// Minimum `SXOT` v1 wire size:
/// 4 (magic) + 2 (ver) + 1 (role) + 1 (reserved) + 3*8 (versions/expiry)
/// + 3*32 (sha256s) + 2*8 (sizes) + 2 (name_len) + 2 (sig_count) = 148 bytes.
const SXOT_MIN_WIRE_LEN: usize = 4 + 2 + 1 + 1 + 24 + 96 + 16 + 2 + 2;

impl OtaManifest {
    /// Encodes the canonical unsigned payload (everything signed by each key).
    pub fn canonical_payload(&self) -> Result<Vec<u8>, TufError> {
        let name_bytes = self.artifact_name.as_bytes();
        if name_bytes.len() > MAX_ARTIFACT_NAME_LEN {
            return Err(TufError::InvalidArtifactName);
        }

        let mut out = Vec::with_capacity(SXOT_MIN_WIRE_LEN - 2 + name_bytes.len());
        out.extend_from_slice(&SXOT_MAGIC);
        out.extend_from_slice(&SXOT_VERSION.to_le_bytes());
        out.push(self.role.as_u8());
        out.push(0u8); // reserved
        out.extend_from_slice(&self.version.to_le_bytes());
        out.extend_from_slice(&self.expires_unix.to_le_bytes());
        out.extend_from_slice(&self.target_version.to_le_bytes());
        out.extend_from_slice(&self.source_sha256);
        out.extend_from_slice(&self.target_sha256);
        out.extend_from_slice(&self.delta_sha256);
        out.extend_from_slice(&self.delta_size.to_le_bytes());
        out.extend_from_slice(&self.target_size.to_le_bytes());
        out.extend_from_slice(&(name_bytes.len() as u16).to_le_bytes());
        out.extend_from_slice(name_bytes);
        Ok(out)
    }

    /// Computes the domain-separated signing input for this manifest.
    fn signing_input(&self) -> Result<Vec<u8>, TufError> {
        let payload = self.canonical_payload()?;
        let mut msg = Vec::with_capacity(MANIFEST_DOMAIN_SEP.len() + payload.len());
        msg.extend_from_slice(MANIFEST_DOMAIN_SEP);
        msg.extend_from_slice(&payload);
        Ok(msg)
    }

    /// Signs the manifest with `key` and appends the resulting signature.
    pub fn sign_with(&mut self, key: &TrustedKey) -> Result<(), TufError> {
        if self.signatures.len() >= MAX_SIGNATURES {
            return Err(TufError::TooManySignatures(self.signatures.len() + 1));
        }
        let msg = self.signing_input()?;
        let mac = hmac_sha256(&key.secret, &msg);
        self.signatures.push(Signature {
            key_id: key.key_id,
            mac,
        });
        Ok(())
    }

    /// Encodes the full manifest (canonical payload + signatures) to `SXOT` v1 wire bytes.
    pub fn encode(&self) -> Result<Vec<u8>, TufError> {
        if self.signatures.len() > MAX_SIGNATURES {
            return Err(TufError::TooManySignatures(self.signatures.len()));
        }
        let mut out = self.canonical_payload()?;
        out.extend_from_slice(&(self.signatures.len() as u16).to_le_bytes());
        for sig in &self.signatures {
            out.extend_from_slice(&sig.key_id.to_le_bytes());
            out.extend_from_slice(&sig.mac);
        }
        Ok(out)
    }

    /// Decodes an `SXOT` v1 manifest from wire bytes with strict bounds checks.
    pub fn decode(bytes: &[u8]) -> Result<Self, TufError> {
        if bytes.len() < SXOT_MIN_WIRE_LEN {
            return Err(TufError::TruncatedWire);
        }

        let mut cursor = 0usize;
        if bytes[0..4] != SXOT_MAGIC {
            return Err(TufError::InvalidMagic);
        }
        cursor += 4;

        let wire_version = read_u16_le(bytes, &mut cursor)?;
        if wire_version != SXOT_VERSION {
            return Err(TufError::UnsupportedVersion(wire_version));
        }

        let role_byte = read_u8(bytes, &mut cursor)?;
        let role = KeyRole::from_u8(role_byte).ok_or(TufError::InvalidRole(role_byte))?;

        let reserved = read_u8(bytes, &mut cursor)?;
        if reserved != 0 {
            return Err(TufError::InvalidReservedByte(reserved));
        }

        let version = read_u64_le(bytes, &mut cursor)?;
        let expires_unix = read_u64_le(bytes, &mut cursor)?;
        let target_version = read_u64_le(bytes, &mut cursor)?;
        let source_sha256 = read_hash32(bytes, &mut cursor)?;
        let target_sha256 = read_hash32(bytes, &mut cursor)?;
        let delta_sha256 = read_hash32(bytes, &mut cursor)?;
        let delta_size = read_u64_le(bytes, &mut cursor)?;
        let target_size = read_u64_le(bytes, &mut cursor)?;

        let name_len = read_u16_le(bytes, &mut cursor)? as usize;
        if name_len > MAX_ARTIFACT_NAME_LEN {
            return Err(TufError::InvalidArtifactName);
        }
        let name_end = cursor.checked_add(name_len).ok_or(TufError::TruncatedWire)?;
        if name_end > bytes.len() {
            return Err(TufError::TruncatedWire);
        }
        let artifact_name = core::str::from_utf8(&bytes[cursor..name_end])
            .map_err(|_| TufError::InvalidArtifactName)?;
        let artifact_name = String::from(artifact_name);
        cursor = name_end;

        let sig_count = read_u16_le(bytes, &mut cursor)? as usize;
        if sig_count > MAX_SIGNATURES {
            return Err(TufError::TooManySignatures(sig_count));
        }

        let sig_bytes = sig_count.checked_mul(4 + SHA256_LEN).ok_or(TufError::TruncatedWire)?;
        let expected_end = cursor.checked_add(sig_bytes).ok_or(TufError::TruncatedWire)?;
        if expected_end > bytes.len() {
            return Err(TufError::TruncatedWire);
        }

        let mut signatures = Vec::with_capacity(sig_count);
        for _ in 0..sig_count {
            let key_id = read_u32_le(bytes, &mut cursor)?;
            let mac = read_hash32(bytes, &mut cursor)?;
            signatures.push(Signature { key_id, mac });
        }

        if cursor != bytes.len() {
            return Err(TufError::TrailingBytes);
        }

        Ok(Self {
            role,
            version,
            expires_unix,
            target_version,
            artifact_name,
            source_sha256,
            target_sha256,
            delta_sha256,
            delta_size,
            target_size,
            signatures,
        })
    }
}

/// Key management operation authorized by a root-signed `RootRotation`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum KeyAction {
    /// Adds a new key or rotates the secret (and clears revoked state) of an existing key ID.
    AddOrRotate {
        key_id: u32,
        role: KeyRole,
        secret: [u8; SHA256_LEN],
    },
    /// Permanently revokes an existing key ID.
    Revoke { key_id: u32 },
    /// Updates the M-of-N threshold for a role.
    SetThreshold { role: KeyRole, threshold: u8 },
}

/// Root-signed key rotation and revocation bundle.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RootRotation {
    pub root_version: u64,
    pub expires_unix: u64,
    pub actions: Vec<KeyAction>,
    pub signatures: Vec<Signature>,
}

impl RootRotation {
    /// Encodes the canonical unsigned rotation payload for signing.
    pub fn canonical_payload(&self) -> Result<Vec<u8>, TufError> {
        if self.actions.len() > MAX_ROTATION_ACTIONS {
            return Err(TufError::TooManyActions(self.actions.len()));
        }
        let mut out = Vec::new();
        out.extend_from_slice(&SXOT_MAGIC);
        out.extend_from_slice(&SXOT_VERSION.to_le_bytes());
        out.extend_from_slice(&self.root_version.to_le_bytes());
        out.extend_from_slice(&self.expires_unix.to_le_bytes());
        out.extend_from_slice(&(self.actions.len() as u16).to_le_bytes());
        for action in &self.actions {
            match action {
                KeyAction::AddOrRotate {
                    key_id,
                    role,
                    secret,
                } => {
                    out.push(0x01);
                    out.extend_from_slice(&key_id.to_le_bytes());
                    out.push(role.as_u8());
                    out.extend_from_slice(secret);
                }
                KeyAction::Revoke { key_id } => {
                    out.push(0x02);
                    out.extend_from_slice(&key_id.to_le_bytes());
                }
                KeyAction::SetThreshold { role, threshold } => {
                    out.push(0x03);
                    out.push(role.as_u8());
                    out.push(*threshold);
                }
            }
        }
        Ok(out)
    }

    fn signing_input(&self) -> Result<Vec<u8>, TufError> {
        let payload = self.canonical_payload()?;
        let mut msg = Vec::with_capacity(ROTATION_DOMAIN_SEP.len() + payload.len());
        msg.extend_from_slice(ROTATION_DOMAIN_SEP);
        msg.extend_from_slice(&payload);
        Ok(msg)
    }

    /// Signs the root rotation payload with a root key and appends the signature.
    pub fn sign_with(&mut self, key: &TrustedKey) -> Result<(), TufError> {
        if self.signatures.len() >= MAX_SIGNATURES {
            return Err(TufError::TooManySignatures(self.signatures.len() + 1));
        }
        let msg = self.signing_input()?;
        let mac = hmac_sha256(&key.secret, &msg);
        self.signatures.push(Signature {
            key_id: key.key_id,
            mac,
        });
        Ok(())
    }
}

/// TUF-style role-separated M-of-N trust store with anti-rollback and root-signed rotation.
#[derive(Debug, Clone)]
pub struct TrustStore {
    root_version: u64,
    keys: Vec<TrustedKey>,
    root_threshold: u8,
    targets_threshold: u8,
    timestamp_threshold: u8,
}

impl TrustStore {
    /// Creates a new trust store with explicit M-of-N thresholds for each role.
    pub fn new(
        root_threshold: u8,
        targets_threshold: u8,
        timestamp_threshold: u8,
    ) -> Result<Self, TufError> {
        if root_threshold == 0 || targets_threshold == 0 || timestamp_threshold == 0 {
            return Err(TufError::InvalidThreshold);
        }
        Ok(Self {
            root_version: 0,
            keys: Vec::new(),
            root_threshold,
            targets_threshold,
            timestamp_threshold,
        })
    }

    /// Registers an initial trusted key during store provisioning.
    pub fn add_key(&mut self, key: TrustedKey) -> Result<(), TufError> {
        if self.keys.iter().any(|k| k.key_id == key.key_id) {
            return Err(TufError::DuplicateKeyId(key.key_id));
        }
        self.keys.push(key);
        Ok(())
    }

    /// Returns the configured M-of-N threshold for `role`.
    pub const fn threshold_for(&self, role: KeyRole) -> u8 {
        match role {
            KeyRole::Root => self.root_threshold,
            KeyRole::Targets => self.targets_threshold,
            KeyRole::Timestamp => self.timestamp_threshold,
        }
    }

    /// Returns the current monotonically increasing root metadata version.
    pub const fn root_version(&self) -> u64 {
        self.root_version
    }

    /// Returns `true` if `key_id` is known and marked revoked.
    pub fn is_revoked(&self, key_id: u32) -> bool {
        self.keys
            .iter()
            .find(|k| k.key_id == key_id)
            .map(|k| k.revoked)
            .unwrap_or(false)
    }

    /// Verifies M-of-N signatures over `signing_input` for `expected_role`.
    fn verify_signatures(
        &self,
        expected_role: KeyRole,
        signing_input: &[u8],
        signatures: &[Signature],
    ) -> Result<usize, TufError> {
        if signatures.len() > MAX_SIGNATURES {
            return Err(TufError::TooManySignatures(signatures.len()));
        }

        let required = self.threshold_for(expected_role) as usize;
        let mut seen_signers: Vec<u32> = Vec::with_capacity(signatures.len());
        let mut valid_count = 0usize;

        for sig in signatures {
            if seen_signers.contains(&sig.key_id) {
                return Err(TufError::DuplicateSigner(sig.key_id));
            }
            seen_signers.push(sig.key_id);

            let key = self
                .keys
                .iter()
                .find(|k| k.key_id == sig.key_id)
                .ok_or(TufError::UnknownKey(sig.key_id))?;

            if key.revoked {
                return Err(TufError::RevokedKey(sig.key_id));
            }
            if key.role != expected_role {
                return Err(TufError::WrongKeyRole {
                    key_id: sig.key_id,
                    expected: expected_role,
                    actual: key.role,
                });
            }

            let expected_mac = hmac_sha256(&key.secret, signing_input);
            if !ct_eq_32(&expected_mac, &sig.mac) {
                return Err(TufError::InvalidSignature(sig.key_id));
            }
            valid_count += 1;
        }

        if valid_count < required {
            return Err(TufError::InsufficientSignatures {
                valid: valid_count,
                required,
            });
        }
        Ok(valid_count)
    }

    /// Verifies an `OtaManifest` against expiration, anti-rollback, and M-of-N signatures.
    ///
    /// Returns the number of valid distinct signatures on success.
    pub fn verify_manifest(
        &self,
        manifest: &OtaManifest,
        current_version: u64,
        now_unix: u64,
    ) -> Result<usize, TufError> {
        if now_unix > manifest.expires_unix {
            return Err(TufError::ManifestExpired {
                now_unix,
                expires_unix: manifest.expires_unix,
            });
        }
        if manifest.version <= current_version {
            return Err(TufError::RollbackDetected {
                manifest_version: manifest.version,
                current_version,
            });
        }

        let signing_input = manifest.signing_input()?;
        self.verify_signatures(manifest.role, &signing_input, &manifest.signatures)
    }

    /// Decodes an `SXOT` v1 wire manifest and verifies it against the trust store.
    pub fn verify_manifest_wire(
        &self,
        wire: &[u8],
        current_version: u64,
        now_unix: u64,
    ) -> Result<OtaManifest, TufError> {
        let manifest = OtaManifest::decode(wire)?;
        let _valid = self.verify_manifest(&manifest, current_version, now_unix)?;
        Ok(manifest)
    }

    /// Applies a root-signed key rotation / revocation bundle atomically.
    pub fn apply_root_rotation(
        &mut self,
        rotation: &RootRotation,
        now_unix: u64,
    ) -> Result<(), TufError> {
        if now_unix > rotation.expires_unix {
            return Err(TufError::ManifestExpired {
                now_unix,
                expires_unix: rotation.expires_unix,
            });
        }
        if rotation.root_version <= self.root_version {
            return Err(TufError::RollbackDetected {
                manifest_version: rotation.root_version,
                current_version: self.root_version,
            });
        }

        let signing_input = rotation.signing_input()?;
        let _valid = self.verify_signatures(KeyRole::Root, &signing_input, &rotation.signatures)?;

        // Stage mutations on a cloned copy so any error leaves the TrustStore untouched.
        let mut next_keys = self.keys.clone();
        let mut next_root_t = self.root_threshold;
        let mut next_targets_t = self.targets_threshold;
        let mut next_timestamp_t = self.timestamp_threshold;

        for action in &rotation.actions {
            match action {
                KeyAction::AddOrRotate {
                    key_id,
                    role,
                    secret,
                } => {
                    if let Some(existing) = next_keys.iter_mut().find(|k| k.key_id == *key_id) {
                        existing.role = *role;
                        existing.secret = *secret;
                        existing.revoked = false;
                    } else {
                        next_keys.push(TrustedKey::new(*key_id, *role, *secret));
                    }
                }
                KeyAction::Revoke { key_id } => {
                    let existing = next_keys
                        .iter_mut()
                        .find(|k| k.key_id == *key_id)
                        .ok_or(TufError::UnknownKey(*key_id))?;
                    existing.revoked = true;
                }
                KeyAction::SetThreshold { role, threshold } => {
                    if *threshold == 0 {
                        return Err(TufError::InvalidThreshold);
                    }
                    match role {
                        KeyRole::Root => next_root_t = *threshold,
                        KeyRole::Targets => next_targets_t = *threshold,
                        KeyRole::Timestamp => next_timestamp_t = *threshold,
                    }
                }
            }
        }

        self.keys = next_keys;
        self.root_threshold = next_root_t;
        self.targets_threshold = next_targets_t;
        self.timestamp_threshold = next_timestamp_t;
        self.root_version = rotation.root_version;
        Ok(())
    }
}

fn read_u8(bytes: &[u8], cursor: &mut usize) -> Result<u8, TufError> {
    if *cursor >= bytes.len() {
        return Err(TufError::TruncatedWire);
    }
    let val = bytes[*cursor];
    *cursor += 1;
    Ok(val)
}

fn read_u16_le(bytes: &[u8], cursor: &mut usize) -> Result<u16, TufError> {
    let end = cursor.checked_add(2).ok_or(TufError::TruncatedWire)?;
    if end > bytes.len() {
        return Err(TufError::TruncatedWire);
    }
    let val = u16::from_le_bytes([bytes[*cursor], bytes[*cursor + 1]]);
    *cursor = end;
    Ok(val)
}

fn read_u32_le(bytes: &[u8], cursor: &mut usize) -> Result<u32, TufError> {
    let end = cursor.checked_add(4).ok_or(TufError::TruncatedWire)?;
    if end > bytes.len() {
        return Err(TufError::TruncatedWire);
    }
    let val = u32::from_le_bytes([
        bytes[*cursor],
        bytes[*cursor + 1],
        bytes[*cursor + 2],
        bytes[*cursor + 3],
    ]);
    *cursor = end;
    Ok(val)
}

fn read_u64_le(bytes: &[u8], cursor: &mut usize) -> Result<u64, TufError> {
    let end = cursor.checked_add(8).ok_or(TufError::TruncatedWire)?;
    if end > bytes.len() {
        return Err(TufError::TruncatedWire);
    }
    let val = u64::from_le_bytes([
        bytes[*cursor],
        bytes[*cursor + 1],
        bytes[*cursor + 2],
        bytes[*cursor + 3],
        bytes[*cursor + 4],
        bytes[*cursor + 5],
        bytes[*cursor + 6],
        bytes[*cursor + 7],
    ]);
    *cursor = end;
    Ok(val)
}

fn read_hash32(bytes: &[u8], cursor: &mut usize) -> Result<[u8; SHA256_LEN], TufError> {
    let end = cursor.checked_add(SHA256_LEN).ok_or(TufError::TruncatedWire)?;
    if end > bytes.len() {
        return Err(TufError::TruncatedWire);
    }
    let mut out = [0u8; SHA256_LEN];
    out.copy_from_slice(&bytes[*cursor..end]);
    *cursor = end;
    Ok(out)
}
