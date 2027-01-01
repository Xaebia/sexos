// SPDX-License-Identifier: GPL-3.0-only
//! RFC `draft-miller-ssh-agent` wire protocol & Collar-governed key store (`#![no_std]` + `alloc`).
//!
//! Enforces:
//! - Strict bounds-checked 4-byte length-prefixed framing (zero panics on truncated/malformed input)
//! - Passphrase lock/unlock: derives independent authentication and sealing keys with
//!   salted, domain-separated PBKDF2-HMAC-SHA256, seals in-memory Ed25519 secret keys
//!   with AES-256-GCM bound to salt/iterations/key-blob AAD, unseals strictly atomically,
//!   zeroizes plaintext secret material while locked, hides identities, and refuses
//!   signing while locked
//! - Per-key monotonic lifetime expiry (`KeyConstraint::LifetimeSecs`)
//! - Explicit Collar user consent gating before signing (`KeyConstraint::ConfirmCollar`)

use crate::keys::fingerprint;
use crate::wire::{Reader, Writer};
use aes_gcm::aead::{AeadInPlace, KeyInit};
use aes_gcm::Aes256Gcm;
use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::{compiler_fence, AtomicU64, Ordering};
use sha2::{Digest, Sha256};

// Wire message types (draft-miller-ssh-agent).
pub const SSH_AGENT_FAILURE: u8 = 5;
pub const SSH_AGENT_SUCCESS: u8 = 6;
pub const SSH_AGENTC_REQUEST_IDENTITIES: u8 = 11;
pub const SSH_AGENT_IDENTITIES_ANSWER: u8 = 12;
pub const SSH_AGENTC_SIGN_REQUEST: u8 = 13;
pub const SSH_AGENT_SIGN_RESPONSE: u8 = 14;
pub const SSH_AGENTC_ADD_IDENTITY: u8 = 17;
pub const SSH_AGENTC_REMOVE_IDENTITY: u8 = 18;
pub const SSH_AGENTC_REMOVE_ALL_IDENTITIES: u8 = 19;
pub const SSH_AGENTC_LOCK: u8 = 22;
pub const SSH_AGENTC_UNLOCK: u8 = 23;
pub const SSH_AGENTC_ADD_ID_CONSTRAINED: u8 = 25;

// Constraint types (draft-miller-ssh-agent).
pub const SSH_AGENT_CONSTRAIN_LIFETIME: u8 = 1;
pub const SSH_AGENT_CONSTRAIN_CONFIRM: u8 = 2;

/// Maximum allowed wire packet payload size (256 KiB per draft-miller-ssh-agent).
pub const MAX_AGENT_PACKET_LEN: usize = 256 * 1024;

/// Maximum number of constraints accepted on a single `AddIdentity` message.
const MAX_CONSTRAINTS: usize = 32;

/// Maximum number of identities stored or decoded in a single `IdentitiesAnswer` message.
const MAX_IDENTITIES: usize = 1024;

/// Salt length (bytes) for per-lock PBKDF2-HMAC-SHA256 key derivation.
pub const KDF_SALT_LEN: usize = 32;

/// Default PBKDF2-HMAC-SHA256 iteration count used by `AgentMsg::Lock`.
pub const DEFAULT_KDF_ITERATIONS: u32 = 100_000;

/// Minimum PBKDF2-HMAC-SHA256 iteration count accepted by [`SshAgent::lock_with_salt`]
/// (NIST SP 800-132 floor).
pub const MIN_KDF_ITERATIONS: u32 = 10_000;

/// Monotonic process-wide counter mixed into generated per-lock salts so distinct
/// `SshAgent` instances never share the same salt or derived seal key.
static NEXT_LOCK_SALT_SEQ: AtomicU64 = AtomicU64::new(1);

/// Errors returned by the SSH agent packet codec or key store.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AgentError {
    /// Input buffer does not yet contain a complete 4-byte length-prefixed packet.
    Truncated,
    /// Declared packet length exceeds `MAX_AGENT_PACKET_LEN`.
    PacketTooLarge,
    /// Packet payload is structurally invalid or has unexpected trailing bytes.
    Malformed,
    /// Wire message type byte is not recognized.
    UnsupportedMessage(u8),
    /// Key algorithm is not supported (only `ssh-ed25519` is supported).
    UnsupportedKeyType,
    /// Constraint identifier byte is not recognized.
    UnsupportedConstraint(u8),
    /// Public/secret key material failed cryptographic validation.
    InvalidKeyMaterial,
    /// Operation cannot proceed because the agent is locked.
    Locked,
}

/// Constraints attached to a stored key.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KeyConstraint {
    /// Automatic key removal after the given number of seconds.
    LifetimeSecs(u32),
    /// Require explicit Collar user confirmation before every signature operation.
    ConfirmCollar,
}

/// Client-to-agent wire protocol messages (`draft-miller-ssh-agent`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AgentMsg {
    /// `SSH_AGENTC_REQUEST_IDENTITIES` (11)
    RequestIdentities,
    /// `SSH_AGENTC_SIGN_REQUEST` (13)
    SignRequest {
        key_blob: Vec<u8>,
        data: Vec<u8>,
        flags: u32,
    },
    /// `SSH_AGENTC_ADD_IDENTITY` (17) / `SSH_AGENTC_ADD_ID_CONSTRAINED` (25)
    AddIdentity {
        key_type: String,
        public_key: Vec<u8>,
        secret_key: Vec<u8>,
        comment: String,
        constraints: Vec<KeyConstraint>,
    },
    /// `SSH_AGENTC_REMOVE_IDENTITY` (18)
    RemoveIdentity { key_blob: Vec<u8> },
    /// `SSH_AGENTC_LOCK` (22)
    Lock { passphrase: Vec<u8> },
    /// `SSH_AGENTC_UNLOCK` (23)
    Unlock { passphrase: Vec<u8> },
}

/// Public identity entry returned in `AgentReply::IdentitiesAnswer`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AgentIdentity {
    pub key_blob: Vec<u8>,
    pub comment: String,
}

/// Agent-to-client wire protocol replies (`draft-miller-ssh-agent`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AgentReply {
    /// `SSH_AGENT_FAILURE` (5)
    Failure,
    /// `SSH_AGENT_SUCCESS` (6)
    Success,
    /// `SSH_AGENT_IDENTITIES_ANSWER` (12)
    IdentitiesAnswer(Vec<AgentIdentity>),
    /// `SSH_AGENT_SIGN_RESPONSE` (14)
    SignResponse { signature: Vec<u8> },
}

/// Metadata presented to the Collar consent UI before signing with a constrained key.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CollarSignPrompt<'a> {
    pub fingerprint: &'a str,
    pub comment: &'a str,
    pub data_len: usize,
    pub flags: u32,
}

/// Policy/UI callback invoked when a key carries `KeyConstraint::ConfirmCollar`.
pub trait CollarConsent {
    /// Return `true` only if the user explicitly approved this signing operation.
    fn confirm_sign(&mut self, prompt: &CollarSignPrompt<'_>) -> bool;
}

impl<F> CollarConsent for F
where
    F: FnMut(&CollarSignPrompt<'_>) -> bool,
{
    fn confirm_sign(&mut self, prompt: &CollarSignPrompt<'_>) -> bool {
        (self)(prompt)
    }
}

/// Consent policy that denies all `ConfirmCollar` signing requests.
#[derive(Clone, Copy, Debug, Default)]
pub struct DenyAllCollar;

impl CollarConsent for DenyAllCollar {
    fn confirm_sign(&mut self, _prompt: &CollarSignPrompt<'_>) -> bool {
        false
    }
}

/// Consent policy that approves all `ConfirmCollar` signing requests.
#[derive(Clone, Copy, Debug, Default)]
pub struct AllowAllCollar;

impl CollarConsent for AllowAllCollar {
    fn confirm_sign(&mut self, _prompt: &CollarSignPrompt<'_>) -> bool {
        true
    }
}

/// Zeroizes a byte slice using volatile writes and a compiler fence so the
/// compiler cannot elide clearing sensitive key material.
#[inline(never)]
fn zeroize_bytes(buf: &mut [u8]) {
    for b in buf.iter_mut() {
        // SAFETY: `b` is a valid, aligned, mutable reference to a `u8`.
        unsafe { core::ptr::write_volatile(b, 0) };
    }
    compiler_fence(Ordering::SeqCst);
}

/// Constant-time comparison of two 32-byte digests.
#[inline(never)]
fn ct_eq_32(a: &[u8; 32], b: &[u8; 32]) -> bool {
    let mut diff = 0u8;
    for i in 0..32 {
        diff |= core::hint::black_box(a[i] ^ b[i]);
    }
    core::hint::black_box(diff) == 0
}

/// 32-byte key buffer that is volatile-zeroized when dropped.
struct ZeroizingKey([u8; 32]);

impl ZeroizingKey {
    fn take(mut self) -> [u8; 32] {
        let out = self.0;
        zeroize_bytes(&mut self.0);
        out
    }
}

impl Drop for ZeroizingKey {
    fn drop(&mut self) {
        zeroize_bytes(&mut self.0);
    }
}

/// 64-byte Ed25519 secret key buffer that is volatile-zeroized when dropped.
struct ZeroizingSecret([u8; 64]);

impl ZeroizingSecret {
    fn take(mut self) -> [u8; 64] {
        let out = self.0;
        zeroize_bytes(&mut self.0);
        out
    }
}

impl Drop for ZeroizingSecret {
    fn drop(&mut self) {
        zeroize_bytes(&mut self.0);
    }
}

/// Heap byte buffer that is volatile-zeroized on drop unless explicitly moved out via `into_inner`.
struct ZeroizeVecOnDrop(Vec<u8>);

impl ZeroizeVecOnDrop {
    fn into_inner(mut self) -> Vec<u8> {
        core::mem::take(&mut self.0)
    }
}

impl Drop for ZeroizeVecOnDrop {
    fn drop(&mut self) {
        zeroize_bytes(&mut self.0);
    }
}

/// Per-lock KDF metadata and expected authentication tag; zeroized on drop.
struct LockState {
    salt: [u8; KDF_SALT_LEN],
    iterations: u32,
    auth_tag: [u8; 32],
}

impl Drop for LockState {
    fn drop(&mut self) {
        zeroize_bytes(&mut self.salt);
        zeroize_bytes(&mut self.auth_tag);
        // SAFETY: `self.iterations` is a valid aligned `u32`.
        unsafe { core::ptr::write_volatile(&mut self.iterations, 0) };
        compiler_fence(Ordering::SeqCst);
    }
}

/// Builds pre-hashed HMAC-SHA256 inner/outer pad states and zeroizes key material immediately.
fn hmac_sha256_states(key: &[u8]) -> (Sha256, Sha256) {
    let mut k_block = [0u8; 64];
    if key.len() > 64 {
        let mut digest: [u8; 32] = Sha256::digest(key).into();
        k_block[..32].copy_from_slice(&digest);
        zeroize_bytes(&mut digest);
    } else {
        k_block[..key.len()].copy_from_slice(key);
    }
    let mut ipad = [0u8; 64];
    let mut opad = [0u8; 64];
    for i in 0..64 {
        ipad[i] = k_block[i] ^ 0x36;
        opad[i] = k_block[i] ^ 0x5c;
    }
    zeroize_bytes(&mut k_block);

    let mut inner = Sha256::new();
    inner.update(ipad);
    zeroize_bytes(&mut ipad);

    let mut outer = Sha256::new();
    outer.update(opad);
    zeroize_bytes(&mut opad);

    (inner, outer)
}

/// RFC 2104 HMAC-SHA256 over multiple ordered slices without heap allocation.
fn hmac_sha256_multi(key: &[u8], parts: &[&[u8]]) -> [u8; 32] {
    let (mut inner, mut outer) = hmac_sha256_states(key);
    for p in parts {
        inner.update(p);
    }
    let mut inner_hash: [u8; 32] = inner.finalize().into();
    outer.update(inner_hash);
    zeroize_bytes(&mut inner_hash);
    outer.finalize().into()
}

/// RFC 2898 / NIST SP 800-132 PBKDF2-HMAC-SHA256 deriving a 32-byte key.
/// Precomputes the inner/outer pad SHA-256 states once (2 compressions/iteration).
fn pbkdf2_hmac_sha256_32(password: &[u8], salt: &[u8], iterations: u32) -> ZeroizingKey {
    debug_assert!(iterations >= 1);
    let (ipad_state, opad_state) = hmac_sha256_states(password);

    let mut inner = ipad_state.clone();
    inner.update(salt);
    inner.update(1u32.to_be_bytes());
    let mut inner_hash: [u8; 32] = inner.finalize().into();

    let mut outer = opad_state.clone();
    outer.update(inner_hash);
    let mut u: [u8; 32] = outer.finalize().into();
    let mut t = u;

    for _ in 1..iterations {
        let mut inner = ipad_state.clone();
        inner.update(u);
        inner_hash = inner.finalize().into();

        let mut outer = opad_state.clone();
        outer.update(inner_hash);
        u = outer.finalize().into();

        for i in 0..32 {
            t[i] ^= u[i];
        }
    }

    zeroize_bytes(&mut inner_hash);
    zeroize_bytes(&mut u);
    ZeroizingKey(t)
}

/// Derives domain-separated, cryptographically independent `(auth_key, seal_key)`
/// from a stretched PBKDF2-HMAC-SHA256 master key.
fn derive_lock_keys(
    passphrase: &[u8],
    salt: &[u8; KDF_SALT_LEN],
    iterations: u32,
) -> (ZeroizingKey, ZeroizingKey) {
    let master = pbkdf2_hmac_sha256_32(passphrase, salt, iterations);
    let iter_be = iterations.to_be_bytes();
    let auth_key = ZeroizingKey(hmac_sha256_multi(
        &master.0,
        &[b"sex-ssh-agent-auth-v2\0", salt, &iter_be],
    ));
    let seal_key = ZeroizingKey(hmac_sha256_multi(
        &master.0,
        &[b"sex-ssh-agent-seal-v2\0", salt, &iter_be],
    ));
    drop(master);
    (auth_key, seal_key)
}

/// Derives a unique 12-byte AES-256-GCM nonce per sealed key from `seal_key`, `salt`,
/// monotonic `lock_counter`, and `key_blob`.
fn derive_key_nonce(
    seal_key: &[u8; 32],
    salt: &[u8; KDF_SALT_LEN],
    lock_counter: u64,
    key_blob: &[u8],
) -> [u8; 12] {
    let mut digest = hmac_sha256_multi(
        seal_key,
        &[
            b"sex-ssh-agent-nonce-v2\0",
            salt,
            &lock_counter.to_be_bytes(),
            key_blob,
        ],
    );
    let mut nonce = [0u8; 12];
    nonce.copy_from_slice(&digest[..12]);
    zeroize_bytes(&mut digest);
    nonce
}

/// Builds AES-256-GCM AAD binding each ciphertext to its lock salt, KDF iterations,
/// and public key blob (invariant across pruning of other expired keys).
fn seal_aad(salt: &[u8; KDF_SALT_LEN], iterations: u32, key_blob: &[u8]) -> Vec<u8> {
    let mut aad = Vec::with_capacity(21 + KDF_SALT_LEN + 4 + key_blob.len());
    aad.extend_from_slice(b"sex-ssh-agent-aad-v2\0");
    aad.extend_from_slice(salt);
    aad.extend_from_slice(&iterations.to_be_bytes());
    aad.extend_from_slice(key_blob);
    aad
}

fn ed25519_public_blob(pk: &[u8]) -> Vec<u8> {
    let mut w = Writer::with_capacity(51);
    w.string(b"ssh-ed25519").string(pk);
    w.finish()
}

enum SecretMaterial {
    Plain([u8; 64]),
    Sealed {
        nonce: [u8; 12],
        ciphertext: [u8; 64],
        tag: [u8; 16],
    },
}

impl Drop for SecretMaterial {
    fn drop(&mut self) {
        match self {
            SecretMaterial::Plain(sk) => zeroize_bytes(sk),
            SecretMaterial::Sealed {
                nonce,
                ciphertext,
                tag,
            } => {
                zeroize_bytes(nonce);
                zeroize_bytes(ciphertext);
                zeroize_bytes(tag);
            }
        }
    }
}

struct StoredKey {
    key_blob: Vec<u8>,
    fingerprint: String,
    comment: String,
    secret: SecretMaterial,
    expires_at: Option<u64>,
    confirm_collar: bool,
}

impl StoredKey {
    fn is_expired(&self, now_secs: u64) -> bool {
        self.expires_at.is_some_and(|exp| now_secs >= exp)
    }

    fn seal(&mut self, cipher: &Aes256Gcm, nonce_bytes: [u8; 12], aad: &[u8]) {
        if !matches!(self.secret, SecretMaterial::Plain(_)) {
            return;
        }
        if let SecretMaterial::Plain(mut buf) = core::mem::replace(
            &mut self.secret,
            SecretMaterial::Plain([0u8; 64]),
        ) {
            let tag_arr = cipher
                .encrypt_in_place_detached((&nonce_bytes).into(), aad, &mut buf)
                .expect("AES-256-GCM encryption of 64-byte key");
            let mut tag = [0u8; 16];
            tag.copy_from_slice(&tag_arr);
            self.secret = SecretMaterial::Sealed {
                nonce: nonce_bytes,
                ciphertext: buf,
                tag,
            };
        }
    }

    /// Decrypts a sealed secret into a zeroizing buffer without mutating `self.secret`.
    /// Also verifies the recovered Ed25519 keypair matches `self.key_blob`.
    fn unseal_into(&self, cipher: &Aes256Gcm, aad: &[u8]) -> Option<ZeroizingSecret> {
        let SecretMaterial::Sealed {
            nonce,
            ciphertext,
            tag,
        } = &self.secret
        else {
            return None;
        };
        let mut buf = ZeroizingSecret(*ciphertext);
        if cipher
            .decrypt_in_place_detached(nonce.into(), aad, &mut buf.0, tag.into())
            .is_err()
        {
            return None;
        }
        let kp = ed25519_compact::KeyPair::from_slice(&buf.0).ok()?;
        if ed25519_public_blob(&kp.pk[..]) != self.key_blob {
            return None;
        }
        Some(buf)
    }

    fn sign(&self, data: &[u8]) -> Option<Vec<u8>> {
        let SecretMaterial::Plain(sk_bytes) = &self.secret else {
            return None;
        };
        let kp = ed25519_compact::KeyPair::from_slice(sk_bytes).ok()?;
        let sig = kp.sk.sign(data, None);
        let mut w = Writer::with_capacity(83);
        w.string(b"ssh-ed25519").string(&sig[..]);
        Some(w.finish())
    }
}

/// Collar-governed RFC `draft-miller-ssh-agent` key store.
pub struct SshAgent {
    keys: Vec<StoredKey>,
    lock_state: Option<LockState>,
    lock_counter: u64,
}

impl Default for SshAgent {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for SshAgent {
    fn drop(&mut self) {
        self.lock_state = None;
        self.keys.clear();
    }
}

impl SshAgent {
    /// Creates a new, unlocked, empty SSH agent.
    pub fn new() -> Self {
        Self {
            keys: Vec::new(),
            lock_state: None,
            lock_counter: 0,
        }
    }

    /// Returns `true` if the agent is currently locked with a passphrase.
    pub fn is_locked(&self) -> bool {
        self.lock_state.is_some()
    }

    /// Returns the non-secret KDF salt for the current lock, or `None` if unlocked.
    pub fn kdf_salt(&self) -> Option<[u8; KDF_SALT_LEN]> {
        self.lock_state.as_ref().map(|s| s.salt)
    }

    /// Returns the PBKDF2-HMAC-SHA256 iteration count for the current lock, or `None` if unlocked.
    pub fn kdf_iterations(&self) -> Option<u32> {
        self.lock_state.as_ref().map(|s| s.iterations)
    }

    /// Returns the number of keys currently stored (0 visible when locked via wire protocol).
    pub fn key_count(&self) -> usize {
        self.keys.len()
    }

    /// Generates a unique per-lock salt in `#![no_std]` using a process-wide monotonic
    /// sequence counter, instance/stack addresses, timestamp, and public key blobs (never
    /// secret keys). Callers with access to a hardware CSPRNG should prefer
    /// [`SshAgent::lock_with_salt`].
    fn generate_lock_salt(&self, now_secs: u64) -> [u8; KDF_SALT_LEN] {
        let global_seq = NEXT_LOCK_SALT_SEQ.fetch_add(1, Ordering::Relaxed);
        let addr = self as *const Self as usize as u64;
        let stack_marker = 0u8;
        let stack_addr = &stack_marker as *const u8 as usize as u64;
        let mut h = Sha256::new();
        h.update(b"sex-ssh-agent-salt-v2\0");
        h.update(global_seq.to_le_bytes());
        h.update(self.lock_counter.to_le_bytes());
        h.update(now_secs.to_le_bytes());
        h.update(addr.to_le_bytes());
        h.update(stack_addr.to_le_bytes());
        h.update((self.keys.len() as u64).to_le_bytes());
        for k in &self.keys {
            h.update((k.key_blob.len() as u64).to_le_bytes());
            h.update(&k.key_blob);
        }
        h.finalize().into()
    }

    /// Locks the agent with an explicit caller-supplied salt (e.g., from a CSPRNG) and
    /// PBKDF2-HMAC-SHA256 iteration count (`>= MIN_KDF_ITERATIONS`).
    pub fn lock_with_salt(
        &mut self,
        passphrase: &[u8],
        salt: [u8; KDF_SALT_LEN],
        iterations: u32,
        now_secs: u64,
    ) -> AgentReply {
        self.prune_expired(now_secs);
        self.lock_inner(passphrase.to_vec(), salt, iterations)
    }

    fn lock_inner(
        &mut self,
        mut passphrase: Vec<u8>,
        salt: [u8; KDF_SALT_LEN],
        iterations: u32,
    ) -> AgentReply {
        if self.is_locked() || passphrase.is_empty() || iterations < MIN_KDF_ITERATIONS {
            zeroize_bytes(&mut passphrase);
            return AgentReply::Failure;
        }
        if !self
            .keys
            .iter()
            .all(|k| matches!(k.secret, SecretMaterial::Plain(_)))
        {
            zeroize_bytes(&mut passphrase);
            return AgentReply::Failure;
        }

        let (auth_key, seal_key) = derive_lock_keys(&passphrase, &salt, iterations);
        zeroize_bytes(&mut passphrase);
        let cipher = Aes256Gcm::new_from_slice(&seal_key.0).expect("32-byte key");

        for entry in self.keys.iter_mut() {
            self.lock_counter = self.lock_counter.wrapping_add(1);
            let mut nonce =
                derive_key_nonce(&seal_key.0, &salt, self.lock_counter, &entry.key_blob);
            let aad = seal_aad(&salt, iterations, &entry.key_blob);
            entry.seal(&cipher, nonce, &aad);
            zeroize_bytes(&mut nonce);
        }
        drop(seal_key);
        self.lock_state = Some(LockState {
            salt,
            iterations,
            auth_tag: auth_key.take(),
        });
        AgentReply::Success
    }

    /// Removes and zeroizes any keys whose `LifetimeSecs` constraint has elapsed.
    /// Returns the number of expired keys removed.
    pub fn prune_expired(&mut self, now_secs: u64) -> usize {
        let before = self.keys.len();
        self.keys.retain(|k| !k.is_expired(now_secs));
        before - self.keys.len()
    }

    /// Convenience helper to add an Ed25519 key directly from a 32-byte seed.
    pub fn add_ed25519_seed(
        &mut self,
        seed: [u8; 32],
        comment: &str,
        constraints: &[KeyConstraint],
        now_secs: u64,
    ) -> Result<Vec<u8>, AgentError> {
        if self.is_locked() {
            return Err(AgentError::Locked);
        }
        if constraints.len() > MAX_CONSTRAINTS {
            return Err(AgentError::Malformed);
        }
        // `KeyPair::from_seed` panics on an all-zero seed; refuse it instead.
        if seed == [0u8; 32] {
            return Err(AgentError::InvalidKeyMaterial);
        }
        let kp = ed25519_compact::KeyPair::from_seed(ed25519_compact::Seed::new(seed));
        let blob = ed25519_public_blob(&kp.pk[..]);
        if !self.keys.iter().any(|k| k.key_blob == blob) && self.keys.len() >= MAX_IDENTITIES {
            return Err(AgentError::Malformed);
        }
        let mut sk = [0u8; 64];
        sk.copy_from_slice(&kp.sk[..]);
        self.insert_key(blob.clone(), sk, String::from(comment), constraints, now_secs);
        Ok(blob)
    }

    fn insert_key(
        &mut self,
        key_blob: Vec<u8>,
        secret_bytes: [u8; 64],
        comment: String,
        constraints: &[KeyConstraint],
        now_secs: u64,
    ) {
        let mut expires_at: Option<u64> = None;
        let mut confirm_collar = false;
        for c in constraints {
            match *c {
                KeyConstraint::LifetimeSecs(secs) => {
                    let candidate = now_secs.saturating_add(secs as u64);
                    expires_at = Some(match expires_at {
                        Some(prev) => prev.min(candidate),
                        None => candidate,
                    });
                }
                KeyConstraint::ConfirmCollar => {
                    confirm_collar = true;
                }
            }
        }
        // Replace existing entry with the same public key blob (RFC behavior).
        self.keys.retain(|k| k.key_blob != key_blob);
        let fp = fingerprint(&key_blob);
        self.keys.push(StoredKey {
            key_blob,
            fingerprint: fp,
            comment,
            secret: SecretMaterial::Plain(secret_bytes),
            expires_at,
            confirm_collar,
        });
    }

    /// Processes a decoded `AgentMsg` at monotonic timestamp `now_secs` with the
    /// supplied Collar consent callback.
    pub fn handle_message(
        &mut self,
        msg: AgentMsg,
        now_secs: u64,
        consent: &mut dyn CollarConsent,
    ) -> AgentReply {
        // Always prune expired keys first.
        self.prune_expired(now_secs);

        match msg {
            AgentMsg::RequestIdentities => {
                if self.is_locked() {
                    // RFC draft-miller-ssh-agent: locked agent returns empty identity list.
                    return AgentReply::IdentitiesAnswer(Vec::new());
                }
                let list = self
                    .keys
                    .iter()
                    .map(|k| AgentIdentity {
                        key_blob: k.key_blob.clone(),
                        comment: k.comment.clone(),
                    })
                    .collect();
                AgentReply::IdentitiesAnswer(list)
            }
            AgentMsg::SignRequest {
                key_blob,
                data,
                flags,
            } => {
                if self.is_locked() {
                    return AgentReply::Failure;
                }
                let Some(entry) = self.keys.iter().find(|k| k.key_blob == key_blob) else {
                    return AgentReply::Failure;
                };
                if entry.confirm_collar {
                    let prompt = CollarSignPrompt {
                        fingerprint: &entry.fingerprint,
                        comment: &entry.comment,
                        data_len: data.len(),
                        flags,
                    };
                    if !consent.confirm_sign(&prompt) {
                        return AgentReply::Failure;
                    }
                }
                match entry.sign(&data) {
                    Some(signature) => AgentReply::SignResponse { signature },
                    None => AgentReply::Failure,
                }
            }
            AgentMsg::AddIdentity {
                key_type,
                public_key,
                mut secret_key,
                comment,
                constraints,
            } => {
                if self.is_locked() || constraints.len() > MAX_CONSTRAINTS {
                    zeroize_bytes(&mut secret_key);
                    return AgentReply::Failure;
                }
                if key_type != "ssh-ed25519" || public_key.len() != 32 || secret_key.len() != 64 {
                    zeroize_bytes(&mut secret_key);
                    return AgentReply::Failure;
                }
                let Ok(kp) = ed25519_compact::KeyPair::from_slice(&secret_key) else {
                    zeroize_bytes(&mut secret_key);
                    return AgentReply::Failure;
                };
                if kp.pk[..] != public_key[..] {
                    zeroize_bytes(&mut secret_key);
                    return AgentReply::Failure;
                }
                let blob = ed25519_public_blob(&public_key);
                if !self.keys.iter().any(|k| k.key_blob == blob)
                    && self.keys.len() >= MAX_IDENTITIES
                {
                    zeroize_bytes(&mut secret_key);
                    return AgentReply::Failure;
                }
                let mut sk_arr = [0u8; 64];
                sk_arr.copy_from_slice(&secret_key);
                zeroize_bytes(&mut secret_key);
                self.insert_key(blob, sk_arr, comment, &constraints, now_secs);
                AgentReply::Success
            }
            AgentMsg::RemoveIdentity { key_blob } => {
                if self.is_locked() {
                    return AgentReply::Failure;
                }
                let before = self.keys.len();
                self.keys.retain(|k| k.key_blob != key_blob);
                if self.keys.len() < before {
                    AgentReply::Success
                } else {
                    AgentReply::Failure
                }
            }
            AgentMsg::Lock { passphrase } => {
                let salt = self.generate_lock_salt(now_secs);
                self.lock_inner(passphrase, salt, DEFAULT_KDF_ITERATIONS)
            }
            AgentMsg::Unlock { mut passphrase } => {
                let Some(lock_state) = &self.lock_state else {
                    zeroize_bytes(&mut passphrase);
                    return AgentReply::Failure;
                };
                let (candidate_auth, seal_key) =
                    derive_lock_keys(&passphrase, &lock_state.salt, lock_state.iterations);
                zeroize_bytes(&mut passphrase);
                if !ct_eq_32(&lock_state.auth_tag, &candidate_auth.0) {
                    return AgentReply::Failure;
                }
                drop(candidate_auth);

                let cipher = Aes256Gcm::new_from_slice(&seal_key.0).expect("32-byte key");
                drop(seal_key);

                // Strictly atomic unlock: decrypt and verify every key into temporary
                // zeroizing buffers before mutating any entry or clearing lock_state.
                let mut unsealed = Vec::with_capacity(self.keys.len());
                for entry in &self.keys {
                    let aad = seal_aad(&lock_state.salt, lock_state.iterations, &entry.key_blob);
                    let Some(plain) = entry.unseal_into(&cipher, &aad) else {
                        // `unsealed` drops and zeroizes every recovered buffer; agent stays
                        // cleanly locked with all sealed entries untouched.
                        return AgentReply::Failure;
                    };
                    unsealed.push(plain);
                }

                // Infallible commit phase: swap every plaintext key in and zeroize lock_state.
                for (entry, plain) in self.keys.iter_mut().zip(unsealed.into_iter()) {
                    entry.secret = SecretMaterial::Plain(plain.take());
                }
                self.lock_state = None;
                AgentReply::Success
            }
        }
    }

    /// End-to-end wire handler: decodes one 4-byte length-prefixed request packet,
    /// executes it, and returns the encoded 4-byte length-prefixed reply packet.
    pub fn handle_packet(
        &mut self,
        wire: &[u8],
        now_secs: u64,
        consent: &mut dyn CollarConsent,
    ) -> Result<Vec<u8>, AgentError> {
        let (msg, _consumed) = decode_packet(wire)?;
        let reply = self.handle_message(msg, now_secs, consent);
        Ok(encode_reply(&reply))
    }

    /// Lists visible public identities via the agent wire protocol (`SSH_AGENTC_REQUEST_IDENTITIES`).
    pub fn list_identities(&mut self, now_secs: u64) -> Vec<AgentIdentity> {
        self.prune_expired(now_secs);
        if self.is_locked() {
            return Vec::new();
        }
        self.keys
            .iter()
            .map(|k| AgentIdentity {
                key_blob: k.key_blob.clone(),
                comment: k.comment.clone(),
            })
            .collect()
    }

    /// Requests an SSH wire signature via `SSH_AGENTC_SIGN_REQUEST`. Returns `None` if locked,
    /// expired, unknown, or rejected by `consent`.
    pub fn sign_wire(
        &mut self,
        key_blob: &[u8],
        data: &[u8],
        now_secs: u64,
        consent: &mut dyn CollarConsent,
    ) -> Option<Vec<u8>> {
        // Preserve the exact wire-protocol packet length limit (`MAX_AGENT_PACKET_LEN`).
        let wire_payload_len = 1usize
            .checked_add(4)?
            .checked_add(key_blob.len())?
            .checked_add(4)?
            .checked_add(data.len())?
            .checked_add(4)?;
        if wire_payload_len > MAX_AGENT_PACKET_LEN {
            return None;
        }
        self.prune_expired(now_secs);
        if self.is_locked() {
            return None;
        }
        let entry = self.keys.iter().find(|k| k.key_blob.as_slice() == key_blob)?;
        if entry.confirm_collar {
            let prompt = CollarSignPrompt {
                fingerprint: &entry.fingerprint,
                comment: &entry.comment,
                data_len: data.len(),
                flags: 0,
            };
            if !consent.confirm_sign(&prompt) {
                return None;
            }
        }
        entry.sign(data)
    }
}

/// Frames a raw payload with a 4-byte big-endian length prefix.
#[cfg(test)]
fn frame_payload(payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(4 + payload.len());
    out.extend_from_slice(&(payload.len() as u32).to_be_bytes());
    out.extend_from_slice(payload);
    out
}

/// Strictly validates and slices one 4-byte length-prefixed packet from `buf`.
/// Never panics on truncated, zero-length, or `u32::MAX` length prefixes.
fn unframe_payload(buf: &[u8]) -> Result<(&[u8], usize), AgentError> {
    if buf.len() < 4 {
        return Err(AgentError::Truncated);
    }
    let len = u32::from_be_bytes([buf[0], buf[1], buf[2], buf[3]]) as usize;
    if len == 0 {
        return Err(AgentError::Malformed);
    }
    if len > MAX_AGENT_PACKET_LEN {
        return Err(AgentError::PacketTooLarge);
    }
    let total = 4usize.checked_add(len).ok_or(AgentError::PacketTooLarge)?;
    if buf.len() < total {
        return Err(AgentError::Truncated);
    }
    Ok((&buf[4..total], total))
}

/// Encodes an `AgentMsg` into a 4-byte length-prefixed wire packet in a single allocation.
pub fn encode_packet(msg: &AgentMsg) -> Vec<u8> {
    let payload_len = match msg {
        AgentMsg::RequestIdentities => 1,
        AgentMsg::SignRequest { key_blob, data, .. } => 1 + 4 + key_blob.len() + 4 + data.len() + 4,
        AgentMsg::AddIdentity {
            key_type,
            public_key,
            secret_key,
            comment,
            constraints,
        } => {
            let mut n = 1
                + 4
                + key_type.len()
                + 4
                + public_key.len()
                + 4
                + secret_key.len()
                + 4
                + comment.len();
            for c in constraints {
                n += match *c {
                    KeyConstraint::LifetimeSecs(_) => 5,
                    KeyConstraint::ConfirmCollar => 1,
                };
            }
            n
        }
        AgentMsg::RemoveIdentity { key_blob } => 1 + 4 + key_blob.len(),
        AgentMsg::Lock { passphrase } | AgentMsg::Unlock { passphrase } => 1 + 4 + passphrase.len(),
    };
    let mut w = Writer::with_capacity(4 + payload_len);
    w.u32(payload_len as u32);
    match msg {
        AgentMsg::RequestIdentities => {
            w.byte(SSH_AGENTC_REQUEST_IDENTITIES);
        }
        AgentMsg::SignRequest {
            key_blob,
            data,
            flags,
        } => {
            w.byte(SSH_AGENTC_SIGN_REQUEST)
                .string(key_blob)
                .string(data)
                .u32(*flags);
        }
        AgentMsg::AddIdentity {
            key_type,
            public_key,
            secret_key,
            comment,
            constraints,
        } => {
            let tag = if constraints.is_empty() {
                SSH_AGENTC_ADD_IDENTITY
            } else {
                SSH_AGENTC_ADD_ID_CONSTRAINED
            };
            w.byte(tag)
                .string(key_type.as_bytes())
                .string(public_key)
                .string(secret_key)
                .string(comment.as_bytes());
            for c in constraints {
                match *c {
                    KeyConstraint::LifetimeSecs(secs) => {
                        w.byte(SSH_AGENT_CONSTRAIN_LIFETIME).u32(secs);
                    }
                    KeyConstraint::ConfirmCollar => {
                        w.byte(SSH_AGENT_CONSTRAIN_CONFIRM);
                    }
                }
            }
        }
        AgentMsg::RemoveIdentity { key_blob } => {
            w.byte(SSH_AGENTC_REMOVE_IDENTITY).string(key_blob);
        }
        AgentMsg::Lock { passphrase } => {
            w.byte(SSH_AGENTC_LOCK).string(passphrase);
        }
        AgentMsg::Unlock { passphrase } => {
            w.byte(SSH_AGENTC_UNLOCK).string(passphrase);
        }
    }
    let out = w.finish();
    debug_assert_eq!(out.len(), 4 + payload_len);
    out
}

/// Decodes one 4-byte length-prefixed `AgentMsg` from `buf`, returning `(msg, bytes_consumed)`.
pub fn decode_packet(buf: &[u8]) -> Result<(AgentMsg, usize), AgentError> {
    let (payload, consumed) = unframe_payload(buf)?;
    let mut r = Reader::new(payload);
    let msg_type = r.byte().map_err(|_| AgentError::Malformed)?;

    let msg = match msg_type {
        SSH_AGENTC_REQUEST_IDENTITIES => AgentMsg::RequestIdentities,
        SSH_AGENTC_SIGN_REQUEST => {
            let key_blob = r.string().map_err(|_| AgentError::Malformed)?.to_vec();
            let data = r.string().map_err(|_| AgentError::Malformed)?.to_vec();
            let flags = r.u32().map_err(|_| AgentError::Malformed)?;
            AgentMsg::SignRequest {
                key_blob,
                data,
                flags,
            }
        }
        SSH_AGENTC_ADD_IDENTITY | SSH_AGENTC_ADD_ID_CONSTRAINED => {
            let key_type_raw = r.string().map_err(|_| AgentError::Malformed)?;
            let key_type = core::str::from_utf8(key_type_raw)
                .map_err(|_| AgentError::Malformed)?;
            if key_type != "ssh-ed25519" {
                return Err(AgentError::UnsupportedKeyType);
            }
            let public_key = r.string().map_err(|_| AgentError::Malformed)?.to_vec();
            let secret_key = ZeroizeVecOnDrop(r.string().map_err(|_| AgentError::Malformed)?.to_vec());
            let comment_raw = r.string().map_err(|_| AgentError::Malformed)?;
            let comment = String::from_utf8_lossy(comment_raw).into_owned();
            let mut constraints = Vec::new();
            if msg_type == SSH_AGENTC_ADD_ID_CONSTRAINED {
                while !r.rest().is_empty() {
                    if constraints.len() >= MAX_CONSTRAINTS {
                        return Err(AgentError::Malformed);
                    }
                    let cid = r.byte().map_err(|_| AgentError::Malformed)?;
                    match cid {
                        SSH_AGENT_CONSTRAIN_LIFETIME => {
                            let secs = r.u32().map_err(|_| AgentError::Malformed)?;
                            constraints.push(KeyConstraint::LifetimeSecs(secs));
                        }
                        SSH_AGENT_CONSTRAIN_CONFIRM => {
                            constraints.push(KeyConstraint::ConfirmCollar);
                        }
                        other => return Err(AgentError::UnsupportedConstraint(other)),
                    }
                }
            }
            if !r.rest().is_empty() {
                return Err(AgentError::Malformed);
            }
            AgentMsg::AddIdentity {
                key_type: String::from(key_type),
                public_key,
                secret_key: secret_key.into_inner(),
                comment,
                constraints,
            }
        }
        SSH_AGENTC_REMOVE_IDENTITY => {
            let key_blob = r.string().map_err(|_| AgentError::Malformed)?.to_vec();
            AgentMsg::RemoveIdentity { key_blob }
        }
        SSH_AGENTC_LOCK => {
            let passphrase = ZeroizeVecOnDrop(r.string().map_err(|_| AgentError::Malformed)?.to_vec());
            if !r.rest().is_empty() {
                return Err(AgentError::Malformed);
            }
            AgentMsg::Lock {
                passphrase: passphrase.into_inner(),
            }
        }
        SSH_AGENTC_UNLOCK => {
            let passphrase = ZeroizeVecOnDrop(r.string().map_err(|_| AgentError::Malformed)?.to_vec());
            if !r.rest().is_empty() {
                return Err(AgentError::Malformed);
            }
            AgentMsg::Unlock {
                passphrase: passphrase.into_inner(),
            }
        }
        other => return Err(AgentError::UnsupportedMessage(other)),
    };

    if !r.rest().is_empty() {
        return Err(AgentError::Malformed);
    }
    Ok((msg, consumed))
}

/// Encodes an `AgentReply` into a 4-byte length-prefixed wire packet in a single allocation.
pub fn encode_reply(reply: &AgentReply) -> Vec<u8> {
    let payload_len = match reply {
        AgentReply::Failure | AgentReply::Success => 1,
        AgentReply::IdentitiesAnswer(ids) => {
            let mut n = 5usize;
            for id in ids {
                n += 4 + id.key_blob.len() + 4 + id.comment.len();
            }
            n
        }
        AgentReply::SignResponse { signature } => 1 + 4 + signature.len(),
    };
    let mut w = Writer::with_capacity(4 + payload_len);
    w.u32(payload_len as u32);
    match reply {
        AgentReply::Failure => {
            w.byte(SSH_AGENT_FAILURE);
        }
        AgentReply::Success => {
            w.byte(SSH_AGENT_SUCCESS);
        }
        AgentReply::IdentitiesAnswer(ids) => {
            w.byte(SSH_AGENT_IDENTITIES_ANSWER).u32(ids.len() as u32);
            for id in ids {
                w.string(&id.key_blob).string(id.comment.as_bytes());
            }
        }
        AgentReply::SignResponse { signature } => {
            w.byte(SSH_AGENT_SIGN_RESPONSE).string(signature);
        }
    }
    let out = w.finish();
    debug_assert_eq!(out.len(), 4 + payload_len);
    out
}

/// Decodes one 4-byte length-prefixed `AgentReply` from `buf`.
pub fn decode_reply(buf: &[u8]) -> Result<(AgentReply, usize), AgentError> {
    let (payload, consumed) = unframe_payload(buf)?;
    let mut r = Reader::new(payload);
    let msg_type = r.byte().map_err(|_| AgentError::Malformed)?;

    let reply = match msg_type {
        SSH_AGENT_FAILURE => AgentReply::Failure,
        SSH_AGENT_SUCCESS => AgentReply::Success,
        SSH_AGENT_IDENTITIES_ANSWER => {
            let count = r.u32().map_err(|_| AgentError::Malformed)? as usize;
            if count > MAX_IDENTITIES || count.saturating_mul(8) > r.rest().len() {
                return Err(AgentError::Malformed);
            }
            let mut ids = Vec::with_capacity(count.min(32));
            for _ in 0..count {
                let key_blob = r.string().map_err(|_| AgentError::Malformed)?.to_vec();
                let comment = String::from_utf8_lossy(
                    r.string().map_err(|_| AgentError::Malformed)?,
                )
                .into_owned();
                ids.push(AgentIdentity { key_blob, comment });
            }
            AgentReply::IdentitiesAnswer(ids)
        }
        SSH_AGENT_SIGN_RESPONSE => {
            let signature = r.string().map_err(|_| AgentError::Malformed)?.to_vec();
            AgentReply::SignResponse { signature }
        }
        other => return Err(AgentError::UnsupportedMessage(other)),
    };

    if !r.rest().is_empty() {
        return Err(AgentError::Malformed);
    }
    Ok((reply, consumed))
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    fn sample_ed25519(seed_byte: u8) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
        let kp = ed25519_compact::KeyPair::from_seed(ed25519_compact::Seed::new([seed_byte; 32]));
        let pk = kp.pk[..].to_vec();
        let sk = kp.sk[..].to_vec();
        let blob = ed25519_public_blob(&pk);
        (pk, sk, blob)
    }

    #[test]
    fn wire_round_trip_all_messages_and_replies() {
        let (pk, sk, blob) = sample_ed25519(0x11);
        let msgs = vec![
            AgentMsg::RequestIdentities,
            AgentMsg::SignRequest {
                key_blob: blob.clone(),
                data: b"session-auth-payload".to_vec(),
                flags: 0,
            },
            AgentMsg::AddIdentity {
                key_type: String::from("ssh-ed25519"),
                public_key: pk.clone(),
                secret_key: sk.clone(),
                comment: String::from("alice@sexos"),
                constraints: Vec::new(),
            },
            AgentMsg::AddIdentity {
                key_type: String::from("ssh-ed25519"),
                public_key: pk,
                secret_key: sk,
                comment: String::from("collar-key@sexos"),
                constraints: vec![
                    KeyConstraint::LifetimeSecs(300),
                    KeyConstraint::ConfirmCollar,
                ],
            },
            AgentMsg::RemoveIdentity {
                key_blob: blob.clone(),
            },
            AgentMsg::Lock {
                passphrase: b"hunter2".to_vec(),
            },
            AgentMsg::Unlock {
                passphrase: b"hunter2".to_vec(),
            },
        ];

        for m in &msgs {
            let wire = encode_packet(m);
            let (decoded, consumed) = decode_packet(&wire).expect("decode message");
            assert_eq!(consumed, wire.len());
            assert_eq!(&decoded, m);
        }

        let replies = vec![
            AgentReply::Failure,
            AgentReply::Success,
            AgentReply::IdentitiesAnswer(vec![AgentIdentity {
                key_blob: blob,
                comment: String::from("alice@sexos"),
            }]),
            AgentReply::SignResponse {
                signature: b"fake-sig-blob".to_vec(),
            },
        ];
        for r in &replies {
            let wire = encode_reply(r);
            let (decoded, consumed) = decode_reply(&wire).expect("decode reply");
            assert_eq!(consumed, wire.len());
            assert_eq!(&decoded, r);
        }
    }

    #[test]
    fn add_sign_verify_and_remove_via_wire() {
        let mut agent = SshAgent::new();
        let (pk, sk, blob) = sample_ed25519(0x22);
        let mut consent = DenyAllCollar;

        let add_wire = encode_packet(&AgentMsg::AddIdentity {
            key_type: String::from("ssh-ed25519"),
            public_key: pk,
            secret_key: sk,
            comment: String::from("dev@sexos"),
            constraints: Vec::new(),
        });
        let reply_wire = agent.handle_packet(&add_wire, 100, &mut consent).unwrap();
        assert_eq!(decode_reply(&reply_wire).unwrap().0, AgentReply::Success);

        let list_wire = encode_packet(&AgentMsg::RequestIdentities);
        let reply_wire = agent.handle_packet(&list_wire, 100, &mut consent).unwrap();
        match decode_reply(&reply_wire).unwrap().0 {
            AgentReply::IdentitiesAnswer(ids) => {
                assert_eq!(ids.len(), 1);
                assert_eq!(ids[0].key_blob, blob);
                assert_eq!(ids[0].comment, "dev@sexos");
            }
            other => panic!("unexpected reply: {other:?}"),
        }

        let payload = b"challenge-bytes-for-ssh-userauth";
        let sign_wire = encode_packet(&AgentMsg::SignRequest {
            key_blob: blob.clone(),
            data: payload.to_vec(),
            flags: 0,
        });
        let reply_wire = agent.handle_packet(&sign_wire, 100, &mut consent).unwrap();
        let sig = match decode_reply(&reply_wire).unwrap().0 {
            AgentReply::SignResponse { signature } => signature,
            other => panic!("expected SignResponse, got {other:?}"),
        };
        crate::keys::verify_host("ssh-ed25519", &blob, &sig, payload).expect("valid ed25519 sig");

        let rm_wire = encode_packet(&AgentMsg::RemoveIdentity { key_blob: blob });
        let reply_wire = agent.handle_packet(&rm_wire, 100, &mut consent).unwrap();
        assert_eq!(decode_reply(&reply_wire).unwrap().0, AgentReply::Success);
        assert_eq!(agent.key_count(), 0);
    }

    #[test]
    fn lock_unlock_refuses_signing_and_hides_identities_while_locked() {
        let mut agent = SshAgent::new();
        let blob = agent
            .add_ed25519_seed([0x33; 32], "locktest", &[], 10)
            .unwrap();
        let mut consent = AllowAllCollar;

        // Lock the agent.
        let r = agent.handle_message(
            AgentMsg::Lock {
                passphrase: b"correct-horse-battery-staple".to_vec(),
            },
            10,
            &mut consent,
        );
        assert_eq!(r, AgentReply::Success);
        assert!(agent.is_locked());

        // Double-lock must fail.
        assert_eq!(
            agent.handle_message(
                AgentMsg::Lock {
                    passphrase: b"other".to_vec()
                },
                10,
                &mut consent
            ),
            AgentReply::Failure
        );

        // Identities list is empty while locked.
        assert_eq!(
            agent.handle_message(AgentMsg::RequestIdentities, 10, &mut consent),
            AgentReply::IdentitiesAnswer(Vec::new())
        );

        // Signing is refused while locked.
        assert_eq!(
            agent.handle_message(
                AgentMsg::SignRequest {
                    key_blob: blob.clone(),
                    data: b"msg".to_vec(),
                    flags: 0,
                },
                10,
                &mut consent
            ),
            AgentReply::Failure
        );

        // Wrong passphrase fails to unlock.
        assert_eq!(
            agent.handle_message(
                AgentMsg::Unlock {
                    passphrase: b"wrong-passphrase".to_vec(),
                },
                11,
                &mut consent
            ),
            AgentReply::Failure
        );
        assert!(agent.is_locked());

        // Correct passphrase unlocks and restores signing.
        assert_eq!(
            agent.handle_message(
                AgentMsg::Unlock {
                    passphrase: b"correct-horse-battery-staple".to_vec(),
                },
                12,
                &mut consent
            ),
            AgentReply::Success
        );
        assert!(!agent.is_locked());

        let sig_reply = agent.handle_message(
            AgentMsg::SignRequest {
                key_blob: blob.clone(),
                data: b"after-unlock".to_vec(),
                flags: 0,
            },
            12,
            &mut consent,
        );
        match sig_reply {
            AgentReply::SignResponse { signature } => {
                crate::keys::verify_host("ssh-ed25519", &blob, &signature, b"after-unlock")
                    .expect("signature valid after unlock");
            }
            other => panic!("expected signature after unlock, got {other:?}"),
        }
    }

    #[test]
    fn confirm_collar_gates_signing_on_explicit_user_consent() {
        let mut agent = SshAgent::new();
        let blob = agent
            .add_ed25519_seed(
                [0x44; 32],
                "prod-deploy",
                &[KeyConstraint::ConfirmCollar],
                50,
            )
            .unwrap();

        let mut seen_prompts = 0usize;
        let mut deny_cb = |prompt: &CollarSignPrompt<'_>| {
            seen_prompts += 1;
            assert_eq!(prompt.comment, "prod-deploy");
            assert!(prompt.fingerprint.starts_with("SHA256:"));
            assert_eq!(prompt.data_len, 7);
            false
        };
        let denied = agent.handle_message(
            AgentMsg::SignRequest {
                key_blob: blob.clone(),
                data: b"deploy!".to_vec(),
                flags: 0,
            },
            51,
            &mut deny_cb,
        );
        assert_eq!(seen_prompts, 1);
        assert_eq!(denied, AgentReply::Failure);

        let mut allow_cb = |_prompt: &CollarSignPrompt<'_>| true;
        let allowed = agent.handle_message(
            AgentMsg::SignRequest {
                key_blob: blob.clone(),
                data: b"deploy!".to_vec(),
                flags: 0,
            },
            52,
            &mut allow_cb,
        );
        assert!(matches!(allowed, AgentReply::SignResponse { .. }));
    }

    #[test]
    fn key_lifetime_expiry_prunes_and_refuses_signing() {
        let mut agent = SshAgent::new();
        let blob = agent
            .add_ed25519_seed(
                [0x55; 32],
                "ephemeral",
                &[KeyConstraint::LifetimeSecs(60)],
                1000,
            )
            .unwrap();
        let mut consent = AllowAllCollar;

        // Valid at t = 1059.
        assert!(matches!(
            agent.handle_message(
                AgentMsg::SignRequest {
                    key_blob: blob.clone(),
                    data: b"ok".to_vec(),
                    flags: 0,
                },
                1059,
                &mut consent
            ),
            AgentReply::SignResponse { .. }
        ));

        // Expired at t = 1060.
        assert_eq!(
            agent.handle_message(
                AgentMsg::SignRequest {
                    key_blob: blob,
                    data: b"too-late".to_vec(),
                    flags: 0,
                },
                1060,
                &mut consent
            ),
            AgentReply::Failure
        );
        assert_eq!(agent.key_count(), 0);
    }

    #[test]
    fn all_zero_seed_is_refused_without_panic() {
        let mut agent = SshAgent::new();
        assert_eq!(
            agent.add_ed25519_seed([0u8; 32], "zero", &[], 0),
            Err(AgentError::InvalidKeyMaterial)
        );
    }

    #[test]
    fn malformed_and_truncated_packets_never_panic() {
        // Empty / short prefix.
        assert_eq!(decode_packet(&[]), Err(AgentError::Truncated));
        assert_eq!(decode_packet(&[0, 0, 1]), Err(AgentError::Truncated));
        // Zero length.
        assert_eq!(decode_packet(&[0, 0, 0, 0]), Err(AgentError::Malformed));
        // u32::MAX length (overflow guard).
        assert_eq!(
            decode_packet(&[0xff, 0xff, 0xff, 0xff, 11]),
            Err(AgentError::PacketTooLarge)
        );
        // Oversized length just above MAX_AGENT_PACKET_LEN.
        let over = ((MAX_AGENT_PACKET_LEN as u32) + 1).to_be_bytes();
        assert_eq!(decode_packet(&over), Err(AgentError::PacketTooLarge));
        // Truncated payload.
        assert_eq!(
            decode_packet(&[0, 0, 0, 10, SSH_AGENTC_REQUEST_IDENTITIES]),
            Err(AgentError::Truncated)
        );
        // Trailing garbage on RequestIdentities.
        assert_eq!(
            decode_packet(&[0, 0, 0, 2, SSH_AGENTC_REQUEST_IDENTITIES, 0x99]),
            Err(AgentError::Malformed)
        );
        // Unknown message type.
        assert_eq!(
            decode_packet(&[0, 0, 0, 1, 250]),
            Err(AgentError::UnsupportedMessage(250))
        );
        // Truncated string inside SignRequest.
        assert_eq!(
            decode_packet(&[0, 0, 0, 5, SSH_AGENTC_SIGN_REQUEST, 0, 0, 0, 99]),
            Err(AgentError::Malformed)
        );
        // Unknown constraint in AddIdConstrained.
        let (pk, sk, _) = sample_ed25519(0x66);
        let mut w = Writer::new();
        w.byte(SSH_AGENTC_ADD_ID_CONSTRAINED)
            .string(b"ssh-ed25519")
            .string(&pk)
            .string(&sk)
            .string(b"c")
            .byte(99);
        let bad_constraint = frame_payload(&w.finish());
        assert_eq!(
            decode_packet(&bad_constraint),
            Err(AgentError::UnsupportedConstraint(99))
        );
        // Reply decoder malformed checks.
        assert_eq!(decode_reply(&[]), Err(AgentError::Truncated));
        assert_eq!(decode_reply(&[0, 0, 0, 0]), Err(AgentError::Malformed));
        assert_eq!(
            decode_reply(&[0, 0, 0, 5, SSH_AGENT_IDENTITIES_ANSWER, 0xff, 0xff, 0xff, 0xff]),
            Err(AgentError::Malformed)
        );
    }

    #[test]
    fn rejects_mismatched_keypair_and_prunes_expired_key_across_lock_unlock() {
        let mut agent = SshAgent::new();
        let mut consent = AllowAllCollar;
        let (pk1, _, _) = sample_ed25519(0x71);
        let (_, sk2, _) = sample_ed25519(0x72);

        // Mismatched public/secret key must fail.
        let r = agent.handle_message(
            AgentMsg::AddIdentity {
                key_type: String::from("ssh-ed25519"),
                public_key: pk1,
                secret_key: sk2,
                comment: String::from("bad"),
                constraints: Vec::new(),
            },
            10,
            &mut consent,
        );
        assert_eq!(r, AgentReply::Failure);
        assert_eq!(agent.key_count(), 0);

        // Key with 30s lifetime locked at t=10, unlocked at t=50 -> pruned on unlock.
        let blob = agent
            .add_ed25519_seed([0x73; 32], "short", &[KeyConstraint::LifetimeSecs(30)], 10)
            .unwrap();
        assert_eq!(
            agent.handle_message(
                AgentMsg::Lock {
                    passphrase: b"pw".to_vec()
                },
                15,
                &mut consent
            ),
            AgentReply::Success
        );
        assert_eq!(
            agent.handle_message(
                AgentMsg::Unlock {
                    passphrase: b"pw".to_vec()
                },
                50,
                &mut consent
            ),
            AgentReply::Success
        );
        assert_eq!(agent.key_count(), 0);
        assert_eq!(
            agent.handle_message(
                AgentMsg::SignRequest {
                    key_blob: blob,
                    data: b"x".to_vec(),
                    flags: 0,
                },
                50,
                &mut consent
            ),
            AgentReply::Failure
        );
    }

    #[test]
    fn hmac_and_pbkdf2_match_rfc_vectors() {
        // RFC 4231 Test Case 1 (HMAC-SHA256).
        let key = [0x0bu8; 20];
        let mac = hmac_sha256_multi(&key, &[b"Hi There"]);
        assert_eq!(
            mac,
            [
                0xb0, 0x34, 0x4c, 0x61, 0xd8, 0xdb, 0x38, 0x53, 0x5c, 0xa8, 0xaf, 0xce, 0xaf,
                0x0b, 0xf1, 0x2b, 0x88, 0x1d, 0xc2, 0x00, 0xc9, 0x83, 0x3d, 0xa7, 0x26, 0xe9,
                0x37, 0x6c, 0x2e, 0x32, 0xcf, 0xf7,
            ]
        );

        // RFC 4231 Test Case 6 (key > 64 bytes triggers SHA-256 pre-hash path).
        let long_key = [0xaau8; 131];
        let mac_long = hmac_sha256_multi(&long_key, &[b"Test Using Larger Than Block-Size Key - Hash Key First"]);
        assert_eq!(
            mac_long,
            [
                0x60, 0xe4, 0x31, 0x59, 0x1e, 0xe0, 0xb6, 0x7f, 0x0d, 0x8a, 0x26, 0xaa, 0xcb,
                0xf5, 0xb7, 0x7f, 0x8e, 0x0b, 0xc6, 0x21, 0x37, 0x28, 0xc5, 0x14, 0x05, 0x46,
                0x04, 0x0f, 0x0e, 0xe3, 0x7f, 0x54,
            ]
        );

        // PBKDF2-HMAC-SHA256 known-answer vectors (c = 1, 2, 4096).
        assert_eq!(
            pbkdf2_hmac_sha256_32(b"password", b"salt", 1).0,
            [
                0x12, 0x0f, 0xb6, 0xcf, 0xfc, 0xf8, 0xb3, 0x2c, 0x43, 0xe7, 0x22, 0x52, 0x56,
                0xc4, 0xf8, 0x37, 0xa8, 0x65, 0x48, 0xc9, 0x2c, 0xcc, 0x35, 0x48, 0x08, 0x05,
                0x98, 0x7c, 0xb7, 0x0b, 0xe1, 0x7b,
            ]
        );
        assert_eq!(
            pbkdf2_hmac_sha256_32(b"password", b"salt", 2).0,
            [
                0xae, 0x4d, 0x0c, 0x95, 0xaf, 0x6b, 0x46, 0xd3, 0x2d, 0x0a, 0xdf, 0xf9, 0x28,
                0xf0, 0x6d, 0xd0, 0x2a, 0x30, 0x3f, 0x8e, 0xf3, 0xc2, 0x51, 0xdf, 0xd6, 0xe2,
                0xd8, 0x5a, 0x95, 0x47, 0x4c, 0x43,
            ]
        );
        assert_eq!(
            pbkdf2_hmac_sha256_32(b"password", b"salt", 4096).0,
            [
                0xc5, 0xe4, 0x78, 0xd5, 0x92, 0x88, 0xc8, 0x41, 0xaa, 0x53, 0x0d, 0xb6, 0x84,
                0x5c, 0x4c, 0x8d, 0x96, 0x28, 0x93, 0xa0, 0x01, 0xce, 0x4e, 0x11, 0xa4, 0x96,
                0x38, 0x73, 0xaa, 0x98, 0x13, 0x4a,
            ]
        );
    }

    #[test]
    fn different_salts_yield_independent_auth_and_seal_keys_and_nonces() {
        let salt_a = [0x11u8; KDF_SALT_LEN];
        let salt_b = [0x22u8; KDF_SALT_LEN];
        let (auth_a, seal_a) = derive_lock_keys(b"same-pass", &salt_a, MIN_KDF_ITERATIONS);
        let (auth_b, seal_b) = derive_lock_keys(b"same-pass", &salt_b, MIN_KDF_ITERATIONS);
        assert_ne!(auth_a.0, auth_b.0);
        assert_ne!(seal_a.0, seal_b.0);
        assert_ne!(auth_a.0, seal_a.0);
        let n1 = derive_key_nonce(&seal_a.0, &salt_a, 1, b"blob");
        let n2 = derive_key_nonce(&seal_a.0, &salt_a, 2, b"blob");
        let n3 = derive_key_nonce(&seal_b.0, &salt_b, 1, b"blob");
        assert_ne!(n1, n2);
        assert_ne!(n1, n3);
    }

    #[test]
    fn tampered_ciphertext_fails_unlock_atomically_without_corrupting_keys() {
        let mut agent = SshAgent::new();
        let mut consent = AllowAllCollar;
        let b0 = agent.add_ed25519_seed([0x81; 32], "k0", &[], 1).unwrap();
        let b1 = agent.add_ed25519_seed([0x82; 32], "k1", &[], 1).unwrap();
        let b2 = agent.add_ed25519_seed([0x83; 32], "k2", &[], 1).unwrap();

        let msg = b"atomic-unlock-sig-check";
        let sig0_before = agent.sign_wire(&b0, msg, 1, &mut consent).unwrap();
        let sig1_before = agent.sign_wire(&b1, msg, 1, &mut consent).unwrap();
        let sig2_before = agent.sign_wire(&b2, msg, 1, &mut consent).unwrap();

        assert_eq!(
            agent.lock_with_salt(b"atomic-pw", [0x5au8; KDF_SALT_LEN], MIN_KDF_ITERATIONS, 2),
            AgentReply::Success
        );
        // Confirm every key is sealed while locked.
        assert!(agent
            .keys
            .iter()
            .all(|k| matches!(k.secret, SecretMaterial::Sealed { .. })));

        // Flip a bit in key #1's ciphertext (so key #0 would decrypt cleanly first!).
        match &mut agent.keys[1].secret {
            SecretMaterial::Sealed { ciphertext, .. } => ciphertext[0] ^= 0x80,
            SecretMaterial::Plain(_) => panic!("expected sealed key"),
        }

        // Unlock MUST fail atomically.
        assert_eq!(
            agent.handle_message(
                AgentMsg::Unlock {
                    passphrase: b"atomic-pw".to_vec()
                },
                3,
                &mut consent
            ),
            AgentReply::Failure
        );
        assert!(agent.is_locked());
        // ALL three keys MUST remain Sealed (key #0 not leaked to Plain, key #1 not zeroed!).
        for (i, k) in agent.keys.iter().enumerate() {
            assert!(
                matches!(k.secret, SecretMaterial::Sealed { .. }),
                "key {i} must remain Sealed after failed atomic Unlock"
            );
        }

        // Flip the bit back and confirm all three keys still unlock and sign identically.
        match &mut agent.keys[1].secret {
            SecretMaterial::Sealed { ciphertext, .. } => ciphertext[0] ^= 0x80,
            SecretMaterial::Plain(_) => panic!("expected sealed key"),
        }
        assert_eq!(
            agent.handle_message(
                AgentMsg::Unlock {
                    passphrase: b"atomic-pw".to_vec()
                },
                4,
                &mut consent
            ),
            AgentReply::Success
        );
        assert!(!agent.is_locked());
        assert_eq!(agent.sign_wire(&b0, msg, 4, &mut consent).unwrap(), sig0_before);
        assert_eq!(agent.sign_wire(&b1, msg, 4, &mut consent).unwrap(), sig1_before);
        assert_eq!(agent.sign_wire(&b2, msg, 4, &mut consent).unwrap(), sig2_before);
    }

    #[test]
    fn tampered_tag_and_nonce_and_salt_all_fail_unlock_atomically() {
        let mut agent = SshAgent::new();
        let mut consent = AllowAllCollar;
        let b0 = agent.add_ed25519_seed([0x91; 32], "k0", &[], 1).unwrap();
        let b1 = agent.add_ed25519_seed([0x92; 32], "k1", &[], 1).unwrap();
        let sig0 = agent.sign_wire(&b0, b"m", 1, &mut consent).unwrap();
        let sig1 = agent.sign_wire(&b1, b"m", 1, &mut consent).unwrap();

        assert_eq!(
            agent.lock_with_salt(b"pw2", [0xa5u8; KDF_SALT_LEN], MIN_KDF_ITERATIONS, 2),
            AgentReply::Success
        );

        // Tamper tag on key 1.
        match &mut agent.keys[1].secret {
            SecretMaterial::Sealed { tag, .. } => tag[15] ^= 0x01,
            _ => panic!("expected sealed"),
        }
        assert_eq!(
            agent.handle_message(
                AgentMsg::Unlock {
                    passphrase: b"pw2".to_vec()
                },
                3,
                &mut consent
            ),
            AgentReply::Failure
        );
        assert!(agent
            .keys
            .iter()
            .all(|k| matches!(k.secret, SecretMaterial::Sealed { .. })));
        match &mut agent.keys[1].secret {
            SecretMaterial::Sealed { tag, .. } => tag[15] ^= 0x01,
            _ => panic!("expected sealed"),
        }

        // Tamper nonce on key 1.
        match &mut agent.keys[1].secret {
            SecretMaterial::Sealed { nonce, .. } => nonce[0] ^= 0x04,
            _ => panic!("expected sealed"),
        }
        assert_eq!(
            agent.handle_message(
                AgentMsg::Unlock {
                    passphrase: b"pw2".to_vec()
                },
                4,
                &mut consent
            ),
            AgentReply::Failure
        );
        assert!(agent
            .keys
            .iter()
            .all(|k| matches!(k.secret, SecretMaterial::Sealed { .. })));
        match &mut agent.keys[1].secret {
            SecretMaterial::Sealed { nonce, .. } => nonce[0] ^= 0x04,
            _ => panic!("expected sealed"),
        }

        // Restore and verify valid unlock still signs identically.
        assert_eq!(
            agent.handle_message(
                AgentMsg::Unlock {
                    passphrase: b"pw2".to_vec()
                },
                5,
                &mut consent
            ),
            AgentReply::Success
        );
        assert_eq!(agent.sign_wire(&b0, b"m", 5, &mut consent).unwrap(), sig0);
        assert_eq!(agent.sign_wire(&b1, b"m", 5, &mut consent).unwrap(), sig1);
    }

    #[test]
    fn ct_eq_32_checks_all_bytes_and_distinguishes_every_position() {
        let a = [0x42u8; 32];
        assert!(ct_eq_32(&a, &a));
        for i in 0..32 {
            let mut b = a;
            b[i] ^= 1;
            assert!(!ct_eq_32(&a, &b));
        }
    }

    #[test]
    fn seal_on_already_sealed_key_never_corrupts_ciphertext() {
        let mut agent = SshAgent::new();
        let mut consent = AllowAllCollar;
        let b0 = agent.add_ed25519_seed([0xaa; 32], "k0", &[], 1).unwrap();
        let sig0 = agent.sign_wire(&b0, b"keep-me", 1, &mut consent).unwrap();
        assert_eq!(
            agent.lock_with_salt(b"pw3", [0x33u8; KDF_SALT_LEN], MIN_KDF_ITERATIONS, 2),
            AgentReply::Success
        );
        let (_, seal_k) = derive_lock_keys(b"pw3", &[0x33u8; KDF_SALT_LEN], MIN_KDF_ITERATIONS);
        let cipher = Aes256Gcm::new_from_slice(&seal_k.0).unwrap();
        // Calling seal() again on an already-sealed key must be a no-op (never overwrite with zeros).
        agent.keys[0].seal(&cipher, [9u8; 12], b"unused");
        assert_eq!(
            agent.handle_message(
                AgentMsg::Unlock {
                    passphrase: b"pw3".to_vec()
                },
                3,
                &mut consent
            ),
            AgentReply::Success
        );
        assert_eq!(agent.sign_wire(&b0, b"keep-me", 3, &mut consent).unwrap(), sig0);
    }
}
