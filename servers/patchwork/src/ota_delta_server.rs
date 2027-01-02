// SPDX-License-Identifier: GPL-3.0-only
//! Patchwork A/B delta OTA feed model: asymmetric Ed25519 + hybrid PQ (ML-DSA-87 / SLH-DSA)
//! manifests, anti-rollback epochs, chunked delta plans, and boot-slot health.
//!
//! Pure `#![no_std]` + `alloc`, `#![forbid(unsafe_code)]` OTA server module
//! providing:
//! - **`OtaChannel`** (`Stable`, `Beta`, `Canary`) feed channel binding.
//! - **`SignedOtaManifest`** with canonical length-prefixed serialization,
//!   pure-Rust FIPS 180-4 SHA-256 + SHA-384 + BLAKE3 digests, asymmetric
//!   `Ed25519 + ML-DSA-87` (and transitional `Ed25519`) public-key signatures,
//!   optional offline `Ed25519 + SLH-DSA` root delegation pinning, M-of-N threshold
//!   approval, and strict monotonic anti-rollback `security_epoch` enforcement.
//! - **`DeltaChunkPlan`** (`DeltaChunk::CopyFromSlotA` | `DeltaChunk::PatchDeltaBytes`)
//!   with canonical binary wire encoding (`SXDLT\x01`), reconstructing the standby
//!   image into `SlotB` (or `SlotA` on alternating swaps) and verifying the full
//!   post-image SHA-256 before ever marking the standby slot bootable for `Reboot`.
//! - **`SlotHealthController`** tracking A/B boot slots and `boot_attempts`
//!   (default max 3), promoting the standby slot to `Healthy` on the first clean
//!   userspace health-check, or automatically rolling back to the last `Healthy`
//!   slot (`SlotA`) after exhausting boot attempts.
//! - **`OtaFeedClient`** orchestrating manifest verification, delta staging,
//!   and health-gated epoch latching.

#![forbid(unsafe_code)]

extern crate alloc;

use alloc::collections::BTreeSet;
use alloc::string::{String, ToString};
use alloc::vec::Vec;
use core::fmt;

use sex_crypt::hybrid::{HybridSignKey, HybridSignature, HybridVerifyKey, RootVerifyKey};
use sha2::{Digest as _, Sha256};

use crate::hybrid_ota::RootDelegation;
use crate::str_map::{constant_time_eq_32, FlatStrMap};

/// Domain prefix for canonical OTA manifest digests (`SXOTA` v1 manifest).
pub const OTA_MANIFEST_DOMAIN: &[u8] = b"SXOTA\x01MF";

/// Domain prefix for canonical delta chunk plan digests (`SXOTA` v1 plan).
pub const OTA_PLAN_DOMAIN: &[u8] = b"SXOTA\x01PL";

/// Domain prefix for asymmetric OTA manifest signatures (`SXOTA` v2 sig).
pub const OTA_SIGNATURE_DOMAIN: &[u8] = b"SXOTA\x02SIG";

/// Wire magic for serialized [`DeltaChunkPlan`] payloads (`SXDLT` v1).
pub const DELTA_PLAN_WIRE_MAGIC: &[u8; 6] = b"SXDLT\x01";

/// Default maximum failed boot attempts before automatic A/B rollback.
pub const DEFAULT_MAX_BOOT_ATTEMPTS: u8 = 3;

/// Default maximum standby image size accepted during delta reconstruction (64 MiB).
pub const DEFAULT_MAX_IMAGE_BYTES: usize = 64 * 1024 * 1024;

/// Default chunk size used by `DeltaChunkPlan::from_images` (4 KiB).
pub const DEFAULT_DELTA_CHUNK_BYTES: usize = 4096;

/// Release channel subscribed by an `OtaFeedClient`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum OtaChannel {
    Stable,
    Beta,
    Canary,
}

impl OtaChannel {
    /// Canonical lowercase channel identifier.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Stable => "stable",
            Self::Beta => "beta",
            Self::Canary => "canary",
        }
    }

    /// Parses a canonical channel name (case-insensitive).
    #[inline]
    pub fn from_str_ascii(s: &str) -> Option<Self> {
        match s.len() {
            4 if s.eq_ignore_ascii_case("beta") => Some(Self::Beta),
            6 if s.eq_ignore_ascii_case("stable") => Some(Self::Stable),
            6 if s.eq_ignore_ascii_case("canary") => Some(Self::Canary),
            _ => None,
        }
    }

    /// Canonical wire tag byte included in manifest digests.
    pub const fn tag_byte(self) -> u8 {
        match self {
            Self::Stable => 0x01,
            Self::Beta => 0x02,
            Self::Canary => 0x03,
        }
    }
}

impl fmt::Display for OtaChannel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// A/B system boot slot identifier.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum BootSlot {
    SlotA,
    SlotB,
}

impl BootSlot {
    /// Returns the opposite standby slot.
    pub const fn other(self) -> Self {
        match self {
            Self::SlotA => Self::SlotB,
            Self::SlotB => Self::SlotA,
        }
    }

    /// Canonical slot label.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SlotA => "SlotA",
            Self::SlotB => "SlotB",
        }
    }
}

impl fmt::Display for BootSlot {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Lifecycle state of an A/B boot slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SlotState {
    /// Confirmed bootable and verified by userspace health-check.
    Healthy,
    /// Verified `hotswap` image staged; awaiting `Reboot` and clean userspace health-check.
    StagedUnverified,
    /// Empty, invalidated, or rolled back after exhausting boot attempts.
    Unbootable,
}

/// Metadata tracked per A/B boot slot.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SlotMetadata {
    pub slot: BootSlot,
    pub state: SlotState,
    pub security_epoch: u64,
    pub image_sha256: [u8; 32],
    pub boot_attempts: u8,
}

/// Outcome returned by `SlotHealthController` boot lifecycle transitions.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BootOutcome {
    /// Standby slot passed its first clean userspace health-check and is now `Healthy`.
    PromotedHealthy {
        slot: BootSlot,
        security_epoch: u64,
    },
    /// Boot attempt recorded; slot remains active while under the failure limit.
    BootAttemptRecorded {
        slot: BootSlot,
        attempts: u8,
        max_attempts: u8,
    },
    /// Active unverified slot reached `max_boot_attempts` and rolled back to the healthy fallback slot.
    RolledBack {
        failed_slot: BootSlot,
        fallback_slot: BootSlot,
        fallback_epoch: u64,
    },
}

/// Lifecycle state of a trusted OTA release signing key.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OtaKeyStatus {
    Active,
    Revoked,
    Expired,
}

/// Asymmetric public verifying key registered for an OTA signer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OtaVerifyKey {
    /// Dual-mandatory `Ed25519 + ML-DSA-87` (CNSA 2.0 hybrid PQ).
    Hybrid(HybridVerifyKey),
    /// Transitional classical `Ed25519` public key.
    Ed25519([u8; 32]),
}

/// Asymmetric signature attached to a [`SignedOtaManifest`].
#[derive(Clone, PartialEq, Eq)]
pub enum OtaSignature {
    /// Dual-mandatory `Ed25519 + ML-DSA-87` signature.
    Hybrid(HybridSignature),
    /// Transitional classical `Ed25519` signature.
    Ed25519([u8; 64]),
}

impl fmt::Debug for OtaSignature {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Hybrid(h) => write!(f, "OtaSignature::Hybrid({h:?})"),
            Self::Ed25519(s) => write!(f, "OtaSignature::Ed25519({:02x}{:02x}..)", s[0], s[1]),
        }
    }
}

/// Trusted OTA public signing key registered in `OtaFeedClient`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TrustedOtaKey {
    pub key_id: String,
    pub verifying_key: OtaVerifyKey,
    pub status: OtaKeyStatus,
    pub not_before_epoch: Option<u64>,
    pub expires_epoch: Option<u64>,
}

impl TrustedOtaKey {
    /// Creates an active hybrid `Ed25519 + ML-DSA-87` trusted OTA verifying key.
    pub fn active_hybrid(
        key_id: impl Into<String>,
        verifying_key: HybridVerifyKey,
        expires_epoch: Option<u64>,
    ) -> Self {
        Self {
            key_id: key_id.into(),
            verifying_key: OtaVerifyKey::Hybrid(verifying_key),
            status: OtaKeyStatus::Active,
            not_before_epoch: None,
            expires_epoch,
        }
    }

    /// Creates an active transitional `Ed25519` trusted OTA verifying key.
    pub fn active_ed25519(
        key_id: impl Into<String>,
        pk: [u8; 32],
        expires_epoch: Option<u64>,
    ) -> Self {
        Self {
            key_id: key_id.into(),
            verifying_key: OtaVerifyKey::Ed25519(pk),
            status: OtaKeyStatus::Active,
            not_before_epoch: None,
            expires_epoch,
        }
    }

    /// Checks whether the key is active and valid at `epoch`.
    pub fn check_usable(&self, epoch: u64) -> Result<(), OtaError> {
        match self.status {
            OtaKeyStatus::Revoked => Err(OtaError::KeyRevoked {
                key_id: self.key_id.clone(),
            }),
            OtaKeyStatus::Expired => Err(OtaError::KeyExpired {
                key_id: self.key_id.clone(),
            }),
            OtaKeyStatus::Active => {
                if let Some(nb) = self.not_before_epoch {
                    if epoch < nb {
                        return Err(OtaError::KeyExpired {
                            key_id: self.key_id.clone(),
                        });
                    }
                }
                if let Some(exp) = self.expires_epoch {
                    if epoch >= exp {
                        return Err(OtaError::KeyExpired {
                            key_id: self.key_id.clone(),
                        });
                    }
                }
                Ok(())
            }
        }
    }

    /// Verifies `sig` over the domain-separated manifest signature transcript.
    pub fn verify_transcript(&self, transcript: &[u8], sig: &OtaSignature) -> Result<(), OtaError> {
        match (&self.verifying_key, sig) {
            (OtaVerifyKey::Hybrid(vk), OtaSignature::Hybrid(hsig)) => vk
                .verify(OTA_SIGNATURE_DOMAIN, transcript, hsig)
                .map_err(|_| OtaError::InvalidSignature {
                    key_id: self.key_id.clone(),
                }),
            (OtaVerifyKey::Ed25519(pk), OtaSignature::Ed25519(esig)) => {
                let pk = ed25519_compact::PublicKey::new(*pk);
                let sig = ed25519_compact::Signature::new(*esig);
                pk.verify(transcript, &sig)
                    .map_err(|_| OtaError::InvalidSignature {
                        key_id: self.key_id.clone(),
                    })
            }
            _ => Err(OtaError::InvalidSignature {
                key_id: self.key_id.clone(),
            }),
        }
    }
}

/// Detached asymmetric signature attached to a `SignedOtaManifest`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ManifestSignature {
    pub key_id: String,
    pub signature: OtaSignature,
}

/// Errors produced by OTA manifest verification, delta staging, or A/B slot health control.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OtaError {
    InvalidThreshold {
        threshold: usize,
    },
    DuplicateKeyId {
        key_id: String,
    },
    UnknownKey {
        key_id: String,
    },
    KeyRevoked {
        key_id: String,
    },
    KeyExpired {
        key_id: String,
    },
    DuplicateSigner {
        key_id: String,
    },
    InvalidSignature {
        key_id: String,
    },
    InvalidRootDelegation,
    NoPinnedRoot,
    InsufficientSignatures {
        required: usize,
        valid: usize,
    },
    ChannelMismatch {
        expected: OtaChannel,
        actual: OtaChannel,
    },
    RollbackEpochRefused {
        current_epoch: u64,
        manifest_epoch: u64,
    },
    PlanDigestMismatch {
        expected: [u8; 32],
        actual: [u8; 32],
    },
    ManifestPlanMismatch,
    MalformedPlan,
    SourceHashMismatch {
        expected: [u8; 32],
        actual: [u8; 32],
    },
    ChunkHashMismatch {
        chunk_index: usize,
        expected: [u8; 32],
        actual: [u8; 32],
    },
    ChunkOutOfBounds {
        chunk_index: usize,
        offset: u64,
        len: u64,
        source_len: usize,
    },
    TargetSizeExceeded {
        max_allowed: usize,
        requested: u64,
    },
    TargetSizeMismatch {
        expected: usize,
        actual: usize,
    },
    TargetHashMismatch {
        expected: [u8; 32],
        actual: [u8; 32],
    },
    ArithmeticOverflow,
    NoHealthyFallbackSlot,
    SlotNotBootable {
        slot: BootSlot,
    },
    /// The running slot is not yet confirmed healthy; staging now would
    /// overwrite the healthy fallback slot.
    ActiveSlotUnconfirmed {
        slot: BootSlot,
    },
}

impl fmt::Display for OtaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidThreshold { threshold } => {
                write!(f, "invalid OTA signature threshold {}", threshold)
            }
            Self::DuplicateKeyId { key_id } => write!(f, "duplicate trusted key '{}'", key_id),
            Self::UnknownKey { key_id } => write!(f, "unknown OTA signing key '{}'", key_id),
            Self::KeyRevoked { key_id } => write!(f, "revoked OTA signing key '{}'", key_id),
            Self::KeyExpired { key_id } => write!(f, "expired OTA signing key '{}'", key_id),
            Self::DuplicateSigner { key_id } => {
                write!(f, "duplicate manifest signer '{}'", key_id)
            }
            Self::InvalidSignature { key_id } => {
                write!(f, "invalid asymmetric signature for key '{}'", key_id)
            }
            Self::InvalidRootDelegation => {
                f.write_str("root delegation failed SLH-DSA + Ed25519 verification")
            }
            Self::NoPinnedRoot => f.write_str("no pinned offline root key configured"),
            Self::InsufficientSignatures { required, valid } => write!(
                f,
                "insufficient valid OTA signatures: need {}, got {}",
                required, valid
            ),
            Self::ChannelMismatch { expected, actual } => write!(
                f,
                "OTA channel mismatch: subscribed to {}, manifest is {}",
                expected, actual
            ),
            Self::RollbackEpochRefused {
                current_epoch,
                manifest_epoch,
            } => write!(
                f,
                "anti-rollback refused downgrade: manifest epoch {} < current epoch {}",
                manifest_epoch, current_epoch
            ),
            Self::PlanDigestMismatch { .. } => {
                f.write_str("delta chunk plan SHA-256 does not match signed manifest")
            }
            Self::ManifestPlanMismatch => {
                f.write_str("delta chunk plan metadata disagrees with signed manifest")
            }
            Self::MalformedPlan => f.write_str("malformed delta chunk plan wire payload"),
            Self::SourceHashMismatch { .. } => {
                f.write_str("active slot image SHA-256 does not match delta source hash")
            }
            Self::ChunkHashMismatch { chunk_index, .. } => {
                write!(f, "tampered delta chunk {} failed SHA-256 check", chunk_index)
            }
            Self::ChunkOutOfBounds {
                chunk_index,
                offset,
                len,
                source_len,
            } => write!(
                f,
                "delta chunk {} copy range {}..{} exceeds active slot size {}",
                chunk_index,
                offset,
                offset.saturating_add(*len),
                source_len
            ),
            Self::TargetSizeExceeded {
                max_allowed,
                requested,
            } => write!(
                f,
                "target image size {} exceeds max hotswap bound {}",
                requested, max_allowed
            ),
            Self::TargetSizeMismatch { expected, actual } => write!(
                f,
                "reconstructed standby image size mismatch: expected {}, got {}",
                expected, actual
            ),
            Self::TargetHashMismatch { .. } => {
                f.write_str("reconstructed standby image SHA-256 mismatch; standby not marked bootable")
            }
            Self::ArithmeticOverflow => f.write_str("integer overflow while applying delta plan"),
            Self::NoHealthyFallbackSlot => {
                f.write_str("cannot roll back: fallback slot is not healthy")
            }
            Self::SlotNotBootable { slot } => {
                write!(f, "slot {} is not in a bootable state", slot)
            }
            Self::ActiveSlotUnconfirmed { slot } => {
                write!(f, "running slot {} is not confirmed healthy yet", slot)
            }
        }
    }
}

/// Signed OTA manifest authorizing a verified `hotswap` delta update.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SignedOtaManifest {
    pub version: String,
    pub channel: OtaChannel,
    pub security_epoch: u64,
    pub source_image_sha256: [u8; 32],
    pub target_image_sha256: [u8; 32],
    pub target_image_size: u64,
    pub delta_plan_sha256: [u8; 32],
    pub signatures: Vec<ManifestSignature>,
}

impl SignedOtaManifest {
    /// Constructs an unsigned OTA manifest bound to a concrete `DeltaChunkPlan`.
    pub fn from_plan(
        version: impl Into<String>,
        channel: OtaChannel,
        security_epoch: u64,
        plan: &DeltaChunkPlan,
    ) -> Self {
        Self {
            version: version.into(),
            channel,
            security_epoch,
            source_image_sha256: plan.source_image_sha256,
            target_image_sha256: plan.target_image_sha256,
            target_image_size: plan.target_image_size,
            delta_plan_sha256: plan.canonical_digest(),
            signatures: Vec::new(),
        }
    }

    /// Deterministically serializes all signed manifest fields with explicit length prefixes.
    pub fn canonical_payload_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(140 + self.version.len());
        out.extend_from_slice(OTA_MANIFEST_DOMAIN);
        push_len_prefixed(&mut out, self.version.as_bytes());
        out.push(self.channel.tag_byte());
        out.extend_from_slice(&self.security_epoch.to_le_bytes());
        out.extend_from_slice(&self.source_image_sha256);
        out.extend_from_slice(&self.target_image_sha256);
        out.extend_from_slice(&self.target_image_size.to_le_bytes());
        out.extend_from_slice(&self.delta_plan_sha256);
        out
    }

    /// Computes the SHA-256 digest over `canonical_payload_bytes()` (zero-allocation streaming).
    pub fn canonical_digest(&self) -> [u8; 32] {
        let mut hdr = [0u8; 12];
        hdr[0..8].copy_from_slice(OTA_MANIFEST_DOMAIN);
        hdr[8..12].copy_from_slice(&(self.version.len() as u32).to_le_bytes());

        let mut tail = [0u8; 113];
        tail[0] = self.channel.tag_byte();
        tail[1..9].copy_from_slice(&self.security_epoch.to_le_bytes());
        tail[9..41].copy_from_slice(&self.source_image_sha256);
        tail[41..73].copy_from_slice(&self.target_image_sha256);
        tail[73..81].copy_from_slice(&self.target_image_size.to_le_bytes());
        tail[81..113].copy_from_slice(&self.delta_plan_sha256);

        let mut hasher = Sha256::new();
        hasher.update(hdr);
        hasher.update(self.version.as_bytes());
        hasher.update(tail);
        hasher.finalize().into()
    }

    /// Signs this manifest using a hybrid `Ed25519 + ML-DSA-87` release key.
    pub fn sign_with_hybrid(
        &mut self,
        key_id: impl Into<String>,
        sk: &HybridSignKey,
    ) -> Result<(), OtaError> {
        let id = key_id.into();
        let digest = self.canonical_digest();
        let hsig = with_signature_transcript(&id, &digest, |transcript| {
            sk.sign(OTA_SIGNATURE_DOMAIN, transcript)
        })
        .map_err(|_| OtaError::InvalidSignature { key_id: id.clone() })?;
        self.signatures.push(ManifestSignature {
            key_id: id,
            signature: OtaSignature::Hybrid(hsig),
        });
        Ok(())
    }

    /// Signs this manifest using a transitional `Ed25519` secret seed.
    pub fn sign_with_ed25519(&mut self, key_id: impl Into<String>, seed: &[u8; 32]) {
        let id = key_id.into();
        let digest = self.canonical_digest();
        let kp = ed25519_compact::KeyPair::from_seed(ed25519_compact::Seed::new(*seed));
        let sig = with_signature_transcript(&id, &digest, |transcript| kp.sk.sign(transcript, None));
        let mut raw = [0u8; 64];
        raw.copy_from_slice(sig.as_ref());
        self.signatures.push(ManifestSignature {
            key_id: id,
            signature: OtaSignature::Ed25519(raw),
        });
    }
}

/// Receipt produced when `OtaFeedClient::verify_manifest` succeeds.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VerifiedManifestReceipt {
    pub version: String,
    pub channel: OtaChannel,
    pub security_epoch: u64,
    pub manifest_digest: [u8; 32],
    pub approved_by: Vec<String>,
}

/// A single operation in a chunked A/B delta patch plan.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DeltaChunk {
    /// Copy `len` unmodified bytes from active slot (`SlotA`) starting at `src_offset`.
    CopyFromSlotA { src_offset: u64, len: u64 },
    /// Emit patched bytes directly into standby slot (`SlotB`), guarded by per-chunk SHA-256.
    PatchDeltaBytes {
        data: Vec<u8>,
        chunk_sha256: [u8; 32],
    },
}

impl DeltaChunk {
    /// Helper that builds a `PatchDeltaBytes` chunk with its exact SHA-256 digest.
    pub fn patch_bytes(data: Vec<u8>) -> Self {
        let chunk_sha256 = sha256(&data);
        Self::PatchDeltaBytes { data, chunk_sha256 }
    }
}

/// Chunked delta patch plan targeting the standby A/B slot.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeltaChunkPlan {
    pub source_image_sha256: [u8; 32],
    pub source_image_size: u64,
    pub target_image_sha256: [u8; 32],
    pub target_image_size: u64,
    pub chunks: Vec<DeltaChunk>,
}

impl DeltaChunkPlan {
    /// Plans a chunked delta from `slot_a` to `target_image` using fixed `chunk_size` windows.
    ///
    /// Identical blocks emit `DeltaChunk::CopyFromSlotA`; differing or newly appended blocks
    /// emit `DeltaChunk::PatchDeltaBytes` with per-chunk SHA-256 verification.
    ///
    /// Streams both SHA-256 image digests in a single L1-cache-hot pass and shares SHA-256
    /// state across any identical leading prefix until first divergence.
    pub fn from_images(slot_a: &[u8], target_image: &[u8], chunk_size: usize) -> Self {
        let step = chunk_size.max(1);
        let mut chunks = Vec::new();
        let mut offset = 0usize;

        let mut tgt_hasher = Sha256::new();
        let mut src_hasher: Option<Sha256> = None;
        let mut src_hashed_len = 0usize;

        while offset < target_image.len() {
            let end = offset.saturating_add(step).min(target_image.len());
            let target_slice = &target_image[offset..end];
            let len = target_slice.len();

            let matches_slot_a = end <= slot_a.len() && &slot_a[offset..end] == target_slice;
            if matches_slot_a {
                tgt_hasher.update(target_slice);
                if let Some(ref mut sh) = src_hasher {
                    sh.update(target_slice);
                }
                src_hashed_len = end;

                // Coalesce contiguous CopyFromSlotA chunks to keep plans compact.
                if let Some(DeltaChunk::CopyFromSlotA {
                    src_offset,
                    len: prev_len,
                }) = chunks.last_mut()
                {
                    if src_offset.saturating_add(*prev_len) == offset as u64 {
                        *prev_len = prev_len.saturating_add(len as u64);
                        offset = end;
                        continue;
                    }
                }
                chunks.push(DeltaChunk::CopyFromSlotA {
                    src_offset: offset as u64,
                    len: len as u64,
                });
            } else {
                if src_hasher.is_none() {
                    src_hasher = Some(tgt_hasher.clone());
                }
                tgt_hasher.update(target_slice);
                if src_hashed_len < slot_a.len() {
                    let src_end = end.min(slot_a.len());
                    if src_end > src_hashed_len {
                        src_hasher
                            .as_mut()
                            .unwrap()
                            .update(&slot_a[src_hashed_len..src_end]);
                        src_hashed_len = src_end;
                    }
                }
                chunks.push(DeltaChunk::patch_bytes(target_slice.to_vec()));
            }
            offset = end;
        }

        let (source_image_sha256, target_image_sha256) = match src_hasher {
            Some(mut sh) => {
                if src_hashed_len < slot_a.len() {
                    sh.update(&slot_a[src_hashed_len..]);
                }
                (sh.finalize().into(), tgt_hasher.finalize().into())
            }
            None => {
                if src_hashed_len == slot_a.len() {
                    let h: [u8; 32] = tgt_hasher.finalize().into();
                    (h, h)
                } else {
                    let mut sh = tgt_hasher.clone();
                    sh.update(&slot_a[src_hashed_len..]);
                    (sh.finalize().into(), tgt_hasher.finalize().into())
                }
            }
        };

        Self {
            source_image_sha256,
            source_image_size: slot_a.len() as u64,
            target_image_sha256,
            target_image_size: target_image.len() as u64,
            chunks,
        }
    }

    /// Computes a deterministic SHA-256 commitment over the full chunk plan (zero-allocation streaming).
    pub fn canonical_digest(&self) -> [u8; 32] {
        let mut hasher = Sha256::new();
        let mut hdr = [0u8; 96];
        hdr[0..8].copy_from_slice(OTA_PLAN_DOMAIN);
        hdr[8..40].copy_from_slice(&self.source_image_sha256);
        hdr[40..48].copy_from_slice(&self.source_image_size.to_le_bytes());
        hdr[48..80].copy_from_slice(&self.target_image_sha256);
        hdr[80..88].copy_from_slice(&self.target_image_size.to_le_bytes());
        hdr[88..96].copy_from_slice(&(self.chunks.len() as u64).to_le_bytes());
        hasher.update(hdr);

        // Batch small chunk headers on the stack before updating SHA-256.
        let mut scratch = [0u8; 512];
        let mut sp = 0usize;

        for chunk in &self.chunks {
            match chunk {
                DeltaChunk::CopyFromSlotA { src_offset, len } => {
                    if sp + 17 > scratch.len() {
                        hasher.update(&scratch[..sp]);
                        sp = 0;
                    }
                    scratch[sp] = 0x01;
                    scratch[sp + 1..sp + 9].copy_from_slice(&src_offset.to_le_bytes());
                    scratch[sp + 9..sp + 17].copy_from_slice(&len.to_le_bytes());
                    sp += 17;
                }
                DeltaChunk::PatchDeltaBytes { data, chunk_sha256 } => {
                    if sp + 37 > scratch.len() {
                        hasher.update(&scratch[..sp]);
                        sp = 0;
                    }
                    scratch[sp] = 0x02;
                    scratch[sp + 1..sp + 33].copy_from_slice(chunk_sha256);
                    scratch[sp + 33..sp + 37].copy_from_slice(&(data.len() as u32).to_le_bytes());
                    sp += 37;
                    if data.len() <= scratch.len() - sp {
                        scratch[sp..sp + data.len()].copy_from_slice(data);
                        sp += data.len();
                    } else {
                        hasher.update(&scratch[..sp]);
                        sp = 0;
                        hasher.update(data);
                    }
                }
            }
        }
        if sp > 0 {
            hasher.update(&scratch[..sp]);
        }
        hasher.finalize().into()
    }

    /// Encodes the delta plan into deterministic `SXDLT\x01` binary wire bytes in a single allocation.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut exact_len = 90usize;
        for chunk in &self.chunks {
            exact_len = exact_len.saturating_add(match chunk {
                DeltaChunk::CopyFromSlotA { .. } => 17,
                DeltaChunk::PatchDeltaBytes { data, .. } => 37usize.saturating_add(data.len()),
            });
        }
        let mut out = Vec::with_capacity(exact_len);
        let mut hdr = [0u8; 90];
        hdr[0..6].copy_from_slice(DELTA_PLAN_WIRE_MAGIC);
        hdr[6..38].copy_from_slice(&self.source_image_sha256);
        hdr[38..46].copy_from_slice(&self.source_image_size.to_le_bytes());
        hdr[46..78].copy_from_slice(&self.target_image_sha256);
        hdr[78..86].copy_from_slice(&self.target_image_size.to_le_bytes());
        hdr[86..90].copy_from_slice(&(self.chunks.len() as u32).to_le_bytes());
        out.extend_from_slice(&hdr);

        for chunk in &self.chunks {
            match chunk {
                DeltaChunk::CopyFromSlotA { src_offset, len } => {
                    let mut entry = [0u8; 17];
                    entry[0] = 0x01;
                    entry[1..9].copy_from_slice(&src_offset.to_le_bytes());
                    entry[9..17].copy_from_slice(&len.to_le_bytes());
                    out.extend_from_slice(&entry);
                }
                DeltaChunk::PatchDeltaBytes { data, chunk_sha256 } => {
                    let mut entry = [0u8; 37];
                    entry[0] = 0x02;
                    entry[1..33].copy_from_slice(chunk_sha256);
                    entry[33..37].copy_from_slice(&(data.len() as u32).to_le_bytes());
                    out.extend_from_slice(&entry);
                    out.extend_from_slice(data);
                }
            }
        }
        out
    }

    /// Decodes a `SXDLT\x01` binary wire payload, enforcing bounds and trailing-byte checks.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, OtaError> {
        if bytes.len() < 90 || &bytes[..6] != DELTA_PLAN_WIRE_MAGIC {
            return Err(OtaError::MalformedPlan);
        }
        let (hdr, mut rem) = bytes.split_at(90);
        let source_image_sha256: [u8; 32] = hdr[6..38].try_into().unwrap();
        let source_image_size = u64::from_le_bytes(hdr[38..46].try_into().unwrap());
        let target_image_sha256: [u8; 32] = hdr[46..78].try_into().unwrap();
        let target_image_size = u64::from_le_bytes(hdr[78..86].try_into().unwrap());
        let count = u32::from_le_bytes(hdr[86..90].try_into().unwrap()) as usize;

        // Exact minimum encoded size per chunk is 17 bytes (CopyFromSlotA); prevents pre-allocation bombs.
        if count > rem.len() / 17 {
            return Err(OtaError::MalformedPlan);
        }
        let mut chunks = Vec::with_capacity(count);
        for _ in 0..count {
            let (&tag, after_tag) = rem.split_first().ok_or(OtaError::MalformedPlan)?;
            rem = after_tag;
            match tag {
                0x01 => {
                    if rem.len() < 16 {
                        return Err(OtaError::MalformedPlan);
                    }
                    let (body, rest) = rem.split_at(16);
                    rem = rest;
                    let src_offset = u64::from_le_bytes(body[0..8].try_into().unwrap());
                    let len = u64::from_le_bytes(body[8..16].try_into().unwrap());
                    chunks.push(DeltaChunk::CopyFromSlotA { src_offset, len });
                }
                0x02 => {
                    if rem.len() < 36 {
                        return Err(OtaError::MalformedPlan);
                    }
                    let (chdr, rest) = rem.split_at(36);
                    let chunk_sha256: [u8; 32] = chdr[0..32].try_into().unwrap();
                    let len = u32::from_le_bytes(chdr[32..36].try_into().unwrap()) as usize;
                    if rest.len() < len {
                        return Err(OtaError::MalformedPlan);
                    }
                    let (data_slice, after_data) = rest.split_at(len);
                    rem = after_data;
                    chunks.push(DeltaChunk::PatchDeltaBytes {
                        data: data_slice.to_vec(),
                        chunk_sha256,
                    });
                }
                _ => return Err(OtaError::MalformedPlan),
            }
        }
        if !rem.is_empty() {
            return Err(OtaError::MalformedPlan);
        }
        Ok(Self {
            source_image_sha256,
            source_image_size,
            target_image_sha256,
            target_image_size,
            chunks,
        })
    }

    /// Applies the chunk plan against `slot_a`, verifying source hash, every delta chunk hash,
    /// strict size bounds, and the final reconstructed image SHA-256.
    pub fn apply_to_standby(
        &self,
        slot_a: &[u8],
        max_image_bytes: usize,
    ) -> Result<Vec<u8>, OtaError> {
        self.apply_to_standby_with_hash(slot_a, max_image_bytes)
            .map(|(standby, _)| standby)
    }

    /// Internal single-pass reconstruction returning both the verified standby image and its SHA-256.
    fn apply_to_standby_with_hash(
        &self,
        slot_a: &[u8],
        max_image_bytes: usize,
    ) -> Result<(Vec<u8>, [u8; 32]), OtaError> {
        // Identify maximal leading identity-copy prefix from SlotA[0..] so source and target
        // SHA-256 share that prefix state without re-hashing unchanged leading blocks.
        let mut prefix_chunks = 0usize;
        let mut prefix_bytes = 0usize;
        for chunk in &self.chunks {
            if let DeltaChunk::CopyFromSlotA { src_offset, len } = chunk {
                if *src_offset == prefix_bytes as u64 {
                    if let Ok(count) = usize::try_from(*len) {
                        if let Some(next) = prefix_bytes.checked_add(count) {
                            if next <= slot_a.len() && next <= max_image_bytes {
                                prefix_bytes = next;
                                prefix_chunks += 1;
                                continue;
                            }
                        }
                    }
                }
            }
            break;
        }

        let mut src_hasher = Sha256::new();
        if prefix_bytes > 0 {
            src_hasher.update(&slot_a[..prefix_bytes]);
        }
        let mut target_hasher = src_hasher.clone();
        if prefix_bytes < slot_a.len() {
            src_hasher.update(&slot_a[prefix_bytes..]);
        }
        let actual_source_hash: [u8; 32] = src_hasher.finalize().into();

        if slot_a.len() as u64 != self.source_image_size
            || !constant_time_eq(&actual_source_hash, &self.source_image_sha256)
        {
            return Err(OtaError::SourceHashMismatch {
                expected: self.source_image_sha256,
                actual: actual_source_hash,
            });
        }

        if self.target_image_size > max_image_bytes as u64 {
            return Err(OtaError::TargetSizeExceeded {
                max_allowed: max_image_bytes,
                requested: self.target_image_size,
            });
        }
        let expected_size = usize::try_from(self.target_image_size)
            .map_err(|_| OtaError::ArithmeticOverflow)?;

        // Bound pre-allocation by actual chunk output bytes to prevent OOM bombs where
        // target_image_size claims 64 MiB on a plan with zero or tiny chunks.
        let mut planned_bytes = 0usize;
        for chunk in &self.chunks {
            let n = match chunk {
                DeltaChunk::CopyFromSlotA { len, .. } => {
                    usize::try_from(*len).unwrap_or(usize::MAX)
                }
                DeltaChunk::PatchDeltaBytes { data, .. } => data.len(),
            };
            planned_bytes = planned_bytes.saturating_add(n);
            if planned_bytes >= expected_size {
                planned_bytes = expected_size;
                break;
            }
        }
        let mut standby = Vec::with_capacity(planned_bytes);
        if prefix_bytes > 0 {
            standby.extend_from_slice(&slot_a[..prefix_bytes]);
        }

        for (idx, chunk) in self.chunks.iter().enumerate().skip(prefix_chunks) {
            match chunk {
                DeltaChunk::CopyFromSlotA { src_offset, len } => {
                    let start = usize::try_from(*src_offset)
                        .map_err(|_| OtaError::ArithmeticOverflow)?;
                    let count =
                        usize::try_from(*len).map_err(|_| OtaError::ArithmeticOverflow)?;
                    let end = start.checked_add(count).ok_or(OtaError::ArithmeticOverflow)?;
                    if end > slot_a.len() {
                        return Err(OtaError::ChunkOutOfBounds {
                            chunk_index: idx,
                            offset: *src_offset,
                            len: *len,
                            source_len: slot_a.len(),
                        });
                    }
                    let next_len = standby
                        .len()
                        .checked_add(count)
                        .ok_or(OtaError::ArithmeticOverflow)?;
                    if next_len > max_image_bytes {
                        return Err(OtaError::TargetSizeExceeded {
                            max_allowed: max_image_bytes,
                            requested: next_len as u64,
                        });
                    }
                    let src = &slot_a[start..end];
                    target_hasher.update(src);
                    standby.extend_from_slice(src);
                }
                DeltaChunk::PatchDeltaBytes { data, chunk_sha256 } => {
                    let actual_chunk_hash = sha256(data);
                    if !constant_time_eq(&actual_chunk_hash, chunk_sha256) {
                        return Err(OtaError::ChunkHashMismatch {
                            chunk_index: idx,
                            expected: *chunk_sha256,
                            actual: actual_chunk_hash,
                        });
                    }
                    let next_len = standby
                        .len()
                        .checked_add(data.len())
                        .ok_or(OtaError::ArithmeticOverflow)?;
                    if next_len > max_image_bytes {
                        return Err(OtaError::TargetSizeExceeded {
                            max_allowed: max_image_bytes,
                            requested: next_len as u64,
                        });
                    }
                    target_hasher.update(data);
                    standby.extend_from_slice(data);
                }
            }
        }

        if standby.len() != expected_size {
            return Err(OtaError::TargetSizeMismatch {
                expected: expected_size,
                actual: standby.len(),
            });
        }

        let actual_target_hash: [u8; 32] = target_hasher.finalize().into();
        if !constant_time_eq(&actual_target_hash, &self.target_image_sha256) {
            return Err(OtaError::TargetHashMismatch {
                expected: self.target_image_sha256,
                actual: actual_target_hash,
            });
        }

        Ok((standby, actual_target_hash))
    }
}

/// Artifact returned after a verified delta is staged into the standby A/B slot.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StagedHotswapArtifact {
    pub target_slot: BootSlot,
    pub version: String,
    pub security_epoch: u64,
    pub image_sha256: [u8; 32],
    pub image_bytes: Vec<u8>,
    pub approved_by: Vec<String>,
    pub reboot_required: bool,
}

/// A/B slot boot-attempt tracker, promotion gate, and automatic rollback controller.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SlotHealthController {
    active_slot: BootSlot,
    slot_a: SlotMetadata,
    slot_b: SlotMetadata,
    max_boot_attempts: u8,
}

impl SlotHealthController {
    /// Initializes A/B slot health with `SlotA` `Healthy` and `SlotB` `Unbootable`.
    pub fn new(initial_epoch: u64, initial_image_sha256: [u8; 32]) -> Self {
        Self {
            active_slot: BootSlot::SlotA,
            slot_a: SlotMetadata {
                slot: BootSlot::SlotA,
                state: SlotState::Healthy,
                security_epoch: initial_epoch,
                image_sha256: initial_image_sha256,
                boot_attempts: 0,
            },
            slot_b: SlotMetadata {
                slot: BootSlot::SlotB,
                state: SlotState::Unbootable,
                security_epoch: 0,
                image_sha256: [0u8; 32],
                boot_attempts: 0,
            },
            max_boot_attempts: DEFAULT_MAX_BOOT_ATTEMPTS,
        }
    }

    /// Reconstructs controller state from persisted boot-slot metadata.
    pub fn from_persisted(
        active_slot: BootSlot,
        slot_a: SlotMetadata,
        slot_b: SlotMetadata,
        max_boot_attempts: u8,
    ) -> Self {
        Self {
            active_slot,
            slot_a,
            slot_b,
            max_boot_attempts: max_boot_attempts.max(1),
        }
    }

    /// Configures the failed-boot limit before automatic rollback (minimum 1).
    pub fn with_max_boot_attempts(mut self, max_attempts: u8) -> Self {
        self.max_boot_attempts = max_attempts.max(1);
        self
    }

    /// Currently selected boot slot.
    pub const fn active_slot(&self) -> BootSlot {
        self.active_slot
    }

    /// Opposite standby slot targeted by the next `hotswap` delta.
    pub const fn standby_slot(&self) -> BootSlot {
        self.active_slot.other()
    }

    /// Configured maximum boot attempts before automatic rollback.
    pub const fn max_boot_attempts(&self) -> u8 {
        self.max_boot_attempts
    }

    /// Returns metadata for the specified slot.
    pub fn slot_meta(&self, slot: BootSlot) -> &SlotMetadata {
        match slot {
            BootSlot::SlotA => &self.slot_a,
            BootSlot::SlotB => &self.slot_b,
        }
    }

    fn slot_meta_mut(&mut self, slot: BootSlot) -> &mut SlotMetadata {
        match slot {
            BootSlot::SlotA => &mut self.slot_a,
            BootSlot::SlotB => &mut self.slot_b,
        }
    }

    /// Highest `Healthy` security epoch across both slots.
    pub fn highest_healthy_epoch(&self) -> u64 {
        let a = if self.slot_a.state == SlotState::Healthy {
            self.slot_a.security_epoch
        } else {
            0
        };
        let b = if self.slot_b.state == SlotState::Healthy {
            self.slot_b.security_epoch
        } else {
            0
        };
        a.max(b)
    }

    /// Marks the standby slot bootable (`StagedUnverified`) after SHA-256 verification succeeds,
    /// switching `active_slot` to standby for the upcoming `Reboot`.
    pub fn mark_standby_bootable(
        &mut self,
        security_epoch: u64,
        image_sha256: [u8; 32],
    ) -> Result<BootSlot, OtaError> {
        // The standby slot is the fallback while the running slot is still
        // unverified: overwriting it would leave no healthy slot to roll back to.
        if self.slot_meta(self.active_slot).state != SlotState::Healthy {
            return Err(OtaError::ActiveSlotUnconfirmed {
                slot: self.active_slot,
            });
        }
        let floor = self.highest_healthy_epoch();
        if security_epoch < floor {
            return Err(OtaError::RollbackEpochRefused {
                current_epoch: floor,
                manifest_epoch: security_epoch,
            });
        }

        let target = self.standby_slot();
        let meta = self.slot_meta_mut(target);
        meta.state = SlotState::StagedUnverified;
        meta.security_epoch = security_epoch;
        meta.image_sha256 = image_sha256;
        meta.boot_attempts = 0;
        self.active_slot = target;
        Ok(target)
    }

    /// Records a failed boot attempt on the active unverified slot (e.g., watchdog reset or
    /// early crash before userspace health-check). Automatically rolls back to the healthy
    /// fallback slot once `boot_attempts >= max_boot_attempts`.
    pub fn record_boot_failure(&mut self) -> Result<BootOutcome, OtaError> {
        let active = self.active_slot;
        let max_attempts = self.max_boot_attempts;

        match self.slot_meta(active).state {
            SlotState::Unbootable => Err(OtaError::SlotNotBootable { slot: active }),
            SlotState::Healthy => {
                let attempts = self.slot_meta(active).boot_attempts;
                Ok(BootOutcome::BootAttemptRecorded {
                    slot: active,
                    attempts,
                    max_attempts,
                })
            }
            SlotState::StagedUnverified => {
                let next_attempts = self.slot_meta(active).boot_attempts.saturating_add(1);
                self.slot_meta_mut(active).boot_attempts = next_attempts;

                if next_attempts >= max_attempts {
                    let fallback = active.other();
                    let fallback_meta = self.slot_meta(fallback);
                    if fallback_meta.state != SlotState::Healthy {
                        return Err(OtaError::NoHealthyFallbackSlot);
                    }
                    let fallback_epoch = fallback_meta.security_epoch;
                    self.slot_meta_mut(active).state = SlotState::Unbootable;
                    self.active_slot = fallback;
                    Ok(BootOutcome::RolledBack {
                        failed_slot: active,
                        fallback_slot: fallback,
                        fallback_epoch,
                    })
                } else {
                    Ok(BootOutcome::BootAttemptRecorded {
                        slot: active,
                        attempts: next_attempts,
                        max_attempts,
                    })
                }
            }
        }
    }

    /// Promotes the active `StagedUnverified` slot to `Healthy` upon the first clean
    /// userspace health-check after `Reboot`.
    pub fn confirm_userspace_health(&mut self) -> Result<BootOutcome, OtaError> {
        let active = self.active_slot;
        let meta = self.slot_meta_mut(active);
        match meta.state {
            SlotState::Unbootable => Err(OtaError::SlotNotBootable { slot: active }),
            SlotState::Healthy | SlotState::StagedUnverified => {
                meta.state = SlotState::Healthy;
                meta.boot_attempts = 0;
                Ok(BootOutcome::PromotedHealthy {
                    slot: active,
                    security_epoch: meta.security_epoch,
                })
            }
        }
    }
}

/// Patchwork OTA feed client combining asymmetric Ed25519 / hybrid PQ trust-store
/// verification, optional SLH-DSA root delegation, anti-rollback enforcement, chunked
/// delta staging, and A/B `SlotHealthController`.
#[derive(Clone)]
pub struct OtaFeedClient {
    channel: OtaChannel,
    current_epoch: u64,
    signature_threshold: usize,
    max_image_bytes: usize,
    pinned_root: Option<RootVerifyKey>,
    keys: FlatStrMap<TrustedOtaKey>,
    health: SlotHealthController,
}

impl OtaFeedClient {
    /// Creates a new `OtaFeedClient` pinned to `channel` and `initial_epoch`.
    pub fn new(channel: OtaChannel, initial_epoch: u64, active_image_sha256: [u8; 32]) -> Self {
        let seed =
            u64::from_le_bytes(active_image_sha256[..8].try_into().unwrap()) ^ 0x517C_C1B7_2722_0A95;
        Self {
            channel,
            current_epoch: initial_epoch,
            signature_threshold: 1,
            max_image_bytes: DEFAULT_MAX_IMAGE_BYTES,
            pinned_root: None,
            keys: FlatStrMap::with_seed(seed),
            health: SlotHealthController::new(initial_epoch, active_image_sha256),
        }
    }

    /// Pins an offline `Ed25519 + SLH-DSA-SHAKE-256f` root key for verifying [`RootDelegation`]s.
    pub fn with_pinned_root(mut self, root: RootVerifyKey) -> Self {
        self.pinned_root = Some(root);
        self
    }

    /// Sets the M-of-N signature threshold required to accept an OTA manifest.
    pub fn with_signature_threshold(mut self, threshold: usize) -> Result<Self, OtaError> {
        if threshold == 0 {
            return Err(OtaError::InvalidThreshold { threshold });
        }
        self.signature_threshold = threshold;
        Ok(self)
    }

    /// Sets the maximum reconstructed standby image size in bytes.
    pub fn with_max_image_bytes(mut self, max_bytes: usize) -> Self {
        self.max_image_bytes = max_bytes;
        self
    }

    /// Verifies and installs a [`RootDelegation`] signed by the pinned `SLH-DSA` root key.
    pub fn install_root_delegation(&mut self, delegation: &RootDelegation) -> Result<(), OtaError> {
        let root = self.pinned_root.as_ref().ok_or(OtaError::NoPinnedRoot)?;
        delegation
            .verify(root)
            .map_err(|_| OtaError::InvalidRootDelegation)?;
        if delegation.channel != self.channel {
            return Err(OtaError::ChannelMismatch {
                expected: self.channel,
                actual: delegation.channel,
            });
        }
        let key = TrustedOtaKey {
            key_id: delegation.key_id.clone(),
            verifying_key: OtaVerifyKey::Hybrid(delegation.release_vk.clone()),
            status: OtaKeyStatus::Active,
            not_before_epoch: Some(delegation.not_before_epoch),
            expires_epoch: delegation.not_after_epoch.checked_add(1),
        };
        self.add_trusted_key(key)
    }

    /// Registers a trusted OTA release verifying key.
    pub fn add_trusted_key(&mut self, key: TrustedOtaKey) -> Result<(), OtaError> {
        if self.keys.contains_key(&key.key_id) {
            return Err(OtaError::DuplicateKeyId { key_id: key.key_id });
        }
        self.keys.insert(key.key_id.clone(), key);
        Ok(())
    }

    /// Permanently revokes a registered OTA release verifying key.
    pub fn revoke_key(&mut self, key_id: &str) -> Result<(), OtaError> {
        let key = self.keys.get_mut(key_id).ok_or_else(|| OtaError::UnknownKey {
            key_id: key_id.to_string(),
        })?;
        key.status = OtaKeyStatus::Revoked;
        Ok(())
    }

    /// Subscribed OTA feed channel.
    pub const fn channel(&self) -> OtaChannel {
        self.channel
    }

    /// Current monotonic anti-rollback security epoch floor.
    pub const fn current_epoch(&self) -> u64 {
        self.current_epoch
    }

    /// Read-only access to the A/B `SlotHealthController`.
    pub const fn health(&self) -> &SlotHealthController {
        &self.health
    }

    /// Mutable access to the A/B `SlotHealthController`.
    pub fn health_mut(&mut self) -> &mut SlotHealthController {
        &mut self.health
    }

    /// Verifies channel match, monotonic anti-rollback epoch, and M-of-N asymmetric signatures.
    pub fn verify_manifest(
        &self,
        manifest: &SignedOtaManifest,
    ) -> Result<VerifiedManifestReceipt, OtaError> {
        if manifest.channel != self.channel {
            return Err(OtaError::ChannelMismatch {
                expected: self.channel,
                actual: manifest.channel,
            });
        }

        if manifest.security_epoch < self.current_epoch {
            return Err(OtaError::RollbackEpochRefused {
                current_epoch: self.current_epoch,
                manifest_epoch: manifest.security_epoch,
            });
        }

        let digest = manifest.canonical_digest();
        let mut large_seen = if manifest.signatures.len() > 16 {
            Some(BTreeSet::<&str>::new())
        } else {
            None
        };
        let mut approved_by = Vec::with_capacity(manifest.signatures.len().min(64));

        for (idx, sig) in manifest.signatures.iter().enumerate() {
            let is_dup = match large_seen.as_mut() {
                Some(set) => !set.insert(sig.key_id.as_str()),
                None => manifest.signatures[..idx]
                    .iter()
                    .any(|prev| prev.key_id == sig.key_id),
            };
            if is_dup {
                return Err(OtaError::DuplicateSigner {
                    key_id: sig.key_id.clone(),
                });
            }

            let key = self
                .keys
                .get(&sig.key_id)
                .ok_or_else(|| OtaError::UnknownKey {
                    key_id: sig.key_id.clone(),
                })?;

            key.check_usable(manifest.security_epoch)?;

            with_signature_transcript(&key.key_id, &digest, |transcript| {
                key.verify_transcript(transcript, &sig.signature)
            })?;

            approved_by.push(sig.key_id.clone());
        }

        if approved_by.len() < self.signature_threshold {
            return Err(OtaError::InsufficientSignatures {
                required: self.signature_threshold,
                valid: approved_by.len(),
            });
        }

        Ok(VerifiedManifestReceipt {
            version: manifest.version.clone(),
            channel: manifest.channel,
            security_epoch: manifest.security_epoch,
            manifest_digest: digest,
            approved_by,
        })
    }

    /// Verifies `manifest`, validates `plan` against `manifest`, applies delta chunks into
    /// the standby slot, checks final image SHA-256, and ONLY THEN marks the standby slot
    /// bootable for `Reboot`.
    pub fn stage_hotswap_delta(
        &mut self,
        manifest: &SignedOtaManifest,
        plan: &DeltaChunkPlan,
        active_slot_image: &[u8],
    ) -> Result<StagedHotswapArtifact, OtaError> {
        let receipt = self.verify_manifest(manifest)?;

        let actual_plan_digest = plan.canonical_digest();
        if !constant_time_eq(&actual_plan_digest, &manifest.delta_plan_sha256) {
            return Err(OtaError::PlanDigestMismatch {
                expected: manifest.delta_plan_sha256,
                actual: actual_plan_digest,
            });
        }

        if !constant_time_eq(&plan.source_image_sha256, &manifest.source_image_sha256)
            || !constant_time_eq(&plan.target_image_sha256, &manifest.target_image_sha256)
            || plan.target_image_size != manifest.target_image_size
        {
            return Err(OtaError::ManifestPlanMismatch);
        }

        let (reconstructed, final_sha256) =
            plan.apply_to_standby_with_hash(active_slot_image, self.max_image_bytes)?;
        if !constant_time_eq(&final_sha256, &manifest.target_image_sha256) {
            return Err(OtaError::TargetHashMismatch {
                expected: manifest.target_image_sha256,
                actual: final_sha256,
            });
        }

        let target_slot = self
            .health
            .mark_standby_bootable(manifest.security_epoch, final_sha256)?;

        Ok(StagedHotswapArtifact {
            target_slot,
            version: receipt.version,
            security_epoch: receipt.security_epoch,
            image_sha256: final_sha256,
            image_bytes: reconstructed,
            approved_by: receipt.approved_by,
            reboot_required: true,
        })
    }

    /// Confirms clean userspace health after `Reboot`, promoting the active standby slot to
    /// `Healthy` and latching the monotonic anti-rollback `current_epoch`.
    pub fn confirm_boot_health(&mut self) -> Result<BootOutcome, OtaError> {
        let outcome = self.health.confirm_userspace_health()?;
        if let BootOutcome::PromotedHealthy { security_epoch, .. } = &outcome {
            if *security_epoch > self.current_epoch {
                self.current_epoch = *security_epoch;
            }
        }
        Ok(outcome)
    }

    /// Records a failed boot attempt on the active unverified slot, automatically rolling
    /// back to the last `Healthy` slot once `max_boot_attempts` (default 3) is reached.
    pub fn record_boot_failure(&mut self) -> Result<BootOutcome, OtaError> {
        self.health.record_boot_failure()
    }
}

// ============================================================================
// Pure-Rust FIPS 180-4 SHA-256 & Domain-Separated Transcripts
// ============================================================================

/// Computes standard FIPS 180-4 SHA-256 over `data`.
#[inline]
pub fn sha256(data: &[u8]) -> [u8; 32] {
    Sha256::digest(data).into()
}

/// Builds the domain-separated signature transcript bound to `key_id` and `manifest_digest`.
pub fn signature_transcript(key_id: &str, manifest_digest: &[u8; 32]) -> Vec<u8> {
    let mut msg = Vec::with_capacity(OTA_SIGNATURE_DOMAIN.len() + 4 + key_id.len() + 32);
    msg.extend_from_slice(OTA_SIGNATURE_DOMAIN);
    push_len_prefixed(&mut msg, key_id.as_bytes());
    msg.extend_from_slice(manifest_digest);
    msg
}

/// Zero-allocation stack-buffered signature transcript for key IDs up to 211 bytes.
#[inline]
fn with_signature_transcript<R>(
    key_id: &str,
    manifest_digest: &[u8; 32],
    f: impl FnOnce(&[u8]) -> R,
) -> R {
    const STACK_CAP: usize = 256;
    let id = key_id.as_bytes();
    let total = OTA_SIGNATURE_DOMAIN.len() + 4 + id.len() + 32;
    if total <= STACK_CAP {
        let mut buf = [0u8; STACK_CAP];
        let mut pos = 0usize;
        buf[pos..pos + OTA_SIGNATURE_DOMAIN.len()].copy_from_slice(OTA_SIGNATURE_DOMAIN);
        pos += OTA_SIGNATURE_DOMAIN.len();
        buf[pos..pos + 4].copy_from_slice(&(id.len() as u32).to_le_bytes());
        pos += 4;
        buf[pos..pos + id.len()].copy_from_slice(id);
        pos += id.len();
        buf[pos..pos + 32].copy_from_slice(manifest_digest);
        pos += 32;
        f(&buf[..pos])
    } else {
        let msg = signature_transcript(key_id, manifest_digest);
        f(&msg)
    }
}

/// Constant-time comparison for 32-byte digests.
#[inline]
pub fn constant_time_eq(a: &[u8; 32], b: &[u8; 32]) -> bool {
    constant_time_eq_32(a, b)
}

fn push_len_prefixed(out: &mut Vec<u8>, bytes: &[u8]) {
    let len = bytes.len() as u32;
    out.extend_from_slice(&len.to_le_bytes());
    out.extend_from_slice(bytes);
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;
    use sex_crypt::hybrid::RootSignKey;

    fn hybrid_key(id: &str, seed: u8, expires_epoch: Option<u64>) -> (HybridSignKey, TrustedOtaKey) {
        let sk = HybridSignKey::from_seeds([seed; 32], [seed.wrapping_add(0x40); 32]);
        let tk = TrustedOtaKey::active_hybrid(id, sk.verifying_key(), expires_epoch);
        (sk, tk)
    }

    fn ed_key(id: &str, seed: u8, expires_epoch: Option<u64>) -> ([u8; 32], TrustedOtaKey) {
        let sk_seed = [seed; 32];
        let kp = ed25519_compact::KeyPair::from_seed(ed25519_compact::Seed::new(sk_seed));
        let tk = TrustedOtaKey::active_ed25519(id, *kp.pk, expires_epoch);
        (sk_seed, tk)
    }

    fn make_image(len: usize, seed: u8) -> Vec<u8> {
        let mut out = Vec::with_capacity(len);
        for i in 0..len {
            out.push(((i as u32).wrapping_mul(37).wrapping_add(seed as u32) & 0xFF) as u8);
        }
        out
    }

    #[test]
    fn test_sha256_rfc_vector() {
        let digest = sha256(b"abc");
        let expected_sha256: [u8; 32] = [
            0xba, 0x78, 0x16, 0xbf, 0x8f, 0x01, 0xcf, 0xea, 0x41, 0x41, 0x40, 0xde, 0x5d, 0xae,
            0x22, 0x23, 0xb0, 0x03, 0x61, 0xa3, 0x96, 0x17, 0x7a, 0x9c, 0xb4, 0x10, 0xff, 0x61,
            0xf2, 0x00, 0x15, 0xad,
        ];
        assert_eq!(digest, expected_sha256);
    }

    #[test]
    fn test_delta_plan_wire_roundtrip() {
        let slot_a = make_image(12_288, 0x11);
        let mut target = slot_a.clone();
        for b in &mut target[4096..8192] {
            *b ^= 0x5A;
        }
        target.extend_from_slice(&make_image(1024, 0x77));
        let plan = DeltaChunkPlan::from_images(&slot_a, &target, 4096);
        let wire = plan.to_bytes();
        let decoded = DeltaChunkPlan::from_bytes(&wire).unwrap();
        assert_eq!(decoded, plan);
        assert_eq!(decoded.canonical_digest(), plan.canonical_digest());
        assert_eq!(decoded.apply_to_standby(&slot_a, 64 * 1024).unwrap(), target);
        // Corrupt wire fails cleanly.
        assert_eq!(DeltaChunkPlan::from_bytes(&wire[..wire.len() - 1]), Err(OtaError::MalformedPlan));
    }

    #[test]
    fn test_valid_signed_delta_apply_and_final_sha256_match() {
        let slot_a = make_image(12_288, 0x11);
        let mut target = slot_a.clone();
        for b in &mut target[4096..8192] {
            *b ^= 0x5A;
        }
        target.extend_from_slice(&make_image(1024, 0x77));

        let plan = DeltaChunkPlan::from_images(&slot_a, &target, 4096);
        assert!(plan.chunks.iter().any(|c| matches!(c, DeltaChunk::CopyFromSlotA { .. })));
        assert!(plan.chunks.iter().any(|c| matches!(c, DeltaChunk::PatchDeltaBytes { .. })));

        let (sk, tk) = hybrid_key("rel-stable-1", 0x01, None);
        let mut manifest = SignedOtaManifest::from_plan("2026.12.4", OtaChannel::Stable, 12, &plan);
        manifest.sign_with_hybrid("rel-stable-1", &sk).unwrap();

        let mut client = OtaFeedClient::new(OtaChannel::Stable, 10, sha256(&slot_a));
        client.add_trusted_key(tk).unwrap();

        let staged = client
            .stage_hotswap_delta(&manifest, &plan, &slot_a)
            .expect("valid signed delta must stage cleanly into SlotB");

        assert_eq!(staged.target_slot, BootSlot::SlotB);
        assert_eq!(staged.image_bytes, target);
        assert_eq!(staged.image_sha256, sha256(&target));
        assert!(staged.reboot_required);
        assert_eq!(client.health().active_slot(), BootSlot::SlotB);
        assert_eq!(client.health().slot_meta(BootSlot::SlotB).state, SlotState::StagedUnverified);
        assert_eq!(client.health().slot_meta(BootSlot::SlotA).state, SlotState::Healthy);
    }

    #[test]
    fn test_root_delegated_slhdsa_chain_and_tampered_delta_refusal() {
        let root = RootSignKey::from_seeds([0xA1; 32], [0xA2; 32], [0xA3; 32], [0xA4; 32]);
        let (rel_sk, _) = hybrid_key("rel-root-1", 0x12, None);
        let del = RootDelegation::issue(
            &root,
            "rel-root-1",
            OtaChannel::Stable,
            10,
            20,
            rel_sk.verifying_key(),
        )
        .unwrap();

        let slot_a = make_image(8192, 0x22);
        let mut target = slot_a.clone();
        target[5000] ^= 0xFF;
        let plan = DeltaChunkPlan::from_images(&slot_a, &target, 4096);

        let mut manifest = SignedOtaManifest::from_plan("2026.12.5", OtaChannel::Stable, 15, &plan);
        manifest.sign_with_hybrid("rel-root-1", &rel_sk).unwrap();

        let mut client = OtaFeedClient::new(OtaChannel::Stable, 10, sha256(&slot_a))
            .with_pinned_root(root.verifying_key());
        client.install_root_delegation(&del).unwrap();

        let mut tampered_plan = plan.clone();
        for chunk in &mut tampered_plan.chunks {
            if let DeltaChunk::PatchDeltaBytes { data, .. } = chunk {
                data[0] ^= 0x01;
                break;
            }
        }
        assert!(matches!(
            client.stage_hotswap_delta(&manifest, &tampered_plan, &slot_a),
            Err(OtaError::PlanDigestMismatch { .. })
        ));
        assert_eq!(client.health().active_slot(), BootSlot::SlotA);
        assert_eq!(client.health().slot_meta(BootSlot::SlotB).state, SlotState::Unbootable);

        // Even with valid signature over tampered chunk_sha256, apply_to_standby catches it.
        let mut bad_chunk_manifest =
            SignedOtaManifest::from_plan("2026.12.5", OtaChannel::Stable, 15, &tampered_plan);
        bad_chunk_manifest.sign_with_hybrid("rel-root-1", &rel_sk).unwrap();
        assert!(matches!(
            client.stage_hotswap_delta(&bad_chunk_manifest, &tampered_plan, &slot_a),
            Err(OtaError::ChunkHashMismatch { .. })
        ));
        assert_eq!(client.health().slot_meta(BootSlot::SlotB).state, SlotState::Unbootable);
    }

    #[test]
    fn test_tampered_signature_revoked_and_expired_keys_refused() {
        let slot_a = make_image(4096, 0x33);
        let target = make_image(4096, 0x44);
        let plan = DeltaChunkPlan::from_images(&slot_a, &target, 2048);

        let (k1_sk, k1_tk) = hybrid_key("rel-k1", 0x10, None);
        let (k_rev_sk, k_rev_tk) = hybrid_key("rel-revoked", 0x20, None);
        let (k_exp_seed, k_exp_tk) = ed_key("rel-expired", 0x30, Some(20));

        let mut client = OtaFeedClient::new(OtaChannel::Beta, 10, sha256(&slot_a));
        client.add_trusted_key(k1_tk).unwrap();
        client.add_trusted_key(k_rev_tk).unwrap();
        client.add_trusted_key(k_exp_tk).unwrap();
        client.revoke_key("rel-revoked").unwrap();

        // 1. Tampered signature fails.
        let mut m_tampered = SignedOtaManifest::from_plan("2026.12.6", OtaChannel::Beta, 15, &plan);
        m_tampered.sign_with_hybrid("rel-k1", &k1_sk).unwrap();
        let mut bytes = match &m_tampered.signatures[0].signature {
            OtaSignature::Hybrid(h) => h.to_bytes(),
            _ => unreachable!(),
        };
        bytes[7] ^= 0x80;
        m_tampered.signatures[0].signature = OtaSignature::Hybrid(HybridSignature::from_bytes(&bytes).unwrap());
        assert_eq!(
            client.stage_hotswap_delta(&m_tampered, &plan, &slot_a),
            Err(OtaError::InvalidSignature { key_id: "rel-k1".to_string() })
        );

        // 2. Revoked key -> KeyRevoked.
        let mut m_rev = SignedOtaManifest::from_plan("2026.12.6", OtaChannel::Beta, 15, &plan);
        m_rev.sign_with_hybrid("rel-revoked", &k_rev_sk).unwrap();
        assert_eq!(
            client.verify_manifest(&m_rev),
            Err(OtaError::KeyRevoked { key_id: "rel-revoked".to_string() })
        );

        // 3. Expired key at epoch >= 20 -> KeyExpired.
        let mut m_exp = SignedOtaManifest::from_plan("2026.12.7", OtaChannel::Beta, 20, &plan);
        m_exp.sign_with_ed25519("rel-expired", &k_exp_seed);
        assert_eq!(
            client.verify_manifest(&m_exp),
            Err(OtaError::KeyExpired { key_id: "rel-expired".to_string() })
        );
    }

    #[test]
    fn test_anti_rollback_downgrade_epoch_refused() {
        let slot_a = make_image(4096, 0x55);
        let target = make_image(4096, 0x66);
        let plan = DeltaChunkPlan::from_images(&slot_a, &target, 2048);

        let (sk, tk) = hybrid_key("rel-main", 0x41, None);
        let mut client = OtaFeedClient::new(OtaChannel::Stable, 25, sha256(&slot_a));
        client.add_trusted_key(tk).unwrap();

        let mut m_old = SignedOtaManifest::from_plan("2026.11.9", OtaChannel::Stable, 24, &plan);
        m_old.sign_with_hybrid("rel-main", &sk).unwrap();
        assert_eq!(
            client.stage_hotswap_delta(&m_old, &plan, &slot_a),
            Err(OtaError::RollbackEpochRefused { current_epoch: 25, manifest_epoch: 24 })
        );

        let mut m_new = SignedOtaManifest::from_plan("2026.12.8", OtaChannel::Stable, 30, &plan);
        m_new.sign_with_hybrid("rel-main", &sk).unwrap();
        client.stage_hotswap_delta(&m_new, &plan, &slot_a).unwrap();
        client.confirm_boot_health().unwrap();
        assert_eq!(client.current_epoch(), 30);

        let plan_back = DeltaChunkPlan::from_images(&target, &slot_a, 2048);
        let mut m_regress = SignedOtaManifest::from_plan("2026.12.7", OtaChannel::Stable, 29, &plan_back);
        m_regress.sign_with_hybrid("rel-main", &sk).unwrap();
        assert_eq!(
            client.stage_hotswap_delta(&m_regress, &plan_back, &target),
            Err(OtaError::RollbackEpochRefused { current_epoch: 30, manifest_epoch: 29 })
        );
    }

    #[test]
    fn test_m_of_n_threshold_and_duplicate_signer_rejection() {
        let slot_a = make_image(2048, 0xB1);
        let target = make_image(2048, 0xB2);
        let plan = DeltaChunkPlan::from_images(&slot_a, &target, 1024);

        let (sk1, tk1) = hybrid_key("quorum-1", 0x01, None);
        let (_, tk2) = hybrid_key("quorum-2", 0x02, None);
        let (seed3, tk3) = ed_key("quorum-3", 0x03, None);

        let mut client = OtaFeedClient::new(OtaChannel::Stable, 1, sha256(&slot_a))
            .with_signature_threshold(2)
            .unwrap();
        client.add_trusted_key(tk1).unwrap();
        client.add_trusted_key(tk2).unwrap();
        client.add_trusted_key(tk3).unwrap();

        let mut m1 = SignedOtaManifest::from_plan("2026.12.13", OtaChannel::Stable, 2, &plan);
        m1.sign_with_hybrid("quorum-1", &sk1).unwrap();
        assert_eq!(
            client.verify_manifest(&m1),
            Err(OtaError::InsufficientSignatures { required: 2, valid: 1 })
        );

        m1.sign_with_hybrid("quorum-1", &sk1).unwrap();
        assert_eq!(
            client.verify_manifest(&m1),
            Err(OtaError::DuplicateSigner { key_id: "quorum-1".to_string() })
        );

        let mut m2 = SignedOtaManifest::from_plan("2026.12.13", OtaChannel::Stable, 2, &plan);
        m2.sign_with_hybrid("quorum-1", &sk1).unwrap();
        m2.sign_with_ed25519("quorum-3", &seed3);
        let staged = client.stage_hotswap_delta(&m2, &plan, &slot_a).unwrap();
        assert_eq!(staged.approved_by, vec!["quorum-1", "quorum-3"]);
    }

    #[test]
    fn test_automatic_rollback_to_slot_a_after_three_failed_boots() {
        let slot_a = make_image(4096, 0x91);
        let target = make_image(4096, 0x92);
        let plan = DeltaChunkPlan::from_images(&slot_a, &target, 2048);

        let (sk, tk) = hybrid_key("rel-stable", 0x71, None);
        let mut client = OtaFeedClient::new(OtaChannel::Stable, 10, sha256(&slot_a));
        client.add_trusted_key(tk).unwrap();

        let mut manifest = SignedOtaManifest::from_plan("2026.12.11", OtaChannel::Stable, 14, &plan);
        manifest.sign_with_hybrid("rel-stable", &sk).unwrap();
        client.stage_hotswap_delta(&manifest, &plan, &slot_a).unwrap();

        assert_eq!(
            client.record_boot_failure().unwrap(),
            BootOutcome::BootAttemptRecorded { slot: BootSlot::SlotB, attempts: 1, max_attempts: 3 }
        );
        assert_eq!(
            client.record_boot_failure().unwrap(),
            BootOutcome::BootAttemptRecorded { slot: BootSlot::SlotB, attempts: 2, max_attempts: 3 }
        );
        assert_eq!(
            client.record_boot_failure().unwrap(),
            BootOutcome::RolledBack {
                failed_slot: BootSlot::SlotB,
                fallback_slot: BootSlot::SlotA,
                fallback_epoch: 10,
            }
        );
        assert_eq!(client.health().active_slot(), BootSlot::SlotA);
        assert_eq!(client.health().slot_meta(BootSlot::SlotB).state, SlotState::Unbootable);
        assert_eq!(client.current_epoch(), 10);
    }
}
