// SPDX-License-Identifier: GPL-3.0-only
//! Hybrid CNSA 2.0 asymmetric OTA trust chain for Patchwork.
//!
//! Replaces shared-key HMAC-SHA256 release tags with a 2-tier public-key hierarchy built on
//! [`sex_crypt::hybrid`]:
//! 1. **Offline Root (`Ed25519 + SLH-DSA-SHAKE-256f`):** Pinned in the OS image; signs
//!    epoch-scoped [`RootDelegation`] certificates authorizing online release keys.
//!    Stateless hash-based `SLH-DSA` ensures root trust survives even a lattice break.
//! 2. **Rotating Release Keys (`Ed25519 + ML-DSA-87`):** M-of-N threshold signatures over
//!    canonical [`HybridOtaManifest`] payloads bound to `OtaChannel`, monotonic
//!    `security_epoch`, `SHA-384` manifest digests, and `BLAKE3` + `SHA-384` image digests.

#![forbid(unsafe_code)]

extern crate alloc;

use alloc::collections::BTreeSet;
use alloc::string::String;
use alloc::vec::Vec;

use sex_crypt::hybrid::{
    blake3_hash, sha384, HybridError, HybridSignKey, HybridSignature, HybridVerifyKey,
    RootSignKey, RootSignature, RootVerifyKey, HYBRID_VK_LEN,
};
use sha2::{Digest as _, Sha384};

use crate::ota_delta_server::OtaChannel;
use crate::str_map::{constant_time_eq_32, constant_time_eq_48, FlatStrMap, FlatStrSet};

pub const HYBRID_ROOT_DELEGATION_DOMAIN: &[u8] = b"patchwork.ota.root_delegation.v2";
pub const HYBRID_MANIFEST_SIG_DOMAIN: &[u8] = b"patchwork.ota.manifest.v2";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HybridOtaError {
    InvalidRootSignature,
    InvalidManifestSignature,
    UnknownReleaseKey,
    RevokedReleaseKey,
    DuplicateSigner,
    DelegationChannelMismatch,
    DelegationEpochExpired,
    ManifestChannelMismatch,
    RollbackRejected,
    ThresholdNotMet,
    ImageDigestMismatch,
    CryptoError(HybridError),
}

impl From<HybridError> for HybridOtaError {
    fn from(e: HybridError) -> Self {
        Self::CryptoError(e)
    }
}

/// Offline-root-signed delegation binding a rotating `Ed25519 + ML-DSA-87` release key
/// to a specific channel and valid security-epoch window.
#[derive(Clone, PartialEq, Eq)]
pub struct RootDelegation {
    pub key_id: String,
    pub channel: OtaChannel,
    pub not_before_epoch: u64,
    pub not_after_epoch: u64,
    pub release_vk: HybridVerifyKey,
    pub root_signature: RootSignature,
}

impl RootDelegation {
    /// Canonical length-prefixed transcript signed by the offline `Ed25519 + SLH-DSA` root.
    pub fn canonical_payload(
        key_id: &str,
        channel: OtaChannel,
        not_before_epoch: u64,
        not_after_epoch: u64,
        release_vk: &HybridVerifyKey,
    ) -> Vec<u8> {
        let mut vk_bytes = [0u8; HYBRID_VK_LEN];
        release_vk.write_bytes(&mut vk_bytes);
        let mut out = Vec::with_capacity(34 + key_id.len() + HYBRID_VK_LEN);
        out.extend_from_slice(b"SXOTA\x02DEL");
        out.extend_from_slice(&(key_id.len() as u32).to_be_bytes());
        out.extend_from_slice(key_id.as_bytes());
        out.push(channel.tag_byte());
        out.extend_from_slice(&not_before_epoch.to_be_bytes());
        out.extend_from_slice(&not_after_epoch.to_be_bytes());
        out.extend_from_slice(&(HYBRID_VK_LEN as u32).to_be_bytes());
        out.extend_from_slice(&vk_bytes);
        out
    }

    fn with_canonical_payload<R>(
        key_id: &str,
        channel: OtaChannel,
        not_before_epoch: u64,
        not_after_epoch: u64,
        release_vk: &HybridVerifyKey,
        f: impl FnOnce(&[u8]) -> R,
    ) -> R {
        const FIXED_HDR: usize = 9 + 4 + 1 + 8 + 8 + 4;
        const STACK_CAP: usize = FIXED_HDR + 158 + HYBRID_VK_LEN;
        let total = FIXED_HDR.saturating_add(key_id.len()).saturating_add(HYBRID_VK_LEN);
        if total <= STACK_CAP {
            let mut buf = [0u8; STACK_CAP];
            let mut pos = 0usize;
            buf[pos..pos + 9].copy_from_slice(b"SXOTA\x02DEL");
            pos += 9;
            buf[pos..pos + 4].copy_from_slice(&(key_id.len() as u32).to_be_bytes());
            pos += 4;
            buf[pos..pos + key_id.len()].copy_from_slice(key_id.as_bytes());
            pos += key_id.len();
            buf[pos] = channel.tag_byte();
            pos += 1;
            buf[pos..pos + 8].copy_from_slice(&not_before_epoch.to_be_bytes());
            pos += 8;
            buf[pos..pos + 8].copy_from_slice(&not_after_epoch.to_be_bytes());
            pos += 8;
            buf[pos..pos + 4].copy_from_slice(&(HYBRID_VK_LEN as u32).to_be_bytes());
            pos += 4;
            let vk_slot: &mut [u8; HYBRID_VK_LEN] =
                (&mut buf[pos..pos + HYBRID_VK_LEN]).try_into().unwrap();
            release_vk.write_bytes(vk_slot);
            pos += HYBRID_VK_LEN;
            f(&buf[..pos])
        } else {
            let payload = Self::canonical_payload(
                key_id,
                channel,
                not_before_epoch,
                not_after_epoch,
                release_vk,
            );
            f(&payload)
        }
    }

    pub fn issue(
        root_sk: &RootSignKey,
        key_id: impl Into<String>,
        channel: OtaChannel,
        not_before_epoch: u64,
        not_after_epoch: u64,
        release_vk: HybridVerifyKey,
    ) -> Result<Self, HybridOtaError> {
        let key_id = key_id.into();
        let root_signature = Self::with_canonical_payload(
            &key_id,
            channel,
            not_before_epoch,
            not_after_epoch,
            &release_vk,
            |payload| root_sk.sign(HYBRID_ROOT_DELEGATION_DOMAIN, payload),
        )?;
        Ok(Self {
            key_id,
            channel,
            not_before_epoch,
            not_after_epoch,
            release_vk,
            root_signature,
        })
    }

    pub fn verify(&self, pinned_root: &RootVerifyKey) -> Result<(), HybridOtaError> {
        Self::with_canonical_payload(
            &self.key_id,
            self.channel,
            self.not_before_epoch,
            self.not_after_epoch,
            &self.release_vk,
            |payload| {
                pinned_root
                    .verify(HYBRID_ROOT_DELEGATION_DOMAIN, payload, &self.root_signature)
                    .map_err(|_| HybridOtaError::InvalidRootSignature)
            },
        )
    }
}

/// One release-key signature entry attached to a [`HybridOtaManifest`].
#[derive(Clone, PartialEq, Eq)]
pub struct ManifestSignatureEntry {
    pub key_id: String,
    pub signature: HybridSignature,
}

/// Canonical v2 OTA release manifest protected by M-of-N `Ed25519 + ML-DSA-87` signatures
/// and dual `SHA-384` + `BLAKE3` image digests.
#[derive(Clone, PartialEq, Eq)]
pub struct HybridOtaManifest {
    pub channel: OtaChannel,
    pub release_id: String,
    pub security_epoch: u64,
    pub target_image_bytes: u64,
    pub target_image_sha384: [u8; 48],
    pub target_image_blake3: [u8; 32],
    pub signatures: Vec<ManifestSignatureEntry>,
}

impl HybridOtaManifest {
    pub fn new(
        channel: OtaChannel,
        release_id: impl Into<String>,
        security_epoch: u64,
        target_image: &[u8],
    ) -> Self {
        Self {
            channel,
            release_id: release_id.into(),
            security_epoch,
            target_image_bytes: target_image.len() as u64,
            target_image_sha384: sha384(target_image),
            target_image_blake3: blake3_hash(target_image),
            signatures: Vec::new(),
        }
    }

    /// Canonical length-prefixed unsigned manifest bytes.
    pub fn canonical_body(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(109 + self.release_id.len());
        out.extend_from_slice(b"SXOTA\x02MF");
        out.push(self.channel.tag_byte());
        out.extend_from_slice(&(self.release_id.len() as u32).to_be_bytes());
        out.extend_from_slice(self.release_id.as_bytes());
        out.extend_from_slice(&self.security_epoch.to_be_bytes());
        out.extend_from_slice(&self.target_image_bytes.to_be_bytes());
        out.extend_from_slice(&self.target_image_sha384);
        out.extend_from_slice(&self.target_image_blake3);
        out
    }

    fn with_canonical_body<R>(&self, f: impl FnOnce(&[u8]) -> R) -> R {
        const FIXED_LEN: usize = 8 + 1 + 4 + 8 + 8 + 48 + 32;
        const STACK_CAP: usize = 256;
        let total = FIXED_LEN.saturating_add(self.release_id.len());
        if total <= STACK_CAP {
            let mut buf = [0u8; STACK_CAP];
            let mut pos = 0usize;
            buf[pos..pos + 8].copy_from_slice(b"SXOTA\x02MF");
            pos += 8;
            buf[pos] = self.channel.tag_byte();
            pos += 1;
            buf[pos..pos + 4].copy_from_slice(&(self.release_id.len() as u32).to_be_bytes());
            pos += 4;
            let id = self.release_id.as_bytes();
            buf[pos..pos + id.len()].copy_from_slice(id);
            pos += id.len();
            buf[pos..pos + 8].copy_from_slice(&self.security_epoch.to_be_bytes());
            pos += 8;
            buf[pos..pos + 8].copy_from_slice(&self.target_image_bytes.to_be_bytes());
            pos += 8;
            buf[pos..pos + 48].copy_from_slice(&self.target_image_sha384);
            pos += 48;
            buf[pos..pos + 32].copy_from_slice(&self.target_image_blake3);
            pos += 32;
            f(&buf[..pos])
        } else {
            let body = self.canonical_body();
            f(&body)
        }
    }

    /// `SHA-384` digest of the canonical manifest body (zero-allocation streaming).
    pub fn manifest_sha384(&self) -> [u8; 48] {
        let mut hdr = [0u8; 13];
        hdr[0..8].copy_from_slice(b"SXOTA\x02MF");
        hdr[8] = self.channel.tag_byte();
        hdr[9..13].copy_from_slice(&(self.release_id.len() as u32).to_be_bytes());

        let mut tail = [0u8; 96];
        tail[0..8].copy_from_slice(&self.security_epoch.to_be_bytes());
        tail[8..16].copy_from_slice(&self.target_image_bytes.to_be_bytes());
        tail[16..64].copy_from_slice(&self.target_image_sha384);
        tail[64..96].copy_from_slice(&self.target_image_blake3);

        let mut hasher = Sha384::new();
        hasher.update(hdr);
        hasher.update(self.release_id.as_bytes());
        hasher.update(tail);
        hasher.finalize().into()
    }

    /// Sign the manifest with a delegated `Ed25519 + ML-DSA-87` release key.
    pub fn sign_with(
        &mut self,
        key_id: impl Into<String>,
        release_sk: &HybridSignKey,
    ) -> Result<(), HybridOtaError> {
        let signature = self.with_canonical_body(|body| {
            release_sk.sign(HYBRID_MANIFEST_SIG_DOMAIN, body)
        })?;
        self.signatures.push(ManifestSignatureEntry {
            key_id: key_id.into(),
            signature,
        });
        Ok(())
    }
}

/// Stateful device-side verifier enforcing the 2-tier `SLH-DSA` root -> `Ed25519 + ML-DSA-87`
/// M-of-N release chain, revocations, channel binding, monotonic anti-rollback, and image digests.
pub struct HybridOtaVerifier {
    pinned_root: RootVerifyKey,
    channel: OtaChannel,
    threshold: usize,
    latched_epoch: u64,
    delegations: FlatStrMap<RootDelegation>,
    revoked_keys: FlatStrSet,
}

impl HybridOtaVerifier {
    pub fn new(
        pinned_root: RootVerifyKey,
        channel: OtaChannel,
        threshold: usize,
        initial_epoch: u64,
    ) -> Self {
        let root_bytes = pinned_root.to_bytes();
        let seed = u64::from_le_bytes(root_bytes[..8].try_into().unwrap()) ^ 0x517C_C1B7_2722_0A95;
        Self {
            pinned_root,
            channel,
            threshold: threshold.max(1),
            latched_epoch: initial_epoch,
            delegations: FlatStrMap::with_seed(seed),
            revoked_keys: FlatStrSet::with_seed(seed ^ 0x9E37_79B9_7F4A_7C15),
        }
    }

    pub fn latched_epoch(&self) -> u64 {
        self.latched_epoch
    }

    /// Install a release key only after its `Ed25519 + SLH-DSA` root signature verifies
    /// and its channel matches this device's subscribed channel.
    pub fn install_delegation(&mut self, delegation: RootDelegation) -> Result<(), HybridOtaError> {
        delegation.verify(&self.pinned_root)?;
        if delegation.channel != self.channel {
            return Err(HybridOtaError::DelegationChannelMismatch);
        }
        self.delegations.insert(delegation.key_id.clone(), delegation);
        Ok(())
    }

    pub fn revoke_release_key(&mut self, key_id: &str) {
        self.revoked_keys.insert(String::from(key_id));
    }

    /// Verify manifest authenticity, M-of-N threshold, delegation windows, and anti-rollback.
    pub fn verify_manifest(&self, manifest: &HybridOtaManifest) -> Result<(), HybridOtaError> {
        if manifest.channel != self.channel {
            return Err(HybridOtaError::ManifestChannelMismatch);
        }
        if manifest.security_epoch <= self.latched_epoch {
            return Err(HybridOtaError::RollbackRejected);
        }
        if manifest.signatures.is_empty() {
            return Err(HybridOtaError::ThresholdNotMet);
        }

        manifest.with_canonical_body(|body| {
            let mut large_seen = if manifest.signatures.len() > 16 {
                Some(BTreeSet::<&str>::new())
            } else {
                None
            };
            let mut valid_signers = 0usize;

            for (idx, entry) in manifest.signatures.iter().enumerate() {
                let is_dup = match large_seen.as_mut() {
                    Some(set) => !set.insert(entry.key_id.as_str()),
                    None => manifest.signatures[..idx]
                        .iter()
                        .any(|prev| prev.key_id == entry.key_id),
                };
                if is_dup {
                    return Err(HybridOtaError::DuplicateSigner);
                }
                if self.revoked_keys.contains(&entry.key_id) {
                    return Err(HybridOtaError::RevokedReleaseKey);
                }
                let del = self
                    .delegations
                    .get(&entry.key_id)
                    .ok_or(HybridOtaError::UnknownReleaseKey)?;
                if manifest.security_epoch < del.not_before_epoch
                    || manifest.security_epoch > del.not_after_epoch
                {
                    return Err(HybridOtaError::DelegationEpochExpired);
                }
                del.release_vk
                    .verify(HYBRID_MANIFEST_SIG_DOMAIN, body, &entry.signature)
                    .map_err(|_| HybridOtaError::InvalidManifestSignature)?;
                valid_signers += 1;
            }

            if valid_signers < self.threshold {
                return Err(HybridOtaError::ThresholdNotMet);
            }
            Ok(())
        })
    }

    /// Verify both the manifest and the reconstructed standby image (`BLAKE3` + `SHA-384`).
    pub fn verify_manifest_and_image(
        &self,
        manifest: &HybridOtaManifest,
        reconstructed_image: &[u8],
    ) -> Result<(), HybridOtaError> {
        self.verify_manifest(manifest)?;
        if reconstructed_image.len() as u64 != manifest.target_image_bytes {
            return Err(HybridOtaError::ImageDigestMismatch);
        }
        // Check fast BLAKE3 first (constant-time), then CNSA 2.0 SHA-384 (constant-time).
        let actual_blake3 = blake3_hash(reconstructed_image);
        if !constant_time_eq_32(&actual_blake3, &manifest.target_image_blake3) {
            return Err(HybridOtaError::ImageDigestMismatch);
        }
        let actual_sha384 = sha384(reconstructed_image);
        if !constant_time_eq_48(&actual_sha384, &manifest.target_image_sha384) {
            return Err(HybridOtaError::ImageDigestMismatch);
        }
        Ok(())
    }

    /// Advance the anti-rollback epoch only after a verified boot health-check succeeds.
    pub fn latch_verified_epoch(&mut self, epoch: u64) -> Result<(), HybridOtaError> {
        if epoch <= self.latched_epoch {
            return Err(HybridOtaError::RollbackRejected);
        }
        self.latched_epoch = epoch;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_root() -> RootSignKey {
        RootSignKey::from_seeds([0xA1; 32], [0xA2; 32], [0xA3; 32], [0xA4; 32])
    }

    fn test_release_key(tag: u8) -> HybridSignKey {
        HybridSignKey::from_seeds([tag; 32], [tag.wrapping_add(0x40); 32])
    }

    #[test]
    fn two_tier_slhdsa_root_and_m_of_n_hybrid_ota_succeeds() {
        let root = test_root();
        let rel1 = test_release_key(0x11);
        let rel2 = test_release_key(0x22);

        let del1 = RootDelegation::issue(&root, "rel-2026-a", OtaChannel::Stable, 1, 100, rel1.verifying_key()).unwrap();
        let del2 = RootDelegation::issue(&root, "rel-2026-b", OtaChannel::Stable, 1, 100, rel2.verifying_key()).unwrap();

        let mut verifier = HybridOtaVerifier::new(root.verifying_key(), OtaChannel::Stable, 2, 10);
        verifier.install_delegation(del1).unwrap();
        verifier.install_delegation(del2).unwrap();

        let image = b"sexos-standby-image-v1.0.42-payload";
        let mut manifest = HybridOtaManifest::new(OtaChannel::Stable, "2026.12.07", 11, image);
        manifest.sign_with("rel-2026-a", &rel1).unwrap();
        // 1-of-2 is not enough yet.
        assert_eq!(verifier.verify_manifest(&manifest), Err(HybridOtaError::ThresholdNotMet));

        manifest.sign_with("rel-2026-b", &rel2).unwrap();
        verifier.verify_manifest_and_image(&manifest, image).unwrap();

        // Image tamper is caught.
        assert_eq!(
            verifier.verify_manifest_and_image(&manifest, b"sexos-standby-image-v1.0.42-TAMPERD"),
            Err(HybridOtaError::ImageDigestMismatch)
        );

        // Anti-rollback after latching epoch 11.
        verifier.latch_verified_epoch(11).unwrap();
        assert_eq!(verifier.verify_manifest(&manifest), Err(HybridOtaError::RollbackRejected));
    }

    #[test]
    fn rejects_wrong_root_channel_revoked_and_expired_delegations() {
        let root = test_root();
        let rogue_root = RootSignKey::from_seeds([0xF1; 32], [0xF2; 32], [0xF3; 32], [0xF4; 32]);
        let rel = test_release_key(0x33);

        let mut verifier = HybridOtaVerifier::new(root.verifying_key(), OtaChannel::Stable, 1, 5);

        // Delegation signed by rogue root fails.
        let rogue_del = RootDelegation::issue(&rogue_root, "rogue", OtaChannel::Stable, 1, 50, rel.verifying_key()).unwrap();
        assert_eq!(verifier.install_delegation(rogue_del), Err(HybridOtaError::InvalidRootSignature));

        // Delegation for wrong channel fails.
        let canary_del = RootDelegation::issue(&root, "canary-key", OtaChannel::Canary, 1, 50, rel.verifying_key()).unwrap();
        assert_eq!(verifier.install_delegation(canary_del), Err(HybridOtaError::DelegationChannelMismatch));

        // Valid delegation with epoch window 1..=10.
        let valid_del = RootDelegation::issue(&root, "rel-window", OtaChannel::Stable, 1, 10, rel.verifying_key()).unwrap();
        verifier.install_delegation(valid_del).unwrap();

        // Epoch 11 exceeds delegation's not_after_epoch.
        let mut expired = HybridOtaManifest::new(OtaChannel::Stable, "2026.12.99", 11, b"img");
        expired.sign_with("rel-window", &rel).unwrap();
        assert_eq!(verifier.verify_manifest(&expired), Err(HybridOtaError::DelegationEpochExpired));

        // Duplicate signer rejected.
        let mut dup = HybridOtaManifest::new(OtaChannel::Stable, "2026.12.08", 8, b"img");
        dup.sign_with("rel-window", &rel).unwrap();
        dup.sign_with("rel-window", &rel).unwrap();
        assert_eq!(verifier.verify_manifest(&dup), Err(HybridOtaError::DuplicateSigner));

        // Revoking the release key immediately invalidates manifests signed by it.
        let mut ok_mf = HybridOtaManifest::new(OtaChannel::Stable, "2026.12.08", 8, b"img");
        ok_mf.sign_with("rel-window", &rel).unwrap();
        verifier.verify_manifest(&ok_mf).unwrap();
        verifier.revoke_release_key("rel-window");
        assert_eq!(verifier.verify_manifest(&ok_mf), Err(HybridOtaError::RevokedReleaseKey));
    }
}
