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

use alloc::collections::{BTreeMap, BTreeSet};
use alloc::string::String;
use alloc::vec::Vec;

use sex_crypt::hybrid::{
    blake3_hash, sha384, HybridError, HybridSignKey, HybridSignature, HybridVerifyKey,
    RootSignKey, RootSignature, RootVerifyKey,
};

use crate::ota_delta_server::OtaChannel;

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
        let vk_bytes = release_vk.to_bytes();
        let mut out = Vec::with_capacity(32 + key_id.len() + vk_bytes.len());
        out.extend_from_slice(b"SXOTA\x02DEL");
        out.extend_from_slice(&(key_id.len() as u32).to_be_bytes());
        out.extend_from_slice(key_id.as_bytes());
        out.push(channel.tag_byte());
        out.extend_from_slice(&not_before_epoch.to_be_bytes());
        out.extend_from_slice(&not_after_epoch.to_be_bytes());
        out.extend_from_slice(&(vk_bytes.len() as u32).to_be_bytes());
        out.extend_from_slice(&vk_bytes);
        out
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
        let payload = Self::canonical_payload(
            &key_id,
            channel,
            not_before_epoch,
            not_after_epoch,
            &release_vk,
        );
        let root_signature = root_sk.sign(HYBRID_ROOT_DELEGATION_DOMAIN, &payload)?;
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
        let payload = Self::canonical_payload(
            &self.key_id,
            self.channel,
            self.not_before_epoch,
            self.not_after_epoch,
            &self.release_vk,
        );
        pinned_root
            .verify(HYBRID_ROOT_DELEGATION_DOMAIN, &payload, &self.root_signature)
            .map_err(|_| HybridOtaError::InvalidRootSignature)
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
        let mut out = Vec::with_capacity(128 + self.release_id.len());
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

    /// `SHA-384` digest of the canonical manifest body.
    pub fn manifest_sha384(&self) -> [u8; 48] {
        sha384(&self.canonical_body())
    }

    /// Sign the manifest with a delegated `Ed25519 + ML-DSA-87` release key.
    pub fn sign_with(
        &mut self,
        key_id: impl Into<String>,
        release_sk: &HybridSignKey,
    ) -> Result<(), HybridOtaError> {
        let body = self.canonical_body();
        let signature = release_sk.sign(HYBRID_MANIFEST_SIG_DOMAIN, &body)?;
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
    delegations: BTreeMap<String, RootDelegation>,
    revoked_keys: BTreeSet<String>,
}

impl HybridOtaVerifier {
    pub fn new(
        pinned_root: RootVerifyKey,
        channel: OtaChannel,
        threshold: usize,
        initial_epoch: u64,
    ) -> Self {
        Self {
            pinned_root,
            channel,
            threshold: threshold.max(1),
            latched_epoch: initial_epoch,
            delegations: BTreeMap::new(),
            revoked_keys: BTreeSet::new(),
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

        let body = manifest.canonical_body();
        let mut seen = BTreeSet::new();
        let mut valid_signers = 0usize;

        for entry in &manifest.signatures {
            if !seen.insert(entry.key_id.as_str()) {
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
                .verify(HYBRID_MANIFEST_SIG_DOMAIN, &body, &entry.signature)
                .map_err(|_| HybridOtaError::InvalidManifestSignature)?;
            valid_signers += 1;
        }

        if valid_signers < self.threshold {
            return Err(HybridOtaError::ThresholdNotMet);
        }
        Ok(())
    }

    /// Verify both the manifest and the reconstructed standby image (`SHA-384` + `BLAKE3`).
    pub fn verify_manifest_and_image(
        &self,
        manifest: &HybridOtaManifest,
        reconstructed_image: &[u8],
    ) -> Result<(), HybridOtaError> {
        self.verify_manifest(manifest)?;
        if reconstructed_image.len() as u64 != manifest.target_image_bytes
            || sha384(reconstructed_image) != manifest.target_image_sha384
            || blake3_hash(reconstructed_image) != manifest.target_image_blake3
        {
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
