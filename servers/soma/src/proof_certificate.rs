// SPDX-License-Identifier: GPL-3.0-only
//! Pure `#![no_std]` + `alloc` cryptographic [`ProofCertificate`] and hash-chained
//! [`CertificateChain`] (`#![forbid(unsafe_code)]`, zero new deps).
//!
//! Reuses [`crate::crypto::blake3_hash`] and [`crate::crypto::ct_eq_32`] exclusively
//! (zero duplicate crypto) and binds:
//! - `epoch` (`u64`)
//! - `domain` (`u8`)
//! - `artifact_hash` (`[u8; 32]`)
//! - `verifier_flags` (`u32`)
//! - `homeostasis_action` ([`HomeostasisAction`])
//! - `score_q16` (`i32`, Q16.16 fixed-point matching `SXP9`)
//! - `prev_cert_hash` (`[u8; 32]`)

use alloc::format;
use alloc::vec::Vec;

use crate::crypto::{blake3_hash, ct_eq_32, DIGEST_LEN};
use crate::error::SomaDaemonError;
use crate::homeostasis::HomeostasisAction;

/// Domain-separation prefix included in every [`ProofCertificate`] BLAKE3 seal.
pub const PROOF_CERT_DOMAIN_TAG: &[u8] = b"soma.proof_certificate/1.0";

/// Binary magic header for [`ProofCertificate::encode_bytes`] / `decode_bytes`.
const PROOF_CERT_MAGIC: [u8; 8] = *b"SOMA-PC1";

/// Fixed genesis `prev_cert_hash` expected for the root certificate in a default chain.
pub const GENESIS_PREV_HASH: [u8; DIGEST_LEN] = [0u8; DIGEST_LEN];

/// Exact byte length of the canonical BLAKE3 seal preimage.
///
/// Layout: `tag[26] | epoch(8) | domain(1) | verifier_flags(4) | homeostasis(1) | score_q16(4) | artifact_hash(32) | prev_cert_hash(32)`.
pub const PROOF_CERT_SEAL_INPUT_LEN: usize =
    26 + 8 + 1 + 4 + 1 + 4 + DIGEST_LEN + DIGEST_LEN;

/// Exact byte length of [`ProofCertificate::encode_bytes`].
///
/// Layout: `magic[8] | epoch(8) | domain(1) | verifier_flags(4) | homeostasis(1) | score_q16(4) | artifact_hash(32) | prev_cert_hash(32) | cert_hash(32)`.
pub const PROOF_CERT_WIRE_LEN: usize =
    8 + 8 + 1 + 4 + 1 + 4 + DIGEST_LEN + DIGEST_LEN + DIGEST_LEN;

/// Cryptographically sealed execution/verification certificate for one SOMA epoch transition.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProofCertificate {
    pub epoch: u64,
    pub domain: u8,
    pub artifact_hash: [u8; DIGEST_LEN],
    pub verifier_flags: u32,
    pub homeostasis_action: HomeostasisAction,
    pub score_q16: i32,
    pub prev_cert_hash: [u8; DIGEST_LEN],
    pub cert_hash: [u8; DIGEST_LEN],
}

impl ProofCertificate {
    /// Compute the deterministic BLAKE3 seal digest for the given certificate fields.
    #[inline]
    pub fn compute_seal(
        epoch: u64,
        domain: u8,
        artifact_hash: &[u8; DIGEST_LEN],
        verifier_flags: u32,
        homeostasis_action: HomeostasisAction,
        score_q16: i32,
        prev_cert_hash: &[u8; DIGEST_LEN],
    ) -> [u8; DIGEST_LEN] {
        let mut buf = [0u8; PROOF_CERT_SEAL_INPUT_LEN];
        let mut pos = 0;
        buf[pos..pos + PROOF_CERT_DOMAIN_TAG.len()].copy_from_slice(PROOF_CERT_DOMAIN_TAG);
        pos += PROOF_CERT_DOMAIN_TAG.len();
        buf[pos..pos + 8].copy_from_slice(&epoch.to_le_bytes());
        pos += 8;
        buf[pos] = domain;
        pos += 1;
        buf[pos..pos + 4].copy_from_slice(&verifier_flags.to_le_bytes());
        pos += 4;
        buf[pos] = homeostasis_action as u8;
        pos += 1;
        buf[pos..pos + 4].copy_from_slice(&score_q16.to_le_bytes());
        pos += 4;
        buf[pos..pos + DIGEST_LEN].copy_from_slice(artifact_hash);
        pos += DIGEST_LEN;
        buf[pos..pos + DIGEST_LEN].copy_from_slice(prev_cert_hash);
        blake3_hash(&buf)
    }

    /// Construct and seal a new [`ProofCertificate`] with a deterministic BLAKE3 hash.
    #[inline]
    pub fn seal(
        epoch: u64,
        domain: u8,
        artifact_hash: [u8; DIGEST_LEN],
        verifier_flags: u32,
        homeostasis_action: HomeostasisAction,
        score_q16: i32,
        prev_cert_hash: [u8; DIGEST_LEN],
    ) -> Self {
        let cert_hash = Self::compute_seal(
            epoch,
            domain,
            &artifact_hash,
            verifier_flags,
            homeostasis_action,
            score_q16,
            &prev_cert_hash,
        );
        Self {
            epoch,
            domain,
            artifact_hash,
            verifier_flags,
            homeostasis_action,
            score_q16,
            prev_cert_hash,
            cert_hash,
        }
    }

    /// Recompute this certificate's canonical BLAKE3 seal digest.
    #[inline]
    pub fn recompute_seal(&self) -> [u8; DIGEST_LEN] {
        Self::compute_seal(
            self.epoch,
            self.domain,
            &self.artifact_hash,
            self.verifier_flags,
            self.homeostasis_action,
            self.score_q16,
            &self.prev_cert_hash,
        )
    }

    /// Constant-time check that `self.cert_hash` matches the recomputed BLAKE3 seal.
    #[inline]
    pub fn verify_seal(&self) -> bool {
        let expected = self.recompute_seal();
        ct_eq_32(&expected, &self.cert_hash)
    }

    /// Verify both the BLAKE3 seal and chain continuity (`prev_cert_hash`, monotonic `epoch`).
    pub fn verify_link(
        &self,
        expected_prev_hash: &[u8; DIGEST_LEN],
        prev_epoch: Option<u64>,
    ) -> Result<(), SomaDaemonError> {
        if !self.verify_seal() {
            return Err(SomaDaemonError::InvalidReceipt(
                "proof certificate blake3 seal mismatch".into(),
            ));
        }
        if !ct_eq_32(&self.prev_cert_hash, expected_prev_hash) {
            return Err(SomaDaemonError::InvalidReceipt(
                "proof certificate hash-chain break (prev_cert_hash mismatch)".into(),
            ));
        }
        if let Some(last_epoch) = prev_epoch {
            if self.epoch <= last_epoch {
                return Err(SomaDaemonError::InvalidReceipt(format!(
                    "proof certificate non-monotonic epoch: {} <= {last_epoch}",
                    self.epoch
                )));
            }
        }
        Ok(())
    }

    /// Serialize this certificate into its exact canonical [`PROOF_CERT_WIRE_LEN`]-byte representation.
    pub fn encode_bytes(&self) -> [u8; PROOF_CERT_WIRE_LEN] {
        let mut out = [0u8; PROOF_CERT_WIRE_LEN];
        let mut pos = 0;
        out[pos..pos + 8].copy_from_slice(&PROOF_CERT_MAGIC);
        pos += 8;
        out[pos..pos + 8].copy_from_slice(&self.epoch.to_le_bytes());
        pos += 8;
        out[pos] = self.domain;
        pos += 1;
        out[pos..pos + 4].copy_from_slice(&self.verifier_flags.to_le_bytes());
        pos += 4;
        out[pos] = self.homeostasis_action as u8;
        pos += 1;
        out[pos..pos + 4].copy_from_slice(&self.score_q16.to_le_bytes());
        pos += 4;
        out[pos..pos + DIGEST_LEN].copy_from_slice(&self.artifact_hash);
        pos += DIGEST_LEN;
        out[pos..pos + DIGEST_LEN].copy_from_slice(&self.prev_cert_hash);
        pos += DIGEST_LEN;
        out[pos..pos + DIGEST_LEN].copy_from_slice(&self.cert_hash);
        out
    }

    /// Decode and seal-verify untrusted bytes into a [`ProofCertificate`] with zero panics.
    pub fn decode_bytes(bytes: &[u8]) -> Result<Self, SomaDaemonError> {
        if bytes.len() != PROOF_CERT_WIRE_LEN {
            return Err(SomaDaemonError::InvalidReceipt(format!(
                "proof certificate wire len {} != expected {PROOF_CERT_WIRE_LEN}",
                bytes.len()
            )));
        }
        let Some(magic) = bytes.get(0..8) else {
            return Err(SomaDaemonError::InvalidReceipt(
                "truncated proof certificate magic".into(),
            ));
        };
        if magic != PROOF_CERT_MAGIC {
            return Err(SomaDaemonError::InvalidReceipt(
                "invalid SOMA-PC1 proof certificate magic".into(),
            ));
        }

        let epoch = u64::from_le_bytes(read_fixed::<8>(bytes, 8)?);
        let domain = *bytes.get(16).ok_or_else(|| {
            SomaDaemonError::InvalidReceipt("truncated proof certificate domain".into())
        })?;
        let verifier_flags = u32::from_le_bytes(read_fixed::<4>(bytes, 17)?);
        let action_byte = *bytes.get(21).ok_or_else(|| {
            SomaDaemonError::InvalidReceipt("truncated proof certificate homeostasis_action".into())
        })?;
        let homeostasis_action = HomeostasisAction::from_u8(action_byte).ok_or_else(|| {
            SomaDaemonError::InvalidReceipt(format!(
                "invalid proof certificate homeostasis_action byte {action_byte}"
            ))
        })?;
        let score_q16 = i32::from_le_bytes(read_fixed::<4>(bytes, 22)?);
        let artifact_hash = read_fixed::<DIGEST_LEN>(bytes, 26)?;
        let prev_cert_hash = read_fixed::<DIGEST_LEN>(bytes, 58)?;
        let cert_hash = read_fixed::<DIGEST_LEN>(bytes, 90)?;

        let cert = Self {
            epoch,
            domain,
            artifact_hash,
            verifier_flags,
            homeostasis_action,
            score_q16,
            prev_cert_hash,
            cert_hash,
        };
        if !cert.verify_seal() {
            return Err(SomaDaemonError::InvalidReceipt(
                "proof certificate blake3 seal mismatch on decode".into(),
            ));
        }
        Ok(cert)
    }
}

#[inline]
fn read_fixed<const N: usize>(bytes: &[u8], offset: usize) -> Result<[u8; N], SomaDaemonError> {
    let end = offset.checked_add(N).ok_or_else(|| {
        SomaDaemonError::InvalidReceipt("proof certificate offset overflow".into())
    })?;
    let slice = bytes.get(offset..end).ok_or_else(|| {
        SomaDaemonError::InvalidReceipt("truncated proof certificate payload".into())
    })?;
    slice.try_into().map_err(|_| {
        SomaDaemonError::InvalidReceipt("proof certificate field length mismatch".into())
    })
}

/// Append-only BLAKE3 hash-chained ledger of verified [`ProofCertificate`]s.
///
/// Enforces:
/// 1. Valid BLAKE3 seal on every certificate (constant-time `ct_eq_32`).
/// 2. Continuous hash linking (`cert.prev_cert_hash == last_hash`).
/// 3. Strictly monotonic epochs (`cert.epoch > last_epoch` after genesis).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CertificateChain {
    genesis_hash: [u8; DIGEST_LEN],
    last_hash: [u8; DIGEST_LEN],
    last_epoch: Option<u64>,
    certs: Vec<ProofCertificate>,
}

impl Default for CertificateChain {
    fn default() -> Self {
        Self::new()
    }
}

impl CertificateChain {
    /// Create an empty chain anchored at [`GENESIS_PREV_HASH`].
    #[inline]
    pub const fn new() -> Self {
        Self::with_genesis_hash(GENESIS_PREV_HASH)
    }

    /// Create an empty chain anchored at a caller-supplied genesis digest.
    #[inline]
    pub const fn with_genesis_hash(genesis_hash: [u8; DIGEST_LEN]) -> Self {
        Self {
            genesis_hash,
            last_hash: genesis_hash,
            last_epoch: None,
            certs: Vec::new(),
        }
    }

    #[inline]
    pub const fn genesis_hash(&self) -> [u8; DIGEST_LEN] {
        self.genesis_hash
    }

    #[inline]
    pub const fn last_hash(&self) -> [u8; DIGEST_LEN] {
        self.last_hash
    }

    #[inline]
    pub const fn last_epoch(&self) -> Option<u64> {
        self.last_epoch
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.certs.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.certs.is_empty()
    }

    #[inline]
    pub fn certs(&self) -> &[ProofCertificate] {
        &self.certs
    }

    #[inline]
    pub fn latest(&self) -> Option<&ProofCertificate> {
        self.certs.last()
    }

    /// Verify and atomically append `cert` to the chain.
    ///
    /// On any seal, hash-link, or epoch-monotonicity failure, returns `Err` without
    /// mutating the chain state.
    pub fn append_verified(&mut self, cert: ProofCertificate) -> Result<(), SomaDaemonError> {
        cert.verify_link(&self.last_hash, self.last_epoch)?;
        self.last_hash = cert.cert_hash;
        self.last_epoch = Some(cert.epoch);
        self.certs.push(cert);
        Ok(())
    }

    /// Seal a new certificate linked to `self.last_hash`, verify, and append it atomically.
    pub fn seal_and_append(
        &mut self,
        epoch: u64,
        domain: u8,
        artifact_hash: [u8; DIGEST_LEN],
        verifier_flags: u32,
        homeostasis_action: HomeostasisAction,
        score_q16: i32,
    ) -> Result<ProofCertificate, SomaDaemonError> {
        let cert = ProofCertificate::seal(
            epoch,
            domain,
            artifact_hash,
            verifier_flags,
            homeostasis_action,
            score_q16,
            self.last_hash,
        );
        self.append_verified(cert)?;
        Ok(cert)
    }

    /// Re-verify every certificate in the chain from `genesis_hash` and confirm head consistency.
    pub fn verify_all(&self) -> Result<(), SomaDaemonError> {
        let mut expected_prev = self.genesis_hash;
        let mut prev_epoch: Option<u64> = None;
        for cert in &self.certs {
            cert.verify_link(&expected_prev, prev_epoch)?;
            expected_prev = cert.cert_hash;
            prev_epoch = Some(cert.epoch);
        }
        if !ct_eq_32(&expected_prev, &self.last_hash) || prev_epoch != self.last_epoch {
            return Err(SomaDaemonError::InvalidReceipt(
                "certificate chain head state inconsistent with entries".into(),
            ));
        }
        Ok(())
    }
}
