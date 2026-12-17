// SPDX-License-Identifier: GPL-3.0-only
//! Hybrid CNSA 2.0 (`Ed25519 + ML-DSA-87` + `SHA-384`) attestation for Multipass stamps
//! and `act`-for-account grants.
//!
//! External OAuth/DPoP servers still use `p256` in [`crate::dpop`] for wire compatibility,
//! while all internal SexOS / Leeloo Multipass stamp proofs and scoped app grants are signed
//! with [`sex_crypt::hybrid::HybridSignKey`] (`Ed25519 + ML-DSA-87`).

use alloc::string::String;
use alloc::vec::Vec;
use sex_crypt::hybrid::{sha384, HybridSignKey, HybridSignature, HybridVerifyKey};

pub const STAMP_ATTESTATION_DOMAIN: &[u8] = b"sexos.multipass.stamp.v1";
pub const ACT_GRANT_DOMAIN: &[u8] = b"sexos.multipass.act_grant.v1";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AttestationError {
    InvalidSignature,
    Expired,
    AppMismatch,
    HostNotAllowed,
    SigningFailed,
}

/// Hybrid-signed proof that `principal` owns `address` on `provider`.
#[derive(Clone, PartialEq, Eq)]
pub struct StampAttestation {
    pub principal: String,
    pub provider: String,
    pub address: String,
    pub verified_at_unix: u64,
    pub stamp_sha384: [u8; 48],
    pub signature: HybridSignature,
}

impl StampAttestation {
    fn canonical_body(
        principal: &str,
        provider: &str,
        address: &str,
        verified_at_unix: u64,
        stamp_sha384: &[u8; 48],
    ) -> Vec<u8> {
        let mut out = Vec::with_capacity(80 + principal.len() + provider.len() + address.len());
        out.extend_from_slice(b"MPSTAMP1");
        for field in [principal.as_bytes(), provider.as_bytes(), address.as_bytes()] {
            out.extend_from_slice(&(field.len() as u32).to_be_bytes());
            out.extend_from_slice(field);
        }
        out.extend_from_slice(&verified_at_unix.to_be_bytes());
        out.extend_from_slice(stamp_sha384);
        out
    }

    pub fn issue(
        sk: &HybridSignKey,
        principal: impl Into<String>,
        provider: impl Into<String>,
        address: impl Into<String>,
        verified_at_unix: u64,
        proof_context: &[u8],
    ) -> Result<Self, AttestationError> {
        let principal = principal.into();
        let provider = provider.into();
        let address = address.into();
        let stamp_sha384 = sha384(proof_context);
        let body = Self::canonical_body(&principal, &provider, &address, verified_at_unix, &stamp_sha384);
        let signature = sk
            .sign(STAMP_ATTESTATION_DOMAIN, &body)
            .map_err(|_| AttestationError::SigningFailed)?;
        Ok(Self { principal, provider, address, verified_at_unix, stamp_sha384, signature })
    }

    pub fn verify(&self, vk: &HybridVerifyKey) -> Result<(), AttestationError> {
        let body = Self::canonical_body(
            &self.principal,
            &self.provider,
            &self.address,
            self.verified_at_unix,
            &self.stamp_sha384,
        );
        vk.verify(STAMP_ATTESTATION_DOMAIN, &body, &self.signature)
            .map_err(|_| AttestationError::InvalidSignature)
    }
}

/// Hybrid-signed, expiring `act`-for-account grant allowing `app_name` to ask Multipass
/// to perform requests for `account_id` only against `allowed_hosts` — never exposing tokens.
#[derive(Clone, PartialEq, Eq)]
pub struct ActGrantToken {
    pub grant_id: u64,
    pub principal: String,
    pub account_id: u64,
    pub app_name: String,
    pub allowed_hosts: Vec<String>,
    pub expires_at_unix: u64,
    pub signature: HybridSignature,
}

impl ActGrantToken {
    fn canonical_body(
        grant_id: u64,
        principal: &str,
        account_id: u64,
        app_name: &str,
        allowed_hosts: &[String],
        expires_at_unix: u64,
    ) -> Vec<u8> {
        let mut out = Vec::with_capacity(64 + principal.len() + app_name.len());
        out.extend_from_slice(b"MPGRANT1");
        out.extend_from_slice(&grant_id.to_be_bytes());
        out.extend_from_slice(&(principal.len() as u32).to_be_bytes());
        out.extend_from_slice(principal.as_bytes());
        out.extend_from_slice(&account_id.to_be_bytes());
        out.extend_from_slice(&(app_name.len() as u32).to_be_bytes());
        out.extend_from_slice(app_name.as_bytes());
        out.extend_from_slice(&(allowed_hosts.len() as u32).to_be_bytes());
        for h in allowed_hosts {
            out.extend_from_slice(&(h.len() as u32).to_be_bytes());
            out.extend_from_slice(h.as_bytes());
        }
        out.extend_from_slice(&expires_at_unix.to_be_bytes());
        out
    }

    pub fn issue(
        sk: &HybridSignKey,
        grant_id: u64,
        principal: impl Into<String>,
        account_id: u64,
        app_name: impl Into<String>,
        allowed_hosts: Vec<String>,
        expires_at_unix: u64,
    ) -> Result<Self, AttestationError> {
        let principal = principal.into();
        let app_name = app_name.into();
        let body = Self::canonical_body(grant_id, &principal, account_id, &app_name, &allowed_hosts, expires_at_unix);
        let signature = sk
            .sign(ACT_GRANT_DOMAIN, &body)
            .map_err(|_| AttestationError::SigningFailed)?;
        Ok(Self { grant_id, principal, account_id, app_name, allowed_hosts, expires_at_unix, signature })
    }

    /// Verify dual-mandatory `Ed25519 + ML-DSA-87` signature, expiry, app binding, and host scope.
    pub fn verify_for_request(
        &self,
        vk: &HybridVerifyKey,
        app_name: &str,
        target_host: &str,
        now_unix: u64,
    ) -> Result<(), AttestationError> {
        if now_unix >= self.expires_at_unix {
            return Err(AttestationError::Expired);
        }
        if self.app_name != app_name {
            return Err(AttestationError::AppMismatch);
        }
        if !self.allowed_hosts.iter().any(|h| h.eq_ignore_ascii_case(target_host)) {
            return Err(AttestationError::HostNotAllowed);
        }
        let body = Self::canonical_body(
            self.grant_id,
            &self.principal,
            self.account_id,
            &self.app_name,
            &self.allowed_hosts,
            self.expires_at_unix,
        );
        vk.verify(ACT_GRANT_DOMAIN, &body, &self.signature)
            .map_err(|_| AttestationError::InvalidSignature)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    #[test]
    fn hybrid_stamp_and_act_grant_attestation_roundtrip() {
        let sk = HybridSignKey::from_seeds([0x41; 32], [0x42; 32]);
        let vk = sk.verifying_key();

        let stamp = StampAttestation::issue(
            &sk,
            "andreas",
            "bluesky",
            "@andreas.bsky.social",
            1_796_600_000,
            b"oauth-proof-transcript",
        )
        .unwrap();
        stamp.verify(&vk).unwrap();

        let mut tampered_stamp = stamp;
        tampered_stamp.address = String::from("@impostor.bsky.social");
        assert_eq!(tampered_stamp.verify(&vk), Err(AttestationError::InvalidSignature));

        let grant = ActGrantToken::issue(
            &sk,
            42,
            "andreas",
            7,
            "scarlet",
            vec![String::from("bsky.social")],
            1_796_603_600,
        )
        .unwrap();
        grant.verify_for_request(&vk, "scarlet", "BSKY.SOCIAL", 1_796_600_100).unwrap();
        assert_eq!(
            grant.verify_for_request(&vk, "other-app", "bsky.social", 1_796_600_100),
            Err(AttestationError::AppMismatch)
        );
        assert_eq!(
            grant.verify_for_request(&vk, "scarlet", "evil.example", 1_796_600_100),
            Err(AttestationError::HostNotAllowed)
        );
        assert_eq!(
            grant.verify_for_request(&vk, "scarlet", "bsky.social", 1_796_603_600),
            Err(AttestationError::Expired)
        );
    }
}
