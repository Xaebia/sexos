// SPDX-License-Identifier: GPL-3.0-only
//! **SexOS Server Edition — Engine 5 (`sex-vault`)**
//!
//! Unified, non-POSIX, `#![no_std]` + `alloc` Personal Cloud, S3 Object Gateway,
//! Gaze Web Photo/Video Cloud, WebDAV/CalDAV/CardDAV + X9 Remote Mount Coordinator,
//! and NVMe/SATA SMART + `SEXFS2` CoW Snapshot Engine.
//!
//! Replaces MinIO S3 + Immich + Nextcloud/WebDAV + NFSv3/SMB plumbing + `smartmontools`
//! (~1.5+ GiB Linux RAM -> ~24–36 MiB native SexOS RAM).

#![no_std]

extern crate alloc;

pub mod dav;
pub mod gaze_web;
pub mod quil_cloud;
pub mod s3;
pub mod smb3;
pub mod storage_health;
mod util;
pub mod webui;

use alloc::vec::Vec;

/// Summary telemetry exported by `sex-vault` to the `sex-ops` Server Dashboard Workspace.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VaultTelemetry {
    pub s3_buckets: usize,
    pub gaze_assets: usize,
    pub gaze_albums: usize,
    pub gaze_bytes: u64,
    pub dav_collections: usize,
    pub dav_resources: usize,
    pub x9_active_mounts: usize,
    pub storage_severity: storage_health::HealthSeverity,
    pub active_alerts: usize,
    pub tracked_snapshots: usize,
    pub quil_docs: usize,
    pub quil_shares: usize,
    pub smb3_sessions: usize,
}

/// Configuration error returned when constructing a [`VaultEngine`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VaultConfigError {
    /// The SMB3 Shibari authentication/signing secret must not be empty.
    EmptySmbSecret,
}

impl core::fmt::Display for VaultConfigError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::EmptySmbSecret => f.write_str("SMB3 secret must not be empty"),
        }
    }
}

/// Unified `sex-vault` engine facade combining all subsystems.
pub struct VaultEngine<S: s3::ObjectStorage> {
    pub s3: s3::S3Gateway<S>,
    pub gaze: gaze_web::GazeWebIndex,
    pub dav: dav::DavRouter,
    pub x9: dav::X9MountCoordinator,
    pub smart: storage_health::SmartMonitor,
    pub snapshots: storage_health::SnapshotScheduler,
    pub quil: quil_cloud::QuilCloudEngine,
    pub smb3: smb3::Smb3Server,
}

impl<S: s3::ObjectStorage> VaultEngine<S> {
    /// Construct a [`VaultEngine`] with the default [`smb3::Smb3Server`].
    ///
    /// Production daemons should use [`Self::with_smb_secret`] with an explicit
    /// non-empty secret instead of relying on the default repository key.
    pub fn new(
        storage: S,
        s3_credentials: Vec<s3::SigV4Credentials>,
        smart_thresholds: storage_health::SmartThresholds,
        snapshot_policy: storage_health::RetentionPolicy,
    ) -> Self {
        Self {
            s3: s3::S3Gateway::new(storage, s3_credentials),
            gaze: gaze_web::GazeWebIndex::new(),
            dav: dav::DavRouter::new(),
            x9: dav::X9MountCoordinator::new(),
            smart: storage_health::SmartMonitor::new(smart_thresholds),
            snapshots: storage_health::SnapshotScheduler::new(snapshot_policy),
            quil: quil_cloud::QuilCloudEngine::default(),
            smb3: smb3::Smb3Server::default(),
        }
    }

    /// Construct a [`VaultEngine`] with an explicit non-empty SMB3 Shibari secret.
    pub fn with_smb_secret(
        storage: S,
        s3_credentials: Vec<s3::SigV4Credentials>,
        smart_thresholds: storage_health::SmartThresholds,
        snapshot_policy: storage_health::RetentionPolicy,
        smb_secret: &[u8],
    ) -> Result<Self, VaultConfigError> {
        if smb_secret.is_empty() {
            return Err(VaultConfigError::EmptySmbSecret);
        }
        Ok(Self {
            s3: s3::S3Gateway::new(storage, s3_credentials),
            gaze: gaze_web::GazeWebIndex::new(),
            dav: dav::DavRouter::new(),
            x9: dav::X9MountCoordinator::new(),
            smart: storage_health::SmartMonitor::new(smart_thresholds),
            snapshots: storage_health::SnapshotScheduler::new(snapshot_policy),
            quil: quil_cloud::QuilCloudEngine::default(),
            smb3: smb3::Smb3Server::new(smb3::ShareTable::zima_defaults(), smb_secret),
        })
    }

    /// Collect a lightweight telemetry snapshot for `sex-ops`.
    pub fn telemetry(&self) -> VaultTelemetry {
        VaultTelemetry {
            s3_buckets: self.s3.storage.list_buckets().len(),
            gaze_assets: self.gaze.asset_count(),
            gaze_albums: self.gaze.album_count(),
            gaze_bytes: self.gaze.total_bytes(),
            dav_collections: self.dav.collection_count(),
            dav_resources: self.dav.resource_count(),
            x9_active_mounts: self.x9.list_mounts().iter().filter(|m| m.active).count(),
            storage_severity: self.smart.fleet_severity(),
            active_alerts: self.smart.all_alerts().len(),
            tracked_snapshots: self.snapshots.snapshots().len(),
            quil_docs: self.quil.doc_count(),
            quil_shares: self.quil.share_count(),
            smb3_sessions: self.smb3.active_session_count(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::s3::MemoryStorage;
    use crate::smb3::{
        build_negotiate_req, build_session_setup_req, mint_shibari_token, NtStatus, SmbDialect,
        SMB2_FLAGS_SIGNED,
    };
    use crate::util::hmac_sha256;
    use alloc::format;

    #[test]
    fn with_smb_secret_rejects_empty_secret() {
        let res = VaultEngine::with_smb_secret(
            MemoryStorage::new(),
            Vec::new(),
            storage_health::SmartThresholds::default(),
            storage_health::RetentionPolicy::default(),
            b"",
        );
        assert!(matches!(res, Err(VaultConfigError::EmptySmbSecret)));
    }

    #[test]
    fn with_smb_secret_rejects_public_default_token_and_signs_with_configured_secret() {
        let configured = b"prod-vault-smb-secret-0123456789abcdef";
        let public_default = b"sex-vault-shibari-smb3-key";
        let mut engine = VaultEngine::with_smb_secret(
            MemoryStorage::new(),
            Vec::new(),
            storage_health::SmartThresholds::default(),
            storage_health::RetentionPolicy::default(),
            configured,
        )
        .expect("non-empty secret should succeed");

        let neg = engine
            .smb3
            .handle_frame(&build_negotiate_req(1, &[SmbDialect::Smb311]), &mut engine.s3.storage, 10);
        assert_eq!(neg.header.status, NtStatus::Success as u32);

        let forged_tok = mint_shibari_token(public_default, "admin");
        let forged_resp = engine.smb3.handle_frame(
            &build_session_setup_req(2, &forged_tok),
            &mut engine.s3.storage,
            11,
        );
        assert_eq!(forged_resp.header.status, NtStatus::AccessDenied as u32);
        assert_eq!(engine.smb3.active_session_count(), 0);

        let valid_tok = mint_shibari_token(configured, "alice");
        let valid_resp = engine.smb3.handle_frame(
            &build_session_setup_req(3, &valid_tok),
            &mut engine.s3.storage,
            12,
        );
        assert_eq!(valid_resp.header.status, NtStatus::Success as u32);
        assert_ne!(valid_resp.header.flags & SMB2_FLAGS_SIGNED, 0);

        let sid = valid_resp.header.session_id;
        let info = format!("smb3-session-key:{sid}:alice");
        let mut unsigned_hdr = valid_resp.header.clone();
        unsigned_hdr.signature = [0u8; 16];
        let mut signed_bytes = unsigned_hdr.serialize().to_vec();
        signed_bytes.extend_from_slice(&valid_resp.payload);

        let expected_mac = hmac_sha256(&hmac_sha256(configured, info.as_bytes()), &signed_bytes);
        let forged_mac = hmac_sha256(&hmac_sha256(public_default, info.as_bytes()), &signed_bytes);
        assert_eq!(&valid_resp.header.signature[..], &expected_mac[..16]);
        assert_ne!(&valid_resp.header.signature[..], &forged_mac[..16]);
    }
}
