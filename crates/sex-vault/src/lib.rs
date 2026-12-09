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
pub mod s3;
pub mod storage_health;
mod util;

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
}

/// Unified `sex-vault` engine facade combining all four subsystems.
pub struct VaultEngine<S: s3::ObjectStorage> {
    pub s3: s3::S3Gateway<S>,
    pub gaze: gaze_web::GazeWebIndex,
    pub dav: dav::DavRouter,
    pub x9: dav::X9MountCoordinator,
    pub smart: storage_health::SmartMonitor,
    pub snapshots: storage_health::SnapshotScheduler,
}

impl<S: s3::ObjectStorage> VaultEngine<S> {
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
        }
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
        }
    }
}
