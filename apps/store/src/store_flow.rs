// SPDX-License-Identifier: GPL-3.0-only
//! Unified Patchwork Store flow wiring `sex_pkg::catalogue` + `sex_pkg::journal`,
//! `graft_resolver`, `delta_patch`, and `sbom_store_ui` with snapshot-based UI
//! rollback on failed extraction or verification refusal.

use crate::delta_patch::{apply_delta_bytes, DeltaError, HotswapArtifact, DEFAULT_MAX_TARGET_BYTES};
use crate::graft_resolver::{
    Dependency, GraftPlan, GraftPlanner, PackageSpec, PrunePlan, ResolveError, SemVer, VersionReq,
};
use crate::sbom_store_ui::{
    AdvisorySeverity, CollarCapability, PackageListing, SbomBadge, SignatureStatus, StoreAction,
    StoreSbomUi, StoreUiError,
};
use alloc::collections::BTreeSet;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;
use sex_pkg::index::Listing;
use sex_pkg::Version;

/// Converts `sex_pkg::Version` (up to 4 segments) into a `SemVer` (`major.minor.patch`).
pub fn to_semver(v: Version) -> SemVer {
    SemVer::new(v.0[0], v.0[1], v.0[2])
}

/// Maps `sex_pkg::GRANT_*` bits onto Collar permission preview tokens.
pub fn collar_caps_from_grants(grants: u32) -> BTreeSet<CollarCapability> {
    let mut caps = BTreeSet::new();
    if grants & sex_pkg::GRANT_NETWORK != 0 {
        caps.insert(CollarCapability::Network);
    }
    if grants & sex_pkg::GRANT_MICROPHONE != 0 {
        caps.insert(CollarCapability::Microphone);
    }
    caps
}

/// Short lowercase hex prefix for display badges.
pub fn hex_prefix(bytes: &[u8; 32], chars: usize) -> String {
    sex_pkg::hex(bytes).chars().take(chars).collect()
}

/// Converts a verified `sex_pkg::index::Listing` into a `sbom_store_ui::PackageListing`.
///
/// Only verified metadata actually present in the listing/manifest is populated: when
/// `license` is `None` (e.g. legacy `sexos-store.txt` entries without a license or SBOM
/// document), the badge honestly reports `"Unknown"` / `0` components / `"Unattached"`
/// instead of fabricating license or SPDX claims.
pub fn listing_to_sbom(
    listing: &Listing,
    sig_status: SignatureStatus,
    dedup_saved: u64,
    license: Option<&str>,
    component_count: u32,
    sbom_format: Option<&str>,
) -> PackageListing {
    let sha_short = hex_prefix(&listing.item.sha256, 12);
    let lic = license
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("Unknown");
    let fmt_label = sbom_format
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("Unattached");
    PackageListing {
        id: listing.full_name(),
        name: listing.item.name.clone(),
        category: listing.item.category().to_string(),
        summary: listing.item.summary.clone(),
        version: listing.item.version.to_string(),
        installed_version: listing.installed.map(|v| v.to_string()),
        publisher: listing.repo.clone(),
        signer_key_id: sha_short.clone(),
        signature_status: sig_status,
        sbom: SbomBadge::new(
            lic,
            component_count,
            0,
            AdvisorySeverity::None,
            fmt_label,
            sha_short,
        ),
        requested_capabilities: collar_caps_from_grants(listing.item.grants),
        raw_size_bytes: listing.item.bytes,
        bytes_saved_by_dedup: dedup_saved,
        requires_reboot: false,
    }
}

/// High-level UI lifecycle state surfaced in the Patchwork status bar.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OperationUiState {
    Idle,
    Verifying { package: String },
    Staging { package: String },
    Committed { package: String, verb: &'static str },
    RolledBack { package: String, reason: String },
    Refused { package: String, reason: String },
}

impl OperationUiState {
    pub fn banner(&self) -> String {
        match self {
            Self::Idle => String::from("Verified Ed25519 + SHA-256 package storefront"),
            Self::Verifying { package } => format!("Verifying signature & digest for {package}..."),
            Self::Staging { package } => format!("Staging verified blobs for {package}..."),
            Self::Committed { package, verb } => format!("{verb} committed cleanly: {package}"),
            Self::RolledBack { package, reason } => {
                format!("Rolled back {package}: {reason} (previous state preserved)")
            }
            Self::Refused { package, reason } => format!("Refused {package}: {reason}"),
        }
    }
}

/// Snapshot of catalog listings captured before an operation so failed extracts
/// restore exact UI state cleanly without leaving stale `installed`/`newer` flags.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UiSnapshot {
    pub installed: Vec<(String, Option<Version>, Option<Version>, bool)>,
    pub prev_state: OperationUiState,
}

impl UiSnapshot {
    pub fn capture(listings: &[Listing], state: &OperationUiState) -> Self {
        Self {
            installed: listings
                .iter()
                .map(|l| (l.full_name(), l.installed, l.previous, l.newer))
                .collect(),
            prev_state: state.clone(),
        }
    }

    /// Restores captured `installed`/`previous`/`newer` flags onto `listings` in place.
    pub fn restore(&self, listings: &mut [Listing]) {
        for l in listings.iter_mut() {
            let key = l.full_name();
            if let Some((_, inst, prev, newer)) = self.installed.iter().find(|(k, ..)| k == &key) {
                l.installed = *inst;
                l.previous = *prev;
                l.newer = *newer;
            }
        }
    }
}

/// Plans a dependency-ordered graft/upgrade for `target` from a slice of `PackageSpec`s.
pub fn plan_graft(
    catalog: &[PackageSpec],
    grafted: &[PackageSpec],
    target: &str,
) -> Result<GraftPlan, ResolveError> {
    let mut planner = GraftPlanner::new();
    for spec in catalog {
        planner.add_catalog_package(spec.clone());
    }
    for spec in grafted {
        planner.add_grafted_package(spec.clone());
    }
    planner.plan_graft_one(target, VersionReq::any())
}

/// Plans a safe prune for `target` (refusing if another grafted package still depends on it).
pub fn plan_prune(
    grafted: &[PackageSpec],
    target: &str,
    cascade: bool,
) -> Result<PrunePlan, ResolveError> {
    let mut planner = GraftPlanner::new();
    for spec in grafted {
        planner.add_grafted_package(spec.clone());
    }
    planner.plan_prune_one(target, cascade)
}

/// Builds a `GraftPlanner` spec from a `sex_pkg::index::Listing` and optional dependency names.
pub fn listing_to_spec(listing: &Listing, dep_names: &[String]) -> PackageSpec {
    let deps = dep_names
        .iter()
        .map(|d| Dependency::new(d.clone(), VersionReq::any()))
        .collect();
    PackageSpec::new(listing.item.name.clone(), to_semver(listing.item.version), deps)
}

/// Applies and verifies a `hotswap` binary delta patch against `source`.
pub fn verify_delta_upgrade(source: &[u8], encoded_patch: &[u8]) -> Result<HotswapArtifact, DeltaError> {
    apply_delta_bytes(source, encoded_patch, DEFAULT_MAX_TARGET_BYTES)
}

/// Drives a complete `StoreSbomUi` graft/upgrade with pre-apply verification, Collar
/// preview approval, and automatic UI rollback if the extraction callback returns `Err`.
pub fn execute_ui_graft_with_rollback<FApply>(
    ui: &mut StoreSbomUi,
    package_id: &str,
    approved_caps: BTreeSet<CollarCapability>,
    apply_fn: FApply,
) -> Result<OperationUiState, StoreUiError>
where
    FApply: FnOnce() -> Result<(), String>,
{
    let snapshot_ui = ui.clone();
    ui.dispatch(StoreAction::PreviewCollarPermissions {
        package_id: package_id.to_string(),
    })?;
    ui.dispatch(StoreAction::ApproveCollarPermissions {
        package_id: package_id.to_string(),
        granted: approved_caps,
    })?;
    let is_upgrade = ui
        .package(package_id)
        .is_some_and(|p| p.has_hotswap_update());
    let verb = if is_upgrade { "hotswap" } else { "graft" };
    let action = if is_upgrade {
        StoreAction::Hotswap {
            package_id: package_id.to_string(),
        }
    } else {
        StoreAction::Graft {
            package_id: package_id.to_string(),
        }
    };
    let receipt = ui.dispatch(action)?;
    if let Err(reason) = apply_fn() {
        *ui = snapshot_ui;
        return Ok(OperationUiState::RolledBack {
            package: receipt.package_id,
            reason,
        });
    }
    Ok(OperationUiState::Committed {
        package: receipt.package_id,
        verb,
    })
}

/// Drives a `StoreSbomUi` prune with automatic UI rollback if the backend fails.
pub fn execute_ui_prune_with_rollback<FApply>(
    ui: &mut StoreSbomUi,
    package_id: &str,
    apply_fn: FApply,
) -> Result<OperationUiState, StoreUiError>
where
    FApply: FnOnce() -> Result<(), String>,
{
    let snapshot_ui = ui.clone();
    let receipt = ui.dispatch(StoreAction::Prune {
        package_id: package_id.to_string(),
    })?;
    if let Err(reason) = apply_fn() {
        *ui = snapshot_ui;
        return Ok(OperationUiState::RolledBack {
            package: receipt.package_id,
            reason,
        });
    }
    Ok(OperationUiState::Committed {
        package: receipt.package_id,
        verb: "prune",
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::delta_patch::compute_delta;
    use alloc::vec;
    use sex_pkg::index::Item;

    fn sample_listing(name: &str, ver: &str, installed: Option<&str>, grants: u32) -> Listing {
        Listing {
            repo: "friends".into(),
            base: "https://example.org/sexos/".into(),
            installed: installed.and_then(Version::parse),
            previous: None,
            newer: installed.is_some() && installed != Some(ver),
            item: Item {
                name: name.into(),
                version: Version::parse(ver).unwrap(),
                file: format!("{name}-{ver}.sexpkg"),
                bytes: 2048,
                sha256: [0xAB; 32],
                grants,
                summary: "Test app".into(),
                category: "tools".into(),
                ..Default::default()
            },
        }
    }

    #[test]
    fn failed_extract_rolls_back_ui_state_and_tampered_package_is_refused() {
        let ok_item = listing_to_sbom(
            &sample_listing("widget", "1.0", None, sex_pkg::GRANT_NETWORK),
            SignatureStatus::Verified,
            512,
            None,
            0,
            None,
        );
        // Legacy index listings with no license or SBOM must NOT fabricate SPDX/GPL claims.
        assert_eq!(ok_item.sbom.spdx_license, "Unknown");
        assert_eq!(ok_item.sbom.component_count, 0);
        assert_eq!(ok_item.sbom.sbom_format, "Unattached");

        let bad_item = listing_to_sbom(
            &sample_listing("evil", "1.0", None, 0),
            SignatureStatus::Tampered,
            0,
            Some("MIT"),
            2,
            Some("catalogue-v1"),
        );
        assert_eq!(bad_item.sbom.spdx_license, "MIT");
        assert_eq!(bad_item.sbom.component_count, 2);
        assert_eq!(bad_item.sbom.sbom_format, "catalogue-v1");
        let mut ui = StoreSbomUi::new(vec![ok_item, bad_item]);

        // Tampered signature MUST be refused before any apply closure runs.
        let mut called = false;
        let err = execute_ui_graft_with_rollback(&mut ui, "friends/evil", BTreeSet::new(), || {
            called = true;
            Ok(())
        })
        .unwrap_err();
        assert!(matches!(err, StoreUiError::TamperedSignatureRefused { .. }));
        assert!(!called);

        // Failed extract rolls back UI state completely.
        let mut caps = BTreeSet::new();
        caps.insert(CollarCapability::Network);
        let state = execute_ui_graft_with_rollback(&mut ui, "friends/widget", caps.clone(), || {
            Err("disk write failed".into())
        })
        .unwrap();
        assert!(matches!(state, OperationUiState::RolledBack { .. }));
        assert!(!ui.package("friends/widget").unwrap().is_grafted());
        assert!(ui.granted_capabilities("friends/widget").is_none());

        // Successful extract commits state + Collar grants.
        let ok_state = execute_ui_graft_with_rollback(&mut ui, "friends/widget", caps, || Ok(())).unwrap();
        assert!(matches!(ok_state, OperationUiState::Committed { verb: "graft", .. }));
        assert!(ui.package("friends/widget").unwrap().is_grafted());
        assert_eq!(ui.bytes_saved_by_dedup(), 512);

        // Failed prune rolls back UI state; successful prune revokes Collar caps.
        let p_fail = execute_ui_prune_with_rollback(&mut ui, "friends/widget", || Err("busy".into())).unwrap();
        assert!(matches!(p_fail, OperationUiState::RolledBack { .. }));
        assert!(ui.package("friends/widget").unwrap().is_grafted());
        let p_ok = execute_ui_prune_with_rollback(&mut ui, "friends/widget", || Ok(())).unwrap();
        assert!(matches!(p_ok, OperationUiState::Committed { verb: "prune", .. }));
        assert!(!ui.package("friends/widget").unwrap().is_grafted());
        assert!(ui.granted_capabilities("friends/widget").is_none());
    }

    #[test]
    fn graft_resolver_snapshot_and_delta_upgrade_integration() {
        let mut listings = vec![sample_listing("widget", "2.0", Some("1.0"), 0)];
        let snap = UiSnapshot::capture(&listings, &OperationUiState::Idle);
        listings[0].installed = Version::parse("2.0");
        listings[0].newer = false;
        snap.restore(&mut listings);
        assert_eq!(listings[0].installed, Version::parse("1.0"));
        assert!(listings[0].newer);

        let core_spec = listing_to_spec(&sample_listing("core", "1.0", Some("1.0"), 0), &[]);
        let app_spec = listing_to_spec(
            &sample_listing("widget", "2.0", None, 0),
            &["core".into()],
        );
        let plan = plan_graft(&[core_spec.clone(), app_spec.clone()], &[core_spec.clone()], "widget").unwrap();
        assert_eq!(plan.steps.len(), 1);
        assert!(matches!(
            plan_prune(&[core_spec, app_spec], "core", false),
            Err(ResolveError::RequiredBy { .. })
        ));

        let v1 = b"sexos-widget-binary-v1-payload-bytes";
        let v2 = b"sexos-widget-binary-v2-payload-bytes-with-extra";
        let patch = compute_delta(v1, v2).encode();
        let artifact = verify_delta_upgrade(v1, &patch).unwrap();
        assert_eq!(artifact.bytes, v2);
    }
}
