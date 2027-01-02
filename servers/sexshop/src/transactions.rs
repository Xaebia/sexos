// SPDX-License-Identifier: GPL-3.0-only
//! Atomic transaction coordinator for the Sexshop package-store service.

use crate::cache::WorkspaceBuildCache;
use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicU64, Ordering};
use sex_pkg::catalogue::{CatalogueError, CatalogueManifest, TrustPolicy};
use sex_pkg::journal::{
    GcReport, InstalledMeta, RecoveryReport, StoreBackend, StoreEngine, StoreError, TxReceipt,
};

/// Aggregate operational counters for the Sexshop service.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ServiceStats {
    pub ops_total: u64,
    pub denied_ops: u64,
    pub grafts_committed: u64,
    pub prunes_committed: u64,
    pub rollbacks_executed: u64,
    pub cas_blobs: usize,
    pub cas_bytes: u64,
    pub orphan_bytes: u64,
}

/// Stateful Sexshop service backed by any [`StoreBackend`].
pub struct SexshopService<B: StoreBackend> {
    engine: StoreEngine<B>,
    cache: WorkspaceBuildCache,
    ops_total: AtomicU64,
    denied_ops: AtomicU64,
    grafts_committed: AtomicU64,
    prunes_committed: AtomicU64,
    rollbacks_executed: AtomicU64,
}

impl<B: StoreBackend> SexshopService<B> {
    pub fn new(backend: B) -> Self {
        Self {
            engine: StoreEngine::new(backend),
            cache: WorkspaceBuildCache::default(),
            ops_total: AtomicU64::new(0),
            denied_ops: AtomicU64::new(0),
            grafts_committed: AtomicU64::new(0),
            prunes_committed: AtomicU64::new(0),
            rollbacks_executed: AtomicU64::new(0),
        }
    }

    pub fn with_cache_limits(backend: B, max_cache_bytes: usize, max_cache_entries: usize) -> Self {
        Self {
            engine: StoreEngine::new(backend),
            cache: WorkspaceBuildCache::with_limits(max_cache_bytes, max_cache_entries),
            ops_total: AtomicU64::new(0),
            denied_ops: AtomicU64::new(0),
            grafts_committed: AtomicU64::new(0),
            prunes_committed: AtomicU64::new(0),
            rollbacks_executed: AtomicU64::new(0),
        }
    }

    pub fn engine(&self) -> &StoreEngine<B> {
        &self.engine
    }

    pub fn engine_mut(&mut self) -> &mut StoreEngine<B> {
        &mut self.engine
    }

    pub fn cache(&self) -> &WorkspaceBuildCache {
        &self.cache
    }

    pub fn cache_mut(&mut self) -> &mut WorkspaceBuildCache {
        &mut self.cache
    }

    pub fn record_op(&self) {
        self.ops_total.fetch_add(1, Ordering::Relaxed);
    }

    pub fn record_denied(&self) {
        self.denied_ops.fetch_add(1, Ordering::Relaxed);
    }

    /// Persists a trusted CNSA 2.0 PQ hybrid (`Ed25519 + ML-DSA-87`) publisher verify key.
    pub fn trust_hybrid_key(&mut self, vk: &[u8]) -> Result<(), StoreError> {
        self.engine.trust_hybrid_key(vk)
    }

    /// Verifies a signed third-party catalogue (Ed25519 or PQ hybrid `Ed25519+ML-DSA-87`)
    /// and advances the repository's monotonic anti-downgrade epoch floor.
    pub fn verify_catalogue(
        &mut self,
        manifest_bytes: &[u8],
        sig_bytes: &[u8],
        policy: TrustPolicy,
    ) -> Result<CatalogueManifest, StoreError> {
        let Some(ref repo) = policy.expected_repo else {
            return Err(StoreError::Catalogue(CatalogueError::Malformed(
                "TrustPolicy.expected_repo is required to record repository epochs.",
            )));
        };
        if !sex_pkg::valid_name(repo) {
            return Err(StoreError::Catalogue(CatalogueError::Malformed(
                "TrustPolicy.expected_repo must be a valid repository name.",
            )));
        }
        self.engine
            .verify_and_record_catalogue(manifest_bytes, sig_bytes, policy)
    }

    /// Verifies a catalogue + package payload (SHA-256 + BLAKE3 CAS + Ed25519/PQ)
    /// strictly against the store's own trusted keys (never trusting caller-supplied
    /// Ed25519 trust roots) and atomically grafts or upgrades `package_name`.
    #[allow(clippy::too_many_arguments)]
    pub fn graft_from_catalogue(
        &mut self,
        catalogue_bytes: &[u8],
        catalogue_sig: &[u8],
        mut policy: TrustPolicy,
        package_name: &str,
        pkg_bytes: &[u8],
        icon_bytes: Option<&[u8]>,
        allow_downgrade: bool,
        keep_previous: bool,
    ) -> Result<TxReceipt, StoreError> {
        let store_trusted = self.engine.trusted_keys();
        let store_hybrid = self.engine.trusted_hybrid_keys();
        if store_trusted.is_empty() || store_hybrid.is_empty() {
            return Err(StoreError::Catalogue(CatalogueError::UntrustedKey));
        }
        // Trust roots and the signature suite are the store's, never the caller's: replace
        // caller-supplied classical AND hybrid keys with the persisted ones, and always
        // require the CNSA 2.0 `Ed25519 + ML-DSA-87` hybrid catalogue signature (a caller
        // must not be able to downgrade to classical-only by sending `require_pq: false`,
        // nor pair a trusted Ed25519 key with an ML-DSA key of its own choosing).
        policy.trusted_ed25519 = store_trusted.clone();
        policy.trusted_hybrid = store_hybrid;
        policy.require_pq = true;
        let manifest = self.verify_catalogue(catalogue_bytes, catalogue_sig, policy)?;
        let entry = manifest
            .get(package_name)
            .ok_or_else(|| StoreError::PackageNotFound(String::from(package_name)))?;
        let res = self.engine.install_from_catalogue(
            &manifest.repo,
            manifest.epoch,
            entry,
            pkg_bytes,
            icon_bytes,
            &store_trusted,
            allow_downgrade,
            keep_previous,
        );
        match res {
            Ok(receipt) => {
                self.grafts_committed.fetch_add(1, Ordering::Relaxed);
                Ok(receipt)
            }
            Err(err @ StoreError::ExtractFailed { rolled_back: true, .. }) => {
                self.rollbacks_executed.fetch_add(1, Ordering::Relaxed);
                Err(err)
            }
            Err(err) => Err(err),
        }
    }

    /// Atomically prunes `name_or_program` and reclaims all unreferenced CAS blobs.
    pub fn prune(&mut self, name_or_program: &str) -> Result<TxReceipt, StoreError> {
        match self.engine.prune(name_or_program) {
            Ok(receipt) => {
                self.prunes_committed.fetch_add(1, Ordering::Relaxed);
                Ok(receipt)
            }
            Err(err @ StoreError::ExtractFailed { rolled_back: true, .. }) => {
                self.rollbacks_executed.fetch_add(1, Ordering::Relaxed);
                Err(err)
            }
            Err(err) => Err(err),
        }
    }

    /// Rolls back `program` to its recorded `prev/` version.
    pub fn rollback(&mut self, program: &str) -> Result<TxReceipt, StoreError> {
        match self.engine.rollback(program) {
            Ok(receipt) => {
                self.rollbacks_executed.fetch_add(1, Ordering::Relaxed);
                Ok(receipt)
            }
            Err(err @ StoreError::ExtractFailed { rolled_back: true, .. }) => {
                self.rollbacks_executed.fetch_add(1, Ordering::Relaxed);
                Err(err)
            }
            Err(err) => Err(err),
        }
    }

    /// Recovers/rolls back any incomplete WAL records left on crash.
    pub fn recover_pending(&mut self) -> Result<RecoveryReport, StoreError> {
        let report = self.engine.recover_pending()?;
        self.rollbacks_executed
            .fetch_add(report.recovered as u64, Ordering::Relaxed);
        Ok(report)
    }

    pub fn gc_orphans(&mut self) -> Result<GcReport, StoreError> {
        self.engine.gc_orphans()
    }

    pub fn execution_metadata(&self, program: &str) -> Option<InstalledMeta> {
        self.engine.execution_metadata(program)
    }

    pub fn list_installed(&self) -> Vec<InstalledMeta> {
        self.engine.list_installed()
    }

    /// Counts valid installed packages without scanning CAS or formatting reply lines.
    pub fn installed_count(&self) -> usize {
        self.engine.list_installed().len()
    }

    /// Returns `(grafts_committed, prunes_committed)` in O(1) without scanning CAS.
    #[inline]
    pub fn committed_counts(&self) -> (u64, u64) {
        (
            self.grafts_committed.load(Ordering::Relaxed),
            self.prunes_committed.load(Ordering::Relaxed),
        )
    }

    pub fn stats(&self) -> ServiceStats {
        let (cas_blobs, cas_bytes, orphan_bytes) = self.engine.cas_usage();
        ServiceStats {
            ops_total: self.ops_total.load(Ordering::Relaxed),
            denied_ops: self.denied_ops.load(Ordering::Relaxed),
            grafts_committed: self.grafts_committed.load(Ordering::Relaxed),
            prunes_committed: self.prunes_committed.load(Ordering::Relaxed),
            rollbacks_executed: self.rollbacks_executed.load(Ordering::Relaxed),
            cas_blobs,
            cas_bytes,
            orphan_bytes,
        }
    }
}
