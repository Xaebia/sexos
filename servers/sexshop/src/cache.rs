// SPDX-License-Identifier: GPL-3.0-only
//! Content-addressed workspace build artifact cache backed by `sex_pkg::build_cache`.

use alloc::string::String;
use alloc::vec::Vec;
use sex_pkg::build_cache::{
    BuildArtifactCache, BuildFingerprint, BuildInputs, CacheError, CacheStats, CachedArtifact,
};

/// Default byte budget for cached workspace artifacts inside the sexshop service (16 MiB).
pub const DEFAULT_CACHE_BUDGET_BYTES: usize = 16 * 1024 * 1024;

/// Content-addressed build cache mapping canonical SHA-256 input fingerprints to verified bytes.
pub struct WorkspaceBuildCache {
    inner: BuildArtifactCache,
}

impl Default for WorkspaceBuildCache {
    fn default() -> Self {
        Self::new(DEFAULT_CACHE_BUDGET_BYTES)
    }
}

impl WorkspaceBuildCache {
    pub fn new(max_bytes: usize) -> Self {
        Self {
            inner: BuildArtifactCache::new(max_bytes),
        }
    }

    pub fn fingerprint(inputs: &BuildInputs) -> BuildFingerprint {
        BuildFingerprint::compute(inputs)
    }

    pub fn store(
        &mut self,
        fp: BuildFingerprint,
        artifact: Vec<u8>,
        metadata: impl Into<String>,
    ) -> Result<usize, CacheError> {
        self.inner.put(fp, artifact, metadata)
    }

    pub fn fetch(
        &mut self,
        fp: &BuildFingerprint,
    ) -> Result<Option<&CachedArtifact>, CacheError> {
        self.inner.get(fp)
    }

    pub fn stats(&self) -> CacheStats {
        self.inner.stats()
    }
}
