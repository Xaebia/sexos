// SPDX-License-Identifier: GPL-3.0-only
//! Content-addressed workspace build artifact cache backed by `sex_pkg::build_cache`.

use alloc::collections::VecDeque;
use alloc::string::String;
use alloc::vec::Vec;
use sex_pkg::build_cache::{
    BuildArtifactCache, BuildFingerprint, BuildInputs, CacheError, CacheStats, CachedArtifact,
};

/// Default byte budget for cached workspace artifacts inside the sexshop service (16 MiB).
pub const DEFAULT_CACHE_BUDGET_BYTES: usize = 16 * 1024 * 1024;
/// Default maximum number of cached entries (guards against zero-byte metadata OOM).
pub const DEFAULT_MAX_CACHE_ENTRIES: usize = 256;
/// Maximum metadata string length stored per cached artifact.
pub const MAX_CACHE_METADATA_BYTES: usize = 256;

/// Content-addressed build cache mapping canonical SHA-256 input fingerprints to verified bytes,
/// bounded by both total payload bytes and total entry count with LRU eviction.
pub struct WorkspaceBuildCache {
    inner: BuildArtifactCache,
    lru_order: VecDeque<BuildFingerprint>,
    max_entries: usize,
    entry_evictions: u64,
}

impl Default for WorkspaceBuildCache {
    fn default() -> Self {
        Self::new(DEFAULT_CACHE_BUDGET_BYTES)
    }
}

impl WorkspaceBuildCache {
    pub fn new(max_bytes: usize) -> Self {
        Self::with_limits(max_bytes, DEFAULT_MAX_CACHE_ENTRIES)
    }

    pub fn with_limits(max_bytes: usize, max_entries: usize) -> Self {
        Self {
            inner: BuildArtifactCache::new(max_bytes),
            lru_order: VecDeque::new(),
            max_entries: max_entries.max(1),
            entry_evictions: 0,
        }
    }

    pub fn max_entries(&self) -> usize {
        self.max_entries
    }

    pub fn fingerprint(inputs: &BuildInputs) -> BuildFingerprint {
        BuildFingerprint::compute(inputs)
    }

    fn touch_lru(&mut self, fp: BuildFingerprint) {
        if let Some(pos) = self.lru_order.iter().position(|existing| *existing == fp) {
            self.lru_order.remove(pos);
        }
        self.lru_order.push_back(fp);
    }

    fn prune_stale_lru(&mut self) {
        let inner = &self.inner;
        self.lru_order.retain(|fp| inner.contains(fp));
    }

    fn truncate_metadata(raw: String) -> String {
        if raw.len() <= MAX_CACHE_METADATA_BYTES {
            return raw;
        }
        let mut end = MAX_CACHE_METADATA_BYTES;
        while end > 0 && !raw.is_char_boundary(end) {
            end -= 1;
        }
        String::from(&raw[..end])
    }

    pub fn store(
        &mut self,
        fp: BuildFingerprint,
        artifact: Vec<u8>,
        metadata: impl Into<String>,
    ) -> Result<usize, CacheError> {
        let max_bytes = self.inner.stats().max_bytes;
        if artifact.len() > max_bytes {
            return Err(CacheError::ExceedsBudget {
                artifact_bytes: artifact.len(),
                max_bytes,
            });
        }

        let mut extra_evictions = 0usize;
        if !self.inner.contains(&fp) {
            self.prune_stale_lru();
            while self.inner.stats().entry_count >= self.max_entries {
                let Some(victim) = self.lru_order.pop_front() else {
                    break;
                };
                if self.inner.remove(&victim).is_some() {
                    extra_evictions += 1;
                    self.entry_evictions += 1;
                }
            }
        }

        let bounded_meta = Self::truncate_metadata(metadata.into());
        let byte_evictions = self.inner.put(fp, artifact, bounded_meta)?;
        self.prune_stale_lru();
        self.touch_lru(fp);
        Ok(extra_evictions + byte_evictions)
    }

    pub fn fetch(
        &mut self,
        fp: &BuildFingerprint,
    ) -> Result<Option<&CachedArtifact>, CacheError> {
        let hit = self.inner.contains(fp);
        if hit {
            self.touch_lru(*fp);
        }
        let res = self.inner.get(fp);
        if res.is_err() {
            self.lru_order.retain(|existing| existing != fp);
        }
        res
    }

    pub fn contains(&self, fp: &BuildFingerprint) -> bool {
        self.inner.contains(fp)
    }

    pub fn remove(&mut self, fp: &BuildFingerprint) -> Option<CachedArtifact> {
        self.lru_order.retain(|existing| existing != fp);
        self.inner.remove(fp)
    }

    pub fn clear(&mut self) {
        self.lru_order.clear();
        self.inner.clear();
    }

    pub fn stats(&self) -> CacheStats {
        let mut st = self.inner.stats();
        st.evictions = st.evictions.saturating_add(self.entry_evictions);
        st
    }
}
