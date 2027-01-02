// SPDX-License-Identifier: GPL-3.0-only
//! Content-addressed workspace build artifact cache backed by `sex_pkg::build_cache`.

use alloc::collections::{BTreeMap, BTreeSet};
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
/// bounded by both total payload bytes and total entry count with O(log E) LRU eviction.
pub struct WorkspaceBuildCache {
    inner: BuildArtifactCache,
    lru_ticks: BTreeMap<BuildFingerprint, u64>,
    lru_order: BTreeSet<(u64, BuildFingerprint)>,
    clock: u64,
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
            lru_ticks: BTreeMap::new(),
            lru_order: BTreeSet::new(),
            clock: 0,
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

    #[inline]
    fn touch_lru_fields(
        lru_ticks: &mut BTreeMap<BuildFingerprint, u64>,
        lru_order: &mut BTreeSet<(u64, BuildFingerprint)>,
        clock: &mut u64,
        fp: BuildFingerprint,
    ) {
        let next_tick = clock.wrapping_add(1);
        *clock = next_tick;
        if let Some(old_tick) = lru_ticks.insert(fp, next_tick) {
            lru_order.remove(&(old_tick, fp));
        }
        lru_order.insert((next_tick, fp));
    }

    #[inline]
    fn remove_lru_fields(
        lru_ticks: &mut BTreeMap<BuildFingerprint, u64>,
        lru_order: &mut BTreeSet<(u64, BuildFingerprint)>,
        fp: &BuildFingerprint,
    ) {
        if let Some(tick) = lru_ticks.remove(fp) {
            lru_order.remove(&(tick, *fp));
        }
    }

    #[inline]
    fn touch_lru(&mut self, fp: BuildFingerprint) {
        Self::touch_lru_fields(&mut self.lru_ticks, &mut self.lru_order, &mut self.clock, fp);
    }

    #[inline]
    fn remove_lru(&mut self, fp: &BuildFingerprint) {
        Self::remove_lru_fields(&mut self.lru_ticks, &mut self.lru_order, fp);
    }

    /// Pops front entries already evicted by `inner`'s byte-budget LRU (same LRU order).
    #[inline]
    fn drain_byte_evicted_front(&mut self) {
        while let Some(&(_, oldest)) = self.lru_order.first() {
            if self.inner.contains(&oldest) {
                break;
            }
            self.lru_order.pop_first();
            self.lru_ticks.remove(&oldest);
        }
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
            while self.inner.stats().entry_count >= self.max_entries {
                let Some((_, victim)) = self.lru_order.pop_first() else {
                    break;
                };
                self.lru_ticks.remove(&victim);
                if self.inner.remove(&victim).is_some() {
                    extra_evictions += 1;
                    self.entry_evictions = self.entry_evictions.saturating_add(1);
                }
            }
        }

        let bounded_meta = Self::truncate_metadata(metadata.into());
        let byte_evictions = self.inner.put(fp, artifact, bounded_meta)?;
        // Touch `fp` BEFORE draining byte-evicted entries so replacing the oldest key
        // moves it to the back and exposes any second-oldest victim evicted by `inner.put`.
        self.touch_lru(fp);
        if byte_evictions > 0 {
            self.drain_byte_evicted_front();
        }
        Ok(extra_evictions + byte_evictions)
    }

    pub fn fetch(
        &mut self,
        fp: &BuildFingerprint,
    ) -> Result<Option<&CachedArtifact>, CacheError> {
        // Borrow `self.inner` disjointly from LRU index fields for single-lookup hits.
        let res = self.inner.get(fp);
        match &res {
            Ok(Some(_)) => Self::touch_lru_fields(
                &mut self.lru_ticks,
                &mut self.lru_order,
                &mut self.clock,
                *fp,
            ),
            Ok(None) => {}
            Err(_) => Self::remove_lru_fields(&mut self.lru_ticks, &mut self.lru_order, fp),
        }
        res
    }

    pub fn contains(&self, fp: &BuildFingerprint) -> bool {
        self.inner.contains(fp)
    }

    pub fn remove(&mut self, fp: &BuildFingerprint) -> Option<CachedArtifact> {
        self.remove_lru(fp);
        self.inner.remove(fp)
    }

    pub fn clear(&mut self) {
        self.lru_ticks.clear();
        self.lru_order.clear();
        self.inner.clear();
    }

    pub fn stats(&self) -> CacheStats {
        let mut st = self.inner.stats();
        st.evictions = st.evictions.saturating_add(self.entry_evictions);
        st
    }
}
