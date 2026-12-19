// SPDX-License-Identifier: GPL-3.0-only
//! Bounded in-memory hot asset cache with FNV-1a strong ETags.
//!
//! Avoids repeated VFS/block I/O for hot Three.js / xmetaspace bundles, shaders,
//! WASM modules, and textures. Uses a simple, lock-friendly LRU-ish eviction
//! (oldest insertion/hit generation) bounded by `max_bytes`.

use std::collections::BTreeMap;
use std::sync::Arc;

#[derive(Clone, Debug)]
pub struct CachedAsset {
    pub bytes: Arc<Vec<u8>>,
    pub etag: String,
    pub mime: &'static str,
    pub encoding: Option<&'static str>,
    pub cache_control: &'static str,
    last_touch: u64,
}

pub struct AssetCache {
    entries: BTreeMap<String, CachedAsset>,
    used_bytes: usize,
    max_bytes: usize,
    max_entry_bytes: usize,
    tick: u64,
    pub hits: u64,
    pub misses: u64,
}

impl AssetCache {
    pub fn new(max_bytes: usize) -> Self {
        Self {
            entries: BTreeMap::new(),
            used_bytes: 0,
            max_bytes,
            max_entry_bytes: (max_bytes / 4).max(1024 * 1024),
            tick: 0,
            hits: 0,
            misses: 0,
        }
    }

    pub fn used_bytes(&self) -> usize {
        self.used_bytes
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn get(&mut self, key: &str) -> Option<CachedAsset> {
        self.tick = self.tick.wrapping_add(1);
        let t = self.tick;
        if let Some(entry) = self.entries.get_mut(key) {
            entry.last_touch = t;
            self.hits = self.hits.wrapping_add(1);
            Some(entry.clone())
        } else {
            self.misses = self.misses.wrapping_add(1);
            None
        }
    }

    pub fn insert(
        &mut self,
        key: String,
        bytes: Vec<u8>,
        mime: &'static str,
        encoding: Option<&'static str>,
        cache_control: &'static str,
    ) -> CachedAsset {
        let etag = compute_etag(&bytes);
        let len = bytes.len();
        self.tick = self.tick.wrapping_add(1);
        let asset = CachedAsset {
            bytes: Arc::new(bytes),
            etag,
            mime,
            encoding,
            cache_control,
            last_touch: self.tick,
        };
        if len > self.max_entry_bytes || len > self.max_bytes {
            return asset;
        }
        if let Some(old) = self.entries.remove(&key) {
            self.used_bytes = self.used_bytes.saturating_sub(old.bytes.len());
        }
        while self.used_bytes + len > self.max_bytes {
            let Some(victim) = self
                .entries
                .iter()
                .min_by_key(|(_, v)| v.last_touch)
                .map(|(k, _)| k.clone())
            else {
                break;
            };
            if let Some(old) = self.entries.remove(&victim) {
                self.used_bytes = self.used_bytes.saturating_sub(old.bytes.len());
            }
        }
        self.used_bytes += len;
        self.entries.insert(key, asset.clone());
        asset
    }

    pub fn invalidate_all(&mut self) {
        self.entries.clear();
        self.used_bytes = 0;
    }
}

pub fn compute_etag(bytes: &[u8]) -> String {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    format!("\"{:016x}-{:x}\"", h, bytes.len())
}
