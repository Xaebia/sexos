// SPDX-License-Identifier: GPL-3.0-only
//! Bounded in-memory HTTP/asset cache (`#![no_std]`) for subresources (CSS, JS, images,
//! fonts) with `O(1)` indexed LRU eviction by byte budget and basic `Cache-Control` / `ETag`
//! handling. Zero `unsafe`, `#![no_std]` + `alloc`.
use alloc::rc::Rc;
use alloc::string::String;
use alloc::vec::Vec;

const NONE: u32 = u32::MAX;
const HASH_K0: u64 = 0xa076_1d64_78bd_642f;
const HASH_K1: u64 = 0xe703_7ed1_a0b4_28db;
const HASH_K2: u64 = 0x8ebc_6af0_9c88_c6e3;

#[inline]
fn fold_mul(a: u64, b: u64) -> u64 {
    let wide = u128::from(a) * u128::from(b);
    (wide as u64) ^ ((wide >> 64) as u64)
}

#[inline]
fn hash_str(seed: u64, s: &str) -> u64 {
    let bytes = s.as_bytes();
    let mut h = seed ^ (bytes.len() as u64).wrapping_mul(HASH_K0);
    let mut chunks = bytes.chunks_exact(8);
    for chunk in chunks.by_ref() {
        let w = u64::from_le_bytes([
            chunk[0], chunk[1], chunk[2], chunk[3],
            chunk[4], chunk[5], chunk[6], chunk[7],
        ]);
        h = fold_mul(h ^ w, HASH_K1);
    }
    let rem = chunks.remainder();
    if !rem.is_empty() {
        let mut tail = 0u64;
        for (i, &b) in rem.iter().enumerate() {
            tail |= u64::from(b) << (i * 8);
        }
        h = fold_mul(h ^ tail, HASH_K2);
    }
    fold_mul(h ^ HASH_K0, HASH_K1)
}

/// One cached HTTP response body and its freshness metadata.
#[derive(Clone, Debug)]
pub struct CachedAsset {
    pub content_type: String,
    pub body: Rc<[u8]>,
    pub etag: Option<String>,
    pub stored_ms: u64,
    pub max_age_ms: u64,
    last_used: u64,
}

impl CachedAsset {
    /// Whether this entry is still fresh at `now_ms`.
    pub fn is_fresh(&self, now_ms: u64) -> bool {
        now_ms.saturating_sub(self.stored_ms) <= self.max_age_ms
    }
}

/// Cache telemetry counters.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CacheStats {
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
    pub entries: usize,
    pub bytes: usize,
}

/// Parses `Cache-Control` header directives.
/// Returns `None` if caching is forbidden (`no-store`), otherwise `Some(max_age_ms)`.
pub fn parse_cache_control(header: &str, default_max_age_ms: u64) -> Option<u64> {
    let mut max_age: Option<u64> = None;
    let mut no_cache = false;
    for part in header.split(',') {
        let token = part.trim();
        if token.eq_ignore_ascii_case("no-store") {
            return None;
        }
        if token.eq_ignore_ascii_case("no-cache") {
            no_cache = true;
            continue;
        }
        if let Some((k, v)) = token.split_once('=') {
            if k.trim().eq_ignore_ascii_case("max-age") {
                let v = v.trim().trim_matches('"');
                if let Ok(secs) = v.parse::<u64>() {
                    max_age = Some(secs.saturating_mul(1000));
                }
            }
        }
    }
    if no_cache {
        return Some(0);
    }
    Some(max_age.unwrap_or(default_max_age_ms))
}

struct Node {
    key: String,
    hash: u64,
    asset: CachedAsset,
    prev: u32,
    next: u32,
}

/// Bounded in-memory LRU cache keyed by resolved URL.
///
/// Uses an open-addressed hash table (with backward-shift deletion, zero tombstones)
/// paired with an intrusive doubly-linked list inside a recycled `Vec` slot arena,
/// giving `O(1)` lookup, `O(1)` touch-to-MRU, and `O(1)` LRU eviction with zero `unsafe`.
pub struct AssetCache {
    max_bytes: usize,
    bytes: usize,
    tick: u64,
    seed: u64,
    buckets: Vec<u32>,
    nodes: Vec<Option<Node>>,
    free: Vec<u32>,
    len: usize,
    head: u32,
    tail: u32,
    hits: u64,
    misses: u64,
    evictions: u64,
}

impl AssetCache {
    /// Creates a cache bounded to `max_bytes` of response bodies.
    pub fn new(max_bytes: usize) -> Self {
        let seed = fold_mul(
            (&max_bytes as *const usize as usize as u64) ^ HASH_K0,
            (max_bytes as u64) ^ HASH_K2,
        );
        Self {
            max_bytes,
            bytes: 0,
            tick: 0,
            seed,
            buckets: Vec::new(),
            nodes: Vec::new(),
            free: Vec::new(),
            len: 0,
            head: NONE,
            tail: NONE,
            hits: 0,
            misses: 0,
            evictions: 0,
        }
    }

    pub fn stats(&self) -> CacheStats {
        CacheStats {
            hits: self.hits,
            misses: self.misses,
            evictions: self.evictions,
            entries: self.len,
            bytes: self.bytes,
        }
    }

    #[inline]
    fn find_bucket(&self, key: &str, hash: u64) -> Option<(usize, u32)> {
        let cap = self.buckets.len();
        if cap == 0 {
            return None;
        }
        let mask = cap - 1;
        let mut pos = (hash as usize) & mask;
        loop {
            let slot = self.buckets[pos];
            if slot == NONE {
                return None;
            }
            if let Some(node) = self.nodes[slot as usize].as_ref() {
                if node.hash == hash && node.key == key {
                    return Some((pos, slot));
                }
            }
            pos = (pos + 1) & mask;
        }
    }

    fn ensure_bucket_capacity(&mut self) {
        let cap = self.buckets.len();
        if cap == 0 || (self.len + 1).saturating_mul(10) > cap.saturating_mul(7) {
            let new_cap = if cap == 0 { 16 } else { cap * 2 };
            self.rehash(new_cap);
        }
    }

    fn rehash(&mut self, new_cap: usize) {
        debug_assert!(new_cap.is_power_of_two());
        let mask = new_cap - 1;
        let mut new_buckets = alloc::vec![NONE; new_cap];
        for (idx, maybe_node) in self.nodes.iter().enumerate() {
            if let Some(node) = maybe_node {
                let mut pos = (node.hash as usize) & mask;
                while new_buckets[pos] != NONE {
                    pos = (pos + 1) & mask;
                }
                new_buckets[pos] = idx as u32;
            }
        }
        self.buckets = new_buckets;
    }

    #[inline]
    fn insert_bucket(&mut self, hash: u64, slot: u32) {
        let mask = self.buckets.len() - 1;
        let mut pos = (hash as usize) & mask;
        while self.buckets[pos] != NONE {
            pos = (pos + 1) & mask;
        }
        self.buckets[pos] = slot;
    }

    /// Removes `buckets[pos]` using backward-shift deletion so probe chains stay
    /// contiguous with zero tombstones even after millions of evictions.
    #[inline]
    fn remove_bucket_at(&mut self, pos: usize) {
        let mask = self.buckets.len() - 1;
        let mut empty = pos;
        let mut cur = (pos + 1) & mask;
        loop {
            let slot = self.buckets[cur];
            if slot == NONE {
                break;
            }
            let ideal = match self.nodes[slot as usize].as_ref() {
                Some(node) => (node.hash as usize) & mask,
                None => break,
            };
            if (empty.wrapping_sub(ideal) & mask) < (cur.wrapping_sub(ideal) & mask) {
                self.buckets[empty] = slot;
                empty = cur;
            }
            cur = (cur + 1) & mask;
        }
        self.buckets[empty] = NONE;
    }

    #[inline]
    fn unlink(&mut self, slot: u32) {
        let (prev, next) = match self.nodes[slot as usize].as_mut() {
            Some(node) => {
                let p = node.prev;
                let n = node.next;
                node.prev = NONE;
                node.next = NONE;
                (p, n)
            }
            None => return,
        };
        if prev != NONE {
            if let Some(p) = self.nodes[prev as usize].as_mut() {
                p.next = next;
            }
        } else {
            self.head = next;
        }
        if next != NONE {
            if let Some(n) = self.nodes[next as usize].as_mut() {
                n.prev = prev;
            }
        } else {
            self.tail = prev;
        }
    }

    #[inline]
    fn push_front(&mut self, slot: u32) {
        let old_head = self.head;
        if let Some(node) = self.nodes[slot as usize].as_mut() {
            node.prev = NONE;
            node.next = old_head;
        }
        if old_head != NONE {
            if let Some(h) = self.nodes[old_head as usize].as_mut() {
                h.prev = slot;
            }
        } else {
            self.tail = slot;
        }
        self.head = slot;
    }

    #[inline]
    fn move_to_front(&mut self, slot: u32) {
        if self.head == slot {
            return;
        }
        self.unlink(slot);
        self.push_front(slot);
    }

    fn evict_lru(&mut self) -> bool {
        let victim = self.tail;
        if victim == NONE {
            return false;
        }
        self.unlink(victim);
        let Some(hash) = self.nodes[victim as usize].as_ref().map(|n| n.hash) else {
            return false;
        };
        let mask = self.buckets.len() - 1;
        let mut pos = (hash as usize) & mask;
        while self.buckets[pos] != victim {
            if self.buckets[pos] == NONE {
                break;
            }
            pos = (pos + 1) & mask;
        }
        if self.buckets[pos] == victim {
            self.remove_bucket_at(pos);
        }
        if let Some(removed) = self.nodes[victim as usize].take() {
            self.bytes = self.bytes.saturating_sub(removed.asset.body.len());
            self.len -= 1;
            self.evictions += 1;
            self.free.push(victim);
            true
        } else {
            false
        }
    }

    /// Looks up a fresh cached response at `now_ms`.
    pub fn get_fresh(&mut self, url: &str, now_ms: u64) -> Option<Rc<[u8]>> {
        self.tick += 1;
        let hash = hash_str(self.seed, url);
        if let Some((_, slot)) = self.find_bucket(url, hash) {
            let fresh_body = self.nodes[slot as usize]
                .as_mut()
                .filter(|n| n.asset.is_fresh(now_ms))
                .map(|n| {
                    n.asset.last_used = self.tick;
                    n.asset.body.clone()
                });
            if let Some(body) = fresh_body {
                self.move_to_front(slot);
                self.hits += 1;
                return Some(body);
            }
        }
        self.misses += 1;
        None
    }

    /// Returns a stored ETag for conditional `If-None-Match` revalidation (even if stale).
    pub fn etag_of(&self, url: &str) -> Option<&str> {
        let hash = hash_str(self.seed, url);
        let (_, slot) = self.find_bucket(url, hash)?;
        self.nodes[slot as usize].as_ref()?.asset.etag.as_deref()
    }

    /// Returns the stored `Content-Type` header for `url`, if cached.
    pub fn content_type_of(&self, url: &str) -> Option<&str> {
        let hash = hash_str(self.seed, url);
        let (_, slot) = self.find_bucket(url, hash)?;
        Some(self.nodes[slot as usize].as_ref()?.asset.content_type.as_str())
    }

    /// Refreshes an existing entry's freshness timestamp after a `304 Not Modified`.
    pub fn revalidate(&mut self, url: &str, now_ms: u64, max_age_ms: u64) -> bool {
        self.tick += 1;
        let hash = hash_str(self.seed, url);
        if let Some((_, slot)) = self.find_bucket(url, hash) {
            if let Some(node) = self.nodes[slot as usize].as_mut() {
                node.asset.stored_ms = now_ms;
                node.asset.max_age_ms = max_age_ms;
                node.asset.last_used = self.tick;
                self.move_to_front(slot);
                return true;
            }
        }
        false
    }

    /// Inserts or replaces an asset, evicting least-recently-used entries until within `max_bytes`.
    /// Oversized bodies (> `max_bytes`) are not stored.
    pub fn insert(
        &mut self,
        url: impl Into<String>,
        content_type: impl Into<String>,
        body: Vec<u8>,
        etag: Option<String>,
        now_ms: u64,
        max_age_ms: u64,
    ) -> bool {
        let len = body.len();
        if len > self.max_bytes {
            return false;
        }
        let key = url.into();
        let hash = hash_str(self.seed, &key);

        if let Some((_, slot)) = self.find_bucket(&key, hash) {
            let old_len = self.nodes[slot as usize]
                .as_ref()
                .map_or(0, |n| n.asset.body.len());
            self.bytes = self.bytes.saturating_sub(old_len);
            // Temporarily unlink `slot` from the LRU list so eviction below cannot evict it.
            self.unlink(slot);

            while self.bytes > self.max_bytes - len {
                if !self.evict_lru() {
                    break;
                }
            }

            self.tick += 1;
            self.bytes += len;
            if let Some(node) = self.nodes[slot as usize].as_mut() {
                node.asset = CachedAsset {
                    content_type: content_type.into(),
                    body: Rc::from(body),
                    etag,
                    stored_ms: now_ms,
                    max_age_ms,
                    last_used: self.tick,
                };
            }
            self.push_front(slot);
            return true;
        }

        while self.bytes > self.max_bytes - len {
            if !self.evict_lru() {
                break;
            }
        }

        self.ensure_bucket_capacity();
        self.tick += 1;
        self.bytes += len;
        let node = Node {
            key,
            hash,
            asset: CachedAsset {
                content_type: content_type.into(),
                body: Rc::from(body),
                etag,
                stored_ms: now_ms,
                max_age_ms,
                last_used: self.tick,
            },
            prev: NONE,
            next: NONE,
        };
        let slot = if let Some(reused) = self.free.pop() {
            self.nodes[reused as usize] = Some(node);
            reused
        } else {
            let idx = self.nodes.len() as u32;
            self.nodes.push(Some(node));
            idx
        };
        self.len += 1;
        self.insert_bucket(hash, slot);
        self.push_front(slot);
        true
    }

    pub fn clear(&mut self) {
        self.buckets.clear();
        self.nodes.clear();
        self.free.clear();
        self.len = 0;
        self.head = NONE;
        self.tail = NONE;
        self.bytes = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    #[test]
    fn parse_cache_control_handles_max_age_no_store_and_no_cache() {
        assert_eq!(parse_cache_control("public, max-age=120", 60_000), Some(120_000));
        assert_eq!(parse_cache_control("private, no-store, max-age=300", 60_000), None);
        assert_eq!(parse_cache_control("no-cache", 60_000), Some(0));
        assert_eq!(parse_cache_control("public", 30_000), Some(30_000));
    }

    #[test]
    fn lru_eviction_and_freshness_revalidation() {
        let mut cache = AssetCache::new(100);
        assert!(cache.insert("https://a/1.css", "text/css", vec![1u8; 60], Some(String::from("\"v1\"")), 1000, 5000));
        assert!(cache.insert("https://a/2.js", "text/javascript", vec![2u8; 40], None, 1000, 5000));
        assert_eq!(cache.stats().bytes, 100);

        // Touch 1.css so 2.js becomes the LRU victim.
        assert_eq!(cache.get_fresh("https://a/1.css", 2000).unwrap().len(), 60);
        assert!(cache.insert("https://a/3.png", "image/png", vec![3u8; 30], None, 2000, 5000));
        assert_eq!(cache.stats().evictions, 1);
        assert!(cache.get_fresh("https://a/2.js", 2500).is_none());
        assert!(cache.get_fresh("https://a/1.css", 2500).is_some());

        // Past max_age -> stale, but ETag remains for 304 revalidation.
        assert!(cache.get_fresh("https://a/1.css", 7000).is_none());
        assert_eq!(cache.etag_of("https://a/1.css"), Some("\"v1\""));
        assert!(cache.revalidate("https://a/1.css", 7000, 10_000));
        assert!(cache.get_fresh("https://a/1.css", 9000).is_some());
    }
}
