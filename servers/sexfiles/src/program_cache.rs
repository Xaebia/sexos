// SPDX-License-Identifier: GPL-3.0-only
//! Bounded, `no_std` + `alloc` in-RAM LRU program image cache for `sexfiles`.
//!
//! Caches recently launched ELF program images from `/bin/<name>` (VFS) and the
//! disk program store so repeated launches avoid redundant filesystem/disk reads.
//!
//! - Fixed slot table ([`MAX_SLOTS`]) + hard byte budget (`max_bytes`): zero
//!   unbounded heap growth.
//! - Uses `Vec::try_reserve_exact` so memory pressure degrades cleanly to a
//!   cache miss instead of panicking.
//! - Explicit invalidation on any `/bin/<name>` write, overwrite, truncate,
//!   rename, remove, package install/prune/rollback, remount, or OTA update.

use alloc::vec::Vec;

/// Maximum number of cached program images in the fixed slot table.
pub const MAX_SLOTS: usize = 16;

/// Maximum cached VFS path length (bytes). Longer paths bypass the cache.
pub const MAX_PATH_BYTES: usize = 64;

/// Fixed ELF heap threshold (`sex-rt` `HEAP_BYTES = 128 KiB`).
pub const FIXED_HEAP_BYTES: usize = 128 * 1024;

/// Minimum free heap bytes required in a grown arena before enabling the cache.
pub const GROWN_HEAP_MIN_FREE: usize = 4 * 1024 * 1024;

/// Base byte budget when `sexfiles`'s service arena grew (2 MiB).
pub const GROWN_HEAP_BASE_BYTES: usize = 2 * 1024 * 1024;

/// Medium byte budget when grown heap is at least 16 MiB (4 MiB).
pub const GROWN_HEAP_MID_BYTES: usize = 4 * 1024 * 1024;

/// High byte budget when grown heap is at least 64 MiB (16 MiB).
pub const GROWN_HEAP_HIGH_BYTES: usize = 16 * 1024 * 1024;

/// Computes a safe program-image cache byte budget for `sexfiles`'s heap state.
///
/// Never allocates under memory pressure or on the ungrown 128 KiB fixed ELF heap.
pub const fn budget_for_heap(
    heap_total_bytes: usize,
    heap_free_bytes: usize,
    arena_grown: bool,
    pressure: u64,
) -> usize {
    if pressure > 0 || !arena_grown || heap_total_bytes <= FIXED_HEAP_BYTES {
        return 0;
    }
    if heap_free_bytes < GROWN_HEAP_MIN_FREE {
        return 0;
    }
    if heap_total_bytes >= 64 * 1024 * 1024 {
        GROWN_HEAP_HIGH_BYTES
    } else if heap_total_bytes >= 16 * 1024 * 1024 {
        GROWN_HEAP_MID_BYTES
    } else {
        GROWN_HEAP_BASE_BYTES
    }
}

/// Cache key distinguishing VFS program paths from disk-store entries.
#[derive(Clone, Copy, PartialEq, Eq)]
enum CacheKey {
    Path { bytes: [u8; MAX_PATH_BYTES], len: u8 },
    Store([u64; 2]),
}

impl CacheKey {
    fn from_path(path: &[u8]) -> Option<Self> {
        if path.is_empty() || path.len() > MAX_PATH_BYTES {
            return None;
        }
        let mut bytes = [0u8; MAX_PATH_BYTES];
        bytes[..path.len()].copy_from_slice(path);
        Some(Self::Path { bytes, len: path.len() as u8 })
    }

    fn matches_path_or_prefix(&self, path: &[u8]) -> bool {
        let Self::Path { bytes, len } = self else {
            return false;
        };
        let cached = &bytes[..*len as usize];
        if cached == path {
            return true;
        }
        // If a directory (e.g. `/bin`) is renamed/removed, invalidate children under it.
        let trimmed = if path.len() > 1 && path.ends_with(b"/") {
            &path[..path.len() - 1]
        } else {
            path
        };
        cached.len() > trimmed.len()
            && cached.starts_with(trimmed)
            && cached[trimmed.len()] == b'/'
    }
}

/// Pre-parsed ELF64 / LUBE launch fast-path metadata computed once at cache insertion
/// so repeated launches skip re-scanning program headers and relocating hints.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ElfWarmMeta {
    pub valid_elf: bool,
    pub is_pie: bool,
    pub phnum: u16,
    pub entry: u64,
    pub total_mem_bytes: u64,
    pub lube_hash: u64,
}

impl ElfWarmMeta {
    /// Parses ELF64 header and `PT_LOAD` segment bounds without allocating.
    pub fn parse(data: &[u8]) -> Self {
        let mut hash = 0xcbf2_9ce4_8422_2325u64;
        for &b in data.iter().take(256) {
            hash ^= b as u64;
            hash = hash.wrapping_mul(0x0000_0100_0000_01B3);
        }
        if data.len() < 64 || &data[0..4] != b"\x7fELF" || data[4] != 2 || data[5] != 1 {
            return Self {
                valid_elf: false,
                is_pie: false,
                phnum: 0,
                entry: 0,
                total_mem_bytes: data.len() as u64,
                lube_hash: hash,
            };
        }
        let e_type = u16::from_le_bytes([data[16], data[17]]);
        let e_entry = u64::from_le_bytes(data[24..32].try_into().unwrap_or([0; 8]));
        let e_phoff = u64::from_le_bytes(data[32..40].try_into().unwrap_or([0; 8])) as usize;
        let e_phentsize = u16::from_le_bytes([data[54], data[55]]) as usize;
        let e_phnum = u16::from_le_bytes([data[56], data[57]]);
        let mut max_end = 0u64;
        if e_phentsize >= 56 && e_phoff > 0 {
            for i in 0..(e_phnum as usize).min(32) {
                let off = e_phoff.saturating_add(i * e_phentsize);
                if off + 56 > data.len() {
                    break;
                }
                let p_type = u32::from_le_bytes(data[off..off + 4].try_into().unwrap_or([0; 4]));
                if p_type == 1 {
                    let p_vaddr = u64::from_le_bytes(data[off + 16..off + 24].try_into().unwrap_or([0; 8]));
                    let p_memsz = u64::from_le_bytes(data[off + 40..off + 48].try_into().unwrap_or([0; 8]));
                    max_end = max_end.max(p_vaddr.saturating_add(p_memsz));
                }
            }
        }
        Self {
            valid_elf: true,
            is_pie: e_type == 3,
            phnum: e_phnum,
            entry: e_entry,
            total_mem_bytes: if max_end > 0 { max_end } else { data.len() as u64 },
            lube_hash: hash,
        }
    }
}

struct Slot {
    key: CacheKey,
    /// Optional FNV hash (used for disk-store entries; 0 for VFS path entries).
    hash: u64,
    /// Monotonic LRU timestamp (higher = more recently used).
    last_used: u64,
    /// Pre-parsed ELF64 / LUBE launch metadata.
    meta: ElfWarmMeta,
    data: Vec<u8>,
}

/// Read-only counters for observability and tests.
#[allow(dead_code)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CacheStats {
    pub hits: u64,
    pub misses: u64,
    pub inserts: u64,
    pub evictions: u64,
    pub invalidations: u64,
    pub used_bytes: usize,
    pub max_bytes: usize,
    pub entries: usize,
}

/// Bounded in-RAM LRU cache of ELF program images.
pub struct ProgramCache {
    slots: [Option<Slot>; MAX_SLOTS],
    used_bytes: usize,
    max_bytes: usize,
    clock: u64,
    hits: u64,
    misses: u64,
    inserts: u64,
    evictions: u64,
    invalidations: u64,
}

impl ProgramCache {
    /// Creates a new cache with the given hard byte budget (`0` = disabled pass-through).
    pub const fn new(max_bytes: usize) -> Self {
        Self {
            slots: [const { None }; MAX_SLOTS],
            used_bytes: 0,
            max_bytes,
            clock: 0,
            hits: 0,
            misses: 0,
            inserts: 0,
            evictions: 0,
            invalidations: 0,
        }
    }

    /// Returns the configured hard byte budget.
    #[allow(dead_code)]
    pub const fn max_bytes(&self) -> usize {
        self.max_bytes
    }

    /// Returns current cache counters and occupancy.
    #[allow(dead_code)]
    pub fn stats(&self) -> CacheStats {
        let entries = self.slots.iter().filter(|s| s.is_some()).count();
        CacheStats {
            hits: self.hits,
            misses: self.misses,
            inserts: self.inserts,
            evictions: self.evictions,
            invalidations: self.invalidations,
            used_bytes: self.used_bytes,
            max_bytes: self.max_bytes,
            entries,
        }
    }

    /// Looks up a cached VFS program image (e.g. `/bin/<name>`) and copies it into `out`.
    ///
    /// - `None`: cache miss.
    /// - `Some(Ok(len))`: cache hit, `len` bytes copied into `out[..len]`.
    /// - `Some(Err(()))`: cache hit, but `out` is too small for the cached image (`TOO_LARGE`).
    pub fn get_path(&mut self, path: &[u8], out: &mut [u8]) -> Option<Result<usize, ()>> {
        if self.max_bytes == 0 {
            return None;
        }
        let Some(key) = CacheKey::from_path(path) else {
            self.misses += 1;
            return None;
        };
        self.get_key(key, None, out)
    }

    /// Looks up cached ELF64/LUBE warm metadata for a VFS program path without copying bytes.
    #[allow(dead_code)]
    pub fn warm_meta_path(&self, path: &[u8]) -> Option<ElfWarmMeta> {
        let key = CacheKey::from_path(path)?;
        self.slots
            .iter()
            .flatten()
            .find(|s| s.key == key)
            .map(|s| s.meta)
    }

    /// Inserts or replaces a VFS program image in the cache. Returns `true` if cached.
    pub fn put_path(&mut self, path: &[u8], data: &[u8]) -> bool {
        if self.max_bytes == 0 {
            return false;
        }
        let Some(key) = CacheKey::from_path(path) else {
            return false;
        };
        self.put_key(key, 0, data)
    }

    /// Looks up a cached disk-store program image matching `(name, expected_len, expected_hash)`
    /// and copies it into `out`.
    pub fn get_store(
        &mut self,
        name: [u64; 2],
        expected_len: u32,
        expected_hash: u64,
        out: &mut [u8],
    ) -> Option<Result<usize, ()>> {
        if self.max_bytes == 0 {
            return None;
        }
        self.get_key(CacheKey::Store(name), Some((expected_len as usize, expected_hash)), out)
    }

    /// Inserts or replaces a verified disk-store program image in the cache.
    pub fn put_store(&mut self, name: [u64; 2], hash: u64, data: &[u8]) -> bool {
        if self.max_bytes == 0 {
            return false;
        }
        self.put_key(CacheKey::Store(name), hash, data)
    }

    /// Invalidates any cached VFS entry matching `path` (or nested under `path/`).
    /// Returns the number of slots evicted.
    pub fn invalidate_path(&mut self, path: &[u8]) -> usize {
        if path.is_empty() || self.used_bytes == 0 {
            return 0;
        }
        let mut removed = 0usize;
        for slot in &mut self.slots {
            if let Some(entry) = slot.as_ref() {
                if entry.key.matches_path_or_prefix(path) {
                    self.used_bytes = self.used_bytes.saturating_sub(entry.data.len());
                    *slot = None;
                    self.invalidations += 1;
                    removed += 1;
                }
            }
        }
        removed
    }

    /// Invalidates a specific disk-store entry by packed name.
    #[allow(dead_code)]
    pub fn invalidate_store(&mut self, name: [u64; 2]) -> bool {
        if self.used_bytes == 0 {
            return false;
        }
        let key = CacheKey::Store(name);
        for slot in &mut self.slots {
            if let Some(entry) = slot.as_ref() {
                if entry.key == key {
                    self.used_bytes = self.used_bytes.saturating_sub(entry.data.len());
                    *slot = None;
                    self.invalidations += 1;
                    return true;
                }
            }
        }
        false
    }

    /// Drops all cached program images and releases their backing buffers (e.g. on OTA or remount).
    pub fn clear(&mut self) {
        for slot in &mut self.slots {
            if let Some(entry) = slot.take() {
                self.used_bytes = self.used_bytes.saturating_sub(entry.data.len());
                self.invalidations += 1;
            }
        }
        self.used_bytes = 0;
    }

    fn tick(&mut self) -> u64 {
        self.clock = self.clock.wrapping_add(1);
        self.clock
    }

    fn get_key(
        &mut self,
        key: CacheKey,
        verify: Option<(usize, u64)>,
        out: &mut [u8],
    ) -> Option<Result<usize, ()>> {
        let mut stale_idx = None;
        let mut hit_idx = None;
        for (i, slot) in self.slots.iter().enumerate() {
            if let Some(entry) = slot.as_ref() {
                if entry.key == key {
                    if let Some((expected_len, expected_hash)) = verify {
                        if entry.data.len() != expected_len || entry.hash != expected_hash {
                            stale_idx = Some(i);
                            break;
                        }
                    }
                    hit_idx = Some(i);
                    break;
                }
            }
        }
        if let Some(i) = stale_idx {
            if let Some(entry) = self.slots[i].take() {
                self.used_bytes = self.used_bytes.saturating_sub(entry.data.len());
                self.invalidations += 1;
            }
            self.misses += 1;
            return None;
        }
        let Some(i) = hit_idx else {
            self.misses += 1;
            return None;
        };
        let now = self.tick();
        let entry = self.slots[i].as_mut().unwrap();
        entry.last_used = now;
        self.hits += 1;
        let len = entry.data.len();
        if len > out.len() {
            return Some(Err(()));
        }
        out[..len].copy_from_slice(&entry.data);
        Some(Ok(len))
    }

    fn put_key(&mut self, key: CacheKey, hash: u64, data: &[u8]) -> bool {
        let len = data.len();
        if len == 0 || len > self.max_bytes {
            return false;
        }

        // Remove any existing entry for the same key first so its bytes are freed before budgeting.
        for slot in &mut self.slots {
            if let Some(entry) = slot.as_ref() {
                if entry.key == key {
                    self.used_bytes = self.used_bytes.saturating_sub(entry.data.len());
                    *slot = None;
                    break;
                }
            }
        }

        // Evict least-recently-used entries until we have both byte room and a free slot.
        while self.used_bytes + len > self.max_bytes || !self.slots.iter().any(|s| s.is_none()) {
            if !self.evict_lru() {
                return false;
            }
        }

        // Allocate fallibly so OOM / fragmentation never panics sexfiles.
        let mut buf = Vec::new();
        if buf.try_reserve_exact(len).is_err() {
            return false;
        }
        buf.extend_from_slice(data);

        let now = self.tick();
        let meta = ElfWarmMeta::parse(data);
        let target = self.slots.iter_mut().find(|s| s.is_none()).unwrap();
        *target = Some(Slot { key, hash, last_used: now, meta, data: buf });
        self.used_bytes += len;
        self.inserts += 1;
        true
    }

    fn evict_lru(&mut self) -> bool {
        let mut victim: Option<(usize, u64)> = None;
        for (i, slot) in self.slots.iter().enumerate() {
            if let Some(entry) = slot.as_ref() {
                if victim.is_none_or(|(_, best_ts)| entry.last_used < best_ts) {
                    victim = Some((i, entry.last_used));
                }
            }
        }
        let Some((idx, _)) = victim else {
            return false;
        };
        if let Some(entry) = self.slots[idx].take() {
            self.used_bytes = self.used_bytes.saturating_sub(entry.data.len());
            self.evictions += 1;
            return true;
        }
        false
    }
}
