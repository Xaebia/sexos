// SPDX-License-Identifier: GPL-3.0-only
//! Compiled scripts kept between pages and between the passes over one module graph:
//! the bytecode QuickJS wrote for a large classic script or module, found again by a
//! hash of its exact source, its address, its kind and its provenance (muted or not).
//! A browser keeps one cache and gives it to every page ([`crate::Document::code_cache`]),
//! so a site's libraries are parsed once per session rather than on every page.
//!
//! The guest asks with [`crate::op::CODE_GET`] before compiling and answers a miss
//! with [`crate::op::CODE_PUT`] once compiled. Bytecode is only ever read back by the
//! engine build that wrote it (one binary) for byte-identical source, so it is never
//! trusted more than the source itself. Page script cannot reach either op.
//!
//! Small classic scripts (`< LARGE_CLASSIC_THRESHOLD`) are written on their second
//! sighting, as most are seen only once and writing costs about a third of compiling.
//! Large classic bundles (`>= LARGE_CLASSIC_THRESHOLD`, 64 KiB) and ES modules are
//! written on first sighting so heavy site libraries (e.g. SPA/player bundles) hit
//! bytecode immediately on the next navigation.
//!
//! Keys also carry a partition, the top-level page's origin ([`CodeCache::set_partition`]),
//! so one site never finds bytecode another site's visit made (no cross-site timing
//! probe). A browser that keeps the cache across runs takes new entries with
//! [`CodeCache::take_fresh`], stores them with [`encode`], and gives them back after
//! [`decode`] (which checks the engine build, key and a checksum) with
//! [`CodeCache::insert_loaded`].
use alloc::string::String;
use alloc::vec::Vec;
use sha2::{Digest, Sha256};

pub type CodeKey = [u8; 32];

/// Classic scripts whose source is at least this many bytes (64 KiB) are cached on
/// first sighting; smaller classic scripts wait for a second sighting.
pub const LARGE_CLASSIC_THRESHOLD: usize = 64 * 1024;

/// Maximum classic-script keys remembered in the `seen` FIFO table.
const MAX_SEEN: usize = 4096;

/// Sentinel index for empty buckets and doubly-linked list ends.
const NONE: u32 = u32::MAX;

/// Mix all 32 bytes of a `CodeKey` into a well-distributed table hash.
/// Even though real keys are SHA-256 digests, mixing all four `u64` lanes with a
/// SplitMix64 finalizer guarantees O(1) lookup on arbitrary synthetic keys too.
#[inline]
fn key_hash(key: &CodeKey) -> usize {
    let mut h = u64::from_le_bytes([
        key[0], key[1], key[2], key[3], key[4], key[5], key[6], key[7],
    ]);
    h ^= u64::from_le_bytes([
        key[8], key[9], key[10], key[11], key[12], key[13], key[14], key[15],
    ])
    .rotate_left(17);
    h ^= u64::from_le_bytes([
        key[16], key[17], key[18], key[19], key[20], key[21], key[22], key[23],
    ])
    .rotate_left(31);
    h ^= u64::from_le_bytes([
        key[24], key[25], key[26], key[27], key[28], key[29], key[30], key[31],
    ])
    .rotate_left(47);
    h ^= h >> 30;
    h = h.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    h ^= h >> 27;
    h = h.wrapping_mul(0x94d0_49bb_1331_11eb);
    h ^= h >> 31;
    h as usize
}

/// Power-of-2 open-addressing hash index mapping `CodeKey -> u32` slot index.
/// Uses linear probing with backward-shift deletion (no tombstones, <= 50% load).
struct KeyIndex {
    buckets: Vec<u32>,
    len: usize,
}

impl KeyIndex {
    const fn new() -> Self {
        Self { buckets: Vec::new(), len: 0 }
    }

    fn clear(&mut self) {
        self.buckets.clear();
        self.len = 0;
    }

    #[inline]
    fn get<'a>(&self, key: &CodeKey, key_of: impl Fn(u32) -> &'a CodeKey) -> Option<u32> {
        if self.buckets.is_empty() {
            return None;
        }
        let mask = self.buckets.len() - 1;
        let mut pos = key_hash(key) & mask;
        loop {
            let slot = self.buckets[pos];
            if slot == NONE {
                return None;
            }
            if key_of(slot) == key {
                return Some(slot);
            }
            pos = (pos + 1) & mask;
        }
    }

    fn grow<'a>(&mut self, key_of: &impl Fn(u32) -> &'a CodeKey) {
        let new_cap = if self.buckets.is_empty() { 16 } else { self.buckets.len() * 2 };
        let mask = new_cap - 1;
        let mut new_buckets = alloc::vec![NONE; new_cap];
        for &slot in &self.buckets {
            if slot != NONE {
                let mut pos = key_hash(key_of(slot)) & mask;
                while new_buckets[pos] != NONE {
                    pos = (pos + 1) & mask;
                }
                new_buckets[pos] = slot;
            }
        }
        self.buckets = new_buckets;
    }

    #[inline]
    fn insert<'a>(&mut self, key: &CodeKey, slot: u32, key_of: impl Fn(u32) -> &'a CodeKey) {
        if (self.len + 1) * 2 > self.buckets.len() {
            self.grow(&key_of);
        }
        let mask = self.buckets.len() - 1;
        let mut pos = key_hash(key) & mask;
        while self.buckets[pos] != NONE {
            pos = (pos + 1) & mask;
        }
        self.buckets[pos] = slot;
        self.len += 1;
    }

    #[inline]
    fn remove<'a>(&mut self, key: &CodeKey, key_of: impl Fn(u32) -> &'a CodeKey) -> Option<u32> {
        if self.buckets.is_empty() {
            return None;
        }
        let mask = self.buckets.len() - 1;
        let mut pos = key_hash(key) & mask;
        loop {
            let slot = self.buckets[pos];
            if slot == NONE {
                return None;
            }
            if key_of(slot) == key {
                let mut hole = pos;
                let mut cur = (pos + 1) & mask;
                loop {
                    let s = self.buckets[cur];
                    if s == NONE {
                        self.buckets[hole] = NONE;
                        break;
                    }
                    let ideal = key_hash(key_of(s)) & mask;
                    let dist_hole = hole.wrapping_sub(ideal) & mask;
                    let dist_cur = cur.wrapping_sub(ideal) & mask;
                    if dist_hole < dist_cur {
                        self.buckets[hole] = s;
                        hole = cur;
                    }
                    cur = (cur + 1) & mask;
                }
                self.len -= 1;
                return Some(slot);
            }
            pos = (pos + 1) & mask;
        }
    }
}

struct EntrySlot {
    key: CodeKey,
    code: Vec<u8>,
    prev: u32,
    next: u32,
}

/// O(1) indexed slab + intrusive doubly-linked LRU cache (head = LRU, tail = MRU).
/// Zero heap allocations on hit/promotion and slot-recycled eviction.
struct LruEntries {
    slots: Vec<EntrySlot>,
    free: Vec<u32>,
    index: KeyIndex,
    head: u32,
    tail: u32,
    len: usize,
    bytes: usize,
}

impl LruEntries {
    const fn new() -> Self {
        Self {
            slots: Vec::new(),
            free: Vec::new(),
            index: KeyIndex::new(),
            head: NONE,
            tail: NONE,
            len: 0,
            bytes: 0,
        }
    }

    #[inline]
    fn contains(&self, key: &CodeKey) -> bool {
        self.index.get(key, |s| &self.slots[s as usize].key).is_some()
    }

    #[inline]
    fn move_to_tail(&mut self, idx: u32) {
        if idx == self.tail {
            return;
        }
        let prev = self.slots[idx as usize].prev;
        let next = self.slots[idx as usize].next;
        if prev != NONE {
            self.slots[prev as usize].next = next;
        } else {
            self.head = next;
        }
        if next != NONE {
            self.slots[next as usize].prev = prev;
        }
        let old_tail = self.tail;
        self.slots[idx as usize].prev = old_tail;
        self.slots[idx as usize].next = NONE;
        if old_tail != NONE {
            self.slots[old_tail as usize].next = idx;
        } else {
            self.head = idx;
        }
        self.tail = idx;
    }

    #[inline]
    fn touch_and_clone(&mut self, key: &CodeKey) -> Option<Vec<u8>> {
        let idx = self.index.get(key, |s| &self.slots[s as usize].key)?;
        self.move_to_tail(idx);
        Some(self.slots[idx as usize].code.clone())
    }

    fn evict_lru(&mut self) {
        let idx = self.head;
        if idx == NONE {
            return;
        }
        let key = self.slots[idx as usize].key;
        let _ = self.index.remove(&key, |s| &self.slots[s as usize].key);
        let next = self.slots[idx as usize].next;
        self.head = next;
        if next != NONE {
            self.slots[next as usize].prev = NONE;
        } else {
            self.tail = NONE;
        }
        let old = core::mem::take(&mut self.slots[idx as usize].code);
        self.slots[idx as usize].prev = NONE;
        self.slots[idx as usize].next = NONE;
        self.bytes -= old.len();
        self.len -= 1;
        self.free.push(idx);
    }

    fn insert(&mut self, key: CodeKey, code: Vec<u8>, limit: usize) {
        if code.is_empty() || code.len() > limit / 4 || self.contains(&key) {
            return;
        }
        self.bytes += code.len();
        let old_tail = self.tail;
        let idx = if let Some(slot) = self.free.pop() {
            let entry = &mut self.slots[slot as usize];
            entry.key = key;
            entry.code = code;
            entry.prev = old_tail;
            entry.next = NONE;
            slot
        } else {
            let slot = self.slots.len() as u32;
            self.slots.push(EntrySlot { key, code, prev: old_tail, next: NONE });
            slot
        };
        if old_tail != NONE {
            self.slots[old_tail as usize].next = idx;
        } else {
            self.head = idx;
        }
        self.tail = idx;
        self.index.insert(&key, idx, |s| &self.slots[s as usize].key);
        self.len += 1;
        while self.bytes > limit {
            self.evict_lru();
        }
    }

    fn clear(&mut self) {
        self.slots.clear();
        self.free.clear();
        self.index.clear();
        self.head = NONE;
        self.tail = NONE;
        self.len = 0;
        self.bytes = 0;
    }
}

struct SeenSlot {
    key: CodeKey,
    prev: u32,
    next: u32,
}

/// O(1) indexed FIFO set with intrusive doubly-linked list for O(1) membership,
/// O(1) arbitrary removal, and zero-shift FIFO eviction.
struct SeenSet {
    slots: Vec<SeenSlot>,
    free: Vec<u32>,
    index: KeyIndex,
    head: u32,
    tail: u32,
    len: usize,
}

impl SeenSet {
    const fn new() -> Self {
        Self {
            slots: Vec::new(),
            free: Vec::new(),
            index: KeyIndex::new(),
            head: NONE,
            tail: NONE,
            len: 0,
        }
    }

    #[inline]
    fn contains(&self, key: &CodeKey) -> bool {
        self.index.get(key, |s| &self.slots[s as usize].key).is_some()
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.len == 0
    }

    fn unlink(&mut self, idx: u32) {
        let prev = self.slots[idx as usize].prev;
        let next = self.slots[idx as usize].next;
        if prev != NONE {
            self.slots[prev as usize].next = next;
        } else {
            self.head = next;
        }
        if next != NONE {
            self.slots[next as usize].prev = prev;
        } else {
            self.tail = prev;
        }
        self.slots[idx as usize].prev = NONE;
        self.slots[idx as usize].next = NONE;
        self.len -= 1;
        self.free.push(idx);
    }

    fn evict_oldest(&mut self) {
        let idx = self.head;
        if idx == NONE {
            return;
        }
        let key = self.slots[idx as usize].key;
        let _ = self.index.remove(&key, |s| &self.slots[s as usize].key);
        self.unlink(idx);
    }

    /// Inserts `key` at the FIFO tail, evicting the oldest entry if `len >= cap`.
    fn insert_evicting(&mut self, key: CodeKey, cap: usize) {
        if self.contains(&key) {
            return;
        }
        if self.len >= cap {
            self.evict_oldest();
        }
        self.push_unchecked(key);
    }

    /// Inserts `key` at the FIFO tail only if not present and `len < cap`.
    fn insert_bounded(&mut self, key: CodeKey, cap: usize) {
        if self.len >= cap || self.contains(&key) {
            return;
        }
        self.push_unchecked(key);
    }

    fn push_unchecked(&mut self, key: CodeKey) {
        let old_tail = self.tail;
        let idx = if let Some(slot) = self.free.pop() {
            let s = &mut self.slots[slot as usize];
            s.key = key;
            s.prev = old_tail;
            s.next = NONE;
            slot
        } else {
            let slot = self.slots.len() as u32;
            self.slots.push(SeenSlot { key, prev: old_tail, next: NONE });
            slot
        };
        if old_tail != NONE {
            self.slots[old_tail as usize].next = idx;
        } else {
            self.head = idx;
        }
        self.tail = idx;
        self.index.insert(&key, idx, |s| &self.slots[s as usize].key);
        self.len += 1;
    }

    fn remove(&mut self, key: &CodeKey) -> bool {
        let Some(idx) = self.index.remove(key, |s| &self.slots[s as usize].key) else {
            return false;
        };
        self.unlink(idx);
        true
    }

    fn take_all(&mut self) -> Vec<CodeKey> {
        if self.len == 0 {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(self.len);
        let mut cur = self.head;
        while cur != NONE {
            out.push(self.slots[cur as usize].key);
            cur = self.slots[cur as usize].next;
        }
        self.clear();
        out
    }

    fn clear(&mut self) {
        self.slots.clear();
        self.free.clear();
        self.index.clear();
        self.head = NONE;
        self.tail = NONE;
        self.len = 0;
    }
}

pub struct CodeCache {
    /// Indexed O(1) LRU cache of compiled bytecode.
    entries: LruEntries,
    /// Classic scripts seen once, not yet written (O(1) indexed FIFO, capped at `MAX_SEEN`).
    seen: SeenSet,
    /// The key of the last miss that the guest was asked to write.
    pending: Option<CodeKey>,
    limit: usize,
    pub hits: u64,
    pub misses: u64,
    /// Mixed into every key: the top-level page's origin.
    partition: Vec<u8>,
    /// Pre-hashed SHA-256 prefix for `(partition.len() as u64).to_le_bytes() || partition`.
    partition_hasher: Sha256,
    /// Written since the last [`CodeCache::take_fresh`] (only while `persist` is on),
    /// deduplicated by `CodeKey` via `fresh_index`.
    fresh: Vec<(CodeKey, Vec<u8>)>,
    fresh_index: KeyIndex,
    /// Classic scripts seen once since the last [`CodeCache::take_seen`], deduplicated.
    fresh_seen: SeenSet,
    /// Whether new entries are noted for saving.
    pub persist: bool,
}

/// Saved bytecode: magic, engine build, key, SHA-256 of the code, then the code.
const MAGIC: &[u8; 8] = b"SXCODE1\0";
const HEADER: usize = 8 + 32 + 32 + 32;

/// The engine build that wrote bytecode: the guest's own hash. Bytecode only goes back
/// into the exact engine that made it.
pub fn engine_id() -> [u8; 32] {
    static ID: spin_once::Once = spin_once::Once::new();
    ID.get(|| Sha256::digest(crate::QUICKJS_WASM).into())
}

mod spin_once {
    use core::sync::atomic::{AtomicU8, Ordering};
    /// A value computed once; a racing second caller computes it too (same result).
    pub struct Once { state: AtomicU8, value: core::cell::UnsafeCell<[u8; 32]> }
    unsafe impl Sync for Once {}
    impl Once {
        pub const fn new() -> Self { Self { state: AtomicU8::new(0), value: core::cell::UnsafeCell::new([0; 32]) } }
        pub fn get(&self, f: impl FnOnce() -> [u8; 32]) -> [u8; 32] {
            if self.state.load(Ordering::Acquire) == 2 { return unsafe { *self.value.get() }; }
            let v = f();
            if self.state.compare_exchange(0, 1, Ordering::AcqRel, Ordering::Acquire).is_ok() {
                unsafe { *self.value.get() = v; }
                self.state.store(2, Ordering::Release);
            }
            v
        }
    }
}

#[inline]
fn hex_encode_into(bytes: &[u8], out: &mut [u8]) {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    for (i, &b) in bytes.iter().enumerate() {
        out[i * 2] = HEX[(b >> 4) as usize];
        out[i * 2 + 1] = HEX[(b & 0x0f) as usize];
    }
}

const HEX_DEC: [u8; 256] = {
    let mut t = [0xffu8; 256];
    let mut b = b'0';
    while b <= b'9' {
        t[b as usize] = b - b'0';
        b += 1;
    }
    let mut b = b'a';
    while b <= b'f' {
        t[b as usize] = b - b'a' + 10;
        b += 1;
    }
    let mut b = b'A';
    while b <= b'F' {
        t[b as usize] = b - b'A' + 10;
        b += 1;
    }
    t
};

/// A folder name for an origin's saved entries: a hash, so a list of folders is not a
/// readable list of sites.
pub fn partition_name(origin: &str) -> String {
    let digest = Sha256::digest(origin.as_bytes());
    let mut buf = [0u8; 16];
    hex_encode_into(&digest[..8], &mut buf);
    String::from(core::str::from_utf8(&buf).unwrap_or(""))
}

/// A key as the file name it is saved under, and back.
pub fn key_name(key: &CodeKey) -> String {
    let mut buf = [0u8; 64];
    hex_encode_into(key, &mut buf);
    String::from(core::str::from_utf8(&buf).unwrap_or(""))
}

pub fn key_from_name(name: &[u8]) -> Option<CodeKey> {
    if name.len() != 64 {
        return None;
    }
    let mut key = [0u8; 32];
    let mut bad = 0u8;
    for i in 0..32 {
        let hi = HEX_DEC[name[i * 2] as usize];
        let lo = HEX_DEC[name[i * 2 + 1] as usize];
        bad |= hi | lo;
        key[i] = (hi << 4) | lo;
    }
    (bad < 16).then_some(key)
}

/// Saved form of one entry.
pub fn encode(key: &CodeKey, code: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(HEADER + code.len());
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&engine_id());
    out.extend_from_slice(key);
    out.extend_from_slice(&Sha256::digest(code));
    out.extend_from_slice(code);
    out
}

/// The bytecode in a saved entry, if it was written by this engine build for `key` and
/// is whole (checksum); None for anything else.
pub fn decode(key: &CodeKey, saved: &[u8]) -> Option<Vec<u8>> {
    if saved.len() <= HEADER || &saved[..8] != MAGIC || saved[8..40] != engine_id() || &saved[40..72] != key { return None; }
    let code = &saved[HEADER..];
    (saved[72..104] == Sha256::digest(code)[..]).then(|| code.to_vec())
}

fn make_partition_hasher(origin: &[u8]) -> Sha256 {
    let mut h = Sha256::new();
    h.update((origin.len() as u64).to_le_bytes());
    h.update(origin);
    h
}

impl CodeCache {
    /// A cache holding at most `limit` bytes of bytecode.
    pub fn new(limit: usize) -> Self {
        Self {
            entries: LruEntries::new(),
            seen: SeenSet::new(),
            pending: None,
            limit,
            hits: 0,
            misses: 0,
            partition: Vec::new(),
            partition_hasher: make_partition_hasher(b""),
            fresh: Vec::new(),
            fresh_index: KeyIndex::new(),
            fresh_seen: SeenSet::new(),
            persist: false,
        }
    }

    /// Scripts compiled from now on belong to this top-level origin.
    pub fn set_partition(&mut self, origin: &[u8]) {
        if self.partition.as_slice() == origin {
            return;
        }
        self.partition.clear();
        self.partition.extend_from_slice(origin);
        self.partition_hasher = make_partition_hasher(origin);
    }

    fn key(&self, name: &[u8], source: &[u8], flags: &[u8]) -> CodeKey {
        let mut h = self.partition_hasher.clone();
        if flags.len() <= 8 {
            let mut hdr = [0u8; 24];
            let fl = flags.len();
            hdr[..8].copy_from_slice(&(fl as u64).to_le_bytes());
            hdr[8..8 + fl].copy_from_slice(flags);
            hdr[8 + fl..16 + fl].copy_from_slice(&(name.len() as u64).to_le_bytes());
            h.update(&hdr[..16 + fl]);
        } else {
            h.update((flags.len() as u64).to_le_bytes());
            h.update(flags);
            h.update((name.len() as u64).to_le_bytes());
        }
        h.update(name);
        h.update(source);
        h.finalize().into()
    }

    /// The guest's question: Some(bytecode) on a hit; Some(empty) on a miss the guest
    /// should write; None on a miss not worth writing. `flags` is the kind (`c` or `m`)
    /// then the provenance (`0` or `1`).
    pub fn lookup(&mut self, name: &[u8], source: &[u8], flags: &[u8]) -> Option<Vec<u8>> {
        let key = self.key(name, source, flags);
        self.pending = None;
        if let Some(code) = self.entries.touch_and_clone(&key) {
            self.hits += 1;
            return Some(code);
        }
        self.misses += 1;
        let module = flags.first() == Some(&b'm');
        let cache_first = module || source.len() >= LARGE_CLASSIC_THRESHOLD;
        if !cache_first && !self.seen.contains(&key) {
            self.seen.insert_evicting(key, MAX_SEEN);
            if self.persist {
                self.fresh_seen.insert_bounded(key, MAX_SEEN);
            }
            return None;
        }
        self.seen.remove(&key);
        self.fresh_seen.remove(&key);
        self.pending = Some(key);
        Some(Vec::new())
    }

    fn push_fresh(&mut self, key: CodeKey, code: Vec<u8>) {
        if let Some(idx) = self.fresh_index.get(&key, |s| &self.fresh[s as usize].0) {
            self.fresh[idx as usize].1 = code;
            return;
        }
        let idx = self.fresh.len() as u32;
        self.fresh.push((key, code));
        self.fresh_index.insert(&key, idx, |s| &self.fresh[s as usize].0);
    }

    /// The guest's bytecode for the last miss it was asked to write.
    pub fn store(&mut self, code: Vec<u8>) {
        let Some(key) = self.pending.take() else { return };
        if code.is_empty() || code.len() > self.limit / 4 || self.entries.contains(&key) {
            return;
        }
        if self.persist {
            self.push_fresh(key, code.clone());
        }
        self.entries.insert(key, code, self.limit);
    }

    /// Bytecode read back from storage (already checked by [`decode`]).
    pub fn insert_loaded(&mut self, key: CodeKey, code: Vec<u8>) {
        self.entries.insert(key, code, self.limit);
    }

    /// A classic script seen once in an earlier run: it is written on its next sighting.
    pub fn insert_seen(&mut self, key: CodeKey) {
        self.seen.insert_evicting(key, MAX_SEEN);
    }

    /// Entries written since the last call, to save.
    pub fn take_fresh(&mut self) -> Vec<(CodeKey, Vec<u8>)> {
        self.fresh_index.clear();
        core::mem::take(&mut self.fresh)
    }

    /// Classic scripts first seen since the last call, to save.
    pub fn take_seen(&mut self) -> Vec<CodeKey> {
        self.fresh_seen.take_all()
    }

    /// Forgets everything held (a site's data was cleared).
    pub fn clear(&mut self) {
        self.entries.clear();
        self.seen.clear();
        self.fresh.clear();
        self.fresh_index.clear();
        self.fresh_seen.clear();
        self.pending = None;
    }

    /// Whether anything waits to be saved.
    pub fn has_fresh(&self) -> bool {
        !self.fresh.is_empty() || !self.fresh_seen.is_empty()
    }

    /// Bytes of bytecode held.
    pub fn bytes(&self) -> usize { self.entries.bytes }
    pub fn len(&self) -> usize { self.entries.len }
    pub fn is_empty(&self) -> bool { self.entries.len == 0 }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn saved_entries_are_checked() {
        let key = [7u8; 32];
        let code = b"bytecode".to_vec();
        let saved = encode(&key, &code);
        assert_eq!(decode(&key, &saved), Some(code.clone()));
        // Another key, a damaged byte, a cut file or another engine build: refused.
        assert_eq!(decode(&[8u8; 32], &saved), None);
        let mut bad = saved.clone();
        *bad.last_mut().unwrap() ^= 1;
        assert_eq!(decode(&key, &bad), None);
        assert_eq!(decode(&key, &saved[..saved.len() - 1]), None);
        assert_eq!(decode(&key, &saved[..HEADER]), None);
        let mut other_engine = saved.clone();
        other_engine[8] ^= 1;
        assert_eq!(decode(&key, &other_engine), None);
    }

    #[test]
    fn names_round_trip_and_partitions_differ() {
        let key: CodeKey = core::array::from_fn(|i| (i * 9) as u8);
        assert_eq!(key_from_name(key_name(&key).as_bytes()), Some(key));
        assert_eq!(key_from_name(b"seen"), None);
        assert_eq!(key_from_name(&[b'g'; 64]), None);
        let a = partition_name("https://a.test");
        assert_eq!(a.len(), 16);
        assert_ne!(a, partition_name("https://b.test"));
        let mut c = CodeCache::new(1 << 20);
        let k1 = c.key(b"n", b"src", b"m0");
        c.set_partition(b"https://a.test");
        assert_ne!(k1, c.key(b"n", b"src", b"m0"));
    }
}
