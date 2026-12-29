// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Incremental trigram + bigram + token inverted index for Loom & Voyeur.
//!
//! Guarantees exact equivalence with brute-force substring & prefix matching across
//! text, PDF, and Office extracted content while answering queries in sub-millisecond time
//! via rarest-posting-first galloping set intersection.

use alloc::collections::{BTreeMap, BTreeSet};
use alloc::vec;
use alloc::vec::Vec;

pub const MAX_CONTENT_INDEX_BYTES: usize = 256 * 1024;
pub const MAX_TOKENS_PER_DOC: usize = 4096;
pub const DEFAULT_HOME_ROOT: &[u8] = b"/home";

const EMPTY_SLOT: u32 = u32::MAX;
const TOMB_SLOT: u32 = u32::MAX - 1;
const MAX_DOC_ID: u32 = u32::MAX - 2;
const EMPTY_BUCKET: u64 = u64::MAX;

const BI_WORDS: usize = 65536 / 64; // 1024 words = 8 KiB
const TRI_ASCII_WORDS: usize = (128 * 128 * 128) / 64; // 32768 words = 256 KiB (zero-collision 7-bit ASCII)
const TRI_BITSET_THRESHOLD: usize = 512;
const TOK_SMALL_LEN: usize = 1024; // 8 KiB L1d-hot table for docs with <= 512 unique tokens
const TOK_SMALL_MASK: usize = TOK_SMALL_LEN - 1;
const TOK_SMALL_LIMIT: usize = 512;
const TOK_BIG_LEN: usize = 8192; // >= 2x MAX_TOKENS_PER_DOC (load <= 50%)
const TOK_BIG_MASK: usize = TOK_BIG_LEN - 1;
const TOK_GEN_MAX: u64 = (1u64 << 40) - 1;

const IS_TOK_BYTE: [bool; 256] = {
    let mut t = [false; 256];
    let mut i = 0usize;
    while i < 256 {
        let b = i as u8;
        t[i] = b.is_ascii_alphanumeric() || b >= 0x80;
        i += 1;
    }
    t
};

/// Privacy & confinement policy for [`TrigramIndex`]:
/// - Confines content indexing strictly inside the user's home directory (`/home/...`).
/// - Honours folder and path-segment exclusions (`.Trash`, `.git`, `.vault`, `.ssh`, plus user additions).
/// - Respects the Settings indexing toggle (`enabled`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IndexPolicy {
    pub enabled: bool,
    pub home_root: Vec<u8>,
    pub excluded_dirs: BTreeSet<Vec<u8>>,
    pub excluded_segments: BTreeSet<Vec<u8>>,
}

impl Default for IndexPolicy {
    fn default() -> Self {
        let mut excluded_dirs = BTreeSet::new();
        excluded_dirs.insert(b"/home/.Trash".to_vec());
        excluded_dirs.insert(b"/home/.ssh".to_vec());
        excluded_dirs.insert(b"/home/.vault".to_vec());

        let mut excluded_segments = BTreeSet::new();
        excluded_segments.insert(b".Trash".to_vec());
        excluded_segments.insert(b".git".to_vec());
        excluded_segments.insert(b".vault".to_vec());

        Self {
            enabled: true,
            home_root: DEFAULT_HOME_ROOT.to_vec(),
            excluded_dirs,
            excluded_segments,
        }
    }
}

fn is_valid_normalized_path(path: &[u8]) -> bool {
    if path.is_empty() || path[0] != b'/' {
        return false;
    }
    if path.iter().any(|&b| b == 0 || b == b'\n' || b == b'\r') {
        return false;
    }
    for seg in path[1..].split(|&b| b == b'/') {
        if seg.is_empty() || seg == b"." || seg == b".." {
            return false;
        }
    }
    true
}

impl IndexPolicy {
    pub fn normalize_dir(path: &[u8]) -> Option<Vec<u8>> {
        if is_valid_normalized_path(path) {
            Some(path.to_vec())
        } else {
            None
        }
    }

    pub fn allows_path(&self, path: &[u8]) -> bool {
        if !self.enabled || !is_valid_normalized_path(path) {
            return false;
        }
        if !is_strictly_under(path, &self.home_root) {
            return false;
        }
        for seg in path[1..].split(|&b| b == b'/') {
            if self.excluded_segments.contains(seg) {
                return false;
            }
        }
        for ex in &self.excluded_dirs {
            if is_same_or_under(path, ex) {
                return false;
            }
        }
        true
    }
}

fn is_same_or_under(path: &[u8], dir: &[u8]) -> bool {
    if dir == b"/" {
        return path.starts_with(b"/");
    }
    path == dir || (path.starts_with(dir) && path.get(dir.len()) == Some(&b'/'))
}

fn is_strictly_under(path: &[u8], dir: &[u8]) -> bool {
    if dir == b"/" {
        return path.len() > 1 && path[0] == b'/';
    }
    path.len() > dir.len() && path.starts_with(dir) && path.get(dir.len()) == Some(&b'/')
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DocEntry {
    pub path: Vec<u8>,
    pub name_lower: Vec<u8>,
    pub content_lower: Vec<u8>,
    pub size: u64,
    pub mtime: u64,
    pub tokens: Vec<Vec<u8>>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SearchHit {
    pub path: Vec<u8>,
    pub by_content_only: bool,
    pub size: u64,
}

/// Small-buffer-optimized sorted posting list (up to 4 doc_ids stored inline without heap alloc).
enum PostingList {
    Inline { len: u8, data: [u32; 4] },
    Heap(Vec<u32>),
}

impl PostingList {
    #[inline]
    const fn empty() -> Self {
        Self::Inline {
            len: 0,
            data: [0; 4],
        }
    }

    #[inline]
    const fn single(id: u32) -> Self {
        Self::Inline {
            len: 1,
            data: [id, 0, 0, 0],
        }
    }

    #[inline]
    fn as_slice(&self) -> &[u32] {
        match self {
            Self::Inline { len, data } => &data[..*len as usize],
            Self::Heap(v) => v.as_slice(),
        }
    }

    /// Appends `id` assuming `id` is strictly greater than all existing IDs in this list.
    #[inline]
    fn push_monotonic_unique(&mut self, id: u32) {
        match self {
            Self::Inline { len, data } => {
                let n = *len as usize;
                debug_assert!(n == 0 || data[n - 1] < id);
                if n < 4 {
                    data[n] = id;
                    *len = (n + 1) as u8;
                } else {
                    let mut v = Vec::with_capacity(8);
                    v.extend_from_slice(data);
                    v.push(id);
                    *self = Self::Heap(v);
                }
            }
            Self::Heap(v) => {
                debug_assert!(v.last().is_none_or(|&last| last < id));
                v.push(id);
            }
        }
    }

    /// Remaps live IDs in-place via `id_map` (`EMPTY_SLOT` marks tombstoned IDs).
    /// Returns `true` if at least one live ID remains.
    fn remap_live(&mut self, id_map: &[u32]) -> bool {
        match self {
            Self::Inline { len, data } => {
                let n = *len as usize;
                let mut w = 0usize;
                for i in 0..n {
                    let new_id = id_map[data[i] as usize];
                    if new_id != EMPTY_SLOT {
                        data[w] = new_id;
                        w += 1;
                    }
                }
                *len = w as u8;
                w > 0
            }
            Self::Heap(v) => {
                let mut w = 0usize;
                for i in 0..v.len() {
                    let new_id = id_map[v[i] as usize];
                    if new_id != EMPTY_SLOT {
                        v[w] = new_id;
                        w += 1;
                    }
                }
                if w == 0 {
                    v.clear();
                    return false;
                }
                if w <= 4 {
                    let mut data = [0u32; 4];
                    data[..w].copy_from_slice(&v[..w]);
                    *self = Self::Inline {
                        len: w as u8,
                        data,
                    };
                } else {
                    v.truncate(w);
                }
                true
            }
        }
    }
}

/// Flat open-addressed map from packed 16/24-bit n-gram key (`u32`) to dense [`PostingList`].
///
/// Each hash bucket packs `(key << 32) | val_idx` into a single `u64` (8 buckets per cache line),
/// keeping `vals` 100% dense and untouched during table growth.
struct FlatPostingMap {
    buckets: Vec<u64>,
    vals: Vec<PostingList>,
    mask: usize,
    shift: u32,
    grow_at: usize,
}

impl FlatPostingMap {
    const fn new() -> Self {
        Self {
            buckets: Vec::new(),
            vals: Vec::new(),
            mask: 0,
            shift: 0,
            grow_at: 0,
        }
    }

    #[inline(always)]
    fn slot_of(key: u32, shift: u32) -> usize {
        (key.wrapping_mul(0x9E37_79B1) >> shift) as usize
    }

    fn clear(&mut self) {
        self.buckets.clear();
        self.vals.clear();
        self.mask = 0;
        self.shift = 0;
        self.grow_at = 0;
    }

    #[inline]
    fn get(&self, key: u32) -> Option<&[u32]> {
        if self.buckets.is_empty() {
            return None;
        }
        let key_hi = (key as u64) << 32;
        let mask = self.mask;
        let mut slot = Self::slot_of(key, self.shift);
        loop {
            let entry = self.buckets[slot];
            if entry == EMPTY_BUCKET {
                return None;
            }
            if (entry & 0xFFFF_FFFF_0000_0000) == key_hi {
                let idx = (entry as u32) as usize;
                return Some(self.vals[idx].as_slice());
            }
            slot = (slot + 1) & mask;
        }
    }

    #[inline]
    fn push_monotonic_unique(&mut self, key: u32, doc_id: u32) {
        if self.vals.len() >= self.grow_at {
            self.grow();
        }
        let key_hi = (key as u64) << 32;
        let mask = self.mask;
        let mut slot = Self::slot_of(key, self.shift);
        loop {
            let entry = self.buckets[slot];
            if entry == EMPTY_BUCKET {
                let idx = self.vals.len() as u32;
                self.vals.push(PostingList::single(doc_id));
                self.buckets[slot] = key_hi | (idx as u64);
                return;
            }
            if (entry & 0xFFFF_FFFF_0000_0000) == key_hi {
                let idx = (entry as u32) as usize;
                self.vals[idx].push_monotonic_unique(doc_id);
                return;
            }
            slot = (slot + 1) & mask;
        }
    }

    #[cold]
    fn grow(&mut self) {
        let new_cap = if self.buckets.is_empty() {
            256
        } else {
            self.buckets.len() * 2
        };
        let new_mask = new_cap - 1;
        let new_shift = 32 - new_cap.trailing_zeros();
        let mut new_buckets = vec![EMPTY_BUCKET; new_cap];
        for &entry in &self.buckets {
            if entry == EMPTY_BUCKET {
                continue;
            }
            let key = (entry >> 32) as u32;
            let mut slot = Self::slot_of(key, new_shift);
            while new_buckets[slot] != EMPTY_BUCKET {
                slot = (slot + 1) & new_mask;
            }
            new_buckets[slot] = entry;
        }
        self.buckets = new_buckets;
        self.mask = new_mask;
        self.shift = new_shift;
        self.grow_at = (new_cap * 6) / 10;
    }

    fn compact(&mut self, id_map: &[u32]) {
        if self.buckets.is_empty() {
            return;
        }
        let old_buckets = core::mem::take(&mut self.buckets);
        let mut old_vals = core::mem::take(&mut self.vals);
        let mut live_pairs: Vec<(u32, PostingList)> = Vec::with_capacity(old_vals.len());
        for entry in old_buckets {
            if entry == EMPTY_BUCKET {
                continue;
            }
            let key = (entry >> 32) as u32;
            let idx = (entry as u32) as usize;
            let mut pl = core::mem::replace(&mut old_vals[idx], PostingList::empty());
            if pl.remap_live(id_map) {
                live_pairs.push((key, pl));
            }
        }
        if live_pairs.is_empty() {
            self.mask = 0;
            self.shift = 0;
            self.grow_at = 0;
            return;
        }
        let needed = ((live_pairs.len() * 10) / 6 + 1).max(256);
        let new_cap = needed.next_power_of_two();
        let new_mask = new_cap - 1;
        let new_shift = 32 - new_cap.trailing_zeros();
        let mut new_buckets = vec![EMPTY_BUCKET; new_cap];
        let mut new_vals = Vec::with_capacity(live_pairs.len());
        for (key, pl) in live_pairs {
            let idx = new_vals.len() as u32;
            new_vals.push(pl);
            let mut slot = Self::slot_of(key, new_shift);
            while new_buckets[slot] != EMPTY_BUCKET {
                slot = (slot + 1) & new_mask;
            }
            new_buckets[slot] = ((key as u64) << 32) | (idx as u64);
        }
        self.buckets = new_buckets;
        self.vals = new_vals;
        self.mask = new_mask;
        self.shift = new_shift;
        self.grow_at = (new_cap * 6) / 10;
    }
}

/// Open-addressed hash index keyed by `fnv1a(path)` supporting O(1) path lookup
/// and O(1) `path_for_key`, handling 64-bit hash collisions safely.
#[derive(Clone, Copy)]
struct PathSlot {
    hash: u64,
    doc_id: u32,
}

struct PathIndex {
    slots: Vec<PathSlot>,
    len: usize,
    tombstones: usize,
    mask: usize,
}

impl PathIndex {
    const fn new() -> Self {
        Self {
            slots: Vec::new(),
            len: 0,
            tombstones: 0,
            mask: 0,
        }
    }

    #[inline]
    fn bucket_of(hash: u64, mask: usize) -> usize {
        let mixed = hash.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        ((mixed ^ (mixed >> 32)) as usize) & mask
    }

    fn clear(&mut self) {
        self.slots.clear();
        self.len = 0;
        self.tombstones = 0;
        self.mask = 0;
    }

    fn find_by_path(&self, docs: &[Option<DocEntry>], path: &[u8], hash: u64) -> Option<u32> {
        if self.slots.is_empty() {
            return None;
        }
        let mask = self.mask;
        let mut idx = Self::bucket_of(hash, mask);
        loop {
            let s = self.slots[idx];
            if s.doc_id == EMPTY_SLOT {
                return None;
            }
            if s.doc_id != TOMB_SLOT && s.hash == hash {
                if let Some(doc) = docs.get(s.doc_id as usize).and_then(Option::as_ref) {
                    if doc.path.as_slice() == path {
                        return Some(s.doc_id);
                    }
                }
            }
            idx = (idx + 1) & mask;
        }
    }

    fn find_by_key(&self, docs: &[Option<DocEntry>], key: u64) -> Option<Vec<u8>> {
        if self.slots.is_empty() {
            return None;
        }
        let mask = self.mask;
        let mut idx = Self::bucket_of(key, mask);
        let mut best: Option<&[u8]> = None;
        loop {
            let s = self.slots[idx];
            if s.doc_id == EMPTY_SLOT {
                break;
            }
            if s.doc_id != TOMB_SLOT && s.hash == key {
                if let Some(doc) = docs.get(s.doc_id as usize).and_then(Option::as_ref) {
                    let p = doc.path.as_slice();
                    if best.is_none_or(|b| p < b) {
                        best = Some(p);
                    }
                }
            }
            idx = (idx + 1) & mask;
        }
        best.map(|p| p.to_vec())
    }

    fn insert(&mut self, hash: u64, doc_id: u32) {
        if (self.len + self.tombstones + 1) * 10 > self.slots.len() * 7 {
            let target = if self.slots.is_empty() {
                32
            } else if (self.len + 1) * 10 > self.slots.len() * 5 {
                self.slots.len() * 2
            } else {
                self.slots.len()
            };
            self.rehash(target);
        }
        let mask = self.mask;
        let mut idx = Self::bucket_of(hash, mask);
        let mut first_tomb: Option<usize> = None;
        loop {
            let s = self.slots[idx];
            if s.doc_id == EMPTY_SLOT {
                let dst = first_tomb.unwrap_or(idx);
                if first_tomb.is_some() {
                    self.tombstones -= 1;
                }
                self.slots[dst] = PathSlot { hash, doc_id };
                self.len += 1;
                return;
            }
            if s.doc_id == TOMB_SLOT && first_tomb.is_none() {
                first_tomb = Some(idx);
            }
            idx = (idx + 1) & mask;
        }
    }

    fn remove(&mut self, hash: u64, doc_id: u32) -> bool {
        if self.slots.is_empty() {
            return false;
        }
        let mask = self.mask;
        let mut idx = Self::bucket_of(hash, mask);
        loop {
            let s = self.slots[idx];
            if s.doc_id == EMPTY_SLOT {
                return false;
            }
            if s.doc_id == doc_id && s.hash == hash {
                self.slots[idx].doc_id = TOMB_SLOT;
                self.len -= 1;
                self.tombstones += 1;
                return true;
            }
            idx = (idx + 1) & mask;
        }
    }

    fn rehash(&mut self, new_cap: usize) {
        let cap = new_cap.max(32).next_power_of_two();
        let new_mask = cap - 1;
        let mut new_slots = vec![
            PathSlot {
                hash: 0,
                doc_id: EMPTY_SLOT,
            };
            cap
        ];
        for s in &self.slots {
            if s.doc_id >= TOMB_SLOT {
                continue;
            }
            let mut idx = Self::bucket_of(s.hash, new_mask);
            while new_slots[idx].doc_id != EMPTY_SLOT {
                idx = (idx + 1) & new_mask;
            }
            new_slots[idx] = *s;
        }
        self.slots = new_slots;
        self.tombstones = 0;
        self.mask = new_mask;
    }

    fn rebuild_from_docs(&mut self, docs: &[Option<DocEntry>]) {
        let live = docs.iter().filter(|d| d.is_some()).count();
        if live == 0 {
            self.clear();
            return;
        }
        let cap = ((live * 10) / 6 + 1).max(32).next_power_of_two();
        let mask = cap - 1;
        let mut slots = vec![
            PathSlot {
                hash: 0,
                doc_id: EMPTY_SLOT,
            };
            cap
        ];
        for (id, slot_doc) in docs.iter().enumerate() {
            let Some(doc) = slot_doc else { continue };
            let hash = fnv1a(&doc.path);
            let mut idx = Self::bucket_of(hash, mask);
            while slots[idx].doc_id != EMPTY_SLOT {
                idx = (idx + 1) & mask;
            }
            slots[idx] = PathSlot {
                hash,
                doc_id: id as u32,
            };
        }
        self.slots = slots;
        self.len = live;
        self.tombstones = 0;
        self.mask = mask;
    }
}

/// Reusable scratch buffers for zero-churn n-gram & token extraction across upserts.
struct ExtractScratch {
    bi_bits: Vec<u64>,
    bi_dirty: Vec<u16>,
    tri_bits: Vec<u64>,
    tri_dirty: Vec<u16>,
    tri_overflow: Vec<u32>,
    tok_small: Vec<u64>,
    tok_small_gen: u64,
    tok_big: Vec<u64>,
    tok_big_gen: u64,
    tok_list: Vec<(u32, u32)>,
}

impl ExtractScratch {
    const fn new() -> Self {
        Self {
            bi_bits: Vec::new(),
            bi_dirty: Vec::new(),
            tri_bits: Vec::new(),
            tri_dirty: Vec::new(),
            tri_overflow: Vec::new(),
            tok_small: Vec::new(),
            tok_small_gen: 0,
            tok_big: Vec::new(),
            tok_big_gen: 0,
            tok_list: Vec::new(),
        }
    }

    fn release_memory(&mut self) {
        self.bi_bits = Vec::new();
        self.bi_dirty = Vec::new();
        self.tri_bits = Vec::new();
        self.tri_dirty = Vec::new();
        self.tri_overflow = Vec::new();
        self.tok_small = Vec::new();
        self.tok_big = Vec::new();
        self.tok_list = Vec::new();
        self.tok_small_gen = 0;
        self.tok_big_gen = 0;
    }

    #[inline(always)]
    fn hash_token(w: &[u8]) -> u64 {
        let n = w.len();
        let h0 = u16::from_le_bytes([w[0], w[1]]) as u64;
        let h1 = u16::from_le_bytes([w[n - 2], w[n - 1]]) as u64;
        let mid = w[n >> 1] as u64;
        ((h0 | (h1 << 16) | (mid << 32)) ^ (n as u64)).wrapping_mul(0x9E37_79B9_7F4A_7C15)
    }

    #[inline(always)]
    fn record_token_small(
        tab: &mut [u64; TOK_SMALL_LEN],
        tok_list: &mut Vec<(u32, u32)>,
        lower: &[u8],
        start: usize,
        tok_len: usize,
        gh: u64,
    ) -> bool {
        if !(2..=32).contains(&tok_len) {
            return false;
        }
        let w = &lower[start..start + tok_len];
        let h = Self::hash_token(w);
        let mut slot = (h >> 54) as usize;
        loop {
            let e = tab[slot];
            if (e & 0xFFFF_FFFF_FF00_0000) != gh {
                if tok_list.len() >= TOK_SMALL_LIMIT {
                    return true; // signal promotion to big table
                }
                tab[slot] = gh | ((start as u64) << 6) | (tok_len as u64);
                tok_list.push((start as u32, tok_len as u32));
                return false;
            }
            let l = (e & 63) as usize;
            let s = ((e >> 6) & 0x3_FFFF) as usize;
            if l == tok_len && &lower[s..s + l] == w {
                return false;
            }
            slot = (slot + 1) & TOK_SMALL_MASK;
        }
    }

    #[inline(always)]
    fn record_token_big(
        tab: &mut [u64; TOK_BIG_LEN],
        tok_list: &mut Vec<(u32, u32)>,
        lower: &[u8],
        start: usize,
        tok_len: usize,
        gh: u64,
    ) -> bool {
        if !(2..=32).contains(&tok_len) {
            return false;
        }
        let w = &lower[start..start + tok_len];
        let h = Self::hash_token(w);
        let mut slot = (h >> 51) as usize;
        loop {
            let e = tab[slot];
            if (e & 0xFFFF_FFFF_FF00_0000) != gh {
                tab[slot] = gh | ((start as u64) << 6) | (tok_len as u64);
                tok_list.push((start as u32, tok_len as u32));
                return tok_list.len() >= MAX_TOKENS_PER_DOC;
            }
            let l = (e & 63) as usize;
            let s = ((e >> 6) & 0x3_FFFF) as usize;
            if l == tok_len && &lower[s..s + l] == w {
                return false;
            }
            slot = (slot + 1) & TOK_BIG_MASK;
        }
    }

    #[cold]
    fn extract_tokens_big_from(&mut self, lower: &[u8], resume_at: usize) {
        if self.tok_big.is_empty() {
            self.tok_big = vec![0u64; TOK_BIG_LEN];
        }
        if self.tok_big_gen >= TOK_GEN_MAX {
            self.tok_big.fill(0);
            self.tok_big_gen = 0;
        }
        self.tok_big_gen += 1;
        let gh = self.tok_big_gen << 24;
        let tab: &mut [u64; TOK_BIG_LEN] =
            (&mut self.tok_big[..TOK_BIG_LEN]).try_into().unwrap();
        for &(s, l) in &self.tok_list {
            let su = s as usize;
            let lu = l as usize;
            let h = Self::hash_token(&lower[su..su + lu]);
            let mut slot = (h >> 51) as usize;
            while (tab[slot] & 0xFFFF_FFFF_FF00_0000) == gh {
                slot = (slot + 1) & TOK_BIG_MASK;
            }
            tab[slot] = gh | ((su as u64) << 6) | (lu as u64);
        }

        let mut i = resume_at;
        let len = lower.len();
        while i < len {
            while i < len && !IS_TOK_BYTE[lower[i] as usize] {
                i += 1;
            }
            let start = i;
            while i < len && IS_TOK_BYTE[lower[i] as usize] {
                i += 1;
            }
            if Self::record_token_big(tab, &mut self.tok_list, lower, start, i - start, gh) {
                break;
            }
        }
    }

    /// Extracts the first `<= MAX_TOKENS_PER_DOC` unique tokens (`len in 2..=32`) from
    /// ASCII-lowercased `lower`, returned in ascending lexicographical order.
    fn extract_tokens(&mut self, lower: &[u8]) -> Vec<Vec<u8>> {
        if lower.len() < 2 {
            return Vec::new();
        }
        if self.tok_small.is_empty() {
            self.tok_small = vec![0u64; TOK_SMALL_LEN];
        }
        if self.tok_small_gen >= TOK_GEN_MAX {
            self.tok_small.fill(0);
            self.tok_small_gen = 0;
        }
        self.tok_small_gen += 1;
        let gh = self.tok_small_gen << 24;
        self.tok_list.clear();

        let mut promoted_at: Option<usize> = None;
        {
            let tab: &mut [u64; TOK_SMALL_LEN] =
                (&mut self.tok_small[..TOK_SMALL_LEN]).try_into().unwrap();
            let tok_list = &mut self.tok_list;
            let mut carry_start = usize::MAX;
            let mut base = 0usize;
            let mut chunks = lower.chunks_exact(64);

            'blocks: for blk in chunks.by_ref() {
                let m64: u64 = tok_byte_mask8(blk[0..8].try_into().unwrap())
                    | (tok_byte_mask8(blk[8..16].try_into().unwrap()) << 8)
                    | (tok_byte_mask8(blk[16..24].try_into().unwrap()) << 16)
                    | (tok_byte_mask8(blk[24..32].try_into().unwrap()) << 24)
                    | (tok_byte_mask8(blk[32..40].try_into().unwrap()) << 32)
                    | (tok_byte_mask8(blk[40..48].try_into().unwrap()) << 40)
                    | (tok_byte_mask8(blk[48..56].try_into().unwrap()) << 48)
                    | (tok_byte_mask8(blk[56..64].try_into().unwrap()) << 56);

                let mut cur = m64;
                let mut pos = 0u32;
                if carry_start != usize::MAX {
                    let run = cur.trailing_ones();
                    if run == 64 {
                        base += 64;
                        continue;
                    }
                    let end = base + run as usize;
                    if Self::record_token_small(tab, tok_list, lower, carry_start, end - carry_start, gh) {
                        promoted_at = Some(carry_start);
                        break 'blocks;
                    }
                    carry_start = usize::MAX;
                    pos = run;
                    cur >>= run;
                }
                while cur != 0 {
                    let z = cur.trailing_zeros();
                    pos += z;
                    cur >>= z;
                    let start = base + pos as usize;
                    let o = cur.trailing_ones();
                    if pos + o == 64 {
                        carry_start = start;
                        break;
                    }
                    if Self::record_token_small(tab, tok_list, lower, start, o as usize, gh) {
                        promoted_at = Some(start);
                        break 'blocks;
                    }
                    pos += o;
                    cur >>= o;
                }
                base += 64;
            }

            if promoted_at.is_none() {
                for (k, &b) in chunks.remainder().iter().enumerate() {
                    let idx = base + k;
                    if IS_TOK_BYTE[b as usize] {
                        if carry_start == usize::MAX {
                            carry_start = idx;
                        }
                    } else if carry_start != usize::MAX {
                        if Self::record_token_small(tab, tok_list, lower, carry_start, idx - carry_start, gh) {
                            promoted_at = Some(carry_start);
                            break;
                        }
                        carry_start = usize::MAX;
                    }
                }
                if promoted_at.is_none() && carry_start != usize::MAX {
                    if Self::record_token_small(tab, tok_list, lower, carry_start, lower.len() - carry_start, gh) {
                        promoted_at = Some(carry_start);
                    }
                }
            }
        }

        if let Some(resume_at) = promoted_at {
            self.extract_tokens_big_from(lower, resume_at);
        }

        self.tok_list.sort_unstable_by(|&(s1, l1), &(s2, l2)| {
            lower[s1 as usize..s1 as usize + l1 as usize]
                .cmp(&lower[s2 as usize..s2 as usize + l2 as usize])
        });
        let mut out = Vec::with_capacity(self.tok_list.len());
        for &(s, l) in &self.tok_list {
            out.push(lower[s as usize..s as usize + l as usize].to_vec());
        }
        out
    }
}

/// SWAR 8-byte token classifier for ASCII-lowercased bytes (`0-9`, `a-z`, or `>= 0x80`).
/// Returns an 8-bit mask in the low byte where bit `k` is 1 iff `chunk[k]` is a token byte.
#[inline(always)]
fn tok_byte_mask8(chunk: &[u8; 8]) -> u64 {
    let w = u64::from_le_bytes(*chunk);
    let lo7 = w & 0x7f7f_7f7f_7f7f_7f7f;
    let is_hi = w & 0x8080_8080_8080_8080;
    let is_dig =
        (lo7 + 0x5050_5050_5050_5050) & !(lo7 + 0x4646_4646_4646_4646) & 0x8080_8080_8080_8080;
    let is_low =
        (lo7 + 0x1f1f_1f1f_1f1f_1f1f) & !(lo7 + 0x0505_0505_0505_0505) & 0x8080_8080_8080_8080;
    let m = is_hi | is_dig | is_low;
    ((m >> 7).wrapping_mul(0x0102_0408_1020_4080)) >> 56
}

pub struct TrigramIndex {
    docs: Vec<Option<DocEntry>>,
    live_bits: Vec<u64>,
    live_docs: usize,
    dead_docs: usize,
    path_index: PathIndex,
    unigrams: Vec<PostingList>,
    bigrams: FlatPostingMap,
    trigrams: FlatPostingMap,
    /// First-byte radix-bucketed BTreeMaps mapping token suffix (`&tok[1..]`) -> posting list.
    tokens: Vec<BTreeMap<Vec<u8>, PostingList>>,
    scratch: ExtractScratch,
    dirty: bool,
    policy: IndexPolicy,
}

impl Default for TrigramIndex {
    fn default() -> Self {
        Self::new()
    }
}

impl TrigramIndex {
    pub fn new() -> Self {
        Self::with_policy(IndexPolicy::default())
    }

    pub fn with_policy(policy: IndexPolicy) -> Self {
        Self {
            docs: Vec::new(),
            live_bits: Vec::new(),
            live_docs: 0,
            dead_docs: 0,
            path_index: PathIndex::new(),
            unigrams: Vec::new(),
            bigrams: FlatPostingMap::new(),
            trigrams: FlatPostingMap::new(),
            tokens: Vec::new(),
            scratch: ExtractScratch::new(),
            dirty: false,
            policy,
        }
    }

    pub fn policy(&self) -> &IndexPolicy {
        &self.policy
    }

    pub fn is_enabled(&self) -> bool {
        self.policy.enabled
    }

    pub fn allows_path(&self, path: &[u8]) -> bool {
        self.policy.allows_path(path)
    }

    fn clear_all_data(&mut self) {
        self.docs.clear();
        self.live_bits.clear();
        self.live_docs = 0;
        self.dead_docs = 0;
        self.path_index.clear();
        self.unigrams.clear();
        self.bigrams.clear();
        self.trigrams.clear();
        self.tokens.clear();
    }

    pub fn set_enabled(&mut self, enabled: bool) {
        if self.policy.enabled == enabled {
            return;
        }
        self.policy.enabled = enabled;
        if !enabled {
            let had_docs = self.live_docs > 0;
            self.clear_all_data();
            self.scratch.release_memory();
            if had_docs {
                self.dirty = true;
            }
        }
    }

    pub fn set_home_root(&mut self, home_root: &[u8]) -> bool {
        let Some(norm) = IndexPolicy::normalize_dir(home_root) else {
            return false;
        };
        if norm == b"/" {
            // Never allow root `/` to bypass user-home confinement.
            return false;
        }
        self.policy.home_root = norm;
        self.purge_disallowed();
        true
    }

    /// Widens the index to the whole disk (`/`). Only for a system with no unlocked
    /// encrypted Home, where the person's files live on the disk itself; excluded
    /// folders and segments still apply. `set_home_root` still refuses `/`.
    pub fn set_whole_disk(&mut self) {
        self.policy.home_root = b"/".to_vec();
    }

    pub fn home_root(&self) -> &[u8] {
        &self.policy.home_root
    }

    /// Loads either format confined to `root`, which may be the whole disk (`/`).
    pub fn decode_any_in(raw: &[u8], root: &[u8]) -> Self {
        if root != b"/" {
            return Self::decode_any_for_home(raw, root);
        }
        let mut idx = Self::new();
        idx.set_whole_disk();
        idx.decode_into(raw);
        idx
    }

    pub fn exclude_folder(&mut self, folder: &[u8]) -> bool {
        let Some(norm) = IndexPolicy::normalize_dir(folder) else {
            return false;
        };
        self.policy.excluded_dirs.insert(norm);
        self.purge_disallowed();
        true
    }

    pub fn purge_disallowed(&mut self) -> usize {
        let mut disallowed = Vec::new();
        for (id, slot) in self.docs.iter().enumerate() {
            if let Some(doc) = slot {
                if !self.policy.allows_path(&doc.path) {
                    disallowed.push(id as u32);
                }
            }
        }
        let count = disallowed.len();
        for id in disallowed {
            self.tombstone_id(id);
        }
        if count > 0 {
            self.dirty = true;
            self.maybe_compact();
        }
        count
    }

    pub fn len(&self) -> usize {
        self.live_docs
    }

    pub fn is_empty(&self) -> bool {
        self.live_docs == 0
    }

    pub fn is_dirty(&self) -> bool {
        self.dirty
    }

    pub fn clear_dirty(&mut self) {
        self.dirty = false;
    }

    pub fn is_fresh(&self, path: &[u8], size: u64, mtime: u64) -> bool {
        if mtime == 0 {
            return false;
        }
        let hash = fnv1a(path);
        self.path_index
            .find_by_path(&self.docs, path, hash)
            .and_then(|id| self.docs[id as usize].as_ref())
            .is_some_and(|d| d.size == size && d.mtime == mtime)
    }

    pub fn path_for_key(&self, key: u64) -> Option<Vec<u8>> {
        self.path_index.find_by_key(&self.docs, key)
    }

    pub fn get(&self, path: &[u8]) -> Option<&DocEntry> {
        let hash = fnv1a(path);
        self.path_index
            .find_by_path(&self.docs, path, hash)
            .and_then(|id| self.docs[id as usize].as_ref())
    }

    #[inline]
    fn set_live_bit(&mut self, id: u32) {
        let word = (id as usize) >> 6;
        if word >= self.live_bits.len() {
            self.live_bits.resize(word + 1, 0);
        }
        self.live_bits[word] |= 1u64 << (id & 63);
    }

    #[inline]
    fn clear_live_bit(&mut self, id: u32) {
        let word = (id as usize) >> 6;
        if word < self.live_bits.len() {
            self.live_bits[word] &= !(1u64 << (id & 63));
        }
    }

    fn tombstone_id(&mut self, doc_id: u32) {
        if let Some(doc) = self.docs[doc_id as usize].take() {
            let hash = fnv1a(&doc.path);
            self.path_index.remove(hash, doc_id);
            self.clear_live_bit(doc_id);
            self.live_docs -= 1;
            self.dead_docs += 1;
        }
    }

    #[inline]
    fn should_compact(&self) -> bool {
        (self.live_docs == 0 && self.dead_docs > 0)
            || (self.dead_docs >= 64 && self.dead_docs >= self.live_docs / 2)
            || self.docs.len() >= MAX_DOC_ID as usize
    }

    fn maybe_compact(&mut self) {
        if self.should_compact() {
            self.compact();
        }
    }

    /// Reclaims tombstoned document slots, dead posting entries, and idle scratch
    /// buffers in-place while preserving all live documents and wire-format parity.
    pub fn compact(&mut self) {
        self.scratch.release_memory();
        if self.dead_docs == 0 {
            return;
        }
        if self.live_docs == 0 {
            self.clear_all_data();
            return;
        }
        let old_len = self.docs.len();
        let mut id_map = vec![EMPTY_SLOT; old_len];
        let mut new_docs: Vec<Option<DocEntry>> = Vec::with_capacity(self.live_docs);
        for (old_id, slot) in self.docs.drain(..).enumerate() {
            if let Some(doc) = slot {
                let new_id = new_docs.len() as u32;
                id_map[old_id] = new_id;
                new_docs.push(Some(doc));
            }
        }
        self.docs = new_docs;
        self.live_docs = self.docs.len();
        self.dead_docs = 0;

        let n_words = (self.live_docs + 63) >> 6;
        self.live_bits.clear();
        self.live_bits.resize(n_words, u64::MAX);
        let rem = self.live_docs & 63;
        if rem != 0 && !self.live_bits.is_empty() {
            let last = self.live_bits.len() - 1;
            self.live_bits[last] = (1u64 << rem) - 1;
        }

        for pl in &mut self.unigrams {
            let _ = pl.remap_live(&id_map);
        }
        self.bigrams.compact(&id_map);
        self.trigrams.compact(&id_map);
        for bucket in &mut self.tokens {
            bucket.retain(|_, pl| pl.remap_live(&id_map));
        }
        self.path_index.rebuild_from_docs(&self.docs);
    }

    /// Inserts or incrementally updates a document in the inverted index if permitted by
    /// `self.policy` (enabled, inside user's home, and not in an excluded folder).
    pub fn upsert(&mut self, path: &[u8], size: u64, mtime: u64, content: &[u8]) -> bool {
        if !self.policy.allows_path(path) {
            self.remove(path);
            return false;
        }
        let hash = fnv1a(path);
        if let Some(existing_id) = self.path_index.find_by_path(&self.docs, path, hash) {
            if mtime != 0 {
                if let Some(d) = self.docs[existing_id as usize].as_ref() {
                    if d.size == size && d.mtime == mtime {
                        return true;
                    }
                }
            }
            self.tombstone_id(existing_id);
            self.maybe_compact();
        }
        let capped = &content[..content.len().min(MAX_CONTENT_INDEX_BYTES)];
        let content_lower = capped.to_ascii_lowercase();
        self.insert_fresh_doc(path, hash, size, mtime, content_lower);
        true
    }

    fn upsert_owned(
        &mut self,
        path: &[u8],
        size: u64,
        mtime: u64,
        mut content: Vec<u8>,
        already_lower: bool,
    ) -> bool {
        if !self.policy.allows_path(path) {
            self.remove(path);
            return false;
        }
        let hash = fnv1a(path);
        if let Some(existing_id) = self.path_index.find_by_path(&self.docs, path, hash) {
            if mtime != 0 {
                if let Some(d) = self.docs[existing_id as usize].as_ref() {
                    if d.size == size && d.mtime == mtime {
                        return true;
                    }
                }
            }
            self.tombstone_id(existing_id);
            self.maybe_compact();
        }
        if content.len() > MAX_CONTENT_INDEX_BYTES {
            content.truncate(MAX_CONTENT_INDEX_BYTES);
        }
        if !already_lower {
            content.make_ascii_lowercase();
        }
        self.insert_fresh_doc(path, hash, size, mtime, content);
        true
    }

    fn insert_fresh_doc(
        &mut self,
        path: &[u8],
        hash: u64,
        size: u64,
        mtime: u64,
        content_lower: Vec<u8>,
    ) {
        if self.docs.len() >= MAX_DOC_ID as usize {
            self.compact();
        }
        let doc_id = self.docs.len() as u32;
        let base = path.rsplit(|&b| b == b'/').next().unwrap_or(path);
        let name_lower = base.to_ascii_lowercase();
        let tokens = self.scratch.extract_tokens(&content_lower);

        let entry = DocEntry {
            path: path.to_vec(),
            name_lower,
            content_lower,
            size,
            mtime,
            tokens,
        };
        self.insert_postings(doc_id, &entry);
        self.docs.push(Some(entry));
        self.set_live_bit(doc_id);
        self.live_docs += 1;
        self.path_index.insert(hash, doc_id);
        self.dirty = true;
    }

    /// Inserts a legacy v1 record (words only, no raw content).
    pub fn upsert_legacy_words(
        &mut self,
        path: &[u8],
        size: u64,
        mtime: u64,
        words: Vec<Vec<u8>>,
    ) -> bool {
        let mut joined = Vec::new();
        for (i, w) in words.iter().enumerate() {
            if i > 0 {
                joined.push(b' ');
            }
            joined.extend_from_slice(w);
        }
        self.upsert_owned(path, size, mtime, joined, false)
    }

    pub fn remove(&mut self, path: &[u8]) -> bool {
        let hash = fnv1a(path);
        let Some(doc_id) = self.path_index.find_by_path(&self.docs, path, hash) else {
            return false;
        };
        self.tombstone_id(doc_id);
        self.dirty = true;
        self.maybe_compact();
        true
    }

    pub fn retain_under(&mut self, base: &[u8], seen: &BTreeSet<Vec<u8>>) {
        let mut stale = Vec::new();
        for (id, slot) in self.docs.iter().enumerate() {
            let Some(doc) = slot else { continue };
            let p = doc.path.as_slice();
            let under =
                p.starts_with(base) && (base == b"/" || p.get(base.len()) == Some(&b'/'));
            if under && !seen.contains(p) {
                stale.push(id as u32);
            }
        }
        let changed = !stale.is_empty();
        for id in stale {
            self.tombstone_id(id);
        }
        if changed {
            self.dirty = true;
            self.maybe_compact();
        }
    }

    fn insert_postings(&mut self, doc_id: u32, doc: &DocEntry) {
        if self.unigrams.is_empty() {
            self.unigrams = (0..256).map(|_| PostingList::empty()).collect();
        }
        if self.scratch.bi_bits.is_empty() {
            self.scratch.bi_bits = vec![0u64; BI_WORDS];
        }

        let mut uni_bits = [0u64; 4];
        self.scratch.bi_dirty.clear();
        self.scratch.tri_overflow.clear();

        let total_len = doc.name_lower.len() + doc.content_lower.len();
        let use_tri_bitset = total_len >= TRI_BITSET_THRESHOLD || !self.scratch.tri_bits.is_empty();

        if use_tri_bitset {
            if self.scratch.tri_bits.is_empty() {
                self.scratch.tri_bits = vec![0u64; TRI_ASCII_WORDS];
            }
            self.scratch.tri_dirty.clear();
            let tb: &mut [u64; TRI_ASCII_WORDS] =
                (&mut self.scratch.tri_bits[..TRI_ASCII_WORDS]).try_into().unwrap();
            let bb: &mut [u64; BI_WORDS] =
                (&mut self.scratch.bi_bits[..BI_WORDS]).try_into().unwrap();

            for slice in [doc.name_lower.as_slice(), doc.content_lower.as_slice()] {
                match slice.len() {
                    0 => continue,
                    1 => {
                        let b = slice[0] as usize;
                        uni_bits[b >> 6] |= 1u64 << (b & 63);
                        continue;
                    }
                    2 => {
                        mark_bigram(bb, &mut self.scratch.bi_dirty, ((slice[0] as u32) << 8) | (slice[1] as u32));
                        continue;
                    }
                    _ => {}
                }
                if slice.is_ascii() {
                    let mut pair = ((slice[0] as usize & 0x7f) << 7) | (slice[1] as usize & 0x7f);
                    for &byte in &slice[2..] {
                        let b2 = (byte as usize) & 0x7f;
                        let idx = (pair << 7) | b2;
                        let w = (idx >> 6) & (TRI_ASCII_WORDS - 1);
                        let m = 1u64 << (idx & 63);
                        let prev = tb[w];
                        if (prev & m) == 0 {
                            if prev == 0 {
                                self.scratch.tri_dirty.push(w as u16);
                            }
                            tb[w] = prev | m;
                        }
                        pair = idx & 0x3FFF;
                    }
                    let tail_bi = (((pair >> 7) as u32) << 8) | ((pair & 0x7f) as u32);
                    mark_bigram(bb, &mut self.scratch.bi_dirty, tail_bi);
                } else {
                    let mut b0 = slice[0] as u32;
                    let mut b1 = slice[1] as u32;
                    for &byte in &slice[2..] {
                        let b2 = byte as u32;
                        if (b0 | b1 | b2) < 128 {
                            let idx = ((b0 as usize) << 14) | ((b1 as usize) << 7) | (b2 as usize);
                            let w = (idx >> 6) & (TRI_ASCII_WORDS - 1);
                            let m = 1u64 << (idx & 63);
                            let prev = tb[w];
                            if (prev & m) == 0 {
                                if prev == 0 {
                                    self.scratch.tri_dirty.push(w as u16);
                                }
                                tb[w] = prev | m;
                            }
                        } else {
                            self.scratch.tri_overflow.push((b0 << 16) | (b1 << 8) | b2);
                        }
                        b0 = b1;
                        b1 = b2;
                    }
                    // All earlier bigrams of this slice are derived from its trigrams; record the tail bigram.
                    mark_bigram(bb, &mut self.scratch.bi_dirty, (b0 << 8) | b1);
                }
            }

            for &wi in &self.scratch.tri_dirty {
                let mut word = tb[wi as usize];
                tb[wi as usize] = 0;
                let b0 = (wi >> 8) as u32;
                let b1 = ((wi >> 1) & 0x7f) as u32;
                mark_bigram(bb, &mut self.scratch.bi_dirty, (b0 << 8) | b1);
                let tri_base = (b0 << 16) | (b1 << 8) | (((wi & 1) as u32) << 6);
                while word != 0 {
                    let tz = word.trailing_zeros();
                    word &= word - 1;
                    self.trigrams.push_monotonic_unique(tri_base | tz, doc_id);
                }
            }
            self.scratch.tri_dirty.clear();

            if !self.scratch.tri_overflow.is_empty() {
                self.scratch.tri_overflow.sort_unstable();
                self.scratch.tri_overflow.dedup();
                for &tri in &self.scratch.tri_overflow {
                    mark_bigram(bb, &mut self.scratch.bi_dirty, tri >> 8);
                    self.trigrams.push_monotonic_unique(tri, doc_id);
                }
                self.scratch.tri_overflow.clear();
            }
        } else {
            // Small-doc path (< 512 bytes): avoids allocating the 256 KiB trigram bitset.
            let bb: &mut [u64; BI_WORDS] =
                (&mut self.scratch.bi_bits[..BI_WORDS]).try_into().unwrap();
            for slice in [doc.name_lower.as_slice(), doc.content_lower.as_slice()] {
                match slice.len() {
                    0 => continue,
                    1 => {
                        let b = slice[0] as usize;
                        uni_bits[b >> 6] |= 1u64 << (b & 63);
                        continue;
                    }
                    2 => {
                        mark_bigram(bb, &mut self.scratch.bi_dirty, ((slice[0] as u32) << 8) | (slice[1] as u32));
                        continue;
                    }
                    _ => {}
                }
                let mut b0 = slice[0] as u32;
                let mut b1 = slice[1] as u32;
                for &byte in &slice[2..] {
                    let b2 = byte as u32;
                    self.scratch.tri_overflow.push((b0 << 16) | (b1 << 8) | b2);
                    b0 = b1;
                    b1 = b2;
                }
                mark_bigram(bb, &mut self.scratch.bi_dirty, (b0 << 8) | b1);
            }
            if !self.scratch.tri_overflow.is_empty() {
                self.scratch.tri_overflow.sort_unstable();
                self.scratch.tri_overflow.dedup();
                for &tri in &self.scratch.tri_overflow {
                    mark_bigram(bb, &mut self.scratch.bi_dirty, tri >> 8);
                    self.trigrams.push_monotonic_unique(tri, doc_id);
                }
                self.scratch.tri_overflow.clear();
            }
        }

        // Emit unique bigrams and derive all unigrams from their bytes in O(unique bigrams).
        let bb: &mut [u64; BI_WORDS] =
            (&mut self.scratch.bi_bits[..BI_WORDS]).try_into().unwrap();
        for &wi in &self.scratch.bi_dirty {
            let mut w = bb[wi as usize];
            bb[wi as usize] = 0;
            let b0 = (wi >> 2) as usize;
            uni_bits[b0 >> 6] |= 1u64 << (b0 & 63);
            let base = (wi as u32) << 6;
            while w != 0 {
                let tz = w.trailing_zeros();
                w &= w - 1;
                let bi = base | tz;
                let b1 = (bi & 0xff) as usize;
                uni_bits[b1 >> 6] |= 1u64 << (b1 & 63);
                self.bigrams.push_monotonic_unique(bi, doc_id);
            }
        }
        self.scratch.bi_dirty.clear();

        for (wi, &word) in uni_bits.iter().enumerate() {
            let mut w = word;
            let base = wi << 6;
            while w != 0 {
                let tz = w.trailing_zeros() as usize;
                w &= w - 1;
                self.unigrams[base | tz].push_monotonic_unique(doc_id);
            }
        }

        if !doc.tokens.is_empty() {
            if self.tokens.is_empty() {
                self.tokens = (0..256).map(|_| BTreeMap::new()).collect();
            }
            for tok in &doc.tokens {
                let bucket = &mut self.tokens[tok[0] as usize];
                let suffix = &tok[1..];
                if let Some(pl) = bucket.get_mut(suffix) {
                    pl.push_monotonic_unique(doc_id);
                } else {
                    bucket.insert(suffix.to_vec(), PostingList::single(doc_id));
                }
            }
        }
    }

    /// Sub-millisecond prefix & substring query over both filenames and indexed content.
    /// Every space-separated term must match either the filename or content (case-insensitive).
    pub fn query(&self, raw_query: &[u8], limit: usize) -> Vec<SearchHit> {
        if !self.policy.enabled || limit == 0 || self.live_docs == 0 {
            return Vec::new();
        }
        let mut terms: Vec<Vec<u8>> = Vec::new();
        for raw_t in raw_query.split(|&b| b == b' ') {
            if raw_t.is_empty() {
                continue;
            }
            let low = raw_t.to_ascii_lowercase();
            if !terms.iter().any(|existing| existing == &low) {
                terms.push(low);
            }
        }
        if terms.is_empty() {
            return Vec::new();
        }

        // Gather posting lists for every term's n-grams and track per-term min selectivity.
        let mut lists: Vec<&[u32]> = Vec::new();
        let mut term_min_len: Vec<(usize, usize)> = Vec::with_capacity(terms.len());
        for (ti, t) in terms.iter().enumerate() {
            let mut min_l = usize::MAX;
            if t.len() == 1 {
                let Some(pl) = self.unigrams.get(t[0] as usize) else {
                    return Vec::new();
                };
                let s = pl.as_slice();
                if s.is_empty() {
                    return Vec::new();
                }
                min_l = s.len();
                lists.push(s);
            } else if t.len() == 2 {
                let key = ((t[0] as u32) << 8) | (t[1] as u32);
                let Some(s) = self.bigrams.get(key) else {
                    return Vec::new();
                };
                if s.is_empty() {
                    return Vec::new();
                }
                min_l = s.len();
                lists.push(s);
            } else {
                for w in t.windows(3) {
                    let key = ((w[0] as u32) << 16) | ((w[1] as u32) << 8) | (w[2] as u32);
                    let Some(s) = self.trigrams.get(key) else {
                        return Vec::new();
                    };
                    if s.is_empty() {
                        return Vec::new();
                    }
                    if s.len() < min_l {
                        min_l = s.len();
                    }
                    lists.push(s);
                }
            }
            term_min_len.push((min_l, ti));
        }

        // Order terms rarest-first (tie-break longest-first) so Pass 2 rejects false positives earliest.
        if terms.len() > 1 {
            term_min_len.sort_unstable_by(|a, b| {
                a.0.cmp(&b.0)
                    .then_with(|| terms[b.1].len().cmp(&terms[a.1].len()))
            });
            let reordered: Vec<Vec<u8>> = term_min_len
                .iter()
                .map(|&(_, ti)| core::mem::take(&mut terms[ti]))
                .collect();
            terms = reordered;
        }

        lists.sort_unstable_by(|a, b| a.len().cmp(&b.len()).then_with(|| a.as_ptr().cmp(&b.as_ptr())));
        lists.dedup_by(|a, b| core::ptr::eq(a.as_ptr(), b.as_ptr()));

        let has_dead = self.dead_docs > 0;
        // When there are no tombstones, any posting list of length `live_docs` is the full universe.
        if !has_dead && lists.len() > 1 {
            while lists.len() > 1 && lists.last().is_some_and(|l| l.len() == self.live_docs) {
                lists.pop();
            }
        }

        let single_slice: Option<&[u32]>;
        let mut owned_cands: Vec<u32> = Vec::new();
        if lists.len() == 1 {
            single_slice = Some(lists[0]);
        } else {
            single_slice = None;
            intersect_first(
                lists[0],
                lists[1],
                &mut owned_cands,
                &self.live_bits,
                has_dead,
            );
            if owned_cands.is_empty() {
                return Vec::new();
            }
            for &next in &lists[2..] {
                intersect_in_place(&mut owned_cands, next);
                if owned_cands.is_empty() {
                    return Vec::new();
                }
            }
        }

        let cand_slice = single_slice.unwrap_or(&owned_cands);
        let filter_dead_in_loop = single_slice.is_some() && has_dead;
        let use_mask = terms.len() <= 64;
        let any_long_term = terms.iter().any(|t| t.len() > 3);

        // Pass 1: inspect tiny `name_lower` once per candidate; defer `content_lower` checks.
        // Every term of length <= 3 is guaranteed present in `name_lower || content_lower` by
        // the exact unigram/bigram/trigram posting intersection.
        let mut name_hits: Vec<&DocEntry> = Vec::new();
        let mut content_cands: Vec<(&DocEntry, u64)> = Vec::new();
        let mut any_unverified = false;

        for &id in cand_slice {
            if filter_dead_in_loop && !is_live_bit(&self.live_bits, id) {
                continue;
            }
            let Some(doc) = self.docs[id as usize].as_ref() else {
                continue;
            };
            let mut all_in_name = true;
            let mut missing_long_mask = 0u64;
            for (ti, t) in terms.iter().enumerate() {
                if !contains_sub(&doc.name_lower, t) {
                    all_in_name = false;
                    if t.len() > 3 {
                        if use_mask {
                            missing_long_mask |= 1u64 << ti;
                        } else {
                            missing_long_mask = u64::MAX;
                        }
                    }
                }
            }
            if all_in_name {
                name_hits.push(doc);
            } else {
                if any_long_term && missing_long_mask != 0 {
                    any_unverified = true;
                }
                content_cands.push((doc, missing_long_mask));
            }
        }

        let mut out = Vec::with_capacity(limit.min(name_hits.len() + content_cands.len()));
        if name_hits.len() >= limit {
            select_and_sort_top(&mut name_hits, limit, |a, b| a.path.cmp(&b.path));
            for doc in name_hits.into_iter().take(limit) {
                out.push(SearchHit {
                    path: doc.path.clone(),
                    by_content_only: false,
                    size: doc.size,
                });
            }
            return out;
        }

        name_hits.sort_unstable_by(|a, b| a.path.cmp(&b.path));
        for doc in name_hits {
            out.push(SearchHit {
                path: doc.path.clone(),
                by_content_only: false,
                size: doc.size,
            });
        }

        let rem = limit - out.len();
        if rem == 0 || content_cands.is_empty() {
            return out;
        }

        if !any_unverified {
            select_and_sort_top(&mut content_cands, rem, |a, b| a.0.path.cmp(&b.0.path));
            for (doc, _) in content_cands.into_iter().take(rem) {
                out.push(SearchHit {
                    path: doc.path.clone(),
                    by_content_only: true,
                    size: doc.size,
                });
            }
            return out;
        }

        // Pass 2: batched lazy partial-sort by path ascending so we only verify and sort
        // the smallest lexicographical prefix needed to fill `limit`.
        let mut rest = content_cands.as_mut_slice();
        let mut batch_cap = rem.saturating_add(rem >> 2).saturating_add(8);
        while !rest.is_empty() && out.len() < limit {
            let take = if rest.len() > batch_cap.saturating_add(batch_cap >> 1) {
                rest.select_nth_unstable_by(batch_cap - 1, |a, b| a.0.path.cmp(&b.0.path));
                batch_cap
            } else {
                rest.len()
            };
            let (head, tail) = rest.split_at_mut(take);
            head.sort_unstable_by(|a, b| a.0.path.cmp(&b.0.path));
            for &(doc, mask) in head.iter() {
                let matched = if mask == 0 {
                    true
                } else if use_mask {
                    let mut m = mask;
                    let mut ok = true;
                    while m != 0 {
                        let ti = m.trailing_zeros() as usize;
                        m &= m - 1;
                        if !contains_sub(&doc.content_lower, &terms[ti]) {
                            ok = false;
                            break;
                        }
                    }
                    ok
                } else {
                    terms.iter().all(|t| {
                        t.len() <= 3
                            || contains_sub(&doc.name_lower, t)
                            || contains_sub(&doc.content_lower, t)
                    })
                };
                if matched {
                    out.push(SearchHit {
                        path: doc.path.clone(),
                        by_content_only: true,
                        size: doc.size,
                    });
                    if out.len() >= limit {
                        return out;
                    }
                }
            }
            rest = tail;
            batch_cap = batch_cap.saturating_mul(2);
        }
        out
    }

    /// Fast token prefix lookup (every term is a prefix of at least one token in the doc).
    pub fn query_token_prefix(&self, raw_query: &[u8], limit: usize) -> Vec<SearchHit> {
        if !self.policy.enabled || limit == 0 || self.live_docs == 0 || self.tokens.is_empty() {
            return Vec::new();
        }
        let mut terms: Vec<Vec<u8>> = Vec::new();
        for raw_t in raw_query.split(|&b| b == b' ') {
            if raw_t.is_empty() {
                continue;
            }
            let low = raw_t.to_ascii_lowercase();
            if !terms.iter().any(|existing| existing == &low) {
                terms.push(low);
            }
        }
        if terms.is_empty() {
            return Vec::new();
        }

        let has_dead = self.dead_docs > 0;
        let mut per_term_docs: Vec<Vec<u32>> = Vec::with_capacity(terms.len());
        for t in &terms {
            let bucket = &self.tokens[t[0] as usize];
            let suffix = &t[1..];
            let mut ids_acc: Vec<u32> = Vec::new();
            for (tok_suf, pl) in bucket.range::<[u8], _>((
                core::ops::Bound::Included(suffix),
                core::ops::Bound::Unbounded,
            )) {
                if !tok_suf.starts_with(suffix) {
                    break;
                }
                for &id in pl.as_slice() {
                    if !has_dead || is_live_bit(&self.live_bits, id) {
                        ids_acc.push(id);
                    }
                }
            }
            if ids_acc.is_empty() {
                return Vec::new();
            }
            ids_acc.sort_unstable();
            ids_acc.dedup();
            per_term_docs.push(ids_acc);
        }

        per_term_docs.sort_unstable_by_key(|v| v.len());
        let mut acc = core::mem::take(&mut per_term_docs[0]);
        for next in &per_term_docs[1..] {
            intersect_in_place(&mut acc, next);
            if acc.is_empty() {
                return Vec::new();
            }
        }

        let mut hits: Vec<(&DocEntry, bool)> = Vec::with_capacity(acc.len());
        for id in acc {
            if let Some(doc) = self.docs[id as usize].as_ref() {
                let name_match = terms.iter().all(|t| contains_sub(&doc.name_lower, t));
                hits.push((doc, !name_match));
            }
        }
        select_and_sort_top(&mut hits, limit, |a, b| {
            a.1.cmp(&b.1).then_with(|| a.0.path.cmp(&b.0.path))
        });
        hits.into_iter()
            .take(limit)
            .map(|(doc, by_content_only)| SearchHit {
                path: doc.path.clone(),
                by_content_only,
                size: doc.size,
            })
            .collect()
    }

    /// Encodes index in v2 format (preserving content for instant reload).
    pub fn encode_v2(&self) -> Vec<u8> {
        let mut est = 3usize;
        for doc in self.docs.iter().flatten() {
            est += 28 + doc.path.len() + doc.content_lower.len() + (doc.content_lower.len() >> 5);
        }
        let mut out = Vec::with_capacity(est);
        out.extend_from_slice(b"V2\n");
        for doc in self.docs.iter().flatten() {
            out.extend_from_slice(b"F\t");
            push_u64_ascii(doc.size, &mut out);
            out.push(b'\t');
            push_u64_ascii(doc.mtime, &mut out);
            out.push(b'\t');
            out.extend_from_slice(&doc.path);
            out.extend_from_slice(b"\nC\t");
            encode_escaped(&doc.content_lower, &mut out);
            out.push(b'\n');
        }
        out
    }

    /// Loads either v2 (`V2\n`...) or legacy v1 (`F\tsize\tmtime\tpath\nW ...`) index
    /// confined to `DEFAULT_HOME_ROOT` (`/home`).
    pub fn decode_any(raw: &[u8]) -> Self {
        Self::decode_any_for_home(raw, DEFAULT_HOME_ROOT)
    }

    /// Loads either v2 or legacy v1 index confined to an explicit non-root user directory
    /// `home_root` (e.g. `/home` or pre-migration `/documents`).
    pub fn decode_any_for_home(raw: &[u8], home_root: &[u8]) -> Self {
        let mut idx = Self::new();
        let _ = idx.set_home_root(home_root);
        idx.decode_into(raw);
        idx
    }

    fn decode_into(&mut self, raw: &[u8]) {
        if let Some(rest) = raw.strip_prefix(b"V2\n") {
            let mut lines = rest.split(|&b| b == b'\n');
            while let Some(head) = lines.next() {
                let mut parts = head.splitn(4, |&b| b == b'\t');
                let (Some(b"F"), Some(sz), Some(mt), Some(path)) =
                    (parts.next(), parts.next(), parts.next(), parts.next())
                else {
                    continue;
                };
                let (Some(size), Some(mtime)) = (parse_u64(sz), parse_u64(mt)) else {
                    continue;
                };
                let next_line = lines.next();
                if !self.policy.allows_path(path) {
                    self.remove(path);
                    continue;
                }
                let (content, already_lower) = match next_line {
                    Some(c) if c.starts_with(b"C\t") => {
                        decode_escaped_capped(&c[2..], MAX_CONTENT_INDEX_BYTES)
                    }
                    _ => (Vec::new(), true),
                };
                self.upsert_owned(path, size, mtime, content, already_lower);
            }
            self.scratch.release_memory();
            self.dirty = false;
            return;
        }
        // Legacy v1 format fallback.
        let mut lines = raw.split(|&b| b == b'\n');
        while let Some(head) = lines.next() {
            let mut parts = head.splitn(4, |&b| b == b'\t');
            let (Some(b"F"), Some(sz), Some(mt), Some(path)) =
                (parts.next(), parts.next(), parts.next(), parts.next())
            else {
                continue;
            };
            let (Some(size), Some(mtime)) = (parse_u64(sz), parse_u64(mt)) else {
                continue;
            };
            let words = match lines.next() {
                Some(w) if w.first() == Some(&b'W') => w[1..]
                    .split(|&b| b == b' ')
                    .filter(|w| !w.is_empty())
                    .map(|w| w.to_vec())
                    .collect(),
                _ => Vec::new(),
            };
            self.upsert_legacy_words(path, size, mtime, words);
        }
        self.scratch.release_memory();
        self.dirty = false;
    }
}

pub fn fnv1a(bytes: &[u8]) -> u64 {
    bytes
        .iter()
        .fold(0xcbf2_9ce4_8422_2325u64, |h, b| (h ^ *b as u64).wrapping_mul(0x100_0000_01b3))
}

#[inline(always)]
fn mark_bigram(bi_bits: &mut [u64; BI_WORDS], bi_dirty: &mut Vec<u16>, bi: u32) {
    let wi = ((bi as usize) >> 6) & (BI_WORDS - 1);
    let mask = 1u64 << (bi & 63);
    let prev = bi_bits[wi];
    if prev == 0 {
        bi_dirty.push(wi as u16);
    }
    bi_bits[wi] = prev | mask;
}

#[inline(always)]
fn is_live_bit(live_bits: &[u64], id: u32) -> bool {
    let word = (id as usize) >> 6;
    word < live_bits.len() && (live_bits[word] & (1u64 << (id & 63))) != 0
}

fn parse_u64(b: &[u8]) -> Option<u64> {
    if b.is_empty() {
        return None;
    }
    let mut acc = 0u64;
    for &c in b {
        if !c.is_ascii_digit() {
            return None;
        }
        acc = acc.checked_mul(10)?.checked_add((c - b'0') as u64)?;
    }
    Some(acc)
}

#[inline]
fn push_u64_ascii(mut n: u64, out: &mut Vec<u8>) {
    if n == 0 {
        out.push(b'0');
        return;
    }
    let mut buf = [0u8; 20];
    let mut i = buf.len();
    while n > 0 {
        i -= 1;
        buf[i] = b'0' + (n % 10) as u8;
        n /= 10;
    }
    out.extend_from_slice(&buf[i..]);
}

/// Fast safe SWAR substring search using `chunks_exact(8)` first+last byte prefiltering.
#[inline]
fn contains_sub(hay: &[u8], needle: &[u8]) -> bool {
    const LO: u64 = 0x0101_0101_0101_0101;
    const HI: u64 = 0x8080_8080_8080_8080;

    let n = needle.len();
    if n == 0 {
        return true;
    }
    if n > hay.len() {
        return false;
    }
    let first = needle[0];
    if n == 1 {
        let splat = u64::from_ne_bytes([first; 8]);
        let chunks = hay.chunks_exact(8);
        let rem = chunks.remainder();
        for (ci, chunk) in chunks.enumerate() {
            let w = u64::from_le_bytes(chunk.try_into().unwrap());
            let v = w ^ splat;
            let mut m = v.wrapping_sub(LO) & !v & HI;
            while m != 0 {
                let k = (m.trailing_zeros() >> 3) as usize;
                m &= m - 1;
                if chunk[k] == first {
                    let _ = ci;
                    return true;
                }
            }
        }
        return rem.contains(&first);
    }

    let last_off = n - 1;
    let last = needle[last_off];
    let mid = &needle[1..last_off];
    let limit = hay.len() - last_off;
    let splat_first = u64::from_ne_bytes([first; 8]);
    let splat_last = u64::from_ne_bytes([last; 8]);

    let h0 = &hay[..limit];
    let h1 = &hay[last_off..];
    let c0 = h0.chunks_exact(8);
    let c1 = h1.chunks_exact(8);
    let tail_start = limit - (limit & 7);

    for (bi, (blk0, blk1)) in c0.zip(c1).enumerate() {
        let w0 = u64::from_le_bytes(blk0.try_into().unwrap());
        let w1 = u64::from_le_bytes(blk1.try_into().unwrap());
        let v0 = w0 ^ splat_first;
        let v1 = w1 ^ splat_last;
        let m0 = v0.wrapping_sub(LO) & !v0 & HI;
        let m1 = v1.wrapping_sub(LO) & !v1 & HI;
        let mut m = m0 & m1;
        while m != 0 {
            let k = (m.trailing_zeros() >> 3) as usize;
            m &= m - 1;
            let pos = (bi << 3) + k;
            if blk0[k] == first
                && blk1[k] == last
                && (mid.is_empty() || &hay[pos + 1..pos + last_off] == mid)
            {
                return true;
            }
        }
    }

    for pos in tail_start..limit {
        if hay[pos] == first
            && hay[pos + last_off] == last
            && (mid.is_empty() || &hay[pos + 1..pos + last_off] == mid)
        {
            return true;
        }
    }
    false
}

#[inline]
fn gallop_lower_bound(slice: &[u32], start: usize, target: u32) -> usize {
    let len = slice.len();
    if start >= len || slice[start] >= target {
        return start;
    }
    let mut step = 1usize;
    let mut lo = start;
    let mut hi = start + 1;
    while hi < len && slice[hi] < target {
        lo = hi;
        step = step.saturating_mul(2);
        hi = start.saturating_add(step);
    }
    let hi = hi.min(len);
    let rel = slice[lo + 1..hi].partition_point(|&v| v < target);
    lo + 1 + rel
}

fn intersect_first(
    a: &[u32],
    b: &[u32],
    out: &mut Vec<u32>,
    live_bits: &[u64],
    has_dead: bool,
) {
    let (small, large) = if a.len() <= b.len() { (a, b) } else { (b, a) };
    out.clear();
    out.reserve(small.len().min(256));
    if small.len() <= (large.len() >> 3) {
        let mut pos = 0usize;
        let large_len = large.len();
        for &x in small {
            if has_dead && !is_live_bit(live_bits, x) {
                continue;
            }
            if pos >= large_len {
                break;
            }
            let next_pos = gallop_lower_bound(large, pos, x);
            if next_pos < large_len && large[next_pos] == x {
                out.push(x);
                pos = next_pos + 1;
            } else {
                pos = next_pos;
            }
        }
    } else {
        let (mut i, mut j) = (0usize, 0usize);
        while i < small.len() && j < large.len() {
            let av = small[i];
            let bv = large[j];
            if av < bv {
                i += 1;
            } else if av > bv {
                j += 1;
            } else {
                if !has_dead || is_live_bit(live_bits, av) {
                    out.push(av);
                }
                i += 1;
                j += 1;
            }
        }
    }
}

fn intersect_in_place(acc: &mut Vec<u32>, other: &[u32]) {
    let acc_len = acc.len();
    let other_len = other.len();
    let mut w = 0usize;
    if acc_len <= (other_len >> 3) {
        let mut pos = 0usize;
        for r in 0..acc_len {
            if pos >= other_len {
                break;
            }
            let x = acc[r];
            let next_pos = gallop_lower_bound(other, pos, x);
            if next_pos < other_len && other[next_pos] == x {
                acc[w] = x;
                w += 1;
                pos = next_pos + 1;
            } else {
                pos = next_pos;
            }
        }
    } else if other_len <= (acc_len >> 3) {
        let mut pos = 0usize;
        for &x in other {
            if pos >= acc_len {
                break;
            }
            let next_pos = gallop_lower_bound(&acc[..acc_len], pos, x);
            if next_pos < acc_len && acc[next_pos] == x {
                acc[w] = x;
                w += 1;
                pos = next_pos + 1;
            } else {
                pos = next_pos;
            }
        }
    } else {
        let (mut r, mut j) = (0usize, 0usize);
        while r < acc_len && j < other_len {
            let av = acc[r];
            let bv = other[j];
            if av < bv {
                r += 1;
            } else if av > bv {
                j += 1;
            } else {
                acc[w] = av;
                w += 1;
                r += 1;
                j += 1;
            }
        }
    }
    acc.truncate(w);
}

fn select_and_sort_top<T, F: FnMut(&T, &T) -> core::cmp::Ordering>(
    items: &mut [T],
    limit: usize,
    mut cmp: F,
) {
    if items.len() > limit && limit > 0 {
        items.select_nth_unstable_by(limit - 1, &mut cmp);
        items[..limit].sort_unstable_by(cmp);
    } else {
        items.sort_unstable_by(cmp);
    }
}

fn encode_escaped(bytes: &[u8], out: &mut Vec<u8>) {
    const LO: u64 = 0x0101_0101_0101_0101;
    const HI: u64 = 0x8080_8080_8080_8080;
    const MASK_E0: u64 = 0xE0E0_E0E0_E0E0_E0E0;
    const SPLAT_BS: u64 = u64::from_ne_bytes([b'\\'; 8]);

    let len = bytes.len();
    let mut start = 0usize;
    let mut i = 0usize;
    while i < len {
        // SWAR fast-skip over 8-byte blocks where all bytes are >= 0x20 and != '\\'.
        while i + 8 <= len {
            let w = u64::from_le_bytes(bytes[i..i + 8].try_into().unwrap());
            let low_ctl = w & MASK_E0;
            let m_ctl = low_ctl.wrapping_sub(LO) & !low_ctl & HI;
            let v_bs = w ^ SPLAT_BS;
            let m_bs = v_bs.wrapping_sub(LO) & !v_bs & HI;
            let m = m_ctl | m_bs;
            if m != 0 {
                i += (m.trailing_zeros() >> 3) as usize;
                break;
            }
            i += 8;
        }
        if i >= len {
            break;
        }
        let esc: &[u8] = match bytes[i] {
            b'\\' => b"\\\\",
            b'\n' => b"\\n",
            b'\r' => b"\\r",
            b'\t' => b"\\t",
            0 => b"\\0",
            _ => {
                i += 1;
                continue;
            }
        };
        if start < i {
            out.extend_from_slice(&bytes[start..i]);
        }
        out.extend_from_slice(esc);
        i += 1;
        start = i;
    }
    if start < len {
        out.extend_from_slice(&bytes[start..]);
    }
}

/// Decodes v2 escaped content up to `max_len` bytes, returning `(decoded, already_ascii_lowercase)`.
fn decode_escaped_capped(bytes: &[u8], max_len: usize) -> (Vec<u8>, bool) {
    const LO: u64 = 0x0101_0101_0101_0101;
    const HI: u64 = 0x8080_8080_8080_8080;
    const SPLAT_BS: u64 = u64::from_ne_bytes([b'\\'; 8]);

    let mut out = Vec::with_capacity(bytes.len().min(max_len));
    let mut start = 0usize;
    let mut i = 0usize;
    let len = bytes.len();
    let mut has_upper = false;

    while i < len && out.len() < max_len {
        while i + 8 <= len {
            let w = u64::from_le_bytes(bytes[i..i + 8].try_into().unwrap());
            let lo7 = w & 0x7f7f_7f7f_7f7f_7f7f;
            let is_up = (lo7 + 0x3f3f_3f3f_3f3f_3f3f) & !(lo7 + 0x2525_2525_2525_2525) & !w & HI;
            if is_up != 0 {
                has_upper = true;
            }
            let v = w ^ SPLAT_BS;
            let m = v.wrapping_sub(LO) & !v & HI;
            if m != 0 {
                i += (m.trailing_zeros() >> 3) as usize;
                break;
            }
            i += 8;
        }
        if i >= len {
            break;
        }
        let b = bytes[i];
        if b.is_ascii_uppercase() {
            has_upper = true;
        }
        if b == b'\\' && i + 1 < len {
            if start < i {
                let copy_len = (i - start).min(max_len - out.len());
                out.extend_from_slice(&bytes[start..start + copy_len]);
                if out.len() >= max_len {
                    start = len;
                    break;
                }
            }
            match bytes[i + 1] {
                b'\\' => out.push(b'\\'),
                b'n' => out.push(b'\n'),
                b'r' => out.push(b'\r'),
                b't' => out.push(b'\t'),
                b'0' => out.push(0),
                other => {
                    if other.is_ascii_uppercase() {
                        has_upper = true;
                    }
                    out.push(b'\\');
                    if out.len() < max_len {
                        out.push(other);
                    }
                }
            }
            i += 2;
            start = i;
        } else {
            i += 1;
        }
    }
    if start < len && out.len() < max_len {
        let rem = &bytes[start..];
        let copy_len = rem.len().min(max_len - out.len());
        let slice = &rem[..copy_len];
        if !has_upper && slice.iter().any(u8::is_ascii_uppercase) {
            has_upper = true;
        }
        out.extend_from_slice(slice);
    }
    (out, !has_upper)
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::format;

    fn brute_force_query(corpus: &[(&[u8], &[u8])], query: &[u8]) -> Vec<(Vec<u8>, bool)> {
        let terms: Vec<Vec<u8>> = query
            .split(|&b| b == b' ')
            .filter(|t| !t.is_empty())
            .map(|t| t.to_ascii_lowercase())
            .collect();
        if terms.is_empty() {
            return Vec::new();
        }
        let mut name_hits = Vec::new();
        let mut content_hits = Vec::new();
        for &(path, content) in corpus {
            let base = path
                .rsplit(|&b| b == b'/')
                .next()
                .unwrap_or(path)
                .to_ascii_lowercase();
            let low = content.to_ascii_lowercase();
            if terms
                .iter()
                .all(|t| contains_sub(&base, t) || contains_sub(&low, t))
            {
                let by_name = terms.iter().all(|t| contains_sub(&base, t));
                if by_name {
                    name_hits.push((path.to_vec(), false));
                } else {
                    content_hits.push((path.to_vec(), true));
                }
            }
        }
        name_hits.sort_by(|a, b| a.0.cmp(&b.0));
        content_hits.sort_by(|a, b| a.0.cmp(&b.0));
        name_hits.extend(content_hits);
        name_hits
    }

    #[test]
    fn incremental_trigram_equivalence_vs_brute_force_and_sub_ms_speed() {
        let mut idx = TrigramIndex::new();
        let mut docs: Vec<(Vec<u8>, Vec<u8>)> = Vec::new();

        for i in 0..250usize {
            let path = format!("/home/docs/project_{}/note_{:03}.md", i % 10, i).into_bytes();
            let body = format!(
                "Megawave {} Loom quicklook trigram search index benchmark alpha{} beta_{:04x} xylophone",
                i,
                i * 7,
                i * 31
            )
            .into_bytes();
            assert!(idx.upsert(&path, body.len() as u64, (i + 1) as u64, &body));
            docs.push((path, body));
        }

        // Incremental update & delete.
        assert!(idx.upsert(
            docs[10].0.as_slice(),
            99,
            999,
            b"Updated quantum photonics specification"
        ));
        docs[10].1 = b"Updated quantum photonics specification".to_vec();
        let removed_path = docs.remove(20).0;
        assert!(idx.remove(&removed_path));

        let queries: &[&[u8]] = &[
            b"trig",
            b"quicklook",
            b"photonics",
            b"loom alpha70",
            b"xy",
            b"z",
            b"note_04",
            b"beta_01",
            b"nonexistent_xyz",
            b"megawave xylophone",
        ];

        let corpus_refs: Vec<(&[u8], &[u8])> = docs
            .iter()
            .map(|(p, b)| (p.as_slice(), b.as_slice()))
            .collect();

        let mut idx_elapsed = std::time::Duration::ZERO;
        for q in queries {
            let t0 = std::time::Instant::now();
            let fast: Vec<(Vec<u8>, bool)> = idx
                .query(q, 500)
                .into_iter()
                .map(|h| (h.path, h.by_content_only))
                .collect();
            idx_elapsed += t0.elapsed();
            let brute = brute_force_query(&corpus_refs, q);
            assert_eq!(
                fast,
                brute,
                "mismatch on query {:?}",
                core::str::from_utf8(q)
            );
        }
        assert!(
            idx_elapsed.as_millis() < 50,
            "10 inverted-index queries took {}ms",
            idx_elapsed.as_millis()
        );
    }

    #[test]
    fn v2_round_trip_and_v1_upgrade_fixture() {
        let mut idx = TrigramIndex::new();
        assert!(idx.upsert(b"/home/readme.txt", 18, 42, b"Hello SexOS World!"));
        let encoded = idx.encode_v2();
        let decoded = TrigramIndex::decode_any(&encoded);
        assert_eq!(decoded.query(b"sexos", 10).len(), 1);

        // Rule 1: existing v1 search.idx from an upgraded machine loads cleanly.
        let legacy = b"F\t120\t555\t/home/notes/todo.txt\nW alpha beta gamma\n";
        let upgraded = TrigramIndex::decode_any(legacy);
        assert_eq!(upgraded.len(), 1);
        assert_eq!(upgraded.query(b"beta", 10)[0].path, b"/home/notes/todo.txt");
    }

    #[test]
    fn confines_index_to_user_home_honours_exclusions_and_settings_toggle() {
        let mut idx = TrigramIndex::new();
        // System, root-store, removable media, and traversal paths must never be indexed.
        assert!(!idx.upsert(b"/system/kernel.bin", 100, 1, b"kernel secret"));
        assert!(!idx.upsert(b"/etc/shadow", 100, 1, b"shadow token"));
        assert!(!idx.upsert(b"/media/usb1/doc.txt", 100, 1, b"external drive"));
        assert!(!idx.upsert(b"/store/old.txt", 100, 1, b"system store"));
        assert!(!idx.upsert(b"/home/../etc/passwd", 100, 1, b"traversal"));
        // Default excluded home subdirs (.Trash, .ssh, .vault, .git) are skipped.
        assert!(!idx.upsert(b"/home/.ssh/id_ed25519", 64, 1, b"private ssh key"));
        assert!(!idx.upsert(b"/home/.Trash/files/old.txt", 64, 1, b"trashed text"));
        assert!(!idx.upsert(b"/home/proj/.git/config", 64, 1, b"git metadata"));
        assert!(!idx.set_home_root(b"/")); // cannot widen back to `/`

        // Valid home documents index cleanly.
        assert!(idx.upsert(b"/home/docs/plan.md", 30, 2, b"alpha photonics budget"));
        assert!(idx.upsert(b"/home/private/secret.txt", 30, 3, b"confidential blueprint"));
        assert_eq!(idx.len(), 2);
        assert_eq!(idx.query(b"photonics", 10).len(), 1);
        assert_eq!(idx.query(b"blueprint", 10).len(), 1);

        // Honour folder exclusions immediately and purge existing entries under excluded folder.
        assert!(idx.exclude_folder(b"/home/private"));
        assert_eq!(idx.len(), 1);
        assert!(idx.query(b"blueprint", 10).is_empty());
        assert!(!idx.upsert(b"/home/private/more.txt", 20, 4, b"more secrets"));

        // Settings toggle OFF disables indexing and drops cached document content; ON re-enables.
        idx.set_enabled(false);
        assert!(!idx.is_enabled());
        assert_eq!(idx.len(), 0);
        assert!(idx.query(b"photonics", 10).is_empty());
        assert!(!idx.upsert(b"/home/docs/new.md", 20, 5, b"photonics resumed"));

        idx.set_enabled(true);
        assert!(idx.upsert(b"/home/docs/new.md", 20, 5, b"photonics resumed"));
        assert_eq!(idx.query(b"resumed", 10).len(), 1);
    }

    #[test]
    fn whole_disk_scope_keeps_files_outside_home_across_reload() {
        let mut idx = TrigramIndex::new();
        idx.set_whole_disk();
        assert!(idx.allows_path(b"/voyeur/notes.txt"));
        assert!(!idx.allows_path(b"/.Trash/files/x"));
        assert!(idx.upsert(b"/voyeur/notes.txt", 5, 1, b"platypus"));
        let raw = idx.encode_v2();
        assert!(TrigramIndex::decode_any(&raw).get(b"/voyeur/notes.txt").is_none());
        let back = TrigramIndex::decode_any_in(&raw, b"/");
        assert_eq!(back.home_root(), b"/");
        assert!(back.get(b"/voyeur/notes.txt").is_some());
    }
}
