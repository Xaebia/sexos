// SPDX-License-Identifier: GPL-3.0-only
//! Compact, `no_std`, zero-`unsafe` open-addressed hash tables specialized for 32-byte [`Id`]
//! keys and [`PackEntry`] verification sets.

use crate::pack::PackEntry;
use crate::Id;
use alloc::vec;
use alloc::vec::Vec;

const DEFAULT_SEED: u64 = 0x517c_c1b7_2722_0a95;

#[inline]
fn mix64(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// Mixes all 32 bytes of `id` with `seed`. Works uniformly for both HMAC/SHA-256 IDs and
/// synthetic sequential test IDs.
#[inline]
pub(crate) fn hash_id(id: &Id, seed: u64) -> u64 {
    let b = &id.0;
    let w0 = u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]);
    let w1 = u64::from_le_bytes([b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15]]);
    let w2 = u64::from_le_bytes([b[16], b[17], b[18], b[19], b[20], b[21], b[22], b[23]]);
    let w3 = u64::from_le_bytes([b[24], b[25], b[26], b[27], b[28], b[29], b[30], b[31]]);
    let h = (w0 ^ seed)
        .wrapping_mul(0x9e37_79b9_7f4a_7c15)
        ^ w1.wrapping_mul(0xbf58_476d_1ce4_e5b9)
        ^ w2.wrapping_mul(0x94d0_49bb_1331_11eb)
        ^ w3.wrapping_mul(0xd6e8_feb8_6659_fd93);
    mix64(h)
}

#[inline]
fn tag_of(h: u64) -> u8 {
    ((h >> 57) as u8) | 0x80
}

/// Fingerprint-tagged open-addressed map from 32-byte [`Id`] to small `Copy + Default` values.
/// `ctrl[i] == 0` marks an empty slot; `ctrl[i] >= 0x80` stores a 7-bit hash fingerprint so
/// misses avoid loading the 32-byte key + value array.
pub(crate) struct IdMap<V: Copy + Default> {
    ctrl: Vec<u8>,
    slots: Vec<(Id, V)>,
    len: usize,
    seed: u64,
}

impl<V: Copy + Default> Default for IdMap<V> {
    fn default() -> Self {
        Self::with_seed(DEFAULT_SEED)
    }
}

impl<V: Copy + Default> IdMap<V> {
    pub fn with_seed(seed: u64) -> Self {
        Self { ctrl: Vec::new(), slots: Vec::new(), len: 0, seed }
    }

    pub fn clear(&mut self) {
        self.ctrl.fill(0);
        self.len = 0;
    }

    #[inline]
    pub fn get(&self, id: &Id) -> Option<&V> {
        let cap = self.ctrl.len();
        if cap == 0 {
            return None;
        }
        let mask = cap - 1;
        let h = hash_id(id, self.seed);
        let tag = tag_of(h);
        let mut idx = (h as usize) & mask;
        loop {
            let c = self.ctrl[idx];
            if c == 0 {
                return None;
            }
            if c == tag && self.slots[idx].0 == *id {
                return Some(&self.slots[idx].1);
            }
            idx = (idx + 1) & mask;
        }
    }

    #[inline]
    pub fn contains_key(&self, id: &Id) -> bool {
        self.get(id).is_some()
    }

    /// Inserts `(id, val)` only if `id` is not already present (matching `entry(id).or_insert`).
    /// Returns `true` if inserted.
    pub fn insert_if_absent(&mut self, id: Id, val: V) -> bool {
        if (self.len + 1) * 10 > self.ctrl.len() * 7 {
            let next_cap = if self.ctrl.is_empty() { 16 } else { self.ctrl.len() * 2 };
            self.rehash(next_cap);
        }
        let mask = self.ctrl.len() - 1;
        let h = hash_id(&id, self.seed);
        let tag = tag_of(h);
        let mut idx = (h as usize) & mask;
        loop {
            let c = self.ctrl[idx];
            if c == 0 {
                self.ctrl[idx] = tag;
                self.slots[idx] = (id, val);
                self.len += 1;
                return true;
            }
            if c == tag && self.slots[idx].0 == id {
                return false;
            }
            idx = (idx + 1) & mask;
        }
    }

    pub fn reserve(&mut self, additional: usize) {
        let need = self.len.saturating_add(additional);
        let min_cap = ((need as u128 * 10 + 6) / 7) as usize;
        if min_cap > self.ctrl.len() {
            let next_cap = min_cap.max(16).next_power_of_two();
            self.rehash(next_cap);
        }
    }

    fn rehash(&mut self, new_cap: usize) {
        let mut new_ctrl = vec![0u8; new_cap];
        let mut new_slots = vec![(Id::default(), V::default()); new_cap];
        let mask = new_cap - 1;
        for (i, &c) in self.ctrl.iter().enumerate() {
            if c != 0 {
                let (id, val) = self.slots[i];
                let h = hash_id(&id, self.seed);
                let mut idx = (h as usize) & mask;
                while new_ctrl[idx] != 0 {
                    idx = (idx + 1) & mask;
                }
                new_ctrl[idx] = c;
                new_slots[idx] = (id, val);
            }
        }
        self.ctrl = new_ctrl;
        self.slots = new_slots;
    }
}

/// Fingerprint-tagged open-addressed set of 32-byte [`Id`] values.
pub(crate) struct IdSet {
    ctrl: Vec<u8>,
    keys: Vec<Id>,
    len: usize,
    seed: u64,
}

impl Default for IdSet {
    fn default() -> Self {
        Self::with_seed(DEFAULT_SEED)
    }
}

impl IdSet {
    pub fn with_seed(seed: u64) -> Self {
        Self { ctrl: Vec::new(), keys: Vec::new(), len: 0, seed }
    }

    pub fn with_capacity_and_seed(cap: usize, seed: u64) -> Self {
        let mut s = Self::with_seed(seed);
        if cap > 0 {
            s.reserve(cap);
        }
        s
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn clear(&mut self) {
        self.ctrl.fill(0);
        self.len = 0;
    }

    #[inline]
    pub fn contains(&self, id: &Id) -> bool {
        let cap = self.ctrl.len();
        if cap == 0 || self.len == 0 {
            return false;
        }
        let mask = cap - 1;
        let h = hash_id(id, self.seed);
        let tag = tag_of(h);
        let mut idx = (h as usize) & mask;
        loop {
            let c = self.ctrl[idx];
            if c == 0 {
                return false;
            }
            if c == tag && self.keys[idx] == *id {
                return true;
            }
            idx = (idx + 1) & mask;
        }
    }

    /// Inserts `id`; returns `true` if `id` was not previously in the set.
    pub fn insert(&mut self, id: Id) -> bool {
        if (self.len + 1) * 10 > self.ctrl.len() * 7 {
            let next_cap = if self.ctrl.is_empty() { 16 } else { self.ctrl.len() * 2 };
            self.rehash(next_cap);
        }
        let mask = self.ctrl.len() - 1;
        let h = hash_id(&id, self.seed);
        let tag = tag_of(h);
        let mut idx = (h as usize) & mask;
        loop {
            let c = self.ctrl[idx];
            if c == 0 {
                self.ctrl[idx] = tag;
                self.keys[idx] = id;
                self.len += 1;
                return true;
            }
            if c == tag && self.keys[idx] == id {
                return false;
            }
            idx = (idx + 1) & mask;
        }
    }

    pub fn extend_slice(&mut self, ids: &[Id]) {
        if ids.is_empty() {
            return;
        }
        for &id in ids {
            self.insert(id);
        }
    }

    pub fn reserve(&mut self, additional: usize) {
        let need = self.len.saturating_add(additional);
        let min_cap = ((need as u128 * 10 + 6) / 7) as usize;
        if min_cap > self.ctrl.len() {
            let next_cap = min_cap.max(16).next_power_of_two();
            self.rehash(next_cap);
        }
    }

    pub fn iter(&self) -> impl Iterator<Item = &Id> {
        self.ctrl
            .iter()
            .zip(self.keys.iter())
            .filter_map(|(&c, id)| if c != 0 { Some(id) } else { None })
    }

    fn rehash(&mut self, new_cap: usize) {
        let mut new_ctrl = vec![0u8; new_cap];
        let mut new_keys = vec![Id::default(); new_cap];
        let mask = new_cap - 1;
        for (i, &c) in self.ctrl.iter().enumerate() {
            if c != 0 {
                let id = self.keys[i];
                let h = hash_id(&id, self.seed);
                let mut idx = (h as usize) & mask;
                while new_ctrl[idx] != 0 {
                    idx = (idx + 1) & mask;
                }
                new_ctrl[idx] = c;
                new_keys[idx] = id;
            }
        }
        self.ctrl = new_ctrl;
        self.keys = new_keys;
    }
}

/// O(1) lookup set of full [`PackEntry`] records used by `Repository::check` to verify index
/// entries against pack headers without O(N^2) linear scans.
pub(crate) struct PackEntrySet {
    ctrl: Vec<u8>,
    entries: Vec<PackEntry>,
    seed: u64,
}

impl PackEntrySet {
    pub fn from_entries(items: &[PackEntry], seed: u64) -> Self {
        if items.is_empty() {
            return Self { ctrl: Vec::new(), entries: Vec::new(), seed };
        }
        let min_cap = ((items.len() as u128 * 10 + 6) / 7) as usize;
        let cap = min_cap.max(16).next_power_of_two();
        let mask = cap - 1;
        let mut ctrl = vec![0u8; cap];
        let dummy = PackEntry {
            id: Id::default(),
            kind: crate::pack::BlobKind::Data,
            offset: 0,
            length: 0,
            raw_len: 0,
            compressed: false,
        };
        let mut entries = vec![dummy; cap];
        for &e in items {
            let h = Self::hash_entry(&e, seed);
            let tag = tag_of(h);
            let mut idx = (h as usize) & mask;
            loop {
                let c = ctrl[idx];
                if c == 0 {
                    ctrl[idx] = tag;
                    entries[idx] = e;
                    break;
                }
                if c == tag && entries[idx] == e {
                    break;
                }
                idx = (idx + 1) & mask;
            }
        }
        Self { ctrl, entries, seed }
    }

    #[inline]
    fn hash_entry(e: &PackEntry, seed: u64) -> u64 {
        let meta = ((e.offset as u64) << 32)
            ^ (e.length as u64)
            ^ ((e.raw_len as u64) << 16)
            ^ ((e.compressed as u64) << 1)
            ^ (e.kind as u64);
        hash_id(&e.id, seed ^ mix64(meta))
    }

    #[inline]
    pub fn contains(&self, e: &PackEntry) -> bool {
        let cap = self.ctrl.len();
        if cap == 0 {
            return false;
        }
        let mask = cap - 1;
        let h = Self::hash_entry(e, self.seed);
        let tag = tag_of(h);
        let mut idx = (h as usize) & mask;
        loop {
            let c = self.ctrl[idx];
            if c == 0 {
                return false;
            }
            if c == tag && self.entries[idx] == *e {
                return true;
            }
            idx = (idx + 1) & mask;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pack::BlobKind;

    fn seq_id(i: u64) -> Id {
        let mut b = [0u8; 32];
        b[..8].copy_from_slice(&i.to_le_bytes());
        Id(b)
    }

    #[test]
    fn id_map_and_set_roundtrip_and_first_wins() {
        let mut m = IdMap::<u32>::with_seed(0x1234_5678);
        let mut s = IdSet::with_seed(0x8765_4321);
        for i in 0..5000u32 {
            let id = seq_id(i as u64);
            assert!(m.insert_if_absent(id, i));
            assert!(!m.insert_if_absent(id, i + 9999));
            assert!(s.insert(id));
            assert!(!s.insert(id));
        }
        for i in 0..5000u32 {
            let id = seq_id(i as u64);
            assert_eq!(m.get(&id), Some(&i));
            assert!(s.contains(&id));
        }
        assert_eq!(m.get(&seq_id(99_999)), None);
        assert!(!s.contains(&seq_id(99_999)));
        assert_eq!(s.iter().count(), 5000);
        m.clear();
        s.clear();
        assert_eq!(m.get(&seq_id(0)), None);
        assert!(!s.contains(&seq_id(0)));
    }

    #[test]
    fn pack_entry_set_distinguishes_all_fields() {
        let e1 = PackEntry {
            id: seq_id(7),
            kind: BlobKind::Data,
            offset: 0,
            length: 100,
            raw_len: 80,
            compressed: false,
        };
        let e2 = PackEntry { offset: 100, ..e1 };
        let e3 = PackEntry { compressed: true, ..e1 };
        let set = PackEntrySet::from_entries(&[e1, e2], 42);
        assert!(set.contains(&e1));
        assert!(set.contains(&e2));
        assert!(!set.contains(&e3));
    }

    #[test]
    fn bench_index_and_pack_entry_set_before_after() {
        use crate::pack::BlobKind;
        use alloc::collections::BTreeMap;
        use core::hint::black_box;
        use std::time::Instant;

        let n_entries: usize = if cfg!(debug_assertions) { 1_000 } else { 50_000 };
        let n_lookups: usize = if cfg!(debug_assertions) { 2_000 } else { 200_000 };

        let make_id = |i: u64| -> Id {
            let mut x = mix64(i ^ 0x9e37_79b9_7f4a_7c15);
            let mut b = [0u8; 32];
            for chunk in b.chunks_exact_mut(8) {
                x = mix64(x.wrapping_add(0x9e37_79b9_7f4a_7c15));
                chunk.copy_from_slice(&x.to_le_bytes());
            }
            Id(b)
        };

        let keys: Vec<Id> = (0..n_entries).map(|i| make_id(i as u64)).collect();
        let queries: Vec<Id> = (0..n_lookups)
            .map(|i| if i % 2 == 0 { keys[i % n_entries] } else { make_id((n_entries + i) as u64) })
            .collect();

        // 1. Dedup index lookup: BTreeMap<Id, (Id, PackEntry)> vs IdMap<u32>
        let mut btree: BTreeMap<Id, (Id, PackEntry)> = BTreeMap::new();
        let mut idmap: IdMap<u32> = IdMap::with_seed(0x4242);
        let pack_id = make_id(u64::MAX);
        for (i, &id) in keys.iter().enumerate() {
            let pe = PackEntry {
                id,
                kind: BlobKind::Data,
                offset: (i as u32) * 100,
                length: 100,
                raw_len: 80,
                compressed: false,
            };
            btree.entry(id).or_insert((pack_id, pe));
            idmap.insert_if_absent(id, i as u32);
        }

        let t0 = Instant::now();
        let mut hits_before = 0usize;
        for q in &queries {
            if btree.get(black_box(q)).is_some() {
                hits_before += 1;
            }
        }
        let dt_idx_before = t0.elapsed();

        let t1 = Instant::now();
        let mut hits_after = 0usize;
        for q in &queries {
            if idmap.get(black_box(q)).is_some() {
                hits_after += 1;
            }
        }
        let dt_idx_after = t1.elapsed();
        assert_eq!(hits_before, hits_after);
        let idx_speedup = dt_idx_before.as_secs_f64() / dt_idx_after.as_secs_f64().max(1e-9);

        // 2. Pack header verification: O(K^2) Vec::contains vs O(K) PackEntrySet
        let k_pack: usize = if cfg!(debug_assertions) { 300 } else { 4_000 };
        let entries: Vec<PackEntry> = (0..k_pack)
            .map(|i| PackEntry {
                id: keys[i % keys.len()],
                kind: BlobKind::Data,
                offset: (i as u32) * 64,
                length: 64,
                raw_len: 64,
                compressed: false,
            })
            .collect();

        let t0 = Instant::now();
        let mut ok_before = 0usize;
        for e in &entries {
            if black_box(&entries).contains(black_box(e)) {
                ok_before += 1;
            }
        }
        let dt_hdr_before = t0.elapsed();

        let t1 = Instant::now();
        let set = PackEntrySet::from_entries(black_box(&entries), 0x4242);
        let mut ok_after = 0usize;
        for e in &entries {
            if set.contains(black_box(e)) {
                ok_after += 1;
            }
        }
        let dt_hdr_after = t1.elapsed();
        assert_eq!(ok_before, k_pack);
        assert_eq!(ok_after, k_pack);
        let hdr_speedup = dt_hdr_before.as_secs_f64() / dt_hdr_after.as_secs_f64().max(1e-9);

        // 3. Prune per-pack dedup: O(K^2) Vec::iter().any vs O(K) IdSet
        let t0 = Instant::now();
        let mut dedup_before: Vec<PackEntry> = Vec::new();
        for e in black_box(&entries) {
            if !dedup_before.iter().any(|x| x.id == e.id) {
                dedup_before.push(*e);
            }
        }
        let dt_prune_before = t0.elapsed();

        let t1 = Instant::now();
        let mut dedup_after: Vec<PackEntry> = Vec::with_capacity(entries.len());
        let mut seen = IdSet::with_capacity_and_seed(entries.len(), 0x4242);
        for e in black_box(&entries) {
            if seen.insert(e.id) {
                dedup_after.push(*e);
            }
        }
        let dt_prune_after = t1.elapsed();
        assert_eq!(dedup_before.len(), dedup_after.len());
        let prune_speedup = dt_prune_before.as_secs_f64() / dt_prune_after.as_secs_f64().max(1e-9);

        std::println!(
            "AFTERCARE INTERNAL BENCH ({}):\n\
             - Index lookup ({n_entries} blobs, {n_lookups} ops): BEFORE {:.2} ms -> AFTER {:.2} ms | {:.2}x\n\
             - Pack header verify ({k_pack} entries): BEFORE {:.2} ms -> AFTER {:.2} ms | {:.2}x\n\
             - Prune pack dedup ({k_pack} entries):   BEFORE {:.2} ms -> AFTER {:.2} ms | {:.2}x",
            if cfg!(debug_assertions) { "debug" } else { "release" },
            dt_idx_before.as_secs_f64() * 1000.0,
            dt_idx_after.as_secs_f64() * 1000.0,
            idx_speedup,
            dt_hdr_before.as_secs_f64() * 1000.0,
            dt_hdr_after.as_secs_f64() * 1000.0,
            hdr_speedup,
            dt_prune_before.as_secs_f64() * 1000.0,
            dt_prune_after.as_secs_f64() * 1000.0,
            prune_speedup,
        );
    }
}
