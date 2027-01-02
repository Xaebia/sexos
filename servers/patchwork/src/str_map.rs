// SPDX-License-Identifier: GPL-3.0-only
//! Compact, `#![forbid(unsafe_code)]`, `no_std` + `alloc` O(1) flat string table and
//! constant-time digest comparisons shared by Patchwork modules.

#![forbid(unsafe_code)]

extern crate alloc;

use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::hint::black_box;

const EMPTY_SLOT: u32 = u32::MAX;

/// Keyed 64-bit string hash (SplitMix64-style chunked mixing) for `FlatStrMap`.
#[inline]
pub(crate) fn hash_str(seed: u64, s: &str) -> u64 {
    let bytes = s.as_bytes();
    let mut h = seed ^ (bytes.len() as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    let mut chunks = bytes.chunks_exact(8);
    for chunk in &mut chunks {
        let w = u64::from_le_bytes(chunk.try_into().unwrap());
        h ^= w;
        h = h.rotate_left(27).wrapping_mul(0x94D0_49BB_1331_11EB);
    }
    let rem = chunks.remainder();
    if !rem.is_empty() {
        let mut tail = [0u8; 8];
        tail[..rem.len()].copy_from_slice(rem);
        h ^= u64::from_le_bytes(tail);
        h = h.rotate_left(27).wrapping_mul(0x94D0_49BB_1331_11EB);
    }
    h ^= h >> 30;
    h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h ^= h >> 27;
    h = h.wrapping_mul(0x94D0_49BB_1331_11EB);
    h ^ (h >> 31)
}

/// Open-addressed O(1) string-keyed map backed by a flat entry `Vec` and power-of-two slot index.
///
/// Load factor is capped at `<= 0.5`, guaranteeing fast linear probing with zero pointer chasing.
#[derive(Clone, Debug)]
pub(crate) struct FlatStrMap<V> {
    seed: u64,
    entries: Vec<(u64, String, V)>,
    slots: Vec<u32>,
}

impl<V> FlatStrMap<V> {
    #[inline]
    pub(crate) fn with_seed(seed: u64) -> Self {
        Self {
            seed,
            entries: Vec::new(),
            slots: Vec::new(),
        }
    }

    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    #[inline]
    fn find_slot(&self, h: u64, key: &str) -> (usize, Option<usize>) {
        let mask = self.slots.len() - 1;
        let mut slot_idx = (h as usize) & mask;
        loop {
            let entry_idx = self.slots[slot_idx];
            if entry_idx == EMPTY_SLOT {
                return (slot_idx, None);
            }
            let idx = entry_idx as usize;
            let (eh, ref ek, _) = self.entries[idx];
            if eh == h && ek.as_str() == key {
                return (slot_idx, Some(idx));
            }
            slot_idx = (slot_idx + 1) & mask;
        }
    }

    fn grow(&mut self) {
        let new_cap = if self.slots.is_empty() {
            8
        } else {
            self.slots.len().checked_mul(2).expect("FlatStrMap capacity overflow")
        };
        let mask = new_cap - 1;
        let mut new_slots = vec![EMPTY_SLOT; new_cap];
        for (idx, (h, _, _)) in self.entries.iter().enumerate() {
            let mut slot_idx = (*h as usize) & mask;
            while new_slots[slot_idx] != EMPTY_SLOT {
                slot_idx = (slot_idx + 1) & mask;
            }
            new_slots[slot_idx] = idx as u32;
        }
        self.slots = new_slots;
    }

    #[inline]
    pub(crate) fn contains_key(&self, key: &str) -> bool {
        self.get(key).is_some()
    }

    #[inline]
    pub(crate) fn get(&self, key: &str) -> Option<&V> {
        if self.slots.is_empty() {
            return None;
        }
        let h = hash_str(self.seed, key);
        let (_, found) = self.find_slot(h, key);
        found.map(|idx| &self.entries[idx].2)
    }

    #[inline]
    pub(crate) fn get_mut(&mut self, key: &str) -> Option<&mut V> {
        if self.slots.is_empty() {
            return None;
        }
        let h = hash_str(self.seed, key);
        let (_, found) = self.find_slot(h, key);
        found.map(|idx| &mut self.entries[idx].2)
    }

    /// Inserts `(key, value)`, replacing the existing value in-place if `key` is already present.
    pub(crate) fn insert(&mut self, key: String, value: V) -> Option<V> {
        if (self.entries.len() + 1) * 2 > self.slots.len() {
            self.grow();
        }
        let h = hash_str(self.seed, &key);
        let (slot_idx, found) = self.find_slot(h, &key);
        if let Some(entry_idx) = found {
            return Some(core::mem::replace(&mut self.entries[entry_idx].2, value));
        }
        let entry_idx = u32::try_from(self.entries.len()).expect("FlatStrMap entry limit");
        self.entries.push((h, key, value));
        self.slots[slot_idx] = entry_idx;
        None
    }
}

/// Open-addressed O(1) string set with a zero-cost empty fast-path.
#[derive(Clone, Debug)]
pub(crate) struct FlatStrSet {
    inner: FlatStrMap<()>,
}

impl FlatStrSet {
    #[inline]
    pub(crate) fn with_seed(seed: u64) -> Self {
        Self {
            inner: FlatStrMap::with_seed(seed),
        }
    }

    #[inline]
    pub(crate) fn contains(&self, key: &str) -> bool {
        if self.inner.is_empty() {
            return false;
        }
        self.inner.contains_key(key)
    }

    #[inline]
    pub(crate) fn insert(&mut self, key: String) -> bool {
        self.inner.insert(key, ()).is_none()
    }
}

/// Constant-time comparison for 32-byte digests using 4x `u64` word XOR/OR accumulation.
#[inline]
pub(crate) fn constant_time_eq_32(a: &[u8; 32], b: &[u8; 32]) -> bool {
    let a0 = u64::from_ne_bytes(a[0..8].try_into().unwrap());
    let b0 = u64::from_ne_bytes(b[0..8].try_into().unwrap());
    let a1 = u64::from_ne_bytes(a[8..16].try_into().unwrap());
    let b1 = u64::from_ne_bytes(b[8..16].try_into().unwrap());
    let a2 = u64::from_ne_bytes(a[16..24].try_into().unwrap());
    let b2 = u64::from_ne_bytes(b[16..24].try_into().unwrap());
    let a3 = u64::from_ne_bytes(a[24..32].try_into().unwrap());
    let b3 = u64::from_ne_bytes(b[24..32].try_into().unwrap());
    let diff = (a0 ^ b0) | (a1 ^ b1) | (a2 ^ b2) | (a3 ^ b3);
    black_box(diff) == 0
}

/// Constant-time comparison for 48-byte (`SHA-384`) digests using 6x `u64` word XOR/OR accumulation.
#[inline]
pub(crate) fn constant_time_eq_48(a: &[u8; 48], b: &[u8; 48]) -> bool {
    let a0 = u64::from_ne_bytes(a[0..8].try_into().unwrap());
    let b0 = u64::from_ne_bytes(b[0..8].try_into().unwrap());
    let a1 = u64::from_ne_bytes(a[8..16].try_into().unwrap());
    let b1 = u64::from_ne_bytes(b[8..16].try_into().unwrap());
    let a2 = u64::from_ne_bytes(a[16..24].try_into().unwrap());
    let b2 = u64::from_ne_bytes(b[16..24].try_into().unwrap());
    let a3 = u64::from_ne_bytes(a[24..32].try_into().unwrap());
    let b3 = u64::from_ne_bytes(b[24..32].try_into().unwrap());
    let a4 = u64::from_ne_bytes(a[32..40].try_into().unwrap());
    let b4 = u64::from_ne_bytes(b[32..40].try_into().unwrap());
    let a5 = u64::from_ne_bytes(a[40..48].try_into().unwrap());
    let b5 = u64::from_ne_bytes(b[40..48].try_into().unwrap());
    let diff = (a0 ^ b0) | (a1 ^ b1) | (a2 ^ b2) | (a3 ^ b3) | (a4 ^ b4) | (a5 ^ b5);
    black_box(diff) == 0
}
