// SPDX-License-Identifier: GPL-3.0-only
//! Zero-copy content-addressed `GLOBAL_VAS` `.rmeta` & source slab (`SharedMetaSlab`).
//!
//! Under POSIX/Linux, every `rustc` process independently opens, `mmap`s, and
//! deserializes upstream `.rmeta` files into its own private address space.
//! Under SexOS SASOS, `EmitMeta` publishes pre-parsed crate metadata headers,
//! symbol tables, and immutable source slices once into a read-only
//! `GLOBAL_VAS` slab keyed by `(FNV-1a, SHA-256)`. N concurrent workers acquire
//! zero-copy [`SlabLease`] handles pointing directly at the same immutable
//! physical pages with zero duplication and zero deserialization.

use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

const SLAB_ENTRY_ALIGN: usize = 64;
const FNV1A_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV1A_PRIME: u64 = 0x0000_0100_0000_01b3;
const FIB_HASH_MULT: u64 = 0x9e37_79b9_7f4a_7c15;

/// Computes a fast 64-bit FNV-1a hash over `bytes`.
#[inline]
pub fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut hash = FNV1A_OFFSET_BASIS;
    for &b in bytes {
        hash ^= b as u64;
        hash = hash.wrapping_mul(FNV1A_PRIME);
    }
    hash
}

#[inline(always)]
fn sha256_compress(st: &mut [u32; 8], block: &[u8; 64]) {
    macro_rules! round {
        ($a:ident, $b:ident, $c:ident, $d:ident, $e:ident, $f:ident, $g:ident, $h:ident, $k:expr, $w:expr) => {{
            let kw = ($k as u32).wrapping_add($w);
            let hkw = $h.wrapping_add(kw);
            let s1 = $e.rotate_right(6) ^ $e.rotate_right(11) ^ $e.rotate_right(25);
            let ch = $g ^ ($e & ($f ^ $g));
            let t1 = hkw.wrapping_add(s1).wrapping_add(ch);
            let s0 = $a.rotate_right(2) ^ $a.rotate_right(13) ^ $a.rotate_right(22);
            let maj = ($a & ($b | $c)) | ($b & $c);
            let t2 = s0.wrapping_add(maj);
            $d = $d.wrapping_add(t1);
            $h = t1.wrapping_add(t2);
        }};
    }

    macro_rules! schedule {
        ($w:ident, $i:expr) => {{
            let w1 = $w[($i + 1) & 15];
            let s0 = w1.rotate_right(7) ^ w1.rotate_right(18) ^ (w1 >> 3);
            let w14 = $w[($i + 14) & 15];
            let s1 = w14.rotate_right(17) ^ w14.rotate_right(19) ^ (w14 >> 10);
            let val = $w[$i]
                .wrapping_add(s0)
                .wrapping_add($w[($i + 9) & 15])
                .wrapping_add(s1);
            $w[$i] = val;
            val
        }};
    }

    macro_rules! load_be {
        ($idx:expr) => {
            u32::from_be_bytes([
                block[$idx * 4],
                block[$idx * 4 + 1],
                block[$idx * 4 + 2],
                block[$idx * 4 + 3],
            ])
        };
    }

    let mut w = [
        load_be!(0),
        load_be!(1),
        load_be!(2),
        load_be!(3),
        load_be!(4),
        load_be!(5),
        load_be!(6),
        load_be!(7),
        load_be!(8),
        load_be!(9),
        load_be!(10),
        load_be!(11),
        load_be!(12),
        load_be!(13),
        load_be!(14),
        load_be!(15),
    ];

    let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *st;

    // Rounds 0..16
    round!(a, b, c, d, e, f, g, h, 0x428a_2f98, w[0]);
    round!(h, a, b, c, d, e, f, g, 0x7137_4491, w[1]);
    round!(g, h, a, b, c, d, e, f, 0xb5c0_fbcf, w[2]);
    round!(f, g, h, a, b, c, d, e, 0xe9b5_dba5, w[3]);
    round!(e, f, g, h, a, b, c, d, 0x3956_c25b, w[4]);
    round!(d, e, f, g, h, a, b, c, 0x59f1_11f1, w[5]);
    round!(c, d, e, f, g, h, a, b, 0x923f_82a4, w[6]);
    round!(b, c, d, e, f, g, h, a, 0xab1c_5ed5, w[7]);

    round!(a, b, c, d, e, f, g, h, 0xd807_aa98, w[8]);
    round!(h, a, b, c, d, e, f, g, 0x1283_5b01, w[9]);
    round!(g, h, a, b, c, d, e, f, 0x2431_85be, w[10]);
    round!(f, g, h, a, b, c, d, e, 0x550c_7dc3, w[11]);
    round!(e, f, g, h, a, b, c, d, 0x72be_5d74, w[12]);
    round!(d, e, f, g, h, a, b, c, 0x80de_b1fe, w[13]);
    round!(c, d, e, f, g, h, a, b, 0x9bdc_06a7, w[14]);
    round!(b, c, d, e, f, g, h, a, 0xc19b_f174, w[15]);

    // Rounds 16..64 (3 groups of 16, circular 16-word message schedule)
    const K16_64: [[u32; 16]; 3] = [
        [
            0xe49b_69c1, 0xefbe_4786, 0x0fc1_9dc6, 0x240c_a1cc, 0x2de9_2c6f, 0x4a74_84aa,
            0x5cb0_a9dc, 0x76f9_88da, 0x983e_5152, 0xa831_c66d, 0xb003_27c8, 0xbf59_7fc7,
            0xc6e0_0bf3, 0xd5a7_9147, 0x06ca_6351, 0x1429_2967,
        ],
        [
            0x27b7_0a85, 0x2e1b_2138, 0x4d2c_6dfc, 0x5338_0d13, 0x650a_7354, 0x766a_0abb,
            0x81c2_c92e, 0x9272_2c85, 0xa2bf_e8a1, 0xa81a_664b, 0xc24b_8b70, 0xc76c_51a3,
            0xd192_e819, 0xd699_0624, 0xf40e_3585, 0x106a_a070,
        ],
        [
            0x19a4_c116, 0x1e37_6c08, 0x2748_774c, 0x34b0_bcb5, 0x391c_0cb3, 0x4ed8_aa4a,
            0x5b9c_ca4f, 0x682e_6ff3, 0x748f_82ee, 0x78a5_636f, 0x84c8_7814, 0x8cc7_0208,
            0x90be_fffa, 0xa450_6ceb, 0xbef9_a3f7, 0xc671_78f2,
        ],
    ];

    for ks in &K16_64 {
        let w0 = schedule!(w, 0);
        round!(a, b, c, d, e, f, g, h, ks[0], w0);
        let w1 = schedule!(w, 1);
        round!(h, a, b, c, d, e, f, g, ks[1], w1);
        let w2 = schedule!(w, 2);
        round!(g, h, a, b, c, d, e, f, ks[2], w2);
        let w3 = schedule!(w, 3);
        round!(f, g, h, a, b, c, d, e, ks[3], w3);
        let w4 = schedule!(w, 4);
        round!(e, f, g, h, a, b, c, d, ks[4], w4);
        let w5 = schedule!(w, 5);
        round!(d, e, f, g, h, a, b, c, ks[5], w5);
        let w6 = schedule!(w, 6);
        round!(c, d, e, f, g, h, a, b, ks[6], w6);
        let w7 = schedule!(w, 7);
        round!(b, c, d, e, f, g, h, a, ks[7], w7);

        let w8 = schedule!(w, 8);
        round!(a, b, c, d, e, f, g, h, ks[8], w8);
        let w9 = schedule!(w, 9);
        round!(h, a, b, c, d, e, f, g, ks[9], w9);
        let w10 = schedule!(w, 10);
        round!(g, h, a, b, c, d, e, f, ks[10], w10);
        let w11 = schedule!(w, 11);
        round!(f, g, h, a, b, c, d, e, ks[11], w11);
        let w12 = schedule!(w, 12);
        round!(e, f, g, h, a, b, c, d, ks[12], w12);
        let w13 = schedule!(w, 13);
        round!(d, e, f, g, h, a, b, c, ks[13], w13);
        let w14 = schedule!(w, 14);
        round!(c, d, e, f, g, h, a, b, ks[14], w14);
        let w15 = schedule!(w, 15);
        round!(b, c, d, e, f, g, h, a, ks[15], w15);
    }

    st[0] = st[0].wrapping_add(a);
    st[1] = st[1].wrapping_add(b);
    st[2] = st[2].wrapping_add(c);
    st[3] = st[3].wrapping_add(d);
    st[4] = st[4].wrapping_add(e);
    st[5] = st[5].wrapping_add(f);
    st[6] = st[6].wrapping_add(g);
    st[7] = st[7].wrapping_add(h);
}

/// Pure `no_std` FIPS-180-4 SHA-256 digest (zero external crates).
pub fn sha256(data: &[u8]) -> [u8; 32] {
    let mut state: [u32; 8] = [
        0x6a09_e667,
        0xbb67_ae85,
        0x3c6e_f372,
        0xa54f_f53a,
        0x510e_527f,
        0x9b05_688c,
        0x1f83_d9ab,
        0x5be0_cd19,
    ];

    let mut chunks = data.chunks_exact(64);
    for chunk in &mut chunks {
        if let Ok(block) = <&[u8; 64]>::try_from(chunk) {
            sha256_compress(&mut state, block);
        }
    }

    let rem = chunks.remainder();
    let mut tail = [0u8; 64];
    tail[..rem.len()].copy_from_slice(rem);
    tail[rem.len()] = 0x80;

    let bit_len = (data.len() as u64).wrapping_mul(8);
    if rem.len() >= 56 {
        sha256_compress(&mut state, &tail);
        tail = [0u8; 64];
    }
    tail[56..64].copy_from_slice(&bit_len.to_be_bytes());
    sha256_compress(&mut state, &tail);

    let mut out = [0u8; 32];
    for (i, &word) in state.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

/// Content-addressed key combining fast FNV-1a and collision-resistant SHA-256.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ContentDigest {
    pub fnv1a: u64,
    pub sha256: [u8; 32],
}

impl ContentDigest {
    /// Computes the dual `(FNV-1a, SHA-256)` content digest for `bytes`.
    #[inline]
    pub fn compute(bytes: &[u8]) -> Self {
        Self {
            fnv1a: fnv1a_64(bytes),
            sha256: sha256(bytes),
        }
    }
}

/// Semantic kind of an immutable entry stored in [`SharedMetaSlab`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SlabKind {
    /// Pre-parsed crate metadata header.
    RmetaHeader,
    /// Pre-parsed exported symbol table.
    SymbolTable,
    /// Immutable source file slice.
    SourceSlice,
    /// Full `.rmeta` binary payload.
    CrateRmeta,
}

/// Pre-parsed crate metadata header stored alongside `.rmeta` payloads so
/// downstream workers skip header deserialization altogether.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParsedMetaHeader {
    pub crate_name: String,
    pub crate_hash: u64,
    pub symbol_count: u32,
    pub dep_count: u32,
    pub abi_version: u32,
}

/// Zero-copy read-only lease into [`SharedMetaSlab`].
///
/// Multiple workers concurrently hold `SlabLease` values pointing to the exact
/// same `(offset, len)` in `GLOBAL_VAS` with zero byte copies.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SlabLease {
    pub offset: usize,
    pub len: usize,
    pub digest: ContentDigest,
    /// Active lease refcount at the time this lease was acquired.
    pub refcount: u32,
    /// Read-only `GLOBAL_VAS` virtual address (`slab_base_vaddr + offset`).
    pub vaddr: u64,
    pub kind: SlabKind,
}

#[derive(Clone, Debug)]
struct SlabEntry {
    digest: ContentDigest,
    offset: usize,
    len: usize,
    kind: SlabKind,
    refcount: u32,
    header: Option<ParsedMetaHeader>,
}

#[derive(Clone, Debug)]
struct NameEntry {
    crate_name: String,
    kind: SlabKind,
    hash: u64,
    entry_idx: u32,
}

/// Exact zero-copy memory accounting for [`SharedMetaSlab`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SlabStats {
    /// Number of unique content-addressed entries resident in the slab.
    pub total_entries: usize,
    /// Sum of unique payload bytes stored once in the slab.
    pub unique_payload_bytes: usize,
    /// Total backing bytes in the aligned slab buffer (including alignment padding).
    pub total_slab_bytes: usize,
    /// Total number of leases issued (publications + worker acquisitions).
    pub total_acquisitions: u64,
    /// Number of duplicate `publish()` calls deduplicated by content digest.
    pub dedup_hits: u64,
    /// Currently active un-released worker leases.
    pub active_leases: u64,
    /// Bytes served directly via zero-copy `acquire()` (each avoids a POSIX per-process copy).
    pub reader_bytes_saved_zero_copy: u64,
    /// Bytes avoided via content-addressed deduplication on `publish()`.
    pub dedup_bytes_saved: u64,
    /// Total exact bytes saved vs. POSIX per-process copies (`reader + dedup`).
    pub bytes_saved_zero_copy: u64,
}

/// Content-addressed immutable read-only `GLOBAL_VAS` slab for `.rmeta` & sources.
#[derive(Debug)]
pub struct SharedMetaSlab {
    base_vaddr: u64,
    data: Vec<u8>,
    /// Append-only dense slab entries; indices remain permanently stable.
    entries: Vec<SlabEntry>,
    /// O(1) open-addressing hash table mapping `ContentDigest -> entry_idx + 1` (0 = empty).
    digest_buckets: Vec<u32>,
    /// Dense `(crate_name, kind) -> entry_idx` bindings.
    name_entries: Vec<NameEntry>,
    /// O(1) open-addressing hash table mapping `(crate_name, kind) -> name_idx + 1` (0 = empty).
    name_buckets: Vec<u32>,
    unique_payload_bytes: usize,
    total_acquisitions: u64,
    dedup_hits: u64,
    active_leases: u64,
    reader_bytes_saved_zero_copy: u64,
    dedup_bytes_saved: u64,
}

impl SharedMetaSlab {
    /// Creates an empty immutable slab anchored at `base_vaddr` in `GLOBAL_VAS`.
    pub fn new(base_vaddr: u64) -> Self {
        Self {
            base_vaddr,
            data: Vec::new(),
            entries: Vec::new(),
            digest_buckets: Vec::new(),
            name_entries: Vec::new(),
            name_buckets: Vec::new(),
            unique_payload_bytes: 0,
            total_acquisitions: 0,
            dedup_hits: 0,
            active_leases: 0,
            reader_bytes_saved_zero_copy: 0,
            dedup_bytes_saved: 0,
        }
    }

    /// Returns the slab's `GLOBAL_VAS` base virtual address.
    #[inline]
    pub fn base_vaddr(&self) -> u64 {
        self.base_vaddr
    }

    #[inline]
    fn find_digest_index(&self, digest: &ContentDigest) -> Option<usize> {
        let cap = self.digest_buckets.len();
        if cap == 0 {
            return None;
        }
        let mask = cap - 1;
        let mut slot = fib_slot(digest.fnv1a, mask);
        loop {
            let bucket = self.digest_buckets[slot];
            if bucket == 0 {
                return None;
            }
            let idx = (bucket - 1) as usize;
            let entry = &self.entries[idx];
            if entry.digest.fnv1a == digest.fnv1a && entry.digest.sha256 == digest.sha256 {
                return Some(idx);
            }
            slot = (slot + 1) & mask;
        }
    }

    fn insert_digest_index(&mut self, fnv1a: u64, entry_idx: usize) {
        if (self.entries.len()).saturating_mul(2) >= self.digest_buckets.len() {
            let new_cap = (self.digest_buckets.len() * 2).max(16);
            let mut new_buckets = vec![0u32; new_cap];
            let mask = new_cap - 1;
            for (idx, entry) in self.entries.iter().enumerate() {
                let mut slot = fib_slot(entry.digest.fnv1a, mask);
                while new_buckets[slot] != 0 {
                    slot = (slot + 1) & mask;
                }
                new_buckets[slot] = (idx as u32) + 1;
            }
            self.digest_buckets = new_buckets;
            return;
        }
        let mask = self.digest_buckets.len() - 1;
        let mut slot = fib_slot(fnv1a, mask);
        while self.digest_buckets[slot] != 0 {
            slot = (slot + 1) & mask;
        }
        self.digest_buckets[slot] = (entry_idx as u32) + 1;
    }

    #[inline]
    fn find_name_entry_idx(&self, crate_name: &str, kind: SlabKind) -> Option<u32> {
        let cap = self.name_buckets.len();
        if cap == 0 {
            return None;
        }
        let hash = hash_name_kind(crate_name, kind);
        let mask = cap - 1;
        let mut slot = fib_slot(hash, mask);
        loop {
            let bucket = self.name_buckets[slot];
            if bucket == 0 {
                return None;
            }
            let ne = &self.name_entries[(bucket - 1) as usize];
            if ne.hash == hash && ne.kind == kind && ne.crate_name == crate_name {
                return Some(ne.entry_idx);
            }
            slot = (slot + 1) & mask;
        }
    }

    fn upsert_name(&mut self, crate_name: &str, kind: SlabKind, entry_idx: u32) {
        let hash = hash_name_kind(crate_name, kind);
        let cap = self.name_buckets.len();
        if cap > 0 {
            let mask = cap - 1;
            let mut slot = fib_slot(hash, mask);
            loop {
                let bucket = self.name_buckets[slot];
                if bucket == 0 {
                    break;
                }
                let ne = &mut self.name_entries[(bucket - 1) as usize];
                if ne.hash == hash && ne.kind == kind && ne.crate_name == crate_name {
                    ne.entry_idx = entry_idx;
                    return;
                }
                slot = (slot + 1) & mask;
            }
        }

        let name_idx = self.name_entries.len();
        self.name_entries.push(NameEntry {
            crate_name: String::from(crate_name),
            kind,
            hash,
            entry_idx,
        });

        if self.name_entries.len().saturating_mul(2) >= self.name_buckets.len() {
            let new_cap = (self.name_buckets.len() * 2).max(16);
            let mut new_buckets = vec![0u32; new_cap];
            let mask = new_cap - 1;
            for (idx, ne) in self.name_entries.iter().enumerate() {
                let mut slot = fib_slot(ne.hash, mask);
                while new_buckets[slot] != 0 {
                    slot = (slot + 1) & mask;
                }
                new_buckets[slot] = (idx as u32) + 1;
            }
            self.name_buckets = new_buckets;
        } else {
            let mask = self.name_buckets.len() - 1;
            let mut slot = fib_slot(hash, mask);
            while self.name_buckets[slot] != 0 {
                slot = (slot + 1) & mask;
            }
            self.name_buckets[slot] = (name_idx as u32) + 1;
        }
    }

    /// Publishes an immutable payload into the content-addressed slab using a
    /// precomputed FNV-1a hash (avoiding a duplicate pass over `payload`).
    pub(crate) fn publish_indexed_with_fnv1a(
        &mut self,
        kind: SlabKind,
        payload: &[u8],
        fnv1a: u64,
        header: Option<ParsedMetaHeader>,
    ) -> (SlabLease, u32) {
        let digest = ContentDigest {
            fnv1a,
            sha256: sha256(payload),
        };
        self.publish_with_digest(kind, payload, digest, header)
    }

    /// Publishes an immutable payload into the content-addressed slab and returns
    /// `(lease, stable_entry_idx)` for O(1) internal pool indexing.
    #[inline]
    pub(crate) fn publish_indexed(
        &mut self,
        kind: SlabKind,
        payload: &[u8],
        header: Option<ParsedMetaHeader>,
    ) -> (SlabLease, u32) {
        let digest = ContentDigest::compute(payload);
        self.publish_with_digest(kind, payload, digest, header)
    }

    fn publish_with_digest(
        &mut self,
        kind: SlabKind,
        payload: &[u8],
        digest: ContentDigest,
        header: Option<ParsedMetaHeader>,
    ) -> (SlabLease, u32) {

        if let Some(idx) = self.find_digest_index(&digest) {
            let (offset, len, refcount, entry_kind) = {
                let entry = &mut self.entries[idx];
                entry.refcount = entry.refcount.saturating_add(1);
                if entry.header.is_none() {
                    entry.header = header.clone();
                }
                (entry.offset, entry.len, entry.refcount, entry.kind)
            };
            if let Some(ref h) = header {
                self.upsert_name(&h.crate_name, kind, idx as u32);
            }
            self.dedup_hits = self.dedup_hits.saturating_add(1);
            self.dedup_bytes_saved = self.dedup_bytes_saved.saturating_add(payload.len() as u64);
            self.total_acquisitions = self.total_acquisitions.saturating_add(1);
            self.active_leases = self.active_leases.saturating_add(1);
            return (
                SlabLease {
                    offset,
                    len,
                    digest,
                    refcount,
                    vaddr: self.base_vaddr.saturating_add(offset as u64),
                    kind: entry_kind,
                },
                idx as u32,
            );
        }

        // Align entry start to 64-byte cache line in GLOBAL_VAS.
        let aligned = align_up(self.data.len(), SLAB_ENTRY_ALIGN);
        let pad = aligned.saturating_sub(self.data.len());
        self.data.reserve(pad.saturating_add(payload.len()));
        if pad > 0 {
            self.data.resize(aligned, 0);
        }
        let offset = self.data.len();
        self.data.extend_from_slice(payload);

        let idx = self.entries.len();
        if let Some(ref h) = header {
            self.upsert_name(&h.crate_name, kind, idx as u32);
        }

        self.entries.push(SlabEntry {
            digest,
            offset,
            len: payload.len(),
            kind,
            refcount: 1,
            header,
        });
        self.insert_digest_index(digest.fnv1a, idx);

        self.unique_payload_bytes = self.unique_payload_bytes.saturating_add(payload.len());
        self.total_acquisitions = self.total_acquisitions.saturating_add(1);
        self.active_leases = self.active_leases.saturating_add(1);

        (
            SlabLease {
                offset,
                len: payload.len(),
                digest,
                refcount: 1,
                vaddr: self.base_vaddr.saturating_add(offset as u64),
                kind,
            },
            idx as u32,
        )
    }

    /// Publishes an immutable payload into the content-addressed slab.
    ///
    /// If identical content (matching both FNV-1a and SHA-256) is already
    /// resident, no bytes are copied; the existing entry's refcount is
    /// incremented and `dedup_bytes_saved` is credited with `payload.len()`.
    #[inline]
    pub fn publish(
        &mut self,
        kind: SlabKind,
        payload: &[u8],
        header: Option<ParsedMetaHeader>,
    ) -> SlabLease {
        self.publish_indexed(kind, payload, header).0
    }

    #[inline]
    pub(crate) fn acquire_by_index(&mut self, entry_idx: u32) -> Option<SlabLease> {
        let entry = self.entries.get_mut(entry_idx as usize)?;
        entry.refcount = entry.refcount.saturating_add(1);
        let offset = entry.offset;
        let len = entry.len;
        let digest = entry.digest;
        let refcount = entry.refcount;
        let kind = entry.kind;

        self.total_acquisitions = self.total_acquisitions.saturating_add(1);
        self.active_leases = self.active_leases.saturating_add(1);
        self.reader_bytes_saved_zero_copy = self
            .reader_bytes_saved_zero_copy
            .saturating_add(len as u64);

        Some(SlabLease {
            offset,
            len,
            digest,
            refcount,
            vaddr: self.base_vaddr.saturating_add(offset as u64),
            kind,
        })
    }

    #[inline]
    pub(crate) fn release_by_index(&mut self, entry_idx: u32) -> bool {
        let Some(entry) = self.entries.get_mut(entry_idx as usize) else {
            return false;
        };
        if entry.refcount == 0 {
            return false;
        }
        entry.refcount -= 1;
        self.active_leases = self.active_leases.saturating_sub(1);
        true
    }

    /// Acquires a zero-copy read-only [`SlabLease`] by [`ContentDigest`].
    ///
    /// Every worker acquisition avoids a POSIX per-process copy + deserialization
    /// of `len` bytes, credited directly to `bytes_saved_zero_copy`.
    #[inline]
    pub fn acquire(&mut self, digest: &ContentDigest) -> Option<SlabLease> {
        let idx = self.find_digest_index(digest)?;
        self.acquire_by_index(idx as u32)
    }

    /// Acquires a zero-copy read-only [`SlabLease`] by crate name and [`SlabKind`].
    #[inline]
    pub fn acquire_by_name(&mut self, crate_name: &str, kind: SlabKind) -> Option<SlabLease> {
        let entry_idx = self.find_name_entry_idx(crate_name, kind)?;
        self.acquire_by_index(entry_idx)
    }

    /// Releases a worker's [`SlabLease`], decrementing the entry's active refcount.
    ///
    /// The immutable bytes remain resident in `GLOBAL_VAS` for subsequent builds.
    #[inline]
    pub fn release(&mut self, lease: &SlabLease) -> bool {
        let Some(idx) = self.find_digest_index(&lease.digest) else {
            return false;
        };
        self.release_by_index(idx as u32)
    }

    /// Zero-copy read directly from the immutable `GLOBAL_VAS` slab.
    #[inline]
    pub fn read(&self, lease: &SlabLease) -> Option<&[u8]> {
        let idx = self.find_digest_index(&lease.digest)?;
        let entry = &self.entries[idx];
        if entry.offset != lease.offset || entry.len != lease.len {
            return None;
        }
        let end = entry.offset.checked_add(entry.len)?;
        self.data.get(entry.offset..end)
    }

    /// Returns the pre-parsed metadata header for `digest`, if attached.
    #[inline]
    pub fn header(&self, digest: &ContentDigest) -> Option<&ParsedMetaHeader> {
        let idx = self.find_digest_index(digest)?;
        self.entries[idx].header.as_ref()
    }

    /// Returns the current active lease refcount for `digest`.
    #[inline]
    pub fn refcount(&self, digest: &ContentDigest) -> u32 {
        self.find_digest_index(digest)
            .map_or(0, |idx| self.entries[idx].refcount)
    }

    /// Returns true if `digest` is resident in the slab.
    #[inline]
    pub fn contains(&self, digest: &ContentDigest) -> bool {
        self.find_digest_index(digest).is_some()
    }

    /// Returns exact zero-copy slab statistics.
    #[inline]
    pub fn stats(&self) -> SlabStats {
        SlabStats {
            total_entries: self.entries.len(),
            unique_payload_bytes: self.unique_payload_bytes,
            total_slab_bytes: self.data.len(),
            total_acquisitions: self.total_acquisitions,
            dedup_hits: self.dedup_hits,
            active_leases: self.active_leases,
            reader_bytes_saved_zero_copy: self.reader_bytes_saved_zero_copy,
            dedup_bytes_saved: self.dedup_bytes_saved,
            bytes_saved_zero_copy: self
                .reader_bytes_saved_zero_copy
                .saturating_add(self.dedup_bytes_saved),
        }
    }
}

#[inline]
const fn fib_slot(hash: u64, mask: usize) -> usize {
    ((hash.wrapping_mul(FIB_HASH_MULT)) >> 32) as usize & mask
}

#[inline]
fn hash_name_kind(crate_name: &str, kind: SlabKind) -> u64 {
    fnv1a_64(crate_name.as_bytes()) ^ ((kind as u64).wrapping_mul(FIB_HASH_MULT))
}

#[inline]
const fn align_up(value: usize, align: usize) -> usize {
    let mask = align - 1;
    match value.checked_add(mask) {
        Some(v) => v & !mask,
        None => value,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    #[test]
    fn sha256_matches_nist_vectors() {
        // SHA-256("")
        let empty = sha256(b"");
        let expected_empty: [u8; 32] = [
            0xe3, 0xb0, 0xc4, 0x42, 0x98, 0xfc, 0x1c, 0x14, 0x9a, 0xfb, 0xf4, 0xc8, 0x99, 0x6f,
            0xb9, 0x24, 0x27, 0xae, 0x41, 0xe4, 0x64, 0x9b, 0x93, 0x4c, 0xa4, 0x95, 0x99, 0x1b,
            0x78, 0x52, 0xb8, 0x55,
        ];
        assert_eq!(empty, expected_empty);

        // SHA-256("abc")
        let abc = sha256(b"abc");
        let expected_abc: [u8; 32] = [
            0xba, 0x78, 0x16, 0xbf, 0x8f, 0x01, 0xcf, 0xea, 0x41, 0x41, 0x40, 0xde, 0x5d, 0xae,
            0x22, 0x23, 0xb0, 0x03, 0x61, 0xa3, 0x96, 0x17, 0x7a, 0x9c, 0xb4, 0x10, 0xff, 0x61,
            0xf2, 0x00, 0x15, 0xad,
        ];
        assert_eq!(abc, expected_abc);
    }

    #[test]
    fn zero_copy_leases_across_n_workers_and_exact_savings() {
        let mut slab = SharedMetaSlab::new(0x0000_4000_0000_0000);
        let rmeta_bytes = vec![0x42u8; 16 * 1024]; // 16 KiB .rmeta
        let header = ParsedMetaHeader {
            crate_name: String::from("sex_core"),
            crate_hash: fnv1a_64(&rmeta_bytes),
            symbol_count: 1420,
            dep_count: 2,
            abi_version: 1,
        };

        let pub_lease = slab.publish(SlabKind::CrateRmeta, &rmeta_bytes, Some(header));
        assert_eq!(pub_lease.offset, 0);
        assert_eq!(pub_lease.len, 16 * 1024);
        assert_eq!(pub_lease.refcount, 1);
        assert_eq!(pub_lease.vaddr, 0x0000_4000_0000_0000);

        // 12 concurrent workers acquire zero-copy leases to the same .rmeta
        let mut leases = Vec::new();
        for i in 0..12u32 {
            let lease = slab
                .acquire_by_name("sex_core", SlabKind::CrateRmeta)
                .expect("lease exists");
            assert_eq!(lease.offset, pub_lease.offset);
            assert_eq!(lease.vaddr, pub_lease.vaddr);
            assert_eq!(lease.digest, pub_lease.digest);
            assert_eq!(lease.refcount, 2 + i);
            assert_eq!(slab.read(&lease).unwrap(), rmeta_bytes.as_slice());
            leases.push(lease);
        }

        // Duplicate publish deduplicates with zero extra bytes stored.
        let dup_lease = slab.publish(SlabKind::CrateRmeta, &rmeta_bytes, None);
        assert_eq!(dup_lease.offset, pub_lease.offset);
        assert_eq!(slab.stats().total_entries, 1);
        assert_eq!(slab.stats().unique_payload_bytes, 16 * 1024);
        assert_eq!(slab.stats().dedup_hits, 1);

        // Exact savings: 12 worker zero-copy acquisitions + 1 dedup publish = 13 * 16 KiB
        let stats = slab.stats();
        assert_eq!(stats.reader_bytes_saved_zero_copy, 12 * 16 * 1024);
        assert_eq!(stats.dedup_bytes_saved, 16 * 1024);
        assert_eq!(stats.bytes_saved_zero_copy, 13 * 16 * 1024);
        assert_eq!(stats.active_leases, 14);

        // Release all leases
        assert!(slab.release(&pub_lease));
        assert!(slab.release(&dup_lease));
        for l in &leases {
            assert!(slab.release(l));
        }
        assert_eq!(slab.refcount(&pub_lease.digest), 0);
        assert_eq!(slab.stats().active_leases, 0);
        // Immutable data stays resident for future incremental builds
        assert!(slab.contains(&pub_lease.digest));
    }
}
