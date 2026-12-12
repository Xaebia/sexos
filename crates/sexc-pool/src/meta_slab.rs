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

use alloc::collections::BTreeMap;
use alloc::string::String;
use alloc::vec::Vec;

const SLAB_ENTRY_ALIGN: usize = 64;
const FNV1A_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV1A_PRIME: u64 = 0x0000_0100_0000_01b3;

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

/// Pure `no_std` FIPS-180-4 SHA-256 digest (zero external crates).
pub fn sha256(data: &[u8]) -> [u8; 32] {
    const K: [u32; 64] = [
        0x428a_2f98, 0x7137_4491, 0xb5c0_fbcf, 0xe9b5_dba5, 0x3956_c25b, 0x59f1_11f1, 0x923f_82a4,
        0xab1c_5ed5, 0xd807_aa98, 0x1283_5b01, 0x2431_85be, 0x550c_7dc3, 0x72be_5d74, 0x80de_b1fe,
        0x9bdc_06a7, 0xc19b_f174, 0xe49b_69c1, 0xefbe_4786, 0x0fc1_9dc6, 0x240c_a1cc, 0x2de9_2c6f,
        0x4a74_84aa, 0x5cb0_a9dc, 0x76f9_88da, 0x983e_5152, 0xa831_c66d, 0xb003_27c8, 0xbf59_7fc7,
        0xc6e0_0bf3, 0xd5a7_9147, 0x06ca_6351, 0x1429_2967, 0x27b7_0a85, 0x2e1b_2138, 0x4d2c_6dfc,
        0x5338_0d13, 0x650a_7354, 0x766a_0abb, 0x81c2_c92e, 0x9272_2c85, 0xa2bf_e8a1, 0xa81a_664b,
        0xc24b_8b70, 0xc76c_51a3, 0xd192_e819, 0xd699_0624, 0xf40e_3585, 0x106a_a070, 0x19a4_c116,
        0x1e37_6c08, 0x2748_774c, 0x34b0_bcb5, 0x391c_0cb3, 0x4ed8_aa4a, 0x5b9c_ca4f, 0x682e_6ff3,
        0x748f_82ee, 0x78a5_636f, 0x84c8_7814, 0x8cc7_0208, 0x90be_fffa, 0xa450_6ceb, 0xbef9_a3f7,
        0xc671_78f2,
    ];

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

    let compress = |st: &mut [u32; 8], block: &[u8; 64]| {
        let mut w = [0u32; 64];
        for (i, chunk) in block.chunks_exact(4).enumerate() {
            w[i] = u32::from_be_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *st;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }

        st[0] = st[0].wrapping_add(a);
        st[1] = st[1].wrapping_add(b);
        st[2] = st[2].wrapping_add(c);
        st[3] = st[3].wrapping_add(d);
        st[4] = st[4].wrapping_add(e);
        st[5] = st[5].wrapping_add(f);
        st[6] = st[6].wrapping_add(g);
        st[7] = st[7].wrapping_add(h);
    };

    let mut chunks = data.chunks_exact(64);
    for chunk in &mut chunks {
        let mut block = [0u8; 64];
        block.copy_from_slice(chunk);
        compress(&mut state, &block);
    }

    let rem = chunks.remainder();
    let mut tail = [0u8; 64];
    tail[..rem.len()].copy_from_slice(rem);
    tail[rem.len()] = 0x80;

    let bit_len = (data.len() as u64).wrapping_mul(8);
    if rem.len() >= 56 {
        compress(&mut state, &tail);
        tail = [0u8; 64];
    }
    tail[56..64].copy_from_slice(&bit_len.to_be_bytes());
    compress(&mut state, &tail);

    let mut out = [0u8; 32];
    for (i, word) in state.iter().enumerate() {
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
    offset: usize,
    len: usize,
    kind: SlabKind,
    refcount: u32,
    header: Option<ParsedMetaHeader>,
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
    entries: BTreeMap<ContentDigest, SlabEntry>,
    by_name: BTreeMap<(String, SlabKind), ContentDigest>,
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
            entries: BTreeMap::new(),
            by_name: BTreeMap::new(),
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

    /// Publishes an immutable payload into the content-addressed slab.
    ///
    /// If identical content (matching both FNV-1a and SHA-256) is already
    /// resident, no bytes are copied; the existing entry's refcount is
    /// incremented and `dedup_bytes_saved` is credited with `payload.len()`.
    pub fn publish(
        &mut self,
        kind: SlabKind,
        payload: &[u8],
        header: Option<ParsedMetaHeader>,
    ) -> SlabLease {
        let digest = ContentDigest::compute(payload);

        if let Some(entry) = self.entries.get_mut(&digest) {
            entry.refcount = entry.refcount.saturating_add(1);
            if entry.header.is_none() {
                entry.header = header.clone();
            }
            if let Some(ref h) = header {
                self.by_name.insert((h.crate_name.clone(), kind), digest);
            }
            self.dedup_hits = self.dedup_hits.saturating_add(1);
            self.dedup_bytes_saved = self.dedup_bytes_saved.saturating_add(payload.len() as u64);
            self.total_acquisitions = self.total_acquisitions.saturating_add(1);
            self.active_leases = self.active_leases.saturating_add(1);
            return SlabLease {
                offset: entry.offset,
                len: entry.len,
                digest,
                refcount: entry.refcount,
                vaddr: self.base_vaddr.saturating_add(entry.offset as u64),
                kind: entry.kind,
            };
        }

        // Align entry start to 64-byte cache line in GLOBAL_VAS.
        let aligned = align_up(self.data.len(), SLAB_ENTRY_ALIGN);
        if aligned > self.data.len() {
            self.data.resize(aligned, 0);
        }
        let offset = self.data.len();
        self.data.extend_from_slice(payload);

        if let Some(ref h) = header {
            self.by_name.insert((h.crate_name.clone(), kind), digest);
        }

        let entry = SlabEntry {
            offset,
            len: payload.len(),
            kind,
            refcount: 1,
            header,
        };
        self.entries.insert(digest, entry);
        self.unique_payload_bytes = self.unique_payload_bytes.saturating_add(payload.len());
        self.total_acquisitions = self.total_acquisitions.saturating_add(1);
        self.active_leases = self.active_leases.saturating_add(1);

        SlabLease {
            offset,
            len: payload.len(),
            digest,
            refcount: 1,
            vaddr: self.base_vaddr.saturating_add(offset as u64),
            kind,
        }
    }

    /// Acquires a zero-copy read-only [`SlabLease`] by [`ContentDigest`].
    ///
    /// Every worker acquisition avoids a POSIX per-process copy + deserialization
    /// of `len` bytes, credited directly to `bytes_saved_zero_copy`.
    pub fn acquire(&mut self, digest: &ContentDigest) -> Option<SlabLease> {
        let entry = self.entries.get_mut(digest)?;
        entry.refcount = entry.refcount.saturating_add(1);
        self.total_acquisitions = self.total_acquisitions.saturating_add(1);
        self.active_leases = self.active_leases.saturating_add(1);
        self.reader_bytes_saved_zero_copy = self
            .reader_bytes_saved_zero_copy
            .saturating_add(entry.len as u64);

        Some(SlabLease {
            offset: entry.offset,
            len: entry.len,
            digest: *digest,
            refcount: entry.refcount,
            vaddr: self.base_vaddr.saturating_add(entry.offset as u64),
            kind: entry.kind,
        })
    }

    /// Acquires a zero-copy read-only [`SlabLease`] by crate name and [`SlabKind`].
    pub fn acquire_by_name(&mut self, crate_name: &str, kind: SlabKind) -> Option<SlabLease> {
        let digest = *self.by_name.get(&(String::from(crate_name), kind))?;
        self.acquire(&digest)
    }

    /// Releases a worker's [`SlabLease`], decrementing the entry's active refcount.
    ///
    /// The immutable bytes remain resident in `GLOBAL_VAS` for subsequent builds.
    pub fn release(&mut self, lease: &SlabLease) -> bool {
        let Some(entry) = self.entries.get_mut(&lease.digest) else {
            return false;
        };
        if entry.refcount == 0 {
            return false;
        }
        entry.refcount -= 1;
        self.active_leases = self.active_leases.saturating_sub(1);
        true
    }

    /// Zero-copy read directly from the immutable `GLOBAL_VAS` slab.
    pub fn read(&self, lease: &SlabLease) -> Option<&[u8]> {
        let entry = self.entries.get(&lease.digest)?;
        if entry.offset != lease.offset || entry.len != lease.len {
            return None;
        }
        self.data.get(entry.offset..entry.offset + entry.len)
    }

    /// Returns the pre-parsed metadata header for `digest`, if attached.
    pub fn header(&self, digest: &ContentDigest) -> Option<&ParsedMetaHeader> {
        self.entries.get(digest)?.header.as_ref()
    }

    /// Returns the current active lease refcount for `digest`.
    pub fn refcount(&self, digest: &ContentDigest) -> u32 {
        self.entries.get(digest).map_or(0, |e| e.refcount)
    }

    /// Returns true if `digest` is resident in the slab.
    pub fn contains(&self, digest: &ContentDigest) -> bool {
        self.entries.contains_key(digest)
    }

    /// Returns exact zero-copy slab statistics.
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
const fn align_up(value: usize, align: usize) -> usize {
    (value + (align - 1)) & !(align - 1)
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
