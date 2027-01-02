// SPDX-License-Identifier: GPL-3.0-only
//! Content-addressed Merkle build cache with `CoWReflink` / `Hardlink` / `DmaLend`
//! restore policies, LRU eviction, and hit-rate / saved-CPU-ms telemetry.
//!
//! Pure-Rust `#![no_std]` + `alloc`, `#![forbid(unsafe_code)]`, integer-only
//! FIPS 180-4 SHA-256.

use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::fmt;

use crate::dag::CompileStage;

// ============================================================================
// Pure-Rust FIPS 180-4 SHA-256 (no_std, forbid(unsafe_code))
// ============================================================================

const SHA256_H0: [u32; 8] = [
    0x6a09_e667,
    0xbb67_ae85,
    0x3c6e_f372,
    0xa54f_f53a,
    0x510e_527f,
    0x9b05_688c,
    0x1f83_d9ab,
    0x5be0_cd19,
];

const SHA256_K: [u32; 64] = [
    0x428a_2f98, 0x7137_4491, 0xb5c0_fbcf, 0xe9b5_dba5,
    0x3956_c25b, 0x59f1_11f1, 0x923f_82a4, 0xab1c_5ed5,
    0xd807_aa98, 0x1283_5b01, 0x2431_85be, 0x550c_7dc3,
    0x72be_5d74, 0x80de_b1fe, 0x9bdc_06a7, 0xc19b_f174,
    0xe49b_69c1, 0xefbe_4786, 0x0fc1_9dc6, 0x240c_a1cc,
    0x2de9_2c6f, 0x4a74_84aa, 0x5cb0_a9dc, 0x76f9_88da,
    0x983e_5152, 0xa831_c66d, 0xb003_27c8, 0xbf59_7fc7,
    0xc6e0_0bf3, 0xd5a7_9147, 0x06ca_6351, 0x1429_2967,
    0x27b7_0a85, 0x2e1b_2138, 0x4d2c_6dfc, 0x5338_0d13,
    0x650a_7354, 0x766a_0abb, 0x81c2_c92e, 0x9272_2c85,
    0xa2bf_e8a1, 0xa81a_664b, 0xc24b_8b70, 0xc76c_51a3,
    0xd192_e819, 0xd699_0624, 0xf40e_3585, 0x106a_a070,
    0x19a4_c116, 0x1e37_6c08, 0x2748_774c, 0x34b0_bcb5,
    0x391c_0cb3, 0x4ed8_aa4a, 0x5b9c_ca4f, 0x682e_6ff3,
    0x748f_82ee, 0x78a5_636f, 0x84c8_7814, 0x8cc7_0208,
    0x90be_fffa, 0xa450_6ceb, 0xbef9_a3f7, 0xc671_78f2,
];

/// Byte length of a FIPS 180-4 SHA-256 digest.
pub const SHA256_LEN_BYTES: usize = 32;

/// A 256-bit SHA-256 digest.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct Digest(pub [u8; 32]);

const HEX_ENCODE_LUT: [u8; 16] = *b"0123456789abcdef";

const HEX_DECODE_LUT: [u8; 256] = {
    let mut lut = [0xFFu8; 256];
    let mut i = 0usize;
    while i < 10 {
        lut[b'0' as usize + i] = i as u8;
        i += 1;
    }
    let mut j = 0usize;
    while j < 6 {
        lut[b'a' as usize + j] = (10 + j) as u8;
        lut[b'A' as usize + j] = (10 + j) as u8;
        j += 1;
    }
    lut
};

impl Digest {
    pub const ZERO: Self = Self([0u8; 32]);

    pub const fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }

    /// Formats the digest as 64 lowercase hexadecimal characters.
    pub fn to_hex(&self) -> String {
        let mut s = String::with_capacity(64);
        for &b in &self.0 {
            s.push(HEX_ENCODE_LUT[(b >> 4) as usize] as char);
            s.push(HEX_ENCODE_LUT[(b & 0x0f) as usize] as char);
        }
        s
    }

    /// Parses a 64-character hex string into a [`Digest`].
    pub fn from_hex(hex: &str) -> Option<Self> {
        let bytes = hex.as_bytes();
        if bytes.len() != 64 {
            return None;
        }
        let mut out = [0u8; 32];
        let mut bad = 0u8;
        for (dst, pair) in out.iter_mut().zip(bytes.chunks_exact(2)) {
            let hi = HEX_DECODE_LUT[pair[0] as usize];
            let lo = HEX_DECODE_LUT[pair[1] as usize];
            bad |= hi | lo;
            *dst = (hi << 4) | lo;
        }
        if (bad & 0xF0) != 0 {
            return None;
        }
        Some(Self(out))
    }
}

impl fmt::Debug for Digest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Digest({})", &self.to_hex()[..16])
    }
}

impl fmt::Display for Digest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.to_hex())
    }
}

/// Incremental FIPS 180-4 SHA-256 hasher.
#[derive(Clone, Debug)]
pub struct Sha256 {
    state: [u32; 8],
    buffer: [u8; 64],
    buffer_len: usize,
    total_len: u64,
}

impl Default for Sha256 {
    fn default() -> Self {
        Self::new()
    }
}

impl Sha256 {
    pub const fn new() -> Self {
        Self {
            state: SHA256_H0,
            buffer: [0u8; 64],
            buffer_len: 0,
            total_len: 0,
        }
    }

    pub fn update(&mut self, mut data: &[u8]) {
        self.total_len = self.total_len.wrapping_add(data.len() as u64);

        if self.buffer_len > 0 {
            let take = (64 - self.buffer_len).min(data.len());
            self.buffer[self.buffer_len..self.buffer_len + take].copy_from_slice(&data[..take]);
            self.buffer_len += take;
            data = &data[take..];
            if self.buffer_len == 64 {
                let block = self.buffer;
                self.compress(&block);
                self.buffer_len = 0;
            }
        }

        let mut chunks = data.chunks_exact(64);
        self.compress_chunks(&mut chunks);
        let rem = chunks.remainder();
        if !rem.is_empty() {
            self.buffer[..rem.len()].copy_from_slice(rem);
            self.buffer_len = rem.len();
        }
    }

    /// Updates the hasher with a length-prefixed byte slice (prevents ambiguity).
    #[inline]
    pub fn update_len_prefixed(&mut self, bytes: &[u8]) {
        self.update(&(bytes.len() as u64).to_le_bytes());
        self.update(bytes);
    }

    pub fn finalize(mut self) -> Digest {
        let bit_len = self.total_len.wrapping_mul(8);
        self.buffer[self.buffer_len] = 0x80;
        self.buffer_len += 1;

        if self.buffer_len > 56 {
            self.buffer[self.buffer_len..64].fill(0);
            let block = self.buffer;
            self.compress(&block);
            self.buffer_len = 0;
        }

        self.buffer[self.buffer_len..56].fill(0);
        self.buffer[56..64].copy_from_slice(&bit_len.to_be_bytes());
        let block = self.buffer;
        self.compress(&block);

        let mut out = [0u8; 32];
        for (i, word) in self.state.iter().enumerate() {
            out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
        }
        Digest(out)
    }

    #[inline]
    fn compress_chunks(&mut self, chunks: &mut core::slice::ChunksExact<'_, u8>) {
        let mut st = self.state;
        for chunk in chunks {
            if let Ok(block) = <&[u8; 64]>::try_from(chunk) {
                sha256_compress_state(&mut st, block);
            }
        }
        self.state = st;
    }

    #[inline]
    fn compress(&mut self, block: &[u8; 64]) {
        sha256_compress_state(&mut self.state, block);
    }
}

#[inline(always)]
fn sha256_compress_state(state: &mut [u32; 8], block: &[u8; 64]) {
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn round(
        a: u32,
        b: u32,
        c: u32,
        d: &mut u32,
        e: u32,
        f: u32,
        g: u32,
        h: &mut u32,
        k: u32,
        w: u32,
    ) {
        let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
        let ch = (e & f) ^ ((!e) & g);
        let temp1 = (*h)
            .wrapping_add(s1)
            .wrapping_add(ch)
            .wrapping_add(k)
            .wrapping_add(w);
        let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
        let maj = (a & b) ^ (a & c) ^ (b & c);
        *d = d.wrapping_add(temp1);
        *h = temp1.wrapping_add(s0.wrapping_add(maj));
    }

    #[inline(always)]
    fn expand(w: &mut [u32; 16], idx: usize) -> u32 {
        let w1 = w[(idx + 1) & 15];
        let w14 = w[(idx + 14) & 15];
        let s0 = w1.rotate_right(7) ^ w1.rotate_right(18) ^ (w1 >> 3);
        let s1 = w14.rotate_right(17) ^ w14.rotate_right(19) ^ (w14 >> 10);
        w[idx] = w[idx]
            .wrapping_add(s0)
            .wrapping_add(w[(idx + 9) & 15])
            .wrapping_add(s1);
        w[idx]
    }

    let mut w = [
        u32::from_be_bytes([block[0], block[1], block[2], block[3]]),
        u32::from_be_bytes([block[4], block[5], block[6], block[7]]),
        u32::from_be_bytes([block[8], block[9], block[10], block[11]]),
        u32::from_be_bytes([block[12], block[13], block[14], block[15]]),
        u32::from_be_bytes([block[16], block[17], block[18], block[19]]),
        u32::from_be_bytes([block[20], block[21], block[22], block[23]]),
        u32::from_be_bytes([block[24], block[25], block[26], block[27]]),
        u32::from_be_bytes([block[28], block[29], block[30], block[31]]),
        u32::from_be_bytes([block[32], block[33], block[34], block[35]]),
        u32::from_be_bytes([block[36], block[37], block[38], block[39]]),
        u32::from_be_bytes([block[40], block[41], block[42], block[43]]),
        u32::from_be_bytes([block[44], block[45], block[46], block[47]]),
        u32::from_be_bytes([block[48], block[49], block[50], block[51]]),
        u32::from_be_bytes([block[52], block[53], block[54], block[55]]),
        u32::from_be_bytes([block[56], block[57], block[58], block[59]]),
        u32::from_be_bytes([block[60], block[61], block[62], block[63]]),
    ];

    let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;

    // Rounds 0..16
    round(a, b, c, &mut d, e, f, g, &mut h, SHA256_K[0], w[0]);
    round(h, a, b, &mut c, d, e, f, &mut g, SHA256_K[1], w[1]);
    round(g, h, a, &mut b, c, d, e, &mut f, SHA256_K[2], w[2]);
    round(f, g, h, &mut a, b, c, d, &mut e, SHA256_K[3], w[3]);
    round(e, f, g, &mut h, a, b, c, &mut d, SHA256_K[4], w[4]);
    round(d, e, f, &mut g, h, a, b, &mut c, SHA256_K[5], w[5]);
    round(c, d, e, &mut f, g, h, a, &mut b, SHA256_K[6], w[6]);
    round(b, c, d, &mut e, f, g, h, &mut a, SHA256_K[7], w[7]);

    round(a, b, c, &mut d, e, f, g, &mut h, SHA256_K[8], w[8]);
    round(h, a, b, &mut c, d, e, f, &mut g, SHA256_K[9], w[9]);
    round(g, h, a, &mut b, c, d, e, &mut f, SHA256_K[10], w[10]);
    round(f, g, h, &mut a, b, c, d, &mut e, SHA256_K[11], w[11]);
    round(e, f, g, &mut h, a, b, c, &mut d, SHA256_K[12], w[12]);
    round(d, e, f, &mut g, h, a, b, &mut c, SHA256_K[13], w[13]);
    round(c, d, e, &mut f, g, h, a, &mut b, SHA256_K[14], w[14]);
    round(b, c, d, &mut e, f, g, h, &mut a, SHA256_K[15], w[15]);

    macro_rules! rounds16 {
        ($base:expr) => {{
            let w0 = expand(&mut w, 0);
            round(a, b, c, &mut d, e, f, g, &mut h, SHA256_K[$base], w0);
            let w1 = expand(&mut w, 1);
            round(h, a, b, &mut c, d, e, f, &mut g, SHA256_K[$base + 1], w1);
            let w2 = expand(&mut w, 2);
            round(g, h, a, &mut b, c, d, e, &mut f, SHA256_K[$base + 2], w2);
            let w3 = expand(&mut w, 3);
            round(f, g, h, &mut a, b, c, d, &mut e, SHA256_K[$base + 3], w3);
            let w4 = expand(&mut w, 4);
            round(e, f, g, &mut h, a, b, c, &mut d, SHA256_K[$base + 4], w4);
            let w5 = expand(&mut w, 5);
            round(d, e, f, &mut g, h, a, b, &mut c, SHA256_K[$base + 5], w5);
            let w6 = expand(&mut w, 6);
            round(c, d, e, &mut f, g, h, a, &mut b, SHA256_K[$base + 6], w6);
            let w7 = expand(&mut w, 7);
            round(b, c, d, &mut e, f, g, h, &mut a, SHA256_K[$base + 7], w7);

            let w8 = expand(&mut w, 8);
            round(a, b, c, &mut d, e, f, g, &mut h, SHA256_K[$base + 8], w8);
            let w9 = expand(&mut w, 9);
            round(h, a, b, &mut c, d, e, f, &mut g, SHA256_K[$base + 9], w9);
            let w10 = expand(&mut w, 10);
            round(g, h, a, &mut b, c, d, e, &mut f, SHA256_K[$base + 10], w10);
            let w11 = expand(&mut w, 11);
            round(f, g, h, &mut a, b, c, d, &mut e, SHA256_K[$base + 11], w11);
            let w12 = expand(&mut w, 12);
            round(e, f, g, &mut h, a, b, c, &mut d, SHA256_K[$base + 12], w12);
            let w13 = expand(&mut w, 13);
            round(d, e, f, &mut g, h, a, b, &mut c, SHA256_K[$base + 13], w13);
            let w14 = expand(&mut w, 14);
            round(c, d, e, &mut f, g, h, a, &mut b, SHA256_K[$base + 14], w14);
            let w15 = expand(&mut w, 15);
            round(b, c, d, &mut e, f, g, h, &mut a, SHA256_K[$base + 15], w15);
        }};
    }

    rounds16!(16);
    rounds16!(32);
    rounds16!(48);

    state[0] = state[0].wrapping_add(a);
    state[1] = state[1].wrapping_add(b);
    state[2] = state[2].wrapping_add(c);
    state[3] = state[3].wrapping_add(d);
    state[4] = state[4].wrapping_add(e);
    state[5] = state[5].wrapping_add(f);
    state[6] = state[6].wrapping_add(g);
    state[7] = state[7].wrapping_add(h);
}

/// One-shot SHA-256 helper.
pub fn sha256(data: &[u8]) -> Digest {
    let mut h = Sha256::new();
    h.update(data);
    h.finalize()
}

// ============================================================================
// Canonical Merkle Tree Hashing
// ============================================================================

const MERKLE_EMPTY_DOMAIN: &[u8] = b"SEXBUILD-MERKLE-EMPTY-V1\0";
const MERKLE_LEAF_DOMAIN: &[u8] = b"SEXBUILD-MERKLE-LEAF-V1\0";
const MERKLE_NODE_DOMAIN: &[u8] = b"SEXBUILD-MERKLE-NODE-V1\0";
const ARTIFACT_KEY_DOMAIN: &[u8] = b"SEXBUILD-ARTIFACT-KEY-V1\0";

/// A file entry in a source directory Merkle tree.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MerkleEntry {
    /// Canonical forward-slash relative path (e.g. `"src/lib.rs"`).
    pub path: String,
    /// SHA-256 digest of the file's raw contents.
    pub content_hash: Digest,
}

/// Fast fixed-size 2-block SHA-256 for internal Merkle nodes:
/// `MERKLE_NODE_DOMAIN` (24B) || `left` (32B) || `right` (32B) = 88 bytes (704 bits).
#[inline]
fn hash_merkle_node(left: &Digest, right: &Digest) -> Digest {
    let mut b0 = [0u8; 64];
    b0[..24].copy_from_slice(MERKLE_NODE_DOMAIN);
    b0[24..56].copy_from_slice(&left.0);
    b0[56..64].copy_from_slice(&right.0[..8]);

    let mut b1 = [0u8; 64];
    b1[..24].copy_from_slice(&right.0[8..32]);
    b1[24] = 0x80;
    b1[56..64].copy_from_slice(&(88u64 * 8).to_be_bytes());

    let mut h = Sha256::new();
    h.compress(&b0);
    h.compress(&b1);

    let mut out = [0u8; 32];
    for (i, word) in h.state.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
    }
    Digest(out)
}

#[inline]
fn hash_merkle_leaf(e: &MerkleEntry) -> Digest {
    let mut h = Sha256::new();
    h.update(MERKLE_LEAF_DOMAIN);
    h.update_len_prefixed(e.path.as_bytes());
    h.update(e.content_hash.as_bytes());
    h.finalize()
}

/// Computes the canonical balanced binary Merkle root over a set of file entries.
///
/// Entries are sorted deterministically by `(path, content_hash)` so filesystem
/// directory traversal order never affects the root hash.
pub fn compute_merkle_root(entries: &[MerkleEntry]) -> Digest {
    if entries.is_empty() {
        return sha256(MERKLE_EMPTY_DOMAIN);
    }

    let already_sorted = entries.windows(2).all(|w| {
        w[0].path
            .cmp(&w[1].path)
            .then_with(|| w[0].content_hash.cmp(&w[1].content_hash))
            != core::cmp::Ordering::Greater
    });

    let mut level: Vec<Digest> = if already_sorted {
        entries.iter().map(hash_merkle_leaf).collect()
    } else {
        let mut sorted: Vec<&MerkleEntry> = entries.iter().collect();
        sorted.sort_unstable_by(|a, b| {
            a.path
                .cmp(&b.path)
                .then_with(|| a.content_hash.cmp(&b.content_hash))
        });
        sorted.into_iter().map(hash_merkle_leaf).collect()
    };

    // In-place bottom-up tree reduction: zero intermediate Vec allocations.
    while level.len() > 1 {
        let pairs = level.len() / 2;
        for p in 0..pairs {
            level[p] = hash_merkle_node(&level[p * 2], &level[p * 2 + 1]);
        }
        if (level.len() & 1) != 0 {
            let last = level[level.len() - 1];
            level[pairs] = hash_merkle_node(&last, &last);
            level.truncate(pairs + 1);
        } else {
            level.truncate(pairs);
        }
    }

    level[0]
}

// ============================================================================
// Content-Addressed ArtifactKey & CoW Cache
// ============================================================================

/// Inputs used to derive a content-addressed [`ArtifactKey`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ArtifactKeyInputs<'a> {
    pub crate_name: &'a str,
    pub stage: CompileStage,
    pub source_merkle_root: Digest,
    pub toolchain: &'a str,
    pub target: &'a str,
    pub profile: &'a str,
    pub rustflags: &'a str,
    /// `(dep_name, dep_rmeta_digest)` pairs; sorted canonically during hashing.
    pub dep_rmeta_hashes: &'a [(&'a str, Digest)],
}

/// Content-addressed build artifact key (SHA-256 of all build inputs).
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ArtifactKey(pub Digest);

impl ArtifactKey {
    /// Computes the deterministic SHA-256 artifact key from source Merkle root,
    /// toolchain, target, profile, rustflags, compile stage, and sorted
    /// dependency `.rmeta` hashes.
    pub fn compute(inputs: &ArtifactKeyInputs<'_>) -> Self {
        let mut h = Sha256::new();
        h.update(ARTIFACT_KEY_DOMAIN);
        h.update_len_prefixed(inputs.crate_name.as_bytes());
        h.update_len_prefixed(inputs.stage.as_str().as_bytes());
        h.update(inputs.source_merkle_root.as_bytes());
        h.update_len_prefixed(inputs.toolchain.as_bytes());
        h.update_len_prefixed(inputs.target.as_bytes());
        h.update_len_prefixed(inputs.profile.as_bytes());
        h.update_len_prefixed(inputs.rustflags.as_bytes());

        let deps = inputs.dep_rmeta_hashes;
        h.update(&(deps.len() as u64).to_le_bytes());
        let already_sorted = deps.windows(2).all(|w| {
            w[0].0
                .cmp(w[1].0)
                .then_with(|| w[0].1.cmp(&w[1].1))
                != core::cmp::Ordering::Greater
        });
        if already_sorted {
            for &(name, digest) in deps {
                h.update_len_prefixed(name.as_bytes());
                h.update(digest.as_bytes());
            }
        } else {
            let mut sorted: Vec<(&str, Digest)> = deps.to_vec();
            sorted.sort_unstable_by(|a, b| a.0.cmp(b.0).then_with(|| a.1.cmp(&b.1)));
            for (name, digest) in sorted {
                h.update_len_prefixed(name.as_bytes());
                h.update(digest.as_bytes());
            }
        }

        Self(h.finalize())
    }

    pub const fn digest(&self) -> Digest {
        self.0
    }

    pub fn to_hex(&self) -> String {
        self.0.to_hex()
    }
}

impl fmt::Debug for ArtifactKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "ArtifactKey({})", &self.0.to_hex()[..16])
    }
}

impl fmt::Display for ArtifactKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// Artifact restoration strategy when materializing a cache hit into `target/`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RestoreMode {
    /// Zero-copy copy-on-write extent clone (`SEXFS2` reflink, APFS `clonefile`,
    /// or Linux `ioctl(FICLONE)`).
    CoWReflink,
    /// POSIX hardlink into `target/` for immutable `.rmeta`/`.rlib` artifacts.
    Hardlink,
    /// SexOS zero-copy PDX DMA-lend page-table handoff to `sexfiles`/`sex-hotswap`.
    DmaLend,
}

impl RestoreMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::CoWReflink => "cow-reflink",
            Self::Hardlink => "hardlink",
            Self::DmaLend => "dma-lend",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim() {
            "cow-reflink" | "CoWReflink" | "reflink" => Some(Self::CoWReflink),
            "hardlink" | "Hardlink" => Some(Self::Hardlink),
            "dma-lend" | "DmaLend" => Some(Self::DmaLend),
            _ => None,
        }
    }
}

impl fmt::Display for RestoreMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Eviction and restoration policy for [`BuildCache`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CachePolicy {
    /// Maximum total cached artifact bytes before LRU eviction triggers.
    pub max_bytes: u64,
    /// Maximum number of cached entries before LRU eviction triggers.
    pub max_entries: usize,
    /// Preferred zero-copy artifact restore mode.
    pub restore_mode: RestoreMode,
    /// Fall back to `Hardlink` if `CoWReflink` is unsupported on the host FS.
    pub allow_hardlink_fallback: bool,
}

impl Default for CachePolicy {
    fn default() -> Self {
        Self {
            max_bytes: 8 * 1024 * 1024 * 1024, // 8 GiB
            max_entries: 16_384,
            restore_mode: RestoreMode::CoWReflink,
            allow_hardlink_fallback: true,
        }
    }
}

/// Metadata stored for each cached build artifact.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CacheEntry {
    pub key: ArtifactKey,
    pub crate_name: String,
    pub stage: CompileStage,
    pub artifact_digest: Digest,
    pub size_bytes: u64,
    pub compile_cpu_ms: u64,
    pub last_access_tick: u64,
    pub hits: u64,
    pub restore_mode: RestoreMode,
}

/// Snapshot of cache performance and capacity telemetry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CacheTelemetry {
    pub lookups: u64,
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
    pub entries: usize,
    pub used_bytes: u64,
    pub max_bytes: u64,
    pub saved_cpu_ms: u64,
    pub restored_bytes: u64,
    pub restore_mode: RestoreMode,
}

impl CacheTelemetry {
    /// Hit rate in basis points (`0..=10_000`, where `10_000` = 100.00%).
    pub fn hit_rate_bps(&self) -> u64 {
        if self.lookups == 0 {
            0
        } else {
            self.hits.saturating_mul(10_000) / self.lookups
        }
    }

    /// Hit rate percentage (`0.0..=100.0`).
    pub fn hit_rate_pct(&self) -> f64 {
        if self.lookups == 0 {
            0.0
        } else {
            (self.hits as f64 * 100.0) / self.lookups as f64
        }
    }

    /// Serializes telemetry to a deterministic key=value manifest string.
    pub fn to_manifest_string(&self) -> String {
        format!(
            "lookups={}\nhits={}\nmisses={}\nevictions={}\nentries={}\nused_bytes={}\nmax_bytes={}\nsaved_cpu_ms={}\nrestored_bytes={}\nrestore_mode={}\n",
            self.lookups,
            self.hits,
            self.misses,
            self.evictions,
            self.entries,
            self.used_bytes,
            self.max_bytes,
            self.saved_cpu_ms,
            self.restored_bytes,
            self.restore_mode
        )
    }

    /// Parses telemetry from a key=value manifest string.
    pub fn from_manifest_string(text: &str) -> Option<Self> {
        let bytes = text.as_bytes();
        for (i, &b) in bytes.iter().enumerate() {
            if (b < 0x20 && b != b'\t' && b != b'\n' && b != b'\r')
                || b == 0x7F
                || (b == 0xC2 && bytes.get(i + 1).is_some_and(|&n| (0x80..=0x9F).contains(&n)))
            {
                return None;
            }
        }
        let mut t = Self {
            lookups: 0,
            hits: 0,
            misses: 0,
            evictions: 0,
            entries: 0,
            used_bytes: 0,
            max_bytes: CachePolicy::default().max_bytes,
            saved_cpu_ms: 0,
            restored_bytes: 0,
            restore_mode: RestoreMode::CoWReflink,
        };
        let mut saw_any = false;
        for line in text.lines() {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let (k, v) = line.split_once('=')?;
            saw_any = true;
            match k.trim() {
                "lookups" => t.lookups = v.trim().parse().ok()?,
                "hits" => t.hits = v.trim().parse().ok()?,
                "misses" => t.misses = v.trim().parse().ok()?,
                "evictions" => t.evictions = v.trim().parse().ok()?,
                "entries" => t.entries = v.trim().parse().ok()?,
                "used_bytes" => t.used_bytes = v.trim().parse().ok()?,
                "max_bytes" => t.max_bytes = v.trim().parse().ok()?,
                "saved_cpu_ms" => t.saved_cpu_ms = v.trim().parse().ok()?,
                "restored_bytes" => t.restored_bytes = v.trim().parse().ok()?,
                "restore_mode" => t.restore_mode = RestoreMode::parse(v)?,
                _ => {}
            }
        }
        if saw_any {
            Some(t)
        } else {
            None
        }
    }
}

const LRU_NIL: u32 = u32::MAX;
const TABLE_EMPTY: u32 = u32::MAX;
const INITIAL_TABLE_CAP: usize = 16;

#[derive(Clone, Debug)]
struct LruSlot {
    entry: CacheEntry,
    prev: u32,
    next: u32,
}

#[inline]
fn artifact_key_hash(key: &ArtifactKey) -> usize {
    let b = &key.0.0;
    let w0 = u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]);
    let w1 = u64::from_le_bytes([b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15]]);
    let w2 = u64::from_le_bytes([b[16], b[17], b[18], b[19], b[20], b[21], b[22], b[23]]);
    let w3 = u64::from_le_bytes([b[24], b[25], b[26], b[27], b[28], b[29], b[30], b[31]]);
    let mixed = w0 ^ w1.rotate_left(17) ^ w2.rotate_left(33) ^ w3.rotate_left(49);
    mixed.wrapping_mul(0x9E37_79B9_7F4A_7C15) as usize
}

/// In-memory content-addressed Merkle build cache index with O(1) hash lookup
/// and O(1) intrusive-arena LRU eviction.
#[derive(Clone, Debug)]
pub struct BuildCache {
    policy: CachePolicy,
    slots: Vec<Option<LruSlot>>,
    free_slots: Vec<u32>,
    table: Vec<u32>,
    len: usize,
    lru_head: u32,
    lru_tail: u32,
    used_bytes: u64,
    tick: u64,
    lookups: u64,
    hits: u64,
    misses: u64,
    evictions: u64,
    saved_cpu_ms: u64,
    restored_bytes: u64,
}

impl BuildCache {
    pub fn new(policy: CachePolicy) -> Self {
        Self {
            policy,
            slots: Vec::new(),
            free_slots: Vec::new(),
            table: vec![TABLE_EMPTY; INITIAL_TABLE_CAP],
            len: 0,
            lru_head: LRU_NIL,
            lru_tail: LRU_NIL,
            used_bytes: 0,
            tick: 0,
            lookups: 0,
            hits: 0,
            misses: 0,
            evictions: 0,
            saved_cpu_ms: 0,
            restored_bytes: 0,
        }
    }

    pub fn policy(&self) -> &CachePolicy {
        &self.policy
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn used_bytes(&self) -> u64 {
        self.used_bytes
    }

    #[inline]
    fn table_find(&self, key: &ArtifactKey) -> Option<(usize, u32)> {
        let mask = self.table.len() - 1;
        let mut pos = artifact_key_hash(key) & mask;
        loop {
            let slot_idx = self.table[pos];
            if slot_idx == TABLE_EMPTY {
                return None;
            }
            if let Some(ref slot) = self.slots[slot_idx as usize] {
                if slot.entry.key == *key {
                    return Some((pos, slot_idx));
                }
            }
            pos = (pos + 1) & mask;
        }
    }

    fn table_grow(&mut self) {
        let new_cap = self.table.len().saturating_mul(2).max(INITIAL_TABLE_CAP);
        let mask = new_cap - 1;
        let mut new_table = vec![TABLE_EMPTY; new_cap];
        for (idx, maybe_slot) in self.slots.iter().enumerate() {
            if let Some(ref slot) = maybe_slot {
                let mut pos = artifact_key_hash(&slot.entry.key) & mask;
                while new_table[pos] != TABLE_EMPTY {
                    pos = (pos + 1) & mask;
                }
                new_table[pos] = idx as u32;
            }
        }
        self.table = new_table;
    }

    #[inline]
    fn table_insert(&mut self, key: &ArtifactKey, slot_idx: u32) {
        if (self.len + 1).saturating_mul(2) > self.table.len() {
            self.table_grow();
        }
        let mask = self.table.len() - 1;
        let mut pos = artifact_key_hash(key) & mask;
        while self.table[pos] != TABLE_EMPTY {
            pos = (pos + 1) & mask;
        }
        self.table[pos] = slot_idx;
    }

    /// Backward-shift deletion keeps probe chains tombstone-free under infinite churn.
    #[inline]
    fn table_remove_at(&mut self, pos: usize) {
        let mask = self.table.len() - 1;
        let mut hole = pos;
        let mut cur = (hole + 1) & mask;
        loop {
            let slot_idx = self.table[cur];
            if slot_idx == TABLE_EMPTY {
                self.table[hole] = TABLE_EMPTY;
                break;
            }
            let natural = if let Some(ref slot) = self.slots[slot_idx as usize] {
                artifact_key_hash(&slot.entry.key) & mask
            } else {
                cur
            };
            let dist_cur = cur.wrapping_sub(natural) & mask;
            let dist_hole = hole.wrapping_sub(natural) & mask;
            if dist_hole < dist_cur {
                self.table[hole] = slot_idx;
                hole = cur;
            }
            cur = (cur + 1) & mask;
        }
    }

    #[inline]
    fn lru_unlink(&mut self, slot_idx: u32) {
        let (prev, next) = match self.slots[slot_idx as usize] {
            Some(ref s) => (s.prev, s.next),
            None => return,
        };
        if prev != LRU_NIL {
            if let Some(ref mut p) = self.slots[prev as usize] {
                p.next = next;
            }
        } else {
            self.lru_head = next;
        }
        if next != LRU_NIL {
            if let Some(ref mut n) = self.slots[next as usize] {
                n.prev = prev;
            }
        } else {
            self.lru_tail = prev;
        }
        if let Some(ref mut s) = self.slots[slot_idx as usize] {
            s.prev = LRU_NIL;
            s.next = LRU_NIL;
        }
    }

    #[inline]
    fn lru_push_tail(&mut self, slot_idx: u32) {
        let old_tail = self.lru_tail;
        if let Some(ref mut s) = self.slots[slot_idx as usize] {
            s.prev = old_tail;
            s.next = LRU_NIL;
        }
        if old_tail != LRU_NIL {
            if let Some(ref mut t) = self.slots[old_tail as usize] {
                t.next = slot_idx;
            }
        } else {
            self.lru_head = slot_idx;
        }
        self.lru_tail = slot_idx;
    }

    #[inline]
    fn lru_move_to_tail(&mut self, slot_idx: u32) {
        if slot_idx != self.lru_tail {
            self.lru_unlink(slot_idx);
            self.lru_push_tail(slot_idx);
        }
    }

    fn remove_slot(&mut self, table_pos: usize, slot_idx: u32) -> Option<CacheEntry> {
        self.table_remove_at(table_pos);
        self.lru_unlink(slot_idx);
        let removed = self.slots[slot_idx as usize].take();
        if removed.is_some() {
            self.len -= 1;
            self.free_slots.push(slot_idx);
        }
        removed.map(|s| s.entry)
    }

    /// Looks up an artifact by its content-addressed [`ArtifactKey`], updating
    /// LRU recency and hit/saved-CPU telemetry in O(1) time.
    pub fn lookup(&mut self, key: &ArtifactKey) -> Option<&CacheEntry> {
        self.lookups = self.lookups.saturating_add(1);
        self.tick = self.tick.saturating_add(1);
        let tick = self.tick;

        if let Some((_pos, slot_idx)) = self.table_find(key) {
            self.lru_move_to_tail(slot_idx);
            let slot = self.slots[slot_idx as usize].as_mut()?;
            slot.entry.last_access_tick = tick;
            slot.entry.hits = slot.entry.hits.saturating_add(1);
            self.hits = self.hits.saturating_add(1);
            self.saved_cpu_ms = self.saved_cpu_ms.saturating_add(slot.entry.compile_cpu_ms);
            self.restored_bytes = self.restored_bytes.saturating_add(slot.entry.size_bytes);
            Some(&slot.entry)
        } else {
            self.misses = self.misses.saturating_add(1);
            None
        }
    }

    /// Inserts or replaces a cached artifact, evicting least-recently-used
    /// entries in O(1) per eviction until both `max_bytes` and `max_entries`
    /// are respected.
    ///
    /// Returns the list of evicted [`ArtifactKey`]s in eviction order.
    pub fn insert(
        &mut self,
        key: ArtifactKey,
        crate_name: impl Into<String>,
        stage: CompileStage,
        artifact_digest: Digest,
        size_bytes: u64,
        compile_cpu_ms: u64,
    ) -> Vec<ArtifactKey> {
        self.tick = self.tick.saturating_add(1);

        // If replacing an existing key, subtract its old byte count first.
        if let Some((pos, slot_idx)) = self.table_find(&key) {
            if let Some(old) = self.remove_slot(pos, slot_idx) {
                self.used_bytes = self.used_bytes.saturating_sub(old.size_bytes);
            }
        }

        let mut evicted = Vec::new();

        // Single artifact larger than the entire cache budget: do not store.
        if size_bytes > self.policy.max_bytes || self.policy.max_entries == 0 {
            return evicted;
        }

        while self.len > 0
            && (self.used_bytes.saturating_add(size_bytes) > self.policy.max_bytes
                || self.len >= self.policy.max_entries)
        {
            let victim_slot = self.lru_head;
            if victim_slot == LRU_NIL {
                break;
            }
            let victim_key = match self.slots[victim_slot as usize] {
                Some(ref s) => s.entry.key,
                None => break,
            };
            if let Some((table_pos, _)) = self.table_find(&victim_key) {
                if let Some(victim) = self.remove_slot(table_pos, victim_slot) {
                    self.used_bytes = self.used_bytes.saturating_sub(victim.size_bytes);
                    self.evictions = self.evictions.saturating_add(1);
                    evicted.push(victim_key);
                }
            } else {
                break;
            }
        }

        let entry = CacheEntry {
            key,
            crate_name: crate_name.into(),
            stage,
            artifact_digest,
            size_bytes,
            compile_cpu_ms,
            last_access_tick: self.tick,
            hits: 0,
            restore_mode: self.policy.restore_mode,
        };
        let slot_node = LruSlot {
            entry,
            prev: LRU_NIL,
            next: LRU_NIL,
        };
        let slot_idx = if let Some(free_idx) = self.free_slots.pop() {
            self.slots[free_idx as usize] = Some(slot_node);
            free_idx
        } else {
            let idx = self.slots.len() as u32;
            self.slots.push(Some(slot_node));
            idx
        };

        self.len += 1;
        self.used_bytes = self.used_bytes.saturating_add(size_bytes);
        self.table_insert(&key, slot_idx);
        self.lru_push_tail(slot_idx);
        evicted
    }

    /// Returns a snapshot of cache hit-rate, eviction, and saved-CPU telemetry.
    pub fn telemetry(&self) -> CacheTelemetry {
        CacheTelemetry {
            lookups: self.lookups,
            hits: self.hits,
            misses: self.misses,
            evictions: self.evictions,
            entries: self.len,
            used_bytes: self.used_bytes,
            max_bytes: self.policy.max_bytes,
            saved_cpu_ms: self.saved_cpu_ms,
            restored_bytes: self.restored_bytes,
            restore_mode: self.policy.restore_mode,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    #[test]
    fn sha256_matches_nist_vectors() {
        assert_eq!(
            sha256(b"").to_hex(),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256(b"abc").to_hex(),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            sha256(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq").to_hex(),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
    }

    #[test]
    fn merkle_root_is_order_independent_and_change_sensitive() {
        let e1 = MerkleEntry {
            path: "src/lib.rs".to_string(),
            content_hash: sha256(b"pub fn a() {}"),
        };
        let e2 = MerkleEntry {
            path: "src/dag.rs".to_string(),
            content_hash: sha256(b"pub struct BuildGraph;"),
        };
        let e3 = MerkleEntry {
            path: "Cargo.toml".to_string(),
            content_hash: sha256(b"[package]\nname = \"sex-build\""),
        };

        let root_a = compute_merkle_root(&[e1.clone(), e2.clone(), e3.clone()]);
        let root_b = compute_merkle_root(&[e3.clone(), e1.clone(), e2.clone()]);
        assert_eq!(root_a, root_b);

        let e2_mod = MerkleEntry {
            path: "src/dag.rs".to_string(),
            content_hash: sha256(b"pub struct BuildGraph { pub n: usize }"),
        };
        let root_c = compute_merkle_root(&[e1, e2_mod, e3]);
        assert_ne!(root_a, root_c);
    }

    #[test]
    fn artifact_key_changes_with_dep_rmeta_and_profile() {
        let src = sha256(b"source-tree");
        let dep_a = sha256(b"rmeta-a-v1");
        let dep_b = sha256(b"rmeta-b-v1");

        let k1 = ArtifactKey::compute(&ArtifactKeyInputs {
            crate_name: "sex-3d",
            stage: CompileStage::Codegen,
            source_merkle_root: src,
            toolchain: "rustc-1.99.0-nightly",
            target: "x86_64-sex-app",
            profile: "lean-fast",
            rustflags: "",
            dep_rmeta_hashes: &[("sex-gl", dep_a), ("sex-app", dep_b)],
        });
        // Order of dep_rmeta_hashes does not change key.
        let k2 = ArtifactKey::compute(&ArtifactKeyInputs {
            crate_name: "sex-3d",
            stage: CompileStage::Codegen,
            source_merkle_root: src,
            toolchain: "rustc-1.99.0-nightly",
            target: "x86_64-sex-app",
            profile: "lean-fast",
            rustflags: "",
            dep_rmeta_hashes: &[("sex-app", dep_b), ("sex-gl", dep_a)],
        });
        assert_eq!(k1, k2);

        // Changing profile or dep .rmeta invalidates key.
        let k3 = ArtifactKey::compute(&ArtifactKeyInputs {
            crate_name: "sex-3d",
            stage: CompileStage::Codegen,
            source_merkle_root: src,
            toolchain: "rustc-1.99.0-nightly",
            target: "x86_64-sex-app",
            profile: "release",
            rustflags: "",
            dep_rmeta_hashes: &[("sex-gl", dep_a), ("sex-app", dep_b)],
        });
        assert_ne!(k1, k3);
    }

    #[test]
    fn lru_eviction_and_telemetry_work_correctly() {
        let policy = CachePolicy {
            max_bytes: 1000,
            max_entries: 4,
            restore_mode: RestoreMode::CoWReflink,
            allow_hardlink_fallback: true,
        };
        let mut cache = BuildCache::new(policy);

        let k1 = ArtifactKey(sha256(b"k1"));
        let k2 = ArtifactKey(sha256(b"k2"));
        let k3 = ArtifactKey(sha256(b"k3"));

        assert!(cache.insert(k1, "a", CompileStage::Metadata, sha256(b"a"), 400, 500).is_empty());
        assert!(cache.insert(k2, "b", CompileStage::Codegen, sha256(b"b"), 400, 1200).is_empty());

        // Touch k1 so k2 becomes the LRU victim.
        assert!(cache.lookup(&k1).is_some());
        assert!(cache.lookup(&k3).is_none()); // miss

        // Insert k3 (400 bytes): total would be 1200 > 1000 -> must evict k2!
        let evicted = cache.insert(k3, "c", CompileStage::Link, sha256(b"c"), 400, 800);
        assert_eq!(evicted, vec![k2]);
        assert_eq!(cache.used_bytes(), 800);
        assert!(cache.lookup(&k1).is_some());
        assert!(cache.lookup(&k2).is_none());

        let tel = cache.telemetry();
        assert_eq!(tel.lookups, 4);
        assert_eq!(tel.hits, 2);
        assert_eq!(tel.misses, 2);
        assert_eq!(tel.hit_rate_bps(), 5000);
        assert_eq!(tel.evictions, 1);
        assert_eq!(tel.saved_cpu_ms, 1000);
        assert_eq!(tel.restored_bytes, 800);

        // Manifest round-trip.
        let text = tel.to_manifest_string();
        let parsed = CacheTelemetry::from_manifest_string(&text).unwrap();
        assert_eq!(parsed, tel);
    }
}
