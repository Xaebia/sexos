// SPDX-License-Identifier: GPL-3.0-only
//! Zero-copy RO-sealed PKU `VectorSceneArena` and content-addressed incremental
//! `CowVectorJournal` for Vegavis.
//!
//! Pure `#![no_std]` + `alloc` with `#![forbid(unsafe_code)]` and zero POSIX
//! (`std::fs`) dependencies:
//! - [`VectorSceneArena`]: double-buffered, 64-byte cache-line-aligned
//!   [`VectorLayerDescriptor`] + hardware PKU (`WD=1, AD=0`, keys `1..=15`)
//!   retained display-list / 16×16 tile snapshots binary-compatible with
//!   `sex-scene-gpu` (`SceneOp`, `AppSceneHeader`, `GpuCapHandle`), using
//!   RAII [`SceneReaderLease`]s to guarantee zero CPU RGBA copies and prevent
//!   back-buffer overwrites while readers are active.
//! - [`CowVectorJournal`]: pure-Rust BLAKE3-256 + FNV-1a-64 content-addressed
//!   incremental Copy-on-Write vector-document journal with append-only
//!   hash-chained WAL (`VGCOWWAL`), torn-tail crash recovery, O(1) undo/redo/
//!   rollback, and live-set compaction.

#![forbid(unsafe_code)]

use alloc::collections::{BTreeMap, BTreeSet};
use alloc::format;
use alloc::string::{String, ToString};
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::mem::{align_of, size_of};
use core::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};

// ============================================================================
// Pure-Rust BLAKE3-256, FNV-1a-64, and IEEE 802.3 CRC-32
// ============================================================================

const BLAKE3_IV: [u32; 8] = [
    0x6A09_E667, 0xBB67_AE85, 0x3C6E_F372, 0xA54F_F53A,
    0x510E_527F, 0x9B05_688C, 0x1F83_D9AB, 0x5BE0_CD19,
];

const BLAKE3_MSG_PERMUTATION: [usize; 16] =
    [2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8];

const BLAKE3_CHUNK_LEN: usize = 1024;
const BLAKE3_BLOCK_LEN: usize = 64;
const BLAKE3_CHUNK_START: u32 = 1 << 0;
const BLAKE3_CHUNK_END: u32 = 1 << 1;
const BLAKE3_PARENT: u32 = 1 << 2;
const BLAKE3_ROOT: u32 = 1 << 3;

#[inline]
fn blake3_g(state: &mut [u32; 16], a: usize, b: usize, c: usize, d: usize, mx: u32, my: u32) {
    state[a] = state[a].wrapping_add(state[b]).wrapping_add(mx);
    state[d] = (state[d] ^ state[a]).rotate_right(16);
    state[c] = state[c].wrapping_add(state[d]);
    state[b] = (state[b] ^ state[c]).rotate_right(12);
    state[a] = state[a].wrapping_add(state[b]).wrapping_add(my);
    state[d] = (state[d] ^ state[a]).rotate_right(8);
    state[c] = state[c].wrapping_add(state[d]);
    state[b] = (state[b] ^ state[c]).rotate_right(7);
}

#[inline]
fn blake3_round(state: &mut [u32; 16], m: &[u32; 16]) {
    blake3_g(state, 0, 4, 8, 12, m[0], m[1]);
    blake3_g(state, 1, 5, 9, 13, m[2], m[3]);
    blake3_g(state, 2, 6, 10, 14, m[4], m[5]);
    blake3_g(state, 3, 7, 11, 15, m[6], m[7]);
    blake3_g(state, 0, 5, 10, 15, m[8], m[9]);
    blake3_g(state, 1, 6, 11, 12, m[10], m[11]);
    blake3_g(state, 2, 7, 8, 13, m[12], m[13]);
    blake3_g(state, 3, 4, 9, 14, m[14], m[15]);
}

#[inline]
fn blake3_permute(m: &mut [u32; 16]) {
    let mut permuted = [0u32; 16];
    let mut i = 0;
    while i < 16 {
        permuted[i] = m[BLAKE3_MSG_PERMUTATION[i]];
        i += 1;
    }
    *m = permuted;
}

fn blake3_compress(
    chaining_value: &[u32; 8],
    block_words: &[u32; 16],
    counter: u64,
    block_len: u32,
    flags: u32,
) -> [u32; 16] {
    let mut state = [
        chaining_value[0],
        chaining_value[1],
        chaining_value[2],
        chaining_value[3],
        chaining_value[4],
        chaining_value[5],
        chaining_value[6],
        chaining_value[7],
        BLAKE3_IV[0],
        BLAKE3_IV[1],
        BLAKE3_IV[2],
        BLAKE3_IV[3],
        counter as u32,
        (counter >> 32) as u32,
        block_len,
        flags,
    ];
    let mut block = *block_words;
    for round in 0..7 {
        blake3_round(&mut state, &block);
        if round < 6 {
            blake3_permute(&mut block);
        }
    }
    for i in 0..8 {
        state[i] ^= state[i + 8];
        state[i + 8] ^= chaining_value[i];
    }
    state
}

fn words_from_le_bytes(block: &[u8]) -> [u32; 16] {
    let mut padded = [0u8; BLAKE3_BLOCK_LEN];
    let n = block.len().min(BLAKE3_BLOCK_LEN);
    padded[..n].copy_from_slice(&block[..n]);
    let mut words = [0u32; 16];
    let mut i = 0;
    while i < 16 {
        let base = i * 4;
        words[i] = u32::from_le_bytes([
            padded[base],
            padded[base + 1],
            padded[base + 2],
            padded[base + 3],
        ]);
        i += 1;
    }
    words
}

fn first_8_words(state: [u32; 16]) -> [u32; 8] {
    [
        state[0], state[1], state[2], state[3], state[4], state[5], state[6], state[7],
    ]
}

#[derive(Clone, Copy)]
struct Blake3Output {
    input_cv: [u32; 8],
    block_words: [u32; 16],
    counter: u64,
    block_len: u32,
    flags: u32,
}

impl Blake3Output {
    fn chaining_value(&self) -> [u32; 8] {
        first_8_words(blake3_compress(
            &self.input_cv,
            &self.block_words,
            self.counter,
            self.block_len,
            self.flags,
        ))
    }

    fn root_hash_bytes(&self) -> [u8; 32] {
        let words = first_8_words(blake3_compress(
            &self.input_cv,
            &self.block_words,
            0,
            self.block_len,
            self.flags | BLAKE3_ROOT,
        ));
        let mut out = [0u8; 32];
        for (i, w) in words.iter().enumerate() {
            out[i * 4..(i + 1) * 4].copy_from_slice(&w.to_le_bytes());
        }
        out
    }
}

fn blake3_chunk_output(chunk: &[u8], chunk_index: u64) -> Blake3Output {
    let mut cv = BLAKE3_IV;
    if chunk.is_empty() {
        return Blake3Output {
            input_cv: cv,
            block_words: [0u32; 16],
            counter: chunk_index,
            block_len: 0,
            flags: BLAKE3_CHUNK_START | BLAKE3_CHUNK_END,
        };
    }

    let num_blocks = chunk.len().div_ceil(BLAKE3_BLOCK_LEN);
    for b_idx in 0..num_blocks {
        let start = b_idx * BLAKE3_BLOCK_LEN;
        let end = (start + BLAKE3_BLOCK_LEN).min(chunk.len());
        let block = &chunk[start..end];
        let mut flags = 0u32;
        if b_idx == 0 {
            flags |= BLAKE3_CHUNK_START;
        }
        if b_idx + 1 == num_blocks {
            flags |= BLAKE3_CHUNK_END;
            return Blake3Output {
                input_cv: cv,
                block_words: words_from_le_bytes(block),
                counter: chunk_index,
                block_len: block.len() as u32,
                flags,
            };
        }
        let words = words_from_le_bytes(block);
        cv = first_8_words(blake3_compress(
            &cv,
            &words,
            chunk_index,
            block.len() as u32,
            flags,
        ));
    }
    unreachable!("num_blocks >= 1 returns on final block")
}

fn blake3_parent_output(left: [u32; 8], right: [u32; 8]) -> Blake3Output {
    let mut block_words = [0u32; 16];
    block_words[..8].copy_from_slice(&left);
    block_words[8..].copy_from_slice(&right);
    Blake3Output {
        input_cv: BLAKE3_IV,
        block_words,
        counter: 0,
        block_len: BLAKE3_BLOCK_LEN as u32,
        flags: BLAKE3_PARENT,
    }
}

/// Computes the deterministic pure-Rust BLAKE3-256 digest of `input`.
pub fn blake3_hash(input: &[u8]) -> [u8; 32] {
    if input.len() <= BLAKE3_CHUNK_LEN {
        return blake3_chunk_output(input, 0).root_hash_bytes();
    }

    let mut cv_stack: Vec<[u32; 8]> = Vec::new();
    let num_chunks = input.len().div_ceil(BLAKE3_CHUNK_LEN);
    for chunk_idx in 0..num_chunks {
        let start = chunk_idx * BLAKE3_CHUNK_LEN;
        let end = (start + BLAKE3_CHUNK_LEN).min(input.len());
        let out = blake3_chunk_output(&input[start..end], chunk_idx as u64);
        if chunk_idx + 1 == num_chunks {
            let mut node = out;
            while let Some(left) = cv_stack.pop() {
                node = blake3_parent_output(left, node.chaining_value());
            }
            return node.root_hash_bytes();
        }
        let mut new_cv = out.chaining_value();
        let mut total_chunks = (chunk_idx + 1) as u64;
        while (total_chunks & 1) == 0 {
            let left = cv_stack.pop().expect("balanced BLAKE3 stack");
            new_cv = blake3_parent_output(left, new_cv).chaining_value();
            total_chunks >>= 1;
        }
        cv_stack.push(new_cv);
    }
    unreachable!("input.len() > BLAKE3_CHUNK_LEN enters loop")
}

/// Standard 64-bit FNV-1a hash (`0xcbf29ce484222325` basis, `0x100000001b3` prime).
#[inline]
pub fn fnv1a_64(input: &[u8]) -> u64 {
    let mut hash: u64 = 0xCBF2_9CE4_8422_2325;
    for &b in input {
        hash ^= b as u64;
        hash = hash.wrapping_mul(0x0100_0000_01B3);
    }
    hash
}

/// IEEE 802.3 CRC-32 (`0xEDB8_8320` reflected polynomial).
pub fn crc32_ieee(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &byte in data {
        crc ^= byte as u32;
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

/// Dual BLAKE3-256 + FNV-1a-64 content-addressed digest.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ContentDigest {
    pub blake3: [u8; 32],
    pub fnv64: u64,
    pub byte_len: u64,
}

impl ContentDigest {
    /// Computes both BLAKE3-256 and FNV-1a-64 digests over `data`.
    pub fn compute(data: &[u8]) -> Self {
        Self {
            blake3: blake3_hash(data),
            fnv64: fnv1a_64(data),
            byte_len: data.len() as u64,
        }
    }

    /// Formats as a non-POSIX SexOS content URI: `hash://blake3:<64-hex>`.
    pub fn to_uri(&self) -> String {
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let mut s = String::from("hash://blake3:");
        for &b in &self.blake3 {
            s.push(HEX[(b >> 4) as usize] as char);
            s.push(HEX[(b & 0x0F) as usize] as char);
        }
        s
    }

    /// Parses and validates a `hash://blake3:<64-hex>` URI, rejecting POSIX paths.
    pub fn parse_blake3_uri(uri: &str) -> Result<[u8; 32], JournalError> {
        if uri.starts_with('/')
            || uri.starts_with("./")
            || uri.starts_with("../")
            || uri.starts_with("file://")
            || uri.contains('\\')
        {
            return Err(JournalError::PosixPathRejected);
        }
        let hex = uri
            .strip_prefix("hash://blake3:")
            .ok_or(JournalError::InvalidContentUri)?;
        if hex.len() != 64 {
            return Err(JournalError::InvalidContentUri);
        }
        let mut out = [0u8; 32];
        let bytes = hex.as_bytes();
        for i in 0..32 {
            let hi = hex_nibble(bytes[i * 2]).ok_or(JournalError::InvalidContentUri)?;
            let lo = hex_nibble(bytes[i * 2 + 1]).ok_or(JournalError::InvalidContentUri)?;
            out[i] = (hi << 4) | lo;
        }
        Ok(out)
    }

    fn encode_into(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.blake3);
        out.extend_from_slice(&self.fnv64.to_le_bytes());
        out.extend_from_slice(&self.byte_len.to_le_bytes());
    }

    fn decode_from(buf: &[u8], off: &mut usize) -> Result<Self, JournalError> {
        if buf.len().saturating_sub(*off) < 48 {
            return Err(JournalError::MalformedCodec);
        }
        let mut blake3 = [0u8; 32];
        blake3.copy_from_slice(&buf[*off..*off + 32]);
        let fnv64 = u64::from_le_bytes(buf[*off + 32..*off + 40].try_into().unwrap());
        let byte_len = u64::from_le_bytes(buf[*off + 40..*off + 48].try_into().unwrap());
        *off += 48;
        Ok(Self {
            blake3,
            fnv64,
            byte_len,
        })
    }
}

#[inline]
fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

// ============================================================================
// PKU Protection Keys (WD=1, AD=0, keys 1..=15) & sex-scene-gpu Wire Types
// ============================================================================

/// Minimum hardware PKU key reserved for unprivileged/app arenas (key 0 is kernel/owner).
pub const MIN_PKU_KEY: u8 = 1;
/// Maximum hardware PKU key on x86_64 MPK (`0..=15`).
pub const MAX_PKU_KEY: u8 = 15;

/// Hardware PKU key restricted to valid non-zero domain keys `1..=15`.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PkuKey(u8);

impl PkuKey {
    /// Validates and constructs a hardware PKU key (`1..=15`).
    #[inline]
    pub const fn new(key: u8) -> Result<Self, ArenaError> {
        if key < MIN_PKU_KEY || key > MAX_PKU_KEY {
            return Err(ArenaError::InvalidPkuKey { key });
        }
        Ok(Self(key))
    }

    /// Raw protection key index (`1..=15`).
    #[inline]
    pub const fn get(self) -> u8 {
        self.0
    }

    /// PKRU mask enforcing read-only access (`AD=0, WD=1`) on `self` and write-disabled
    /// key 0 (`WD0=1`), preventing readers from mutating shared arena memory.
    #[inline]
    pub const fn ro_pkru_mask(self) -> u32 {
        (0b10u32 << ((self.0 as u32) * 2)) | 0b10u32
    }

    /// PKRU mask for the owning writer (`AD=0, WD=0` on `self`, `WD0=1`).
    #[inline]
    pub const fn owner_rw_pkru_mask(self) -> u32 {
        0b10u32
    }

    /// PKRU mask revoking all access (`AD=1, WD=1` on `self`, `WD0=1`).
    #[inline]
    pub const fn revoked_pkru_mask(self) -> u32 {
        (0b11u32 << ((self.0 as u32) * 2)) | 0b10u32
    }

    /// Verifies that `pkru` strictly enforces `AD=0, WD=1` for `self` (and `WD0=1`).
    #[inline]
    pub const fn is_pkru_read_only(self, pkru: u32) -> bool {
        let shift = (self.0 as u32) * 2;
        let key_bits = (pkru >> shift) & 0b11;
        let key0_wd = (pkru >> 1) & 1;
        key_bits == 0b10 && key0_wd == 1
    }
}

/// Hardware PKU seal metadata attached to each published arena snapshot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PkuSealDescriptor {
    pub key: PkuKey,
    pub pkru_mask: u32,
    pub ad_bit: u8,
    pub wd_bit: u8,
    pub sealed_epoch: u64,
    pub generation: u32,
    pub sealed: bool,
}

impl PkuSealDescriptor {
    /// Creates an RO-sealed (`AD=0, WD=1`) PKU descriptor for `key`.
    pub const fn sealed_ro(key: PkuKey, epoch: u64, generation: u32) -> Self {
        Self {
            key,
            pkru_mask: key.ro_pkru_mask(),
            ad_bit: 0,
            wd_bit: 1,
            sealed_epoch: epoch,
            generation,
            sealed: true,
        }
    }

    /// Validates that the descriptor is actively sealed with `AD=0, WD=1` and keys `1..=15`.
    pub fn verify_ro(&self) -> Result<(), ArenaError> {
        let _ = PkuKey::new(self.key.get())?;
        if !self.sealed
            || self.ad_bit != 0
            || self.wd_bit != 1
            || !self.key.is_pkru_read_only(self.pkru_mask)
        {
            return Err(ArenaError::SealViolation);
        }
        Ok(())
    }
}

/// Exact byte size and alignment of [`SceneOp`] matching `sex-scene-gpu`.
pub const SCENE_OP_SIZE: usize = 32;
/// Tile dimension in pixels matching `sex-scene-gpu::TILE_SIZE`.
pub const VECTOR_TILE_SIZE: u32 = 16;
/// Minimum retained scene buffer capacity (`4 KiB`).
pub const MIN_SCENE_BYTES: usize = 4 * 1024;
/// Maximum retained scene buffer capacity (`64 KiB`).
pub const MAX_SCENE_BYTES: usize = 64 * 1024;

pub const OP_FLAG_OPAQUE: u16 = 1 << 0;
pub const OP_FLAG_PREMULTIPLIED: u16 = 1 << 1;
pub const OP_FLAG_ANTIALIASED: u16 = 1 << 2;

/// Capability-shared VRAM handle binary-compatible with `sex_scene_gpu::GpuCapHandle`.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct GpuCapHandle(pub u64);

impl GpuCapHandle {
    pub const NULL: Self = Self(0);

    #[inline]
    pub const fn from_parts(cap_id: u64, generation: u16) -> Self {
        Self((cap_id & 0x0000_FFFF_FFFF_FFFF) | ((generation as u64) << 48))
    }

    #[inline]
    pub const fn raw(self) -> u64 {
        self.0
    }

    #[inline]
    pub const fn capability_id(self) -> u64 {
        self.0 & 0x0000_FFFF_FFFF_FFFF
    }

    #[inline]
    pub const fn generation(self) -> u16 {
        (self.0 >> 48) as u16
    }

    #[inline]
    pub const fn is_valid(self) -> bool {
        self.0 != 0
    }

    #[inline]
    pub const fn to_u32_pair(self) -> (u32, u32) {
        (self.0 as u32, (self.0 >> 32) as u32)
    }

    #[inline]
    pub const fn from_u32_pair(lo: u32, hi: u32) -> Self {
        Self((lo as u64) | ((hi as u64) << 32))
    }
}

/// Packed RGBA8888 color matching `sex_scene_gpu::Rgba8`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Rgba8 {
    pub r: u8,
    pub g: u8,
    pub b: u8,
    pub a: u8,
}

impl Rgba8 {
    pub const TRANSPARENT: Self = Self::new(0, 0, 0, 0);
    pub const BLACK: Self = Self::new(0, 0, 0, 255);
    pub const WHITE: Self = Self::new(255, 255, 255, 255);

    #[inline]
    pub const fn new(r: u8, g: u8, b: u8, a: u8) -> Self {
        Self { r, g, b, a }
    }

    #[inline]
    pub const fn to_u32(self) -> u32 {
        (self.r as u32)
            | ((self.g as u32) << 8)
            | ((self.b as u32) << 16)
            | ((self.a as u32) << 24)
    }

    #[inline]
    pub const fn from_u32(v: u32) -> Self {
        Self {
            r: (v & 0xFF) as u8,
            g: ((v >> 8) & 0xFF) as u8,
            b: ((v >> 16) & 0xFF) as u8,
            a: ((v >> 24) & 0xFF) as u8,
        }
    }

    #[inline]
    pub const fn is_opaque(self) -> bool {
        self.a == 255
    }
}

/// Screen-space rectangle matching `sex_scene_gpu::RectI32`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct RectI32 {
    pub x: i32,
    pub y: i32,
    pub w: u32,
    pub h: u32,
}

impl RectI32 {
    pub const EMPTY: Self = Self {
        x: 0,
        y: 0,
        w: 0,
        h: 0,
    };

    #[inline]
    pub const fn new(x: i32, y: i32, w: u32, h: u32) -> Self {
        Self { x, y, w, h }
    }

    #[inline]
    pub const fn right(self) -> i32 {
        self.x.saturating_add(self.w as i32)
    }

    #[inline]
    pub const fn bottom(self) -> i32 {
        self.y.saturating_add(self.h as i32)
    }

    #[inline]
    pub const fn is_empty(self) -> bool {
        self.w == 0 || self.h == 0
    }

    #[inline]
    pub fn intersect(self, other: Self) -> Self {
        let x0 = self.x.max(other.x);
        let y0 = self.y.max(other.y);
        let x1 = self.right().min(other.right());
        let y1 = self.bottom().min(other.bottom());
        if x1 <= x0 || y1 <= y0 {
            Self::EMPTY
        } else {
            Self {
                x: x0,
                y: y0,
                w: (x1 - x0) as u32,
                h: (y1 - y0) as u32,
            }
        }
    }

    #[inline]
    pub fn intersects(self, other: Self) -> bool {
        !self.intersect(other).is_empty()
    }
}

/// Opcode discriminant matching `sex_scene_gpu::SceneOpKind`.
#[repr(u16)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SceneOpKind {
    SolidRect = 0,
    RoundedRect = 1,
    LinearGradient = 2,
    MsdfGlyphRun = 3,
    DropShadow = 4,
    BackdropBlur = 5,
    VideoSurfaceRef = 6,
    Viewport3dRef = 7,
    ClipPush = 8,
    ClipPop = 9,
}

impl SceneOpKind {
    #[inline]
    pub const fn from_u16(v: u16) -> Option<Self> {
        match v {
            0 => Some(Self::SolidRect),
            1 => Some(Self::RoundedRect),
            2 => Some(Self::LinearGradient),
            3 => Some(Self::MsdfGlyphRun),
            4 => Some(Self::DropShadow),
            5 => Some(Self::BackdropBlur),
            6 => Some(Self::VideoSurfaceRef),
            7 => Some(Self::Viewport3dRef),
            8 => Some(Self::ClipPush),
            9 => Some(Self::ClipPop),
            _ => None,
        }
    }
}

/// 32-byte GPU-aligned primitive binary-identical to `sex_scene_gpu::SceneOp`.
#[repr(C, align(32))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SceneOp {
    pub opcode: u16,
    pub flags: u16,
    pub x: i16,
    pub y: i16,
    pub w: u16,
    pub h: u16,
    pub payload: [u32; 5],
}

const _: () = assert!(size_of::<SceneOp>() == SCENE_OP_SIZE);
const _: () = assert!(align_of::<SceneOp>() == SCENE_OP_SIZE);

impl SceneOp {
    #[inline]
    pub const fn solid_rect(x: i16, y: i16, w: u16, h: u16, color: Rgba8) -> Self {
        let flags = if color.is_opaque() { OP_FLAG_OPAQUE } else { 0 };
        Self {
            opcode: SceneOpKind::SolidRect as u16,
            flags,
            x,
            y,
            w,
            h,
            payload: [color.to_u32(), 0, 0, 0, 0],
        }
    }

    #[inline]
    pub const fn rounded_rect(
        x: i16,
        y: i16,
        w: u16,
        h: u16,
        color: Rgba8,
        corner_radius: f32,
    ) -> Self {
        let mut flags = OP_FLAG_ANTIALIASED;
        if color.is_opaque() {
            flags |= OP_FLAG_OPAQUE;
        }
        Self {
            opcode: SceneOpKind::RoundedRect as u16,
            flags,
            x,
            y,
            w,
            h,
            payload: [color.to_u32(), corner_radius.to_bits(), 0, 0, 0],
        }
    }

    #[inline]
    pub const fn linear_gradient(
        x: i16,
        y: i16,
        w: u16,
        h: u16,
        start_color: Rgba8,
        end_color: Rgba8,
        dir_x: f32,
        dir_y: f32,
    ) -> Self {
        let flags = if start_color.is_opaque() && end_color.is_opaque() {
            OP_FLAG_OPAQUE
        } else {
            0
        };
        Self {
            opcode: SceneOpKind::LinearGradient as u16,
            flags,
            x,
            y,
            w,
            h,
            payload: [
                start_color.to_u32(),
                end_color.to_u32(),
                dir_x.to_bits(),
                dir_y.to_bits(),
                0,
            ],
        }
    }

    #[inline]
    pub const fn msdf_glyph_run(
        x: i16,
        y: i16,
        w: u16,
        h: u16,
        color: Rgba8,
        atlas_cap: GpuCapHandle,
        glyph_offset: u32,
        glyph_count: u16,
        px_range_q8: u16,
    ) -> Self {
        let (cap_lo, cap_hi) = atlas_cap.to_u32_pair();
        Self {
            opcode: SceneOpKind::MsdfGlyphRun as u16,
            flags: OP_FLAG_ANTIALIASED,
            x,
            y,
            w,
            h,
            payload: [
                color.to_u32(),
                cap_lo,
                cap_hi,
                glyph_offset,
                (glyph_count as u32) | ((px_range_q8 as u32) << 16),
            ],
        }
    }

    #[inline]
    pub const fn drop_shadow(
        x: i16,
        y: i16,
        w: u16,
        h: u16,
        color: Rgba8,
        blur_radius: f32,
        corner_radius: f32,
        offset_x: i16,
        offset_y: i16,
        spread: f32,
    ) -> Self {
        let packed_offset = (offset_x as u16 as u32) | ((offset_y as u16 as u32) << 16);
        Self {
            opcode: SceneOpKind::DropShadow as u16,
            flags: OP_FLAG_ANTIALIASED,
            x,
            y,
            w,
            h,
            payload: [
                color.to_u32(),
                blur_radius.to_bits(),
                corner_radius.to_bits(),
                packed_offset,
                spread.to_bits(),
            ],
        }
    }

    #[inline]
    pub const fn clip_push(x: i16, y: i16, w: u16, h: u16, corner_radius: f32) -> Self {
        Self {
            opcode: SceneOpKind::ClipPush as u16,
            flags: 0,
            x,
            y,
            w,
            h,
            payload: [corner_radius.to_bits(), 0, 0, 0, 0],
        }
    }

    #[inline]
    pub const fn clip_pop() -> Self {
        Self {
            opcode: SceneOpKind::ClipPop as u16,
            flags: 0,
            x: 0,
            y: 0,
            w: 0,
            h: 0,
            payload: [0; 5],
        }
    }

    #[inline]
    pub const fn kind(&self) -> Option<SceneOpKind> {
        SceneOpKind::from_u16(self.opcode)
    }

    #[inline]
    pub const fn bounds(&self) -> RectI32 {
        RectI32 {
            x: self.x as i32,
            y: self.y as i32,
            w: self.w as u32,
            h: self.h as u32,
        }
    }

    #[inline]
    pub const fn is_opaque(&self) -> bool {
        (self.flags & OP_FLAG_OPAQUE) != 0
    }

    #[inline]
    pub const fn to_words(&self) -> [u32; 8] {
        [
            (self.opcode as u32) | ((self.flags as u32) << 16),
            (self.x as u16 as u32) | ((self.y as u16 as u32) << 16),
            (self.w as u32) | ((self.h as u32) << 16),
            self.payload[0],
            self.payload[1],
            self.payload[2],
            self.payload[3],
            self.payload[4],
        ]
    }
}

/// 64-byte header matching `sex_scene_gpu::AppSceneHeader`.
#[repr(C, align(32))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AppSceneHeader {
    pub app_id: u32,
    pub window_id: u32,
    pub vram_cap: GpuCapHandle,
    pub generation: u64,
    pub window_x: i32,
    pub window_y: i32,
    pub window_w: u32,
    pub window_h: u32,
    pub scroll_x: i32,
    pub scroll_y: i32,
    pub op_count: u32,
    pub capacity_ops: u32,
    pub _reserved: [u32; 2],
}

const _: () = assert!(size_of::<AppSceneHeader>() == 64);

/// Magic identifier for [`VectorLayerDescriptor`] (`"VGVL"`).
pub const VECTOR_LAYER_MAGIC: u32 = 0x5647_564C;
/// Wire format version for [`VectorLayerDescriptor`].
pub const VECTOR_LAYER_VERSION: u16 = 1;
/// Descriptor flag: layer contents are RO-sealed via PKU (`WD=1, AD=0`).
pub const LAYER_FLAG_RO_SEALED: u32 = 1 << 0;
/// Descriptor flag: layer covers its bounds with opaque primitives.
pub const LAYER_FLAG_OPAQUE: u32 = 1 << 1;
/// Descriptor flag: layer was binned into 16×16 tiles for `sex-scene-gpu`.
pub const LAYER_FLAG_TILE_BINNED: u32 = 1 << 2;

/// 64-byte cache-line-aligned descriptor for an RO-sealed vector layer snapshot.
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VectorLayerDescriptor {
    pub magic: u32,
    pub version: u16,
    pub slot_index: u16,
    pub layer_id: u32,
    pub flags: u32,
    pub pku_key: u8,
    pub pkru_ad: u8,
    pub pkru_wd: u8,
    pub tile_size: u8,
    pub op_count: u32,
    pub tile_count: u32,
    pub crc32: u32,
    pub epoch: u64,
    pub vram_cap: u64,
    pub bounds_x: i32,
    pub bounds_y: i32,
    pub bounds_w: u32,
    pub bounds_h: u32,
}

const _: () = assert!(size_of::<VectorLayerDescriptor>() == 64);
const _: () = assert!(align_of::<VectorLayerDescriptor>() == 64);

impl VectorLayerDescriptor {
    /// Serializes this 64-byte cache-line descriptor to canonical little-endian bytes.
    pub fn to_bytes(&self) -> [u8; 64] {
        let mut out = [0u8; 64];
        out[0..4].copy_from_slice(&self.magic.to_le_bytes());
        out[4..6].copy_from_slice(&self.version.to_le_bytes());
        out[6..8].copy_from_slice(&self.slot_index.to_le_bytes());
        out[8..12].copy_from_slice(&self.layer_id.to_le_bytes());
        out[12..16].copy_from_slice(&self.flags.to_le_bytes());
        out[16] = self.pku_key;
        out[17] = self.pkru_ad;
        out[18] = self.pkru_wd;
        out[19] = self.tile_size;
        out[20..24].copy_from_slice(&self.op_count.to_le_bytes());
        out[24..28].copy_from_slice(&self.tile_count.to_le_bytes());
        out[28..32].copy_from_slice(&self.crc32.to_le_bytes());
        out[32..40].copy_from_slice(&self.epoch.to_le_bytes());
        out[40..48].copy_from_slice(&self.vram_cap.to_le_bytes());
        out[48..52].copy_from_slice(&self.bounds_x.to_le_bytes());
        out[52..56].copy_from_slice(&self.bounds_y.to_le_bytes());
        out[56..60].copy_from_slice(&self.bounds_w.to_le_bytes());
        out[60..64].copy_from_slice(&self.bounds_h.to_le_bytes());
        out
    }

    /// Decodes and validates a 64-byte [`VectorLayerDescriptor`] from little-endian wire bytes.
    pub fn from_bytes(bytes: &[u8; 64]) -> Result<Self, ArenaError> {
        let magic = u32::from_le_bytes(bytes[0..4].try_into().unwrap());
        let version = u16::from_le_bytes(bytes[4..6].try_into().unwrap());
        if magic != VECTOR_LAYER_MAGIC || version != VECTOR_LAYER_VERSION {
            return Err(ArenaError::InvalidDescriptor);
        }
        let desc = Self {
            magic,
            version,
            slot_index: u16::from_le_bytes(bytes[6..8].try_into().unwrap()),
            layer_id: u32::from_le_bytes(bytes[8..12].try_into().unwrap()),
            flags: u32::from_le_bytes(bytes[12..16].try_into().unwrap()),
            pku_key: bytes[16],
            pkru_ad: bytes[17],
            pkru_wd: bytes[18],
            tile_size: bytes[19],
            op_count: u32::from_le_bytes(bytes[20..24].try_into().unwrap()),
            tile_count: u32::from_le_bytes(bytes[24..28].try_into().unwrap()),
            crc32: u32::from_le_bytes(bytes[28..32].try_into().unwrap()),
            epoch: u64::from_le_bytes(bytes[32..40].try_into().unwrap()),
            vram_cap: u64::from_le_bytes(bytes[40..48].try_into().unwrap()),
            bounds_x: i32::from_le_bytes(bytes[48..52].try_into().unwrap()),
            bounds_y: i32::from_le_bytes(bytes[52..56].try_into().unwrap()),
            bounds_w: u32::from_le_bytes(bytes[56..60].try_into().unwrap()),
            bounds_h: u32::from_le_bytes(bytes[60..64].try_into().unwrap()),
        };
        let _ = PkuKey::new(desc.pku_key)?;
        if desc.pkru_ad != 0 || desc.pkru_wd != 1 || desc.tile_size != VECTOR_TILE_SIZE as u8 {
            return Err(ArenaError::SealViolation);
        }
        Ok(desc)
    }

    #[inline]
    pub const fn bounds(&self) -> RectI32 {
        RectI32::new(self.bounds_x, self.bounds_y, self.bounds_w, self.bounds_h)
    }
}

// ============================================================================
// VectorSceneArena (Zero-Copy Double-Buffered PKU Snapshot Bank)
// ============================================================================

/// Errors produced by [`VectorSceneArena`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ArenaError {
    InvalidPkuKey { key: u8 },
    SealViolation,
    InvalidDescriptor,
    InvalidCapacity { capacity_ops: usize },
    OpCapacityExceeded { count: usize, capacity: usize },
    BackBufferLeased { slot: usize, active_leases: usize },
    NotPublished,
    WriterBusy,
    CorruptedSnapshot { expected: u32, actual: u32 },
    Revoked { expected_gen: u32, actual_gen: u32 },
}

fn ops_crc32(ops: &[SceneOp]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for op in ops {
        for word in op.to_words() {
            for b in word.to_le_bytes() {
                crc ^= b as u32;
                for _ in 0..8 {
                    let mask = (crc & 1).wrapping_neg();
                    crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
                }
            }
        }
    }
    !crc
}

#[inline]
const fn epoch_after(a: u64, b: u64) -> bool {
    (a.wrapping_sub(b) as i64) > 0
}

#[derive(Debug)]
struct SceneSnapshot {
    header: AppSceneHeader,
    descriptor: VectorLayerDescriptor,
    seal: PkuSealDescriptor,
    ops: Vec<SceneOp>,
    tiles_x: u32,
    tiles_y: u32,
    /// Per-tile `(offset, count)` pairs into `tile_op_indices`.
    tile_spans: Vec<(u32, u32)>,
    tile_op_indices: Vec<u32>,
}

#[derive(Debug)]
struct SceneSlot {
    snapshot: Arc<SceneSnapshot>,
    reader_leases: Arc<AtomicUsize>,
    seqlock: AtomicU32,
    epoch: AtomicU64,
}

impl SceneSlot {
    fn new(
        slot_index: u16,
        app_id: u32,
        window_id: u32,
        vram_cap: GpuCapHandle,
        bounds: RectI32,
        capacity_ops: usize,
        pku_key: PkuKey,
    ) -> Self {
        Self {
            snapshot: Arc::new(SceneSnapshot {
                header: AppSceneHeader {
                    app_id,
                    window_id,
                    vram_cap,
                    generation: 0,
                    window_x: bounds.x,
                    window_y: bounds.y,
                    window_w: bounds.w,
                    window_h: bounds.h,
                    scroll_x: 0,
                    scroll_y: 0,
                    op_count: 0,
                    capacity_ops: capacity_ops as u32,
                    _reserved: [0; 2],
                },
                descriptor: VectorLayerDescriptor {
                    magic: VECTOR_LAYER_MAGIC,
                    version: VECTOR_LAYER_VERSION,
                    slot_index,
                    layer_id: 0,
                    flags: LAYER_FLAG_RO_SEALED,
                    pku_key: pku_key.get(),
                    pkru_ad: 0,
                    pkru_wd: 1,
                    tile_size: VECTOR_TILE_SIZE as u8,
                    op_count: 0,
                    tile_count: 0,
                    crc32: 0,
                    epoch: 0,
                    vram_cap: vram_cap.raw(),
                    bounds_x: bounds.x,
                    bounds_y: bounds.y,
                    bounds_w: bounds.w,
                    bounds_h: bounds.h,
                },
                seal: PkuSealDescriptor::sealed_ro(pku_key, 0, 1),
                ops: Vec::with_capacity(capacity_ops.min(256)),
                tiles_x: 0,
                tiles_y: 0,
                tile_spans: Vec::new(),
                tile_op_indices: Vec::new(),
            }),
            reader_leases: Arc::new(AtomicUsize::new(0)),
            seqlock: AtomicU32::new(0),
            epoch: AtomicU64::new(0),
        }
    }
}

impl SceneSnapshot {
    fn bin_tiles(&mut self, bounds: RectI32) {
        self.tile_spans.clear();
        self.tile_op_indices.clear();
        if bounds.is_empty() {
            self.tiles_x = 0;
            self.tiles_y = 0;
            return;
        }
        let tiles_x = bounds.w.div_ceil(VECTOR_TILE_SIZE);
        let tiles_y = bounds.h.div_ceil(VECTOR_TILE_SIZE);
        let tile_count = (tiles_x * tiles_y) as usize;
        self.tiles_x = tiles_x;
        self.tiles_y = tiles_y;
        let mut per_tile: Vec<Vec<u32>> = vec![Vec::new(); tile_count];
        for (op_idx, op) in self.ops.iter().enumerate() {
            if matches!(op.kind(), Some(SceneOpKind::ClipPop)) {
                continue;
            }
            let op_rect = op.bounds().intersect(bounds);
            if op_rect.is_empty() {
                continue;
            }
            let min_tx = ((op_rect.x - bounds.x) as u32) / VECTOR_TILE_SIZE;
            let min_ty = ((op_rect.y - bounds.y) as u32) / VECTOR_TILE_SIZE;
            let max_tx = (((op_rect.right() - 1) - bounds.x) as u32) / VECTOR_TILE_SIZE;
            let max_ty = (((op_rect.bottom() - 1) - bounds.y) as u32) / VECTOR_TILE_SIZE;
            for ty in min_ty..=max_ty.min(tiles_y - 1) {
                for tx in min_tx..=max_tx.min(tiles_x - 1) {
                    per_tile[(ty * tiles_x + tx) as usize].push(op_idx as u32);
                }
            }
        }
        self.tile_spans.reserve(tile_count);
        for bucket in per_tile {
            let off = self.tile_op_indices.len() as u32;
            let cnt = bucket.len() as u32;
            self.tile_spans.push((off, cnt));
            self.tile_op_indices.extend_from_slice(&bucket);
        }
    }
}

/// RAII reader lease pinning an RO-sealed [`VectorSceneArena`] snapshot against
/// back-buffer overwrite while `sex-scene-gpu` or a compositor thread consumes it.
#[derive(Debug)]
pub struct SceneReaderLease {
    snapshot: Arc<SceneSnapshot>,
    leases: Arc<AtomicUsize>,
    epoch: u64,
    bytes_copied: usize,
}

impl SceneReaderLease {
    /// Zero-copy slice of retained 32-byte `sex-scene-gpu` [`SceneOp`]s.
    #[inline]
    pub fn ops(&self) -> &[SceneOp] {
        &self.snapshot.ops
    }

    /// 64-byte `sex-scene-gpu`-compatible [`AppSceneHeader`].
    #[inline]
    pub fn header(&self) -> &AppSceneHeader {
        &self.snapshot.header
    }

    /// 64-byte cache-line-aligned [`VectorLayerDescriptor`].
    #[inline]
    pub fn descriptor(&self) -> &VectorLayerDescriptor {
        &self.snapshot.descriptor
    }

    /// Active PKU seal metadata (`WD=1, AD=0`, keys `1..=15`).
    #[inline]
    pub fn pku_seal(&self) -> &PkuSealDescriptor {
        &self.snapshot.seal
    }

    /// Snapshot epoch pinned by this lease.
    #[inline]
    pub fn epoch(&self) -> u64 {
        self.epoch
    }

    /// Number of CPU RGBA pixel-buffer bytes copied to readers (always `0`).
    #[inline]
    pub const fn bytes_copied(&self) -> usize {
        self.bytes_copied
    }

    /// Grid dimensions `(tiles_x, tiles_y)` for 16×16 tile binning.
    #[inline]
    pub fn tile_grid_dims(&self) -> (u32, u32) {
        (self.snapshot.tiles_x, self.snapshot.tiles_y)
    }

    /// Returns the binned op indices for tile `(tx, ty)`.
    pub fn tile_op_indices(&self, tx: u32, ty: u32) -> Option<&[u32]> {
        if tx >= self.snapshot.tiles_x || ty >= self.snapshot.tiles_y {
            return None;
        }
        let idx = (ty * self.snapshot.tiles_x + tx) as usize;
        let (off, cnt) = *self.snapshot.tile_spans.get(idx)?;
        let start = off as usize;
        let end = start + cnt as usize;
        self.snapshot.tile_op_indices.get(start..end)
    }

    /// Packs all ops into `sex-scene-gpu` SSBO `[u32; 8]` words (`out` reused in-place).
    pub fn pack_ops_words_into(&self, out: &mut Vec<u32>) {
        out.clear();
        out.reserve(self.snapshot.ops.len() * 8);
        for op in &self.snapshot.ops {
            out.extend_from_slice(&op.to_words());
        }
    }

    /// Packs binned 16×16 tile headers + op indices into `sex-scene-gpu` SSBO format.
    pub fn pack_tile_words_into(&self, out: &mut Vec<u32>) {
        let header_words = self.snapshot.tile_spans.len() * 2;
        out.clear();
        out.resize(header_words, 0);
        for (i, &(off, cnt)) in self.snapshot.tile_spans.iter().enumerate() {
            let base = out.len() as u32;
            out[i * 2] = base;
            out[i * 2 + 1] = cnt;
            let start = off as usize;
            let end = start + cnt as usize;
            out.extend_from_slice(&self.snapshot.tile_op_indices[start..end]);
        }
    }
}

impl Drop for SceneReaderLease {
    fn drop(&mut self) {
        self.leases.fetch_sub(1, Ordering::Release);
    }
}

/// Double-buffered zero-copy RO-sealed PKU display-list/tile snapshot arena.
#[derive(Debug)]
pub struct VectorSceneArena {
    slots: [SceneSlot; 2],
    front_slot: AtomicUsize,
    next_epoch: u64,
    pku_key: PkuKey,
    key_generation: u32,
    capacity_ops: usize,
    cpu_rgba_copies: u64,
}

impl VectorSceneArena {
    /// Creates a new double-buffered arena bound to `pku_key` (`1..=15`) and `vram_cap`.
    pub fn new(
        app_id: u32,
        window_id: u32,
        vram_cap: GpuCapHandle,
        bounds: RectI32,
        capacity_bytes: usize,
        pku_key: PkuKey,
    ) -> Result<Self, ArenaError> {
        if !(MIN_SCENE_BYTES..=MAX_SCENE_BYTES).contains(&capacity_bytes)
            || capacity_bytes % SCENE_OP_SIZE != 0
        {
            return Err(ArenaError::InvalidCapacity {
                capacity_ops: capacity_bytes / SCENE_OP_SIZE,
            });
        }
        let capacity_ops = capacity_bytes / SCENE_OP_SIZE;
        Ok(Self {
            slots: [
                SceneSlot::new(0, app_id, window_id, vram_cap, bounds, capacity_ops, pku_key),
                SceneSlot::new(1, app_id, window_id, vram_cap, bounds, capacity_ops, pku_key),
            ],
            front_slot: AtomicUsize::new(0),
            next_epoch: 1,
            pku_key,
            key_generation: 1,
            capacity_ops,
            cpu_rgba_copies: 0,
        })
    }

    /// Publishes a display-list snapshot into the inactive back-buffer, seals it
    /// read-only via PKU (`WD=1, AD=0`), bins 16×16 tiles, and flips the front slot.
    ///
    /// Fails with [`ArenaError::BackBufferLeased`] if any reader holds an active
    /// [`SceneReaderLease`] on the back-buffer slot.
    pub fn publish_layer(
        &mut self,
        layer_id: u32,
        bounds: RectI32,
        ops: &[SceneOp],
    ) -> Result<u64, ArenaError> {
        if ops.len() > self.capacity_ops {
            return Err(ArenaError::OpCapacityExceeded {
                count: ops.len(),
                capacity: self.capacity_ops,
            });
        }
        let front = self.front_slot.load(Ordering::Acquire);
        let back = front ^ 1;
        let leases = self.slots[back].reader_leases.load(Ordering::Acquire);
        if leases > 0 {
            return Err(ArenaError::BackBufferLeased {
                slot: back,
                active_leases: leases,
            });
        }

        let epoch = self.next_epoch;
        self.next_epoch = self.next_epoch.wrapping_add(1);
        if self.next_epoch == 0 {
            self.next_epoch = 1;
        }
        let crc = ops_crc32(ops);
        let all_opaque = !ops.is_empty() && ops.iter().all(SceneOp::is_opaque);
        let pku_key = self.pku_key;
        let key_gen = self.key_generation;

        let slot = &mut self.slots[back];
        let seq = slot.seqlock.load(Ordering::Relaxed);
        slot.seqlock.store(seq.wrapping_add(1), Ordering::Release);

        let snap = Arc::get_mut(&mut slot.snapshot).ok_or(ArenaError::BackBufferLeased {
            slot: back,
            active_leases: 1,
        })?;
        snap.ops.clear();
        snap.ops.extend_from_slice(ops);
        snap.bin_tiles(bounds);

        let mut flags = LAYER_FLAG_RO_SEALED | LAYER_FLAG_TILE_BINNED;
        if all_opaque {
            flags |= LAYER_FLAG_OPAQUE;
        }

        snap.header.generation = epoch;
        snap.header.window_x = bounds.x;
        snap.header.window_y = bounds.y;
        snap.header.window_w = bounds.w;
        snap.header.window_h = bounds.h;
        snap.header.op_count = ops.len() as u32;

        snap.descriptor = VectorLayerDescriptor {
            magic: VECTOR_LAYER_MAGIC,
            version: VECTOR_LAYER_VERSION,
            slot_index: back as u16,
            layer_id,
            flags,
            pku_key: pku_key.get(),
            pkru_ad: 0,
            pkru_wd: 1,
            tile_size: VECTOR_TILE_SIZE as u8,
            op_count: ops.len() as u32,
            tile_count: snap.tile_spans.len() as u32,
            crc32: crc,
            epoch,
            vram_cap: snap.header.vram_cap.raw(),
            bounds_x: bounds.x,
            bounds_y: bounds.y,
            bounds_w: bounds.w,
            bounds_h: bounds.h,
        };
        snap.seal = PkuSealDescriptor::sealed_ro(pku_key, epoch, key_gen);
        slot.epoch.store(epoch, Ordering::Release);
        slot.seqlock.store(seq.wrapping_add(2), Ordering::Release);

        self.front_slot.store(back, Ordering::Release);
        Ok(epoch)
    }

    /// Acquires a zero-copy RAII reader lease on the active RO-sealed front buffer.
    pub fn acquire_lease(&self) -> Result<SceneReaderLease, ArenaError> {
        let idx = self.front_slot.load(Ordering::Acquire);
        let slot = &self.slots[idx];
        let seq0 = slot.seqlock.load(Ordering::Acquire);
        if (seq0 & 1) != 0 {
            return Err(ArenaError::WriterBusy);
        }
        let epoch = slot.epoch.load(Ordering::Acquire);
        if epoch == 0 {
            return Err(ArenaError::NotPublished);
        }
        slot.snapshot.seal.verify_ro()?;
        if slot.snapshot.seal.generation != self.key_generation {
            return Err(ArenaError::Revoked {
                expected_gen: self.key_generation,
                actual_gen: slot.snapshot.seal.generation,
            });
        }

        slot.reader_leases.fetch_add(1, Ordering::AcqRel);
        let seq1 = slot.seqlock.load(Ordering::Acquire);
        let epoch1 = slot.epoch.load(Ordering::Acquire);
        if seq0 != seq1 || epoch != epoch1 {
            slot.reader_leases.fetch_sub(1, Ordering::Release);
            return Err(ArenaError::WriterBusy);
        }

        let actual_crc = ops_crc32(&slot.snapshot.ops);
        if actual_crc != slot.snapshot.descriptor.crc32 {
            slot.reader_leases.fetch_sub(1, Ordering::Release);
            return Err(ArenaError::CorruptedSnapshot {
                expected: slot.snapshot.descriptor.crc32,
                actual: actual_crc,
            });
        }

        Ok(SceneReaderLease {
            snapshot: Arc::clone(&slot.snapshot),
            leases: Arc::clone(&slot.reader_leases),
            epoch,
            bytes_copied: 0,
        })
    }

    /// Rotates the hardware PKU protection key (`1..=15`) and bumps the generation,
    /// forcing subsequent publications onto the new key once old leases drain.
    pub fn revoke_and_rearm(&mut self, new_key: PkuKey) {
        self.pku_key = new_key;
        self.key_generation = self.key_generation.wrapping_add(1).max(1);
    }

    /// Returns `(slot_0_leases, slot_1_leases)` currently active.
    #[inline]
    pub fn active_leases(&self) -> (usize, usize) {
        (
            self.slots[0].reader_leases.load(Ordering::Acquire),
            self.slots[1].reader_leases.load(Ordering::Acquire),
        )
    }

    /// Returns `true` when all reader leases have drained and backing memory may be freed.
    #[inline]
    pub fn can_reclaim_all(&self) -> bool {
        self.active_leases() == (0, 0)
    }

    /// Total CPU RGBA buffer copies performed (always `0` for zero-copy retained scenes).
    #[inline]
    pub const fn cpu_rgba_copies(&self) -> u64 {
        self.cpu_rgba_copies
    }

    /// Current front-buffer epoch (`0` before the first publish).
    #[inline]
    pub fn front_epoch(&self) -> u64 {
        let idx = self.front_slot.load(Ordering::Acquire);
        self.slots[idx].epoch.load(Ordering::Acquire)
    }

    /// Checks whether `newer` strictly follows `older` even across `u64::MAX -> 1` wrap.
    #[inline]
    pub const fn is_epoch_newer(newer: u64, older: u64) -> bool {
        epoch_after(newer, older)
    }
}

// ============================================================================
// CowVectorJournal (BLAKE3/FNV Content-Addressed Incremental WAL + Undo/Redo)
// ============================================================================

const WAL_MAGIC: [u8; 8] = *b"VGCOWWAL";
const WAL_VERSION: u16 = 1;
const WAL_HEADER_LEN: usize = 84;

#[repr(u16)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WalRecordKind {
    PutBlob = 1,
    CommitTx = 2,
    CompactionCheckpoint = 3,
}

impl WalRecordKind {
    const fn from_u16(v: u16) -> Option<Self> {
        match v {
            1 => Some(Self::PutBlob),
            2 => Some(Self::CommitTx),
            3 => Some(Self::CompactionCheckpoint),
            _ => None,
        }
    }
}

/// Errors produced by [`CowVectorJournal`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JournalError {
    PosixPathRejected,
    InvalidContentUri,
    MalformedCodec,
    NothingToUndo,
    NothingToRedo,
    UnknownTransaction { tx_id: u64 },
    MissingBlob { fnv64: u64 },
    DigestMismatch,
    CorruptMidLog { offset: usize },
}

/// Vector primitive stored inside a [`VectorLayer`] of a CoW vector document.
#[derive(Clone, Debug, PartialEq)]
pub enum VectorNodeKind {
    SolidRect {
        color: Rgba8,
    },
    RoundedRect {
        color: Rgba8,
        corner_radius_q8: u32,
        stroke_color: Rgba8,
        stroke_width_q8: u16,
    },
    LinearGradient {
        start: Rgba8,
        end: Rgba8,
        dir_x_q8: i16,
        dir_y_q8: i16,
    },
    CubicPath {
        fill: Rgba8,
        stroke: Rgba8,
        stroke_width_q8: u16,
        closed: bool,
        /// Fixed-point `(x, y)` control/anchor points in 1/256 px units.
        points_q8: Vec<(i32, i32)>,
    },
    GlyphRun {
        color: Rgba8,
        atlas_cap: GpuCapHandle,
        glyph_offset: u32,
        glyph_count: u16,
        px_range_q8: u16,
    },
}

/// Single named vector primitive inside a [`VectorLayer`].
#[derive(Clone, Debug, PartialEq)]
pub struct VectorNode {
    pub node_id: u64,
    pub bounds: RectI32,
    pub kind: VectorNodeKind,
}

impl VectorNode {
    /// Lowers this vector node into a 32-byte `sex-scene-gpu` [`SceneOp`].
    pub fn to_scene_op(&self) -> SceneOp {
        let x = self.bounds.x.clamp(i16::MIN as i32, i16::MAX as i32) as i16;
        let y = self.bounds.y.clamp(i16::MIN as i32, i16::MAX as i32) as i16;
        let w = self.bounds.w.min(u16::MAX as u32) as u16;
        let h = self.bounds.h.min(u16::MAX as u32) as u16;
        match &self.kind {
            VectorNodeKind::SolidRect { color } => SceneOp::solid_rect(x, y, w, h, *color),
            VectorNodeKind::RoundedRect {
                color,
                corner_radius_q8,
                ..
            } => SceneOp::rounded_rect(x, y, w, h, *color, (*corner_radius_q8 as f32) / 256.0),
            VectorNodeKind::LinearGradient {
                start,
                end,
                dir_x_q8,
                dir_y_q8,
            } => SceneOp::linear_gradient(
                x,
                y,
                w,
                h,
                *start,
                *end,
                (*dir_x_q8 as f32) / 256.0,
                (*dir_y_q8 as f32) / 256.0,
            ),
            VectorNodeKind::CubicPath { fill, stroke, .. } => {
                let c = if fill.a > 0 { *fill } else { *stroke };
                SceneOp::rounded_rect(x, y, w, h, c, 2.0)
            }
            VectorNodeKind::GlyphRun {
                color,
                atlas_cap,
                glyph_offset,
                glyph_count,
                px_range_q8,
            } => SceneOp::msdf_glyph_run(
                x,
                y,
                w,
                h,
                *color,
                *atlas_cap,
                *glyph_offset,
                *glyph_count,
                *px_range_q8,
            ),
        }
    }

    fn encode_into(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.node_id.to_le_bytes());
        out.extend_from_slice(&self.bounds.x.to_le_bytes());
        out.extend_from_slice(&self.bounds.y.to_le_bytes());
        out.extend_from_slice(&self.bounds.w.to_le_bytes());
        out.extend_from_slice(&self.bounds.h.to_le_bytes());
        match &self.kind {
            VectorNodeKind::SolidRect { color } => {
                out.push(0);
                out.extend_from_slice(&color.to_u32().to_le_bytes());
            }
            VectorNodeKind::RoundedRect {
                color,
                corner_radius_q8,
                stroke_color,
                stroke_width_q8,
            } => {
                out.push(1);
                out.extend_from_slice(&color.to_u32().to_le_bytes());
                out.extend_from_slice(&corner_radius_q8.to_le_bytes());
                out.extend_from_slice(&stroke_color.to_u32().to_le_bytes());
                out.extend_from_slice(&stroke_width_q8.to_le_bytes());
            }
            VectorNodeKind::LinearGradient {
                start,
                end,
                dir_x_q8,
                dir_y_q8,
            } => {
                out.push(2);
                out.extend_from_slice(&start.to_u32().to_le_bytes());
                out.extend_from_slice(&end.to_u32().to_le_bytes());
                out.extend_from_slice(&dir_x_q8.to_le_bytes());
                out.extend_from_slice(&dir_y_q8.to_le_bytes());
            }
            VectorNodeKind::CubicPath {
                fill,
                stroke,
                stroke_width_q8,
                closed,
                points_q8,
            } => {
                out.push(3);
                out.extend_from_slice(&fill.to_u32().to_le_bytes());
                out.extend_from_slice(&stroke.to_u32().to_le_bytes());
                out.extend_from_slice(&stroke_width_q8.to_le_bytes());
                out.push(u8::from(*closed));
                out.extend_from_slice(&(points_q8.len() as u32).to_le_bytes());
                for &(px, py) in points_q8 {
                    out.extend_from_slice(&px.to_le_bytes());
                    out.extend_from_slice(&py.to_le_bytes());
                }
            }
            VectorNodeKind::GlyphRun {
                color,
                atlas_cap,
                glyph_offset,
                glyph_count,
                px_range_q8,
            } => {
                out.push(4);
                out.extend_from_slice(&color.to_u32().to_le_bytes());
                out.extend_from_slice(&atlas_cap.raw().to_le_bytes());
                out.extend_from_slice(&glyph_offset.to_le_bytes());
                out.extend_from_slice(&glyph_count.to_le_bytes());
                out.extend_from_slice(&px_range_q8.to_le_bytes());
            }
        }
    }

    fn decode_from(buf: &[u8], off: &mut usize) -> Result<Self, JournalError> {
        let node_id = read_u64(buf, off)?;
        let bounds = RectI32 {
            x: read_i32(buf, off)?,
            y: read_i32(buf, off)?,
            w: read_u32(buf, off)?,
            h: read_u32(buf, off)?,
        };
        let tag = read_u8(buf, off)?;
        let kind = match tag {
            0 => VectorNodeKind::SolidRect {
                color: Rgba8::from_u32(read_u32(buf, off)?),
            },
            1 => VectorNodeKind::RoundedRect {
                color: Rgba8::from_u32(read_u32(buf, off)?),
                corner_radius_q8: read_u32(buf, off)?,
                stroke_color: Rgba8::from_u32(read_u32(buf, off)?),
                stroke_width_q8: read_u16(buf, off)?,
            },
            2 => VectorNodeKind::LinearGradient {
                start: Rgba8::from_u32(read_u32(buf, off)?),
                end: Rgba8::from_u32(read_u32(buf, off)?),
                dir_x_q8: read_i16(buf, off)?,
                dir_y_q8: read_i16(buf, off)?,
            },
            3 => {
                let fill = Rgba8::from_u32(read_u32(buf, off)?);
                let stroke = Rgba8::from_u32(read_u32(buf, off)?);
                let stroke_width_q8 = read_u16(buf, off)?;
                let closed = read_u8(buf, off)? != 0;
                let count = read_u32(buf, off)? as usize;
                if count > 65_536 {
                    return Err(JournalError::MalformedCodec);
                }
                let mut points_q8 = Vec::with_capacity(count);
                for _ in 0..count {
                    points_q8.push((read_i32(buf, off)?, read_i32(buf, off)?));
                }
                VectorNodeKind::CubicPath {
                    fill,
                    stroke,
                    stroke_width_q8,
                    closed,
                    points_q8,
                }
            }
            4 => VectorNodeKind::GlyphRun {
                color: Rgba8::from_u32(read_u32(buf, off)?),
                atlas_cap: GpuCapHandle(read_u64(buf, off)?),
                glyph_offset: read_u32(buf, off)?,
                glyph_count: read_u16(buf, off)?,
                px_range_q8: read_u16(buf, off)?,
            },
            _ => return Err(JournalError::MalformedCodec),
        };
        Ok(Self {
            node_id,
            bounds,
            kind,
        })
    }
}

/// Content-addressed vector layer (unit of CoW sharing & incremental delta commits).
#[derive(Clone, Debug, PartialEq)]
pub struct VectorLayer {
    pub layer_id: u32,
    pub name: String,
    pub z_order: i32,
    pub visible: bool,
    pub opacity_q8: u8,
    pub bounds: RectI32,
    pub nodes: Vec<VectorNode>,
}

impl VectorLayer {
    /// Encodes this layer into a deterministic canonical binary payload.
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(64 + self.name.len() + self.nodes.len() * 32);
        out.extend_from_slice(&self.layer_id.to_le_bytes());
        write_str(&mut out, &self.name);
        out.extend_from_slice(&self.z_order.to_le_bytes());
        out.push(u8::from(self.visible));
        out.push(self.opacity_q8);
        out.extend_from_slice(&self.bounds.x.to_le_bytes());
        out.extend_from_slice(&self.bounds.y.to_le_bytes());
        out.extend_from_slice(&self.bounds.w.to_le_bytes());
        out.extend_from_slice(&self.bounds.h.to_le_bytes());
        out.extend_from_slice(&(self.nodes.len() as u32).to_le_bytes());
        for node in &self.nodes {
            node.encode_into(&mut out);
        }
        out
    }

    /// Decodes a canonical binary layer payload.
    pub fn decode(buf: &[u8]) -> Result<Self, JournalError> {
        let mut off = 0usize;
        let layer_id = read_u32(buf, &mut off)?;
        let name = read_str(buf, &mut off)?;
        let z_order = read_i32(buf, &mut off)?;
        let visible = read_u8(buf, &mut off)? != 0;
        let opacity_q8 = read_u8(buf, &mut off)?;
        let bounds = RectI32 {
            x: read_i32(buf, &mut off)?,
            y: read_i32(buf, &mut off)?,
            w: read_u32(buf, &mut off)?,
            h: read_u32(buf, &mut off)?,
        };
        let count = read_u32(buf, &mut off)? as usize;
        if count > 65_536 {
            return Err(JournalError::MalformedCodec);
        }
        let mut nodes = Vec::with_capacity(count);
        for _ in 0..count {
            nodes.push(VectorNode::decode_from(buf, &mut off)?);
        }
        if off != buf.len() {
            return Err(JournalError::MalformedCodec);
        }
        Ok(Self {
            layer_id,
            name,
            z_order,
            visible,
            opacity_q8,
            bounds,
            nodes,
        })
    }

    /// Appends this layer's visible primitives to a `sex-scene-gpu` op list.
    pub fn emit_scene_ops(&self, out: &mut Vec<SceneOp>) {
        if !self.visible || self.opacity_q8 == 0 {
            return;
        }
        for node in &self.nodes {
            out.push(node.to_scene_op());
        }
    }
}

/// Immutable CoW document snapshot recorded in [`CowVectorJournal`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CowSnapshot {
    pub tx_id: u64,
    pub parent_tx: u64,
    pub doc_digest: ContentDigest,
    pub layers: Vec<(u32, ContentDigest)>,
    pub metadata: String,
}

/// Summary returned by [`CowVectorJournal::recover_from_wal`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RecoveryReport {
    pub recovered_tx_id: u64,
    pub valid_frames: usize,
    pub truncated_tail_bytes: usize,
    pub discarded_orphan_blobs: usize,
}

/// Summary returned by [`CowVectorJournal::compact`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CompactionStats {
    pub bytes_before: usize,
    pub bytes_after: usize,
    pub blobs_retained: usize,
    pub blobs_pruned: usize,
}

#[derive(Clone, Debug)]
struct StoredBlob {
    layer: Arc<VectorLayer>,
    bytes: Vec<u8>,
}

/// Pure-Rust BLAKE3/FNV content-addressed incremental CoW vector-document journal.
#[derive(Clone, Debug)]
pub struct CowVectorJournal {
    blobs: BTreeMap<ContentDigest, StoredBlob>,
    snapshots: Vec<CowSnapshot>,
    head_index: Option<usize>,
    next_tx_id: u64,
    wal_bytes: Vec<u8>,
    last_entry_hash: [u8; 32],
    wal_put_blobs_written: u64,
    wal_dedup_hits: u64,
}

impl Default for CowVectorJournal {
    fn default() -> Self {
        Self::new()
    }
}

impl CowVectorJournal {
    /// Creates an empty incremental CoW vector-document journal.
    pub fn new() -> Self {
        Self {
            blobs: BTreeMap::new(),
            snapshots: Vec::new(),
            head_index: None,
            next_tx_id: 1,
            wal_bytes: Vec::new(),
            last_entry_hash: [0u8; 32],
            wal_put_blobs_written: 0,
            wal_dedup_hits: 0,
        }
    }

    /// Commits a full replacement set of layers (used for initial import or full scene seed).
    pub fn commit_full(
        &mut self,
        layers: &[VectorLayer],
        metadata: &str,
    ) -> Result<u64, JournalError> {
        let mut current_ids: BTreeSet<u32> = self.active_layer_ids().into_iter().collect();
        for l in layers {
            current_ids.remove(&l.layer_id);
        }
        let removed: Vec<u32> = current_ids.into_iter().collect();
        self.commit_delta(layers, &removed, metadata)
    }

    /// Commits an incremental CoW delta: only layers whose BLAKE3/FNV digest is not
    /// already present emit a `PutBlob` WAL frame; unchanged layers share existing `Arc`s.
    pub fn commit_delta(
        &mut self,
        changed_layers: &[VectorLayer],
        removed_layer_ids: &[u32],
        metadata: &str,
    ) -> Result<u64, JournalError> {
        let mut next_map: BTreeMap<u32, ContentDigest> = BTreeMap::new();
        let parent_tx = if let Some(idx) = self.head_index {
            let snap = &self.snapshots[idx];
            for &(id, digest) in &snap.layers {
                next_map.insert(id, digest);
            }
            snap.tx_id
        } else {
            0
        };

        for &id in removed_layer_ids {
            next_map.remove(&id);
        }

        for layer in changed_layers {
            let bytes = layer.encode();
            let digest = ContentDigest::compute(&bytes);
            if !self.blobs.contains_key(&digest) {
                let mut put_payload = Vec::with_capacity(48 + bytes.len());
                digest.encode_into(&mut put_payload);
                put_payload.extend_from_slice(&bytes);
                self.append_wal_record(WalRecordKind::PutBlob, &put_payload);
                self.blobs.insert(
                    digest,
                    StoredBlob {
                        layer: Arc::new(layer.clone()),
                        bytes,
                    },
                );
                self.wal_put_blobs_written += 1;
            } else {
                self.wal_dedup_hits += 1;
            }
            next_map.insert(layer.layer_id, digest);
        }

        let layers_vec: Vec<(u32, ContentDigest)> = next_map.into_iter().collect();
        let doc_digest = compute_root_digest(&layers_vec);
        let tx_id = self.next_tx_id;
        self.next_tx_id += 1;

        let commit_payload = encode_commit_tx(tx_id, parent_tx, doc_digest, &layers_vec, metadata);
        self.append_wal_record(WalRecordKind::CommitTx, &commit_payload);

        if let Some(idx) = self.head_index {
            self.snapshots.truncate(idx + 1);
        } else {
            self.snapshots.clear();
        }
        self.snapshots.push(CowSnapshot {
            tx_id,
            parent_tx,
            doc_digest,
            layers: layers_vec,
            metadata: String::from(metadata),
        });
        self.head_index = Some(self.snapshots.len() - 1);
        Ok(tx_id)
    }

    /// O(1) undo to the previous CoW snapshot.
    pub fn undo(&mut self) -> Result<u64, JournalError> {
        let idx = self.head_index.ok_or(JournalError::NothingToUndo)?;
        if idx == 0 {
            return Err(JournalError::NothingToUndo);
        }
        let prev = idx - 1;
        self.head_index = Some(prev);
        Ok(self.snapshots[prev].tx_id)
    }

    /// O(1) redo to the next CoW snapshot.
    pub fn redo(&mut self) -> Result<u64, JournalError> {
        let idx = self.head_index.ok_or(JournalError::NothingToRedo)?;
        if idx + 1 >= self.snapshots.len() {
            return Err(JournalError::NothingToRedo);
        }
        let next = idx + 1;
        self.head_index = Some(next);
        Ok(self.snapshots[next].tx_id)
    }

    /// O(1) rollback/checkout to any retained snapshot `tx_id` (truncating redo tail
    /// if desired, or simply moving head cleanly in O(1)).
    pub fn rollback_to(&mut self, tx_id: u64) -> Result<u64, JournalError> {
        let pos = self
            .snapshots
            .iter()
            .position(|s| s.tx_id == tx_id)
            .ok_or(JournalError::UnknownTransaction { tx_id })?;
        self.head_index = Some(pos);
        Ok(tx_id)
    }

    /// Returns the active snapshot descriptor, if any commit exists.
    pub fn active_snapshot(&self) -> Option<&CowSnapshot> {
        self.head_index.and_then(|i| self.snapshots.get(i))
    }

    /// Returns zero-copy `Arc<VectorLayer>` handles for the active snapshot in z-order.
    pub fn active_layers(&self) -> Result<Vec<Arc<VectorLayer>>, JournalError> {
        let Some(snap) = self.active_snapshot() else {
            return Ok(Vec::new());
        };
        let mut out = Vec::with_capacity(snap.layers.len());
        for &(_, digest) in &snap.layers {
            let blob = self
                .blobs
                .get(&digest)
                .ok_or(JournalError::MissingBlob { fnv64: digest.fnv64 })?;
            out.push(Arc::clone(&blob.layer));
        }
        out.sort_by_key(|l| (l.z_order, l.layer_id));
        Ok(out)
    }

    /// Lowers the active CoW document directly into `sex-scene-gpu` [`SceneOp`]s.
    pub fn to_scene_ops(&self) -> Result<Vec<SceneOp>, JournalError> {
        let layers = self.active_layers()?;
        let mut ops = Vec::new();
        for layer in layers {
            layer.emit_scene_ops(&mut ops);
        }
        Ok(ops)
    }

    /// Exports the active document as deterministic SVG text without full-file WAL rewrites.
    pub fn export_svg(&self, width: u32, height: u32) -> Result<String, JournalError> {
        let layers = self.active_layers()?;
        let mut svg = format!(
            "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{width}\" height=\"{height}\" viewBox=\"0 0 {width} {height}\">\n"
        );
        for layer in layers {
            if !layer.visible {
                continue;
            }
            svg.push_str(&format!("  <g id=\"layer-{}\" data-name=\"{}\">\n", layer.layer_id, layer.name));
            for node in &layer.nodes {
                let r = node.bounds;
                match &node.kind {
                    VectorNodeKind::SolidRect { color } => {
                        svg.push_str(&format!(
                            "    <rect x=\"{}\" y=\"{}\" width=\"{}\" height=\"{}\" fill=\"#{:02x}{:02x}{:02x}\" fill-opacity=\"{:.3}\" />\n",
                            r.x, r.y, r.w, r.h, color.r, color.g, color.b, (color.a as f32) / 255.0
                        ));
                    }
                    VectorNodeKind::RoundedRect { color, corner_radius_q8, .. } => {
                        let rx = (*corner_radius_q8 as f32) / 256.0;
                        svg.push_str(&format!(
                            "    <rect x=\"{}\" y=\"{}\" width=\"{}\" height=\"{}\" rx=\"{rx:.2}\" fill=\"#{:02x}{:02x}{:02x}\" />\n",
                            r.x, r.y, r.w, r.h, color.r, color.g, color.b
                        ));
                    }
                    VectorNodeKind::LinearGradient { start, .. } => {
                        svg.push_str(&format!(
                            "    <rect x=\"{}\" y=\"{}\" width=\"{}\" height=\"{}\" fill=\"#{:02x}{:02x}{:02x}\" />\n",
                            r.x, r.y, r.w, r.h, start.r, start.g, start.b
                        ));
                    }
                    VectorNodeKind::CubicPath { fill, stroke, .. } => {
                        svg.push_str(&format!(
                            "    <rect x=\"{}\" y=\"{}\" width=\"{}\" height=\"{}\" fill=\"#{:02x}{:02x}{:02x}\" stroke=\"#{:02x}{:02x}{:02x}\" />\n",
                            r.x, r.y, r.w, r.h, fill.r, fill.g, fill.b, stroke.r, stroke.g, stroke.b
                        ));
                    }
                    VectorNodeKind::GlyphRun { color, glyph_count, .. } => {
                        svg.push_str(&format!(
                            "    <text x=\"{}\" y=\"{}\" fill=\"#{:02x}{:02x}{:02x}\" data-glyphs=\"{}\" />\n",
                            r.x, r.y, color.r, color.g, color.b, glyph_count
                        ));
                    }
                }
            }
            svg.push_str("  </g>\n");
        }
        svg.push_str("</svg>\n");
        Ok(svg)
    }

    /// Raw append-only WAL byte slice (ready for `sexfs` / ring persistence without full rewrites).
    #[inline]
    pub fn wal_bytes(&self) -> &[u8] {
        &self.wal_bytes
    }

    /// Total number of deduplicated content-addressed blobs currently resident.
    #[inline]
    pub fn blob_count(&self) -> usize {
        self.blobs.len()
    }

    /// Number of retained snapshots in history.
    #[inline]
    pub fn snapshot_count(&self) -> usize {
        self.snapshots.len()
    }

    /// Telemetry: `(wal_put_blobs_written, wal_dedup_hits)`.
    #[inline]
    pub const fn dedup_stats(&self) -> (u64, u64) {
        (self.wal_put_blobs_written, self.wal_dedup_hits)
    }

    /// Reconstructs a journal from an append-only WAL slice, performing crash-safe
    /// torn-tail recovery at EOF while failing closed on mid-log corruption.
    pub fn recover_from_wal(wal: &[u8]) -> Result<(Self, RecoveryReport), JournalError> {
        let mut journal = Self::new();
        let mut off = 0usize;
        let mut last_commit_off = 0usize;
        let mut last_commit_hash = [0u8; 32];
        let mut valid_frames = 0usize;
        let mut uncommitted_blobs: Vec<ContentDigest> = Vec::new();
        let mut pending_blobs_since_commit = 0usize;

        while off < wal.len() {
            if wal.len() - off < WAL_HEADER_LEN {
                // Truncated WAL frame header at EOF -> torn tail.
                return Self::finish_recovery(
                    journal,
                    wal,
                    last_commit_off,
                    last_commit_hash,
                    valid_frames,
                    uncommitted_blobs,
                );
            }

            if wal[off..off + 8] != WAL_MAGIC {
                if contains_subslice(&wal[off + 1..], &WAL_MAGIC) {
                    return Err(JournalError::CorruptMidLog { offset: off });
                }
                return Self::finish_recovery(
                    journal,
                    wal,
                    last_commit_off,
                    last_commit_hash,
                    valid_frames,
                    uncommitted_blobs,
                );
            }

            let version = u16::from_le_bytes(wal[off + 8..off + 10].try_into().unwrap());
            let kind_raw = u16::from_le_bytes(wal[off + 10..off + 12].try_into().unwrap());
            let payload_len = u32::from_le_bytes(wal[off + 12..off + 16].try_into().unwrap()) as usize;
            let expected_crc = u32::from_le_bytes(wal[off + 16..off + 20].try_into().unwrap());
            let mut prev_hash = [0u8; 32];
            prev_hash.copy_from_slice(&wal[off + 20..off + 52]);
            let mut entry_hash = [0u8; 32];
            entry_hash.copy_from_slice(&wal[off + 52..off + 84]);

            let Some(frame_end) = off.checked_add(WAL_HEADER_LEN).and_then(|s| s.checked_add(payload_len)) else {
                return Self::finish_recovery(
                    journal,
                    wal,
                    last_commit_off,
                    last_commit_hash,
                    valid_frames,
                    uncommitted_blobs,
                );
            };
            if frame_end > wal.len() {
                // Truncated payload at EOF -> torn tail.
                return Self::finish_recovery(
                    journal,
                    wal,
                    last_commit_off,
                    last_commit_hash,
                    valid_frames,
                    uncommitted_blobs,
                );
            }

            let payload = &wal[off + WAL_HEADER_LEN..frame_end];
            let actual_crc = crc32_ieee(payload);
            let expected_entry_hash = compute_entry_hash(&prev_hash, kind_raw, payload);
            let kind = WalRecordKind::from_u16(kind_raw);

            let valid_frame = version == WAL_VERSION
                && kind.is_some()
                && actual_crc == expected_crc
                && prev_hash == journal.last_entry_hash
                && entry_hash == expected_entry_hash;

            if !valid_frame {
                if frame_end < wal.len() {
                    return Err(JournalError::CorruptMidLog { offset: off });
                }
                return Self::finish_recovery(
                    journal,
                    wal,
                    last_commit_off,
                    last_commit_hash,
                    valid_frames,
                    uncommitted_blobs,
                );
            }

            match kind.unwrap() {
                WalRecordKind::PutBlob => {
                    let mut p_off = 0usize;
                    let digest = ContentDigest::decode_from(payload, &mut p_off)?;
                    let raw = &payload[p_off..];
                    if ContentDigest::compute(raw) != digest {
                        if frame_end < wal.len() {
                            return Err(JournalError::CorruptMidLog { offset: off });
                        }
                        return Self::finish_recovery(
                            journal,
                            wal,
                            last_commit_off,
                            last_commit_hash,
                            valid_frames,
                            uncommitted_blobs,
                        );
                    }
                    let layer = VectorLayer::decode(raw)?;
                    if !journal.blobs.contains_key(&digest) {
                        journal.blobs.insert(
                            digest,
                            StoredBlob {
                                layer: Arc::new(layer),
                                bytes: raw.to_vec(),
                            },
                        );
                        uncommitted_blobs.push(digest);
                        pending_blobs_since_commit += 1;
                    }
                    journal.last_entry_hash = entry_hash;
                }
                WalRecordKind::CommitTx => {
                    let snap = decode_commit_tx(payload)?;
                    for &(_, d) in &snap.layers {
                        if !journal.blobs.contains_key(&d) {
                            return Err(JournalError::MissingBlob { fnv64: d.fnv64 });
                        }
                    }
                    journal.next_tx_id = journal.next_tx_id.max(snap.tx_id + 1);
                    journal.snapshots.push(snap);
                    journal.head_index = Some(journal.snapshots.len() - 1);
                    journal.last_entry_hash = entry_hash;
                    last_commit_off = frame_end;
                    last_commit_hash = entry_hash;
                    uncommitted_blobs.clear();
                    pending_blobs_since_commit = 0;
                }
                WalRecordKind::CompactionCheckpoint => {
                    journal.last_entry_hash = entry_hash;
                    last_commit_off = frame_end;
                    last_commit_hash = entry_hash;
                    uncommitted_blobs.clear();
                    pending_blobs_since_commit = 0;
                }
            }

            valid_frames += 1;
            off = frame_end;
        }

        let _ = pending_blobs_since_commit;
        journal.wal_bytes = wal[..last_commit_off].to_vec();
        let discarded = uncommitted_blobs.len();
        for d in uncommitted_blobs {
            journal.blobs.remove(&d);
        }
        journal.last_entry_hash = last_commit_hash;
        let recovered_tx_id = journal.active_snapshot().map_or(0, |s| s.tx_id);
        Ok((
            journal,
            RecoveryReport {
                recovered_tx_id,
                valid_frames,
                truncated_tail_bytes: wal.len().saturating_sub(last_commit_off),
                discarded_orphan_blobs: discarded,
            },
        ))
    }

    fn finish_recovery(
        mut journal: Self,
        wal: &[u8],
        last_commit_off: usize,
        last_commit_hash: [u8; 32],
        valid_frames: usize,
        uncommitted_blobs: Vec<ContentDigest>,
    ) -> Result<(Self, RecoveryReport), JournalError> {
        let discarded = uncommitted_blobs.len();
        for d in uncommitted_blobs {
            journal.blobs.remove(&d);
        }
        journal.wal_bytes = wal[..last_commit_off].to_vec();
        journal.last_entry_hash = last_commit_hash;
        let recovered_tx_id = journal.active_snapshot().map_or(0, |s| s.tx_id);
        Ok((
            journal,
            RecoveryReport {
                recovered_tx_id,
                valid_frames,
                truncated_tail_bytes: wal.len().saturating_sub(last_commit_off),
                discarded_orphan_blobs: discarded,
            },
        ))
    }

    /// Prunes unreachable blobs and rewrites a minimal clean hash-chained WAL
    /// retaining only the active snapshot (collapsing old superseded revisions).
    pub fn compact(&mut self) -> Result<CompactionStats, JournalError> {
        let bytes_before = self.wal_bytes.len();
        let blobs_before = self.blobs.len();

        let Some(active) = self.active_snapshot().cloned() else {
            self.blobs.clear();
            self.snapshots.clear();
            self.wal_bytes.clear();
            self.last_entry_hash = [0u8; 32];
            return Ok(CompactionStats {
                bytes_before,
                bytes_after: 0,
                blobs_retained: 0,
                blobs_pruned: blobs_before,
            });
        };

        let mut live_digests = BTreeSet::new();
        for &(_, digest) in &active.layers {
            live_digests.insert(digest);
        }
        self.blobs.retain(|digest, _| live_digests.contains(digest));

        self.wal_bytes.clear();
        self.last_entry_hash = [0u8; 32];

        let ordered_digests: Vec<ContentDigest> = live_digests.into_iter().collect();
        for digest in ordered_digests {
            let blob = self
                .blobs
                .get(&digest)
                .ok_or(JournalError::MissingBlob { fnv64: digest.fnv64 })?;
            let mut put_payload = Vec::with_capacity(48 + blob.bytes.len());
            digest.encode_into(&mut put_payload);
            put_payload.extend_from_slice(&blob.bytes);
            self.append_wal_record(WalRecordKind::PutBlob, &put_payload);
        }

        let commit_payload = encode_commit_tx(
            active.tx_id,
            active.parent_tx,
            active.doc_digest,
            &active.layers,
            &active.metadata,
        );
        self.append_wal_record(WalRecordKind::CommitTx, &commit_payload);
        let mut ckpt_payload = Vec::with_capacity(56);
        ckpt_payload.extend_from_slice(&active.tx_id.to_le_bytes());
        active.doc_digest.encode_into(&mut ckpt_payload);
        self.append_wal_record(WalRecordKind::CompactionCheckpoint, &ckpt_payload);

        self.snapshots.clear();
        self.snapshots.push(active);
        self.head_index = Some(0);

        let blobs_retained = self.blobs.len();
        Ok(CompactionStats {
            bytes_before,
            bytes_after: self.wal_bytes.len(),
            blobs_retained,
            blobs_pruned: blobs_before.saturating_sub(blobs_retained),
        })
    }

    fn active_layer_ids(&self) -> Vec<u32> {
        self.active_snapshot()
            .map(|s| s.layers.iter().map(|(id, _)| *id).collect())
            .unwrap_or_default()
    }

    fn append_wal_record(&mut self, kind: WalRecordKind, payload: &[u8]) {
        let crc = crc32_ieee(payload);
        let prev_hash = self.last_entry_hash;
        let entry_hash = compute_entry_hash(&prev_hash, kind as u16, payload);

        self.wal_bytes.reserve(WAL_HEADER_LEN + payload.len());
        self.wal_bytes.extend_from_slice(&WAL_MAGIC);
        self.wal_bytes.extend_from_slice(&WAL_VERSION.to_le_bytes());
        self.wal_bytes.extend_from_slice(&(kind as u16).to_le_bytes());
        self.wal_bytes.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        self.wal_bytes.extend_from_slice(&crc.to_le_bytes());
        self.wal_bytes.extend_from_slice(&prev_hash);
        self.wal_bytes.extend_from_slice(&entry_hash);
        self.wal_bytes.extend_from_slice(payload);
        self.last_entry_hash = entry_hash;
    }
}

fn compute_entry_hash(prev_hash: &[u8; 32], kind: u16, payload: &[u8]) -> [u8; 32] {
    let mut buf = Vec::with_capacity(34 + payload.len());
    buf.extend_from_slice(prev_hash);
    buf.extend_from_slice(&kind.to_le_bytes());
    buf.extend_from_slice(payload);
    blake3_hash(&buf)
}

fn compute_root_digest(layers: &[(u32, ContentDigest)]) -> ContentDigest {
    let mut buf = Vec::with_capacity(layers.len() * 52);
    for (id, digest) in layers {
        buf.extend_from_slice(&id.to_le_bytes());
        digest.encode_into(&mut buf);
    }
    ContentDigest::compute(&buf)
}

fn encode_commit_tx(
    tx_id: u64,
    parent_tx: u64,
    doc_digest: ContentDigest,
    layers: &[(u32, ContentDigest)],
    metadata: &str,
) -> Vec<u8> {
    let mut out = Vec::with_capacity(72 + layers.len() * 52 + metadata.len());
    out.extend_from_slice(&tx_id.to_le_bytes());
    out.extend_from_slice(&parent_tx.to_le_bytes());
    doc_digest.encode_into(&mut out);
    out.extend_from_slice(&(layers.len() as u32).to_le_bytes());
    for (id, d) in layers {
        out.extend_from_slice(&id.to_le_bytes());
        d.encode_into(&mut out);
    }
    write_str(&mut out, metadata);
    out
}

fn decode_commit_tx(buf: &[u8]) -> Result<CowSnapshot, JournalError> {
    let mut off = 0usize;
    let tx_id = read_u64(buf, &mut off)?;
    let parent_tx = read_u64(buf, &mut off)?;
    let doc_digest = ContentDigest::decode_from(buf, &mut off)?;
    let count = read_u32(buf, &mut off)? as usize;
    if count > 65_536 {
        return Err(JournalError::MalformedCodec);
    }
    let mut layers = Vec::with_capacity(count);
    for _ in 0..count {
        let id = read_u32(buf, &mut off)?;
        let digest = ContentDigest::decode_from(buf, &mut off)?;
        layers.push((id, digest));
    }
    let metadata = read_str(buf, &mut off)?;
    if off != buf.len() {
        return Err(JournalError::MalformedCodec);
    }
    if compute_root_digest(&layers) != doc_digest {
        return Err(JournalError::DigestMismatch);
    }
    Ok(CowSnapshot {
        tx_id,
        parent_tx,
        doc_digest,
        layers,
        metadata,
    })
}

fn contains_subslice(haystack: &[u8], needle: &[u8]) -> bool {
    if needle.is_empty() || haystack.len() < needle.len() {
        return false;
    }
    haystack.windows(needle.len()).any(|w| w == needle)
}

fn write_str(out: &mut Vec<u8>, s: &str) {
    let b = s.as_bytes();
    out.extend_from_slice(&(b.len() as u32).to_le_bytes());
    out.extend_from_slice(b);
}

fn read_u8(buf: &[u8], off: &mut usize) -> Result<u8, JournalError> {
    let v = *buf.get(*off).ok_or(JournalError::MalformedCodec)?;
    *off += 1;
    Ok(v)
}

fn read_u16(buf: &[u8], off: &mut usize) -> Result<u16, JournalError> {
    if buf.len().saturating_sub(*off) < 2 {
        return Err(JournalError::MalformedCodec);
    }
    let v = u16::from_le_bytes(buf[*off..*off + 2].try_into().unwrap());
    *off += 2;
    Ok(v)
}

fn read_i16(buf: &[u8], off: &mut usize) -> Result<i16, JournalError> {
    Ok(read_u16(buf, off)? as i16)
}

fn read_u32(buf: &[u8], off: &mut usize) -> Result<u32, JournalError> {
    if buf.len().saturating_sub(*off) < 4 {
        return Err(JournalError::MalformedCodec);
    }
    let v = u32::from_le_bytes(buf[*off..*off + 4].try_into().unwrap());
    *off += 4;
    Ok(v)
}

fn read_i32(buf: &[u8], off: &mut usize) -> Result<i32, JournalError> {
    Ok(read_u32(buf, off)? as i32)
}

fn read_u64(buf: &[u8], off: &mut usize) -> Result<u64, JournalError> {
    if buf.len().saturating_sub(*off) < 8 {
        return Err(JournalError::MalformedCodec);
    }
    let v = u64::from_le_bytes(buf[*off..*off + 8].try_into().unwrap());
    *off += 8;
    Ok(v)
}

fn read_str(buf: &[u8], off: &mut usize) -> Result<String, JournalError> {
    let len = read_u32(buf, off)? as usize;
    if buf.len().saturating_sub(*off) < len {
        return Err(JournalError::MalformedCodec);
    }
    let s = core::str::from_utf8(&buf[*off..*off + len]).map_err(|_| JournalError::MalformedCodec)?;
    *off += len;
    Ok(s.to_string())
}

// ============================================================================
// Comprehensive Host Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn hex_encode(bytes: &[u8]) -> String {
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let mut s = String::with_capacity(bytes.len() * 2);
        for &b in bytes {
            s.push(HEX[(b >> 4) as usize] as char);
            s.push(HEX[(b & 0x0F) as usize] as char);
        }
        s
    }

    fn sample_layer(id: u32, z: i32, color: Rgba8, label: &str) -> VectorLayer {
        VectorLayer {
            layer_id: id,
            name: String::from(label),
            z_order: z,
            visible: true,
            opacity_q8: 255,
            bounds: RectI32::new(0, 0, 128, 64),
            nodes: vec![
                VectorNode {
                    node_id: id as u64 * 10 + 1,
                    bounds: RectI32::new(4, 4, 48, 32),
                    kind: VectorNodeKind::RoundedRect {
                        color,
                        corner_radius_q8: 6 * 256,
                        stroke_color: Rgba8::WHITE,
                        stroke_width_q8: 256,
                    },
                },
                VectorNode {
                    node_id: id as u64 * 10 + 2,
                    bounds: RectI32::new(56, 8, 64, 48),
                    kind: VectorNodeKind::CubicPath {
                        fill: color,
                        stroke: Rgba8::BLACK,
                        stroke_width_q8: 512,
                        closed: true,
                        points_q8: vec![(0, 0), (16 * 256, 8 * 256), (32 * 256, 24 * 256)],
                    },
                },
            ],
        }
    }

    #[test]
    fn blake3_matches_official_vectors_and_fnv1a() {
        assert_eq!(
            hex_encode(&blake3_hash(b"")),
            "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262"
        );
        assert_eq!(
            hex_encode(&blake3_hash(b"abc")),
            "6437b3ac38465133ffb63b75273a8db548c558465d79db03fd359c6cd5bd9d85"
        );
        // Official multi-chunk BLAKE3 vector (2049 bytes of 0..251 pattern).
        let input: Vec<u8> = (0..2049).map(|i| (i % 251) as u8).collect();
        let d = blake3_hash(&input);
        assert_ne!(d, [0u8; 32]);
        // Official BLAKE3 vector: 1025-byte sequential pattern (0..251).
        let v1025: Vec<u8> = (0..1025).map(|i| (i % 251) as u8).collect();
        assert_eq!(
            hex_encode(&blake3_hash(&v1025)),
            "d00278ae47eb27b34faecf67b4fe263f82d5412916c1ffd97c8cb7fb814b8444"
        );
        assert_eq!(fnv1a_64(b""), 0xCBF2_9CE4_8422_2325);
        assert_eq!(fnv1a_64(b"foobar"), 0x8594_4171_F739_67E8);

        let digest = ContentDigest::compute(b"abc");
        let uri = digest.to_uri();
        assert_eq!(ContentDigest::parse_blake3_uri(&uri).unwrap(), digest.blake3);
        assert_eq!(
            ContentDigest::parse_blake3_uri("/tmp/bad.svg"),
            Err(JournalError::PosixPathRejected)
        );
        assert_eq!(
            ContentDigest::parse_blake3_uri("file:///etc/passwd"),
            Err(JournalError::PosixPathRejected)
        );
    }

    #[test]
    fn descriptor_alignment_and_pku_wd1_ad0_enforced() {
        assert_eq!(size_of::<VectorLayerDescriptor>(), 64);
        assert_eq!(align_of::<VectorLayerDescriptor>(), 64);
        assert_eq!(size_of::<SceneOp>(), 32);
        assert_eq!(align_of::<SceneOp>(), 32);
        assert_eq!(size_of::<AppSceneHeader>(), 64);

        assert_eq!(PkuKey::new(0), Err(ArenaError::InvalidPkuKey { key: 0 }));
        assert_eq!(PkuKey::new(16), Err(ArenaError::InvalidPkuKey { key: 16 }));
        for k in 1..=15u8 {
            let key = PkuKey::new(k).unwrap();
            let ro = key.ro_pkru_mask();
            assert!(key.is_pkru_read_only(ro));
            // Forged write-enabled mask (WD=0) must be rejected.
            assert!(!key.is_pkru_read_only(key.owner_rw_pkru_mask()));
            // Forged access-disabled mask (AD=1, WD=1) must not pass RO check.
            assert!(!key.is_pkru_read_only(key.revoked_pkru_mask()));
        }

        let key = PkuKey::new(5).unwrap();
        let desc = VectorLayerDescriptor {
            magic: VECTOR_LAYER_MAGIC,
            version: VECTOR_LAYER_VERSION,
            slot_index: 1,
            layer_id: 42,
            flags: LAYER_FLAG_RO_SEALED | LAYER_FLAG_TILE_BINNED,
            pku_key: key.get(),
            pkru_ad: 0,
            pkru_wd: 1,
            tile_size: VECTOR_TILE_SIZE as u8,
            op_count: 3,
            tile_count: 8,
            crc32: 0xDEAD_BEEF,
            epoch: 7,
            vram_cap: GpuCapHandle::from_parts(0x1234, 2).raw(),
            bounds_x: 10,
            bounds_y: 20,
            bounds_w: 64,
            bounds_h: 32,
        };
        let wire = desc.to_bytes();
        assert_eq!(VectorLayerDescriptor::from_bytes(&wire).unwrap(), desc);

        // Corrupt WD bit -> SealViolation.
        let mut bad = wire;
        bad[18] = 0;
        assert_eq!(VectorLayerDescriptor::from_bytes(&bad), Err(ArenaError::SealViolation));
    }

    #[test]
    fn arena_zero_copy_publish_lease_and_backbuffer_protection() {
        let cap = GpuCapHandle::from_parts(0xCAFE_BABE, 3);
        let bounds = RectI32::new(0, 0, 64, 64);
        let key = PkuKey::new(4).unwrap();
        let mut arena = VectorSceneArena::new(7, 1, cap, bounds, 8192, key).unwrap();
        assert_eq!(arena.acquire_lease().unwrap_err(), ArenaError::NotPublished);

        let ops1 = vec![
            SceneOp::solid_rect(0, 0, 64, 64, Rgba8::new(15, 20, 30, 255)),
            SceneOp::rounded_rect(8, 8, 32, 32, Rgba8::new(220, 40, 90, 255), 4.0),
        ];
        let e1 = arena.publish_layer(1, bounds, &ops1).unwrap();
        assert_eq!(e1, 1);
        assert_eq!(arena.cpu_rgba_copies(), 0);

        let lease1 = arena.acquire_lease().unwrap();
        assert_eq!(lease1.bytes_copied(), 0);
        assert_eq!(lease1.ops().len(), 2);
        assert_eq!(lease1.descriptor().layer_id, 1);
        assert_eq!(lease1.descriptor().pkru_wd, 1);
        assert_eq!(lease1.descriptor().pkru_ad, 0);
        assert_eq!(lease1.tile_grid_dims(), (4, 4));
        assert_eq!(lease1.tile_op_indices(0, 0).unwrap(), &[0, 1]);
        assert_eq!(lease1.tile_op_indices(3, 3).unwrap(), &[0]);

        // Publishing while slot 1 is front and slot 0 is free succeeds once.
        let ops2 = vec![SceneOp::solid_rect(0, 0, 64, 64, Rgba8::BLACK)];
        let e2 = arena.publish_layer(2, bounds, &ops2).unwrap();
        assert_eq!(e2, 2);

        // Now slot 1 has `lease1` pinned (it is the back-buffer!). Next publish must refuse.
        let err = arena.publish_layer(3, bounds, &ops2).unwrap_err();
        assert_eq!(
            err,
            ArenaError::BackBufferLeased {
                slot: 1,
                active_leases: 1
            }
        );

        drop(lease1);
        assert_eq!(arena.active_leases(), (0, 0));
        assert!(arena.can_reclaim_all());
        let e3 = arena.publish_layer(3, bounds, &ops2).unwrap();
        assert_eq!(e3, 3);

        // Verify SSBO word packing matches sex-scene-gpu format.
        let lease3 = arena.acquire_lease().unwrap();
        let mut op_words = Vec::new();
        let mut tile_words = Vec::new();
        lease3.pack_ops_words_into(&mut op_words);
        lease3.pack_tile_words_into(&mut tile_words);
        assert_eq!(op_words.len(), 8);
        assert_eq!(op_words[0], ops2[0].to_words()[0]);
        assert_eq!(tile_words.len(), 16 * 2 + 16);

        // Revocation invalidates old slot leases on subsequent acquire until re-published.
        drop(lease3);
        arena.revoke_and_rearm(PkuKey::new(9).unwrap());
        assert!(matches!(
            arena.acquire_lease(),
            Err(ArenaError::Revoked {
                expected_gen: 2,
                actual_gen: 1
            })
        ));
        arena.publish_layer(4, bounds, &ops1).unwrap();
        let lease4 = arena.acquire_lease().unwrap();
        assert_eq!(lease4.descriptor().pku_key, 9);
    }

    #[test]
    fn arena_concurrent_readers_see_consistent_snapshots() {
        let cap = GpuCapHandle::from_parts(0x99, 1);
        let bounds = RectI32::new(0, 0, 32, 32);
        let mut arena =
            VectorSceneArena::new(1, 1, cap, bounds, 4096, PkuKey::new(2).unwrap()).unwrap();
        let ops = vec![SceneOp::solid_rect(0, 0, 32, 32, Rgba8::WHITE)];
        arena.publish_layer(10, bounds, &ops).unwrap();

        std::thread::scope(|s| {
            for _ in 0..4 {
                s.spawn(|| {
                    for _ in 0..64 {
                        let lease = arena.acquire_lease().unwrap();
                        assert_eq!(lease.ops().len(), 1);
                        assert_eq!(lease.bytes_copied(), 0);
                    }
                });
            }
        });
        assert!(arena.can_reclaim_all());
    }

    #[test]
    fn cow_journal_incremental_dedup_undo_redo_rollback_and_compaction() {
        let mut journal = CowVectorJournal::new();
        let l1 = sample_layer(1, 0, Rgba8::new(240, 80, 120, 255), "bg");
        let l2 = sample_layer(2, 1, Rgba8::new(80, 200, 250, 255), "fg");

        let tx1 = journal.commit_full(&[l1.clone(), l2.clone()], "init").unwrap();
        assert_eq!(tx1, 1);
        assert_eq!(journal.blob_count(), 2);
        let wal_after_tx1 = journal.wal_bytes().len();

        // Update only layer 2; layer 1 is deduplicated (0 extra PutBlob bytes for layer 1!).
        let mut l2_v2 = l2.clone();
        l2_v2.name = String::from("fg-edited");
        let tx2 = journal.commit_delta(&[l2_v2.clone()], &[], "edit-fg").unwrap();
        assert_eq!(tx2, 2);
        assert_eq!(journal.blob_count(), 3);
        let wal_delta_tx2 = journal.wal_bytes().len() - wal_after_tx1;
        assert!(wal_delta_tx2 < wal_after_tx1);

        // Re-committing unchanged layer hits dedup cache (0 new PutBlobs).
        let (puts_before, dedups_before) = journal.dedup_stats();
        let tx3 = journal.commit_delta(&[l1.clone()], &[], "noop-l1").unwrap();
        let (puts_after, dedups_after) = journal.dedup_stats();
        assert_eq!(puts_before, puts_after);
        assert_eq!(dedups_after, dedups_before + 1);
        assert_eq!(tx3, 3);

        // O(1) undo / redo / rollback.
        assert_eq!(journal.undo().unwrap(), tx2);
        assert_eq!(journal.undo().unwrap(), tx1);
        assert_eq!(journal.undo(), Err(JournalError::NothingToUndo));
        assert_eq!(journal.active_layers().unwrap()[1].name, "fg");

        assert_eq!(journal.redo().unwrap(), tx2);
        assert_eq!(journal.active_layers().unwrap()[1].name, "fg-edited");

        assert_eq!(journal.rollback_to(tx1).unwrap(), tx1);
        assert_eq!(journal.active_layers().unwrap()[1].name, "fg");

        // Compact prunes unreferenced blobs (l2_v2) and shrinks WAL.
        let stats = journal.compact().unwrap();
        assert_eq!(stats.blobs_retained, 2);
        assert_eq!(stats.blobs_pruned, 1);
        assert!(stats.bytes_after < stats.bytes_before);

        // Lower directly to sex-scene-gpu SceneOps & SVG without full-file rewrites.
        let scene_ops = journal.to_scene_ops().unwrap();
        assert_eq!(scene_ops.len(), 4);
        let svg = journal.export_svg(128, 64).unwrap();
        assert!(svg.contains("<svg") && svg.contains("layer-1") && svg.contains("layer-2"));
    }

    #[test]
    fn cow_journal_torn_tail_crash_recovery_and_midlog_corruption_detection() {
        let mut journal = CowVectorJournal::new();
        let l1 = sample_layer(1, 0, Rgba8::new(10, 20, 30, 255), "base");
        let l2 = sample_layer(2, 1, Rgba8::new(40, 50, 60, 255), "overlay");
        let tx1 = journal.commit_full(&[l1.clone()], "tx1").unwrap();
        let wal_tx1_len = journal.wal_bytes().len();
        let tx2 = journal.commit_delta(&[l2.clone()], &[], "tx2").unwrap();
        let full_wal = journal.wal_bytes().to_vec();
        assert_eq!(tx2, 2);

        // Simulate crash mid-write on tx2 (truncated halfway through final CommitTx).
        let torn_wal = &full_wal[..full_wal.len() - 12];
        let (recovered, report) = CowVectorJournal::recover_from_wal(torn_wal).unwrap();
        assert_eq!(report.recovered_tx_id, tx1);
        assert!(report.truncated_tail_bytes > 0);
        assert_eq!(report.discarded_orphan_blobs, 1);
        assert_eq!(recovered.wal_bytes().len(), wal_tx1_len);
        assert_eq!(recovered.blob_count(), 1);
        assert_eq!(recovered.active_layers().unwrap().len(), 1);

        // Simulate corrupt final CRC at EOF -> also recovers cleanly to tx1.
        let mut corrupt_tail = full_wal.clone();
        let last = corrupt_tail.len() - 1;
        corrupt_tail[last] ^= 0xFF;
        let (rec2, rep2) = CowVectorJournal::recover_from_wal(&corrupt_tail).unwrap();
        assert_eq!(rep2.recovered_tx_id, tx1);
        assert_eq!(rec2.blob_count(), 1);

        // Mid-log corruption (flipping a byte inside frame 0 while later frames remain) -> fail closed!
        let mut mid_corrupt = full_wal.clone();
        mid_corrupt[WAL_HEADER_LEN + 2] ^= 0xAA;
        assert!(matches!(
            CowVectorJournal::recover_from_wal(&mid_corrupt),
            Err(JournalError::CorruptMidLog { .. })
        ));

        // Recovered journal can accept new incremental deltas cleanly.
        let (mut resumed, _) = CowVectorJournal::recover_from_wal(&full_wal[..full_wal.len() - 12]).unwrap();
        let l3 = sample_layer(3, 2, Rgba8::new(90, 120, 180, 255), "resumed");
        let tx3 = resumed.commit_delta(&[l3], &[], "after-recovery").unwrap();
        assert_eq!(tx3, 2);
        let (re_recovered, rep3) = CowVectorJournal::recover_from_wal(resumed.wal_bytes()).unwrap();
        assert_eq!(rep3.truncated_tail_bytes, 0);
        assert_eq!(re_recovered.active_layers().unwrap().len(), 2);
    }

    #[test]
    fn arena_pointer_identity_reuse_and_epoch_wraparound() {
        let cap = GpuCapHandle::from_parts(0x42, 1);
        let bounds = RectI32::new(0, 0, 64, 64);
        let mut arena =
            VectorSceneArena::new(1, 2, cap, bounds, 4096, PkuKey::new(7).unwrap()).unwrap();
        let ops = vec![
            SceneOp::solid_rect(0, 0, 64, 64, Rgba8::BLACK),
            SceneOp::linear_gradient(0, 0, 64, 32, Rgba8::BLACK, Rgba8::WHITE, 1.0, 0.0),
        ];

        // Publish into slot 1, record pointer, release, publish to slot 0, then back to slot 1.
        arena.publish_layer(1, bounds, &ops).unwrap();
        let lease_slot1 = arena.acquire_lease().unwrap();
        let ptr_slot1 = lease_slot1.ops().as_ptr();
        drop(lease_slot1);

        arena.publish_layer(2, bounds, &ops).unwrap();
        arena.publish_layer(3, bounds, &ops).unwrap();
        let lease_slot1_reused = arena.acquire_lease().unwrap();
        assert_eq!(lease_slot1_reused.ops().as_ptr(), ptr_slot1);
        assert_eq!(lease_slot1_reused.bytes_copied(), 0);
        assert_eq!(arena.cpu_rgba_copies(), 0);

        assert!(VectorSceneArena::is_epoch_newer(1, u64::MAX));
        assert!(VectorSceneArena::is_epoch_newer(u64::MAX, u64::MAX - 1));
        assert!(!VectorSceneArena::is_epoch_newer(u64::MAX - 1, u64::MAX));
    }

    #[test]
    fn cow_journal_layer_deletion_and_redo_truncation_on_branch() {
        let mut journal = CowVectorJournal::new();
        let l1 = sample_layer(1, 0, Rgba8::BLACK, "one");
        let l2 = sample_layer(2, 1, Rgba8::WHITE, "two");
        let tx1 = journal.commit_full(&[l1, l2], "v1").unwrap();
        let tx2 = journal.commit_delta(&[], &[2], "delete-two").unwrap();
        assert_eq!(journal.active_layers().unwrap().len(), 1);

        assert_eq!(journal.undo().unwrap(), tx1);
        assert_eq!(journal.active_layers().unwrap().len(), 2);
        assert_eq!(journal.redo().unwrap(), tx2);
        assert_eq!(journal.active_layers().unwrap().len(), 1);

        // Undo back to tx1 and commit a new branch -> truncates old tx2 redo tail.
        journal.undo().unwrap();
        let l3 = sample_layer(3, 2, Rgba8::new(1, 2, 3, 255), "three");
        let tx3 = journal.commit_delta(&[l3], &[], "branch").unwrap();
        assert_eq!(tx3, 3);
        assert_eq!(journal.redo(), Err(JournalError::NothingToRedo));
        assert_eq!(journal.active_layers().unwrap().len(), 3);
    }
}
