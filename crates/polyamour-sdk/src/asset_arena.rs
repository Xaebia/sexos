// SPDX-License-Identifier: GPL-3.0-only
//! De-POSIXified GPU asset arena (`hash://blake3:` + RO-sealed PKU slabs +
//! zero-copy GPUDirect Storage handoff) and `LanTileOffload` work-stealing
//! scheduler for Polyamour (`crates/polyamour-sdk`).
//!
//! # Architecture
//! - **Zero POSIX paths / zero `std::fs` loads**: every mesh vertex buffer,
//!   index buffer, and texture payload is addressed exclusively by its
//!   256-bit BLAKE3 content digest (`hash://blake3:<64-lowercase-hex>`).
//! - **64-byte cache-line-aligned [`GpuAssetDescriptor`]**: fits in a single
//!   x86_64/Ampere cache line (`size_of == 64`, `align_of == 64`) and carries
//!   the full 32-byte BLAKE3 digest, 49-bit GPU VA, 64B-aligned slab offset,
//!   `dma_lend` loan ID, PKU protection key (`1..=15`), and RO-seal flags.
//! - **RO-sealed PKU slabs (`WD=1, AD=0`)**: vertex, index, and texture slabs
//!   stage writes in `ReadWrite` (`AD=0, WD=0`) and transition to immutable
//!   `ReadOnlySealed` (`AD=0, WD=1`) before zero-copy GPUDirect Storage
//!   (`0xC7B5` CE2 `AMPERE_DMA_COPY_B`) handoff — eliminating CPU upload bounce
//!   copies while enforcing hardware write protection.
//! - **[`LanTileOffload`] work-stealing scheduler**: dispatches capability-gated
//!   (`CAP_RIGHT_GPU_COMPUTE`) tile packets between the local GPU (e.g.
//!   Alienware `x17` RTX 3070 GA104) and LAN peers (e.g. ASUS `TUF A14`) using
//!   a purely deterministic integer microsecond cost model, with idle-GPU
//!   work stealing and automatic local GPU fallback on peer timeout.

#![forbid(unsafe_code)]

use crate::wire::MeshData;
use alloc::{
    collections::{BTreeMap, VecDeque},
    format,
    string::String,
    vec::Vec,
};
use core::fmt;

// ============================================================================
// Architectural Constants
// ============================================================================

/// Canonical content-addressed asset URI prefix (replaces POSIX filesystem paths).
pub const HASH_URI_PREFIX: &str = "hash://blake3:";

/// Hardware cache line size in bytes for [`GpuAssetDescriptor`] and slab alignment.
pub const CACHE_LINE_BYTES: usize = 64;

/// Architectural page alignment for `dma_lend` staging loans and Ampere GPU VAs.
pub const GDS_PAGE_BYTES: u64 = 4096;

/// Minimum single GPUDirect Storage transfer size (4 KiB, matches `sex-pdx`).
pub const GDS_MIN_TRANSFER_BYTES: u64 = 4 * 1024;

/// Maximum single GPUDirect Storage transfer size (64 MiB, matches `sex-pdx`).
pub const GDS_MAX_TRANSFER_BYTES: u64 = 64 * 1024 * 1024;

/// Maximum `dma_lend` staging window size (128 MiB, matches `sex-pdx`).
pub const GDS_MAX_LOAN_WINDOW_BYTES: u64 = 128 * 1024 * 1024;

/// Maximum 48-bit NVMe LBA supported by the 3x`u64` PDX GPUDirect wire contract.
pub const GDS_MAX_LBA: u64 = (1u64 << 48) - 1;

/// Maximum 49-bit Ampere GMMU v2 GPU virtual address (inclusive).
pub const MAX_GPU_VA: u64 = (1u64 << 49) - 1;

/// NVIDIA Ampere Copy Engine B class (`AMPERE_DMA_COPY_B`, CE2 on RTX 3070 GA104).
pub const AMPERE_DMA_COPY_B_CLASS: u32 = 0xC7B5;

/// GPUDirect wire contract version packed into PDX arg2 `[63:56]`.
pub const GDS_WIRE_VERSION_V1: u8 = 1;

/// Schedule transfer asynchronously on `0xC7B5` CE2 without stalling graphics queue.
pub const GDS_FLAG_CE2_ASYNC: u8 = 1 << 0;
/// Hint to bypass GPU L2 cache allocation for large streaming assets.
pub const GDS_FLAG_BYPASS_L2: u8 = 1 << 1;
/// Emit a CE2 release fence immediately after the final GDDR6 write.
pub const GDS_FLAG_FENCE_AFTER: u8 = 1 << 2;
/// Mask of all defined GPUDirect Storage request flags.
pub const GDS_FLAGS_VALID_MASK: u8 = GDS_FLAG_CE2_ASYNC | GDS_FLAG_BYPASS_L2 | GDS_FLAG_FENCE_AFTER;

/// Minimum hardware PKU protection key assignable to user asset slabs (key 0 is kernel/default).
pub const PKU_MIN_SLAB_KEY: u8 = 1;
/// Maximum hardware PKU protection key on x86_64 (`PKRU` has 16 2-bit domains).
pub const PKU_MAX_SLAB_KEY: u8 = 15;

/// Descriptor flag: backing PKU slab is RO-sealed (`WD=1, AD=0`).
pub const DESC_FLAG_RO_SEALED: u8 = 1 << 0;
/// Descriptor flag: descriptor has valid `dma_lend` + GPU VA metadata for GPUDirect Storage.
pub const DESC_FLAG_GDS_READY: u8 = 1 << 1;
/// Descriptor flag: asset bytes are confirmed resident in GDDR6 VRAM.
pub const DESC_FLAG_VRAM_RESIDENT: u8 = 1 << 2;
/// Descriptor flag: backing slab has been revoked (`AD=1, WD=1`).
pub const DESC_FLAG_REVOKED: u8 = 1 << 3;
const DESC_FLAGS_STATE_MASK: u8 = 0x0F;
const DESC_FORMAT_SHIFT: u8 = 4;

/// Capability right required to submit or execute GPU compute render tiles.
pub const CAP_RIGHT_GPU_COMPUTE: u64 = 1 << 7;
/// Capability right permitting read-only mapping of RO-sealed VRAM asset slabs.
pub const CAP_RIGHT_VRAM_RO_MAP: u64 = 1 << 8;
/// Capability right permitting remote LAN peer tile offload.
pub const CAP_RIGHT_LAN_OFFLOAD: u64 = 1 << 9;

/// Binary magic header (`"PLTL"`) for [`RenderTilePacket`] wire framing.
pub const TILE_PACKET_MAGIC: u32 = 0x504C_544C;
/// Wire format version for [`RenderTilePacket`].
pub const TILE_PACKET_VERSION: u16 = 1;
/// Fixed serialized size in bytes of [`RenderTilePacket`].
pub const TILE_PACKET_WIRE_BYTES: usize = 88;

/// Default peer quarantine cooldown (ms) after a tile timeout before retrying remote offload.
pub const DEFAULT_PEER_COOLDOWN_MS: u64 = 5_000;
/// Linear HDR RGBA32F bytes per rendered tile pixel (4 x `f32`).
pub const TILE_RESULT_BYTES_PER_PIXEL: u64 = 16;

// ============================================================================
// Pure Safe-Rust BLAKE3-256 (`#![no_std]`, zero external dependencies)
// ============================================================================

const BLAKE3_IV: [u32; 8] = [
    0x6A09_E667,
    0xBB67_AE85,
    0x3C6E_F372,
    0xA54F_F53A,
    0x510E_527F,
    0x9B05_688C,
    0x1F83_D9AB,
    0x5BE0_CD19,
];

const BLAKE3_MSG_PERMUTATION: [usize; 16] = [2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8];

const BLAKE3_BLOCK_LEN: usize = 64;
const BLAKE3_CHUNK_LEN: usize = 1024;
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
    // Columns
    blake3_g(state, 0, 4, 8, 12, m[0], m[1]);
    blake3_g(state, 1, 5, 9, 13, m[2], m[3]);
    blake3_g(state, 2, 6, 10, 14, m[4], m[5]);
    blake3_g(state, 3, 7, 11, 15, m[6], m[7]);
    // Diagonals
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

    blake3_round(&mut state, &block); // round 1
    blake3_permute(&mut block);
    blake3_round(&mut state, &block); // round 2
    blake3_permute(&mut block);
    blake3_round(&mut state, &block); // round 3
    blake3_permute(&mut block);
    blake3_round(&mut state, &block); // round 4
    blake3_permute(&mut block);
    blake3_round(&mut state, &block); // round 5
    blake3_permute(&mut block);
    blake3_round(&mut state, &block); // round 6
    blake3_permute(&mut block);
    blake3_round(&mut state, &block); // round 7

    let mut i = 0;
    while i < 8 {
        state[i] ^= state[i + 8];
        state[i + 8] ^= chaining_value[i];
        i += 1;
    }
    state
}

#[inline]
fn first_8_words(out: [u32; 16]) -> [u32; 8] {
    [out[0], out[1], out[2], out[3], out[4], out[5], out[6], out[7]]
}

#[inline]
fn words_from_le_bytes_64(bytes: &[u8; 64]) -> [u32; 16] {
    let mut out = [0u32; 16];
    let mut i = 0;
    while i < 16 {
        let base = i * 4;
        out[i] = u32::from_le_bytes([
            bytes[base],
            bytes[base + 1],
            bytes[base + 2],
            bytes[base + 3],
        ]);
        i += 1;
    }
    out
}

#[derive(Clone, Copy)]
struct Blake3Output {
    input_chaining_value: [u32; 8],
    block_words: [u32; 16],
    counter: u64,
    block_len: u32,
    flags: u32,
}

impl Blake3Output {
    fn chaining_value(&self) -> [u32; 8] {
        first_8_words(blake3_compress(
            &self.input_chaining_value,
            &self.block_words,
            self.counter,
            self.block_len,
            self.flags,
        ))
    }

    fn root_hash_bytes(&self) -> [u8; 32] {
        let words = blake3_compress(
            &self.input_chaining_value,
            &self.block_words,
            0,
            self.block_len,
            self.flags | BLAKE3_ROOT,
        );
        let mut out = [0u8; 32];
        for i in 0..8 {
            let le = words[i].to_le_bytes();
            out[i * 4..i * 4 + 4].copy_from_slice(&le);
        }
        out
    }
}

struct Blake3ChunkState {
    chaining_value: [u32; 8],
    chunk_counter: u64,
    block: [u8; BLAKE3_BLOCK_LEN],
    block_len: u8,
    blocks_compressed: u8,
}

impl Blake3ChunkState {
    fn new(chunk_counter: u64) -> Self {
        Self {
            chaining_value: BLAKE3_IV,
            chunk_counter,
            block: [0u8; BLAKE3_BLOCK_LEN],
            block_len: 0,
            blocks_compressed: 0,
        }
    }

    fn len(&self) -> usize {
        BLAKE3_BLOCK_LEN * (self.blocks_compressed as usize) + (self.block_len as usize)
    }

    fn start_flag(&self) -> u32 {
        if self.blocks_compressed == 0 {
            BLAKE3_CHUNK_START
        } else {
            0
        }
    }

    fn update(&mut self, mut input: &[u8]) {
        while !input.is_empty() {
            if self.block_len as usize == BLAKE3_BLOCK_LEN {
                let block_words = words_from_le_bytes_64(&self.block);
                self.chaining_value = first_8_words(blake3_compress(
                    &self.chaining_value,
                    &block_words,
                    self.chunk_counter,
                    BLAKE3_BLOCK_LEN as u32,
                    self.start_flag(),
                ));
                self.blocks_compressed += 1;
                self.block = [0u8; BLAKE3_BLOCK_LEN];
                self.block_len = 0;
            }
            let want = BLAKE3_BLOCK_LEN - (self.block_len as usize);
            let take = want.min(input.len());
            let cur = self.block_len as usize;
            self.block[cur..cur + take].copy_from_slice(&input[..take]);
            self.block_len += take as u8;
            input = &input[take..];
        }
    }

    fn output(&self) -> Blake3Output {
        let block_words = words_from_le_bytes_64(&self.block);
        Blake3Output {
            input_chaining_value: self.chaining_value,
            block_words,
            counter: self.chunk_counter,
            block_len: self.block_len as u32,
            flags: self.start_flag() | BLAKE3_CHUNK_END,
        }
    }
}

fn parent_output(left_cv: [u32; 8], right_cv: [u32; 8]) -> Blake3Output {
    let mut block_words = [0u32; 16];
    block_words[..8].copy_from_slice(&left_cv);
    block_words[8..].copy_from_slice(&right_cv);
    Blake3Output {
        input_chaining_value: BLAKE3_IV,
        block_words,
        counter: 0,
        block_len: BLAKE3_BLOCK_LEN as u32,
        flags: BLAKE3_PARENT,
    }
}

/// Compute the canonical 256-bit BLAKE3 digest of `input` in pure safe `#![no_std]` Rust.
pub fn blake3_hash(mut input: &[u8]) -> [u8; 32] {
    let mut chunk_state = Blake3ChunkState::new(0);
    let mut cv_stack = [[0u32; 8]; 54];
    let mut cv_stack_len: usize = 0;

    while !input.is_empty() {
        if chunk_state.len() == BLAKE3_CHUNK_LEN {
            let chunk_cv = chunk_state.output().chaining_value();
            let total_chunks = chunk_state.chunk_counter + 1;
            let mut new_cv = chunk_cv;
            let mut chunks = total_chunks;
            while chunks & 1 == 0 {
                cv_stack_len -= 1;
                new_cv = parent_output(cv_stack[cv_stack_len], new_cv).chaining_value();
                chunks >>= 1;
            }
            cv_stack[cv_stack_len] = new_cv;
            cv_stack_len += 1;
            chunk_state = Blake3ChunkState::new(total_chunks);
        }

        let want = BLAKE3_CHUNK_LEN - chunk_state.len();
        let take = want.min(input.len());
        chunk_state.update(&input[..take]);
        input = &input[take..];
    }

    let mut output = chunk_state.output();
    let mut remaining = cv_stack_len;
    while remaining > 0 {
        remaining -= 1;
        output = parent_output(cv_stack[remaining], output.chaining_value());
    }
    output.root_hash_bytes()
}

// ============================================================================
// Content-Addressed `hash://blake3:` Identity
// ============================================================================

/// 256-bit BLAKE3 content digest identifying an immutable mesh or texture asset.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ContentDigest(pub [u8; 32]);

impl ContentDigest {
    /// Hash arbitrary payload bytes using BLAKE3-256.
    pub fn hash(bytes: &[u8]) -> Self {
        Self(blake3_hash(bytes))
    }

    /// Borrow the raw 32-byte digest.
    #[inline]
    pub const fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }

    /// Encode the digest as 64 lowercase hexadecimal ASCII characters.
    pub fn to_hex(&self) -> String {
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let mut out = String::with_capacity(64);
        for &b in &self.0 {
            out.push(HEX[(b >> 4) as usize] as char);
            out.push(HEX[(b & 0x0F) as usize] as char);
        }
        out
    }

    /// Format as a canonical `hash://blake3:<64-hex>` URI.
    pub fn to_uri(&self) -> String {
        format!("{HASH_URI_PREFIX}{}", self.to_hex())
    }

    /// Parse and strictly validate a `hash://blake3:<64-lowercase-hex>` URI.
    ///
    /// Rejects POSIX filesystem paths (`/`, `./`, `../`, `file://`, etc.)
    /// with [`ArenaError::PosixPathRejected`].
    pub fn from_uri(uri: &str) -> Result<Self, ArenaError> {
        if uri.starts_with('/')
            || uri.starts_with("./")
            || uri.starts_with("../")
            || uri.starts_with("file://")
            || uri.contains('\\')
        {
            return Err(ArenaError::PosixPathRejected);
        }
        let hex = uri
            .strip_prefix(HASH_URI_PREFIX)
            .ok_or(ArenaError::InvalidHashUri)?;
        if hex.len() != 64 {
            return Err(ArenaError::InvalidHashUri);
        }
        let bytes = hex.as_bytes();
        let mut out = [0u8; 32];
        for i in 0..32 {
            let hi = decode_lower_hex_nibble(bytes[i * 2])?;
            let lo = decode_lower_hex_nibble(bytes[i * 2 + 1])?;
            out[i] = (hi << 4) | lo;
        }
        Ok(Self(out))
    }
}

impl fmt::Display for ContentDigest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.to_uri())
    }
}

#[inline]
fn decode_lower_hex_nibble(b: u8) -> Result<u8, ArenaError> {
    match b {
        b'0'..=b'9' => Ok(b - b'0'),
        b'a'..=b'f' => Ok(b - b'a' + 10),
        _ => Err(ArenaError::InvalidHashUri),
    }
}

// ============================================================================
// PKU Protection Key State (`WD=1, AD=0` Read-Only Sealing)
// ============================================================================

/// Hardware x86_64 PKU (`PKRU`) permission state for an asset slab protection key.
///
/// For protection key `k` (`1..=15`), Intel SDM `PKRU` stores:
/// - Bit `2*k`     = `AD` (Access Disable)
/// - Bit `2*k + 1` = `WD` (Write Disable)
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PkuPerm {
    /// Staging mode prior to sealing (`AD=0, WD=0`, 2-bit pair `0b00`).
    ReadWrite,
    /// Immutable RO-sealed mode for zero-copy GPU DMA & shared readers (`AD=0, WD=1`, 2-bit pair `0b10`).
    ReadOnlySealed,
    /// Revoked / quarantined slab (`AD=1, WD=1`, 2-bit pair `0b11`).
    Denied,
}

impl PkuPerm {
    /// Validate that `key` is a legal user slab PKU key (`1..=15`; key 0 is reserved).
    #[inline]
    pub const fn validate_slab_key(key: u8) -> Result<(), ArenaError> {
        if key < PKU_MIN_SLAB_KEY || key > PKU_MAX_SLAB_KEY {
            return Err(ArenaError::InvalidPkuKey(key));
        }
        Ok(())
    }

    /// Return the 2-bit `(WD << 1) | AD` pair for this permission.
    #[inline]
    pub const fn pair_bits(self) -> u32 {
        match self {
            Self::ReadWrite => 0b00,      // AD=0, WD=0
            Self::ReadOnlySealed => 0b10, // AD=0, WD=1
            Self::Denied => 0b11,         // AD=1, WD=1
        }
    }

    /// Return the shifted `PKRU` bits for `key` (`1..=15`).
    #[inline]
    pub const fn pkru_bits(self, key: u8) -> Result<u32, ArenaError> {
        if let Err(e) = Self::validate_slab_key(key) {
            return Err(e);
        }
        Ok(self.pair_bits() << ((key as u32) * 2))
    }

    /// Update `current_pkru` with this permission on protection `key` (`1..=15`).
    #[inline]
    pub const fn apply_to_pkru(self, current_pkru: u32, key: u8) -> Result<u32, ArenaError> {
        if let Err(e) = Self::validate_slab_key(key) {
            return Err(e);
        }
        let shift = (key as u32) * 2;
        let cleared = current_pkru & !(0b11u32 << shift);
        Ok(cleared | (self.pair_bits() << shift))
    }

    /// Decode the permission currently encoded in `pkru` for protection `key` (`1..=15`).
    #[inline]
    pub const fn decode_from_pkru(pkru: u32, key: u8) -> Result<Self, ArenaError> {
        if let Err(e) = Self::validate_slab_key(key) {
            return Err(e);
        }
        let pair = (pkru >> ((key as u32) * 2)) & 0b11;
        match pair {
            0b00 => Ok(Self::ReadWrite),
            0b10 => Ok(Self::ReadOnlySealed),
            // AD=1 denies both read and write regardless of WD bit.
            0b01 | 0b11 => Ok(Self::Denied),
            _ => unreachable!(),
        }
    }

    /// Returns `true` iff `pkru` enforces RO-sealed (`WD=1, AD=0`) on `key`.
    #[inline]
    pub const fn is_ro_sealed(pkru: u32, key: u8) -> bool {
        if key < PKU_MIN_SLAB_KEY || key > PKU_MAX_SLAB_KEY {
            return false;
        }
        let pair = (pkru >> ((key as u32) * 2)) & 0b11;
        pair == 0b10
    }
}

// ============================================================================
// 64-Byte Cache-Line-Aligned `GpuAssetDescriptor`
// ============================================================================

/// Semantic kind of GPU asset stored inside [`AssetArena`].
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AssetKind {
    VertexBuffer = 1,
    IndexBuffer = 2,
    Texture2D = 3,
    TextureCube = 4,
    BvhAcceleration = 5,
    MaterialTable = 6,
}

impl AssetKind {
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            1 => Some(Self::VertexBuffer),
            2 => Some(Self::IndexBuffer),
            3 => Some(Self::Texture2D),
            4 => Some(Self::TextureCube),
            5 => Some(Self::BvhAcceleration),
            6 => Some(Self::MaterialTable),
            _ => None,
        }
    }
}

/// Which RO-sealed PKU slab backs a [`GpuAssetDescriptor`].
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum SlabKind {
    Vertex = 0,
    Index = 1,
    Texture = 2,
}

impl SlabKind {
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Vertex),
            1 => Some(Self::Index),
            2 => Some(Self::Texture),
            _ => None,
        }
    }
}

/// Pixel / block format for texture assets stored in the texture PKU slab.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TextureFormat {
    None = 0,
    Rgba8Unorm = 1,
    Rgba8Srgb = 2,
    Rgba16Float = 3,
    Bc7Unorm = 4,
    R32Float = 5,
}

impl TextureFormat {
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::None),
            1 => Some(Self::Rgba8Unorm),
            2 => Some(Self::Rgba8Srgb),
            3 => Some(Self::Rgba16Float),
            4 => Some(Self::Bc7Unorm),
            5 => Some(Self::R32Float),
            _ => None,
        }
    }

    /// Expected byte length for a `width x height` 2D image in this format.
    pub fn expected_byte_len(self, width: u16, height: u16) -> Result<usize, ArenaError> {
        if width == 0 || height == 0 {
            return Err(ArenaError::InvalidTextureDimensions);
        }
        let w = width as usize;
        let h = height as usize;
        let bytes = match self {
            Self::None => return Err(ArenaError::InvalidTextureFormat),
            Self::Rgba8Unorm | Self::Rgba8Srgb | Self::R32Float => w
                .checked_mul(h)
                .and_then(|px| px.checked_mul(4))
                .ok_or(ArenaError::InvalidTextureDimensions)?,
            Self::Rgba16Float => w
                .checked_mul(h)
                .and_then(|px| px.checked_mul(8))
                .ok_or(ArenaError::InvalidTextureDimensions)?,
            Self::Bc7Unorm => {
                let bx = (w + 3) / 4;
                let by = (h + 3) / 4;
                bx.checked_mul(by)
                    .and_then(|blocks| blocks.checked_mul(16))
                    .ok_or(ArenaError::InvalidTextureDimensions)?
            }
        };
        Ok(bytes)
    }
}

/// 64-byte cache-line-aligned GPU asset descriptor for zero-copy GPUDirect
/// Storage (`0xC7B5` CE2) and RO-sealed PKU slab handoff.
///
/// Exact byte layout (zero implicit padding):
/// - `0..32` : `digest` (full 256-bit BLAKE3 content hash)
/// - `32..40`: `gpu_va` (49-bit Ampere GMMU v2 GPU VA)
/// - `40..44`: `slab_offset` (64B-aligned byte offset inside its PKU slab)
/// - `44..48`: `byte_len` (exact payload length in bytes)
/// - `48..52`: `element_count` (vertices, indices, or texels)
/// - `52..54`: `width_or_stride` (texture width or vertex stride in bytes)
/// - `54..56`: `height_or_mips` (texture height or submesh/mip count)
/// - `56..60`: `dma_loan_object` (`dma_lend` staging loan object ID)
/// - `60`    : `asset_kind` ([`AssetKind`])
/// - `61`    : `slab_kind` ([`SlabKind`])
/// - `62`    : `pku_key` (hardware PKU key `1..=15`)
/// - `63`    : `flags` (low nibble `DESC_FLAG_*`, high nibble [`TextureFormat`])
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuAssetDescriptor {
    pub digest: [u8; 32],
    pub gpu_va: u64,
    pub slab_offset: u32,
    pub byte_len: u32,
    pub element_count: u32,
    pub width_or_stride: u16,
    pub height_or_mips: u16,
    pub dma_loan_object: u32,
    pub asset_kind: u8,
    pub slab_kind: u8,
    pub pku_key: u8,
    pub flags: u8,
}

const _: () = {
    assert!(core::mem::size_of::<GpuAssetDescriptor>() == CACHE_LINE_BYTES);
    assert!(core::mem::align_of::<GpuAssetDescriptor>() == CACHE_LINE_BYTES);
};

impl GpuAssetDescriptor {
    /// Content digest of this asset.
    #[inline]
    pub const fn digest(&self) -> ContentDigest {
        ContentDigest(self.digest)
    }

    /// Canonical `hash://blake3:<64-hex>` URI for this descriptor.
    pub fn uri(&self) -> String {
        self.digest().to_uri()
    }

    /// Decoded semantic [`AssetKind`].
    #[inline]
    pub const fn asset_kind(&self) -> Option<AssetKind> {
        AssetKind::from_u8(self.asset_kind)
    }

    /// Decoded backing [`SlabKind`].
    #[inline]
    pub const fn slab_kind(&self) -> Option<SlabKind> {
        SlabKind::from_u8(self.slab_kind)
    }

    /// Decoded [`TextureFormat`] packed in the upper nibble of `flags`.
    #[inline]
    pub const fn texture_format(&self) -> Option<TextureFormat> {
        TextureFormat::from_u8(self.flags >> DESC_FORMAT_SHIFT)
    }

    /// `true` when the backing PKU slab is RO-sealed (`WD=1, AD=0`).
    #[inline]
    pub const fn is_ro_sealed(&self) -> bool {
        (self.flags & DESC_FLAG_RO_SEALED) != 0
    }

    /// `true` when the descriptor carries valid `dma_lend` & GPU VA fields for GPUDirect Storage.
    #[inline]
    pub const fn is_gds_ready(&self) -> bool {
        (self.flags & DESC_FLAG_GDS_READY) != 0
    }

    /// `true` when the asset payload is confirmed resident in GPU VRAM.
    #[inline]
    pub const fn is_vram_resident(&self) -> bool {
        (self.flags & DESC_FLAG_VRAM_RESIDENT) != 0
    }

    /// `true` when the backing slab has been revoked (`AD=1, WD=1`).
    #[inline]
    pub const fn is_revoked(&self) -> bool {
        (self.flags & DESC_FLAG_REVOKED) != 0
    }

    #[inline]
    fn set_state_flag(&mut self, bit: u8) {
        self.flags |= bit & DESC_FLAGS_STATE_MASK;
    }

    #[inline]
    fn clear_state_flag(&mut self, bit: u8) {
        self.flags &= !(bit & DESC_FLAGS_STATE_MASK);
    }
}

// ============================================================================
// Errors & Zero-Copy GPUDirect Storage Handoff Contract
// ============================================================================

/// Errors returned by [`AssetArena`], [`PkuAssetSlab`], and [`GpuDirectHandoff`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ArenaError {
    /// A POSIX filesystem path was supplied where a `hash://blake3:` URI is required.
    PosixPathRejected,
    /// Malformed or non-canonical `hash://blake3:<64-lowercase-hex>` URI.
    InvalidHashUri,
    /// Invalid PKU protection key (must be in `1..=15`).
    InvalidPkuKey(u8),
    /// Slab keys for vertex/index/texture slabs must be valid and non-conflicting where required.
    DuplicateSlabKey(u8),
    /// Invalid GPU VA or loan window configuration.
    InvalidSlabConfig,
    /// Attempted to write/append to a slab already RO-sealed (`WD=1, AD=0`).
    SlabSealed,
    /// Backing slab has been revoked (`AD=1, WD=1`).
    SlabRevoked,
    /// Payload exceeds remaining slab capacity.
    SlabCapacityExceeded,
    /// Payload was empty or invalid.
    EmptyPayload,
    /// Vertex byte length does not match `vertex_count * stride`.
    InvalidVertexLayout,
    /// Texture width or height was zero or overflowed.
    InvalidTextureDimensions,
    /// Unsupported or missing texture format.
    InvalidTextureFormat,
    /// Texture pixel slice length did not match `width x height x format`.
    InvalidTextureByteLen,
    /// Mesh contained a degenerate face (< 3 vertices) or out-of-range vertex index.
    InvalidMeshTopology,
    /// Requested asset digest or alias was not found in the arena.
    AssetNotFound,
    /// GPUDirect Storage handoff requires the backing slab to be RO-sealed (`WD=1, AD=0`) first.
    NotRoSealed,
    /// GPUDirect Storage request failed hardware alignment, LBA, flag, or VA validation.
    InvalidGdsTransfer,
}

impl fmt::Display for ArenaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::PosixPathRejected => f.write_str("POSIX filesystem paths are forbidden; use hash://blake3: URIs"),
            Self::InvalidHashUri => f.write_str("invalid hash://blake3:<64-hex> URI"),
            Self::InvalidPkuKey(k) => write!(f, "invalid PKU slab key {k} (expected 1..=15)"),
            Self::DuplicateSlabKey(k) => write!(f, "duplicate PKU slab key {k}"),
            Self::InvalidSlabConfig => f.write_str("invalid slab GPU VA, capacity, or dma_lend configuration"),
            Self::SlabSealed => f.write_str("slab is RO-sealed (WD=1, AD=0); writes are forbidden"),
            Self::SlabRevoked => f.write_str("slab has been revoked (AD=1, WD=1)"),
            Self::SlabCapacityExceeded => f.write_str("asset payload exceeds slab capacity"),
            Self::EmptyPayload => f.write_str("asset payload cannot be empty"),
            Self::InvalidVertexLayout => f.write_str("vertex buffer byte length does not match vertex_count * stride"),
            Self::InvalidTextureDimensions => f.write_str("invalid texture dimensions"),
            Self::InvalidTextureFormat => f.write_str("invalid texture format"),
            Self::InvalidTextureByteLen => f.write_str("texture byte length does not match dimensions and format"),
            Self::InvalidMeshTopology => f.write_str("mesh topology contains invalid face or vertex index"),
            Self::AssetNotFound => f.write_str("asset digest not found in arena"),
            Self::NotRoSealed => f.write_str("slab must be RO-sealed (WD=1, AD=0) before GPUDirect handoff"),
            Self::InvalidGdsTransfer => f.write_str("invalid GPUDirect Storage transfer bounds, alignment, or flags"),
        }
    }
}

/// Zero-copy GPUDirect Storage (`sexdrive` NVMe -> `dma_lend` -> `sexgpu-nv` `0xC7B5` CE2)
/// handoff descriptor prepared directly from an RO-sealed [`GpuAssetDescriptor`].
///
/// Matches the 3x`u64` PDX wire encoding of `sex_pdx::gpu_direct::StorageToVramRequest`:
/// - `arg0`: `[63:32] loan_object | [31:16] offset_pages | [15:2] (len_pages - 1) | [1] sector_4k | [0] 0`
/// - `arg1`: `target_vram_va` (49-bit page-aligned Ampere GPU VA)
/// - `arg2`: `[63:56] version(1) | [55:48] flags | [47:0] start_lba`
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuDirectHandoff {
    pub digest: ContentDigest,
    pub loan_object: u32,
    /// 4 KiB page-aligned offset inside the `dma_lend` staging window.
    pub offset: u64,
    /// 4 KiB page-aligned transfer byte length (`4 KiB..=64 MiB`).
    pub byte_len: u64,
    /// Exact payload offset within the first 4 KiB page (`slab_offset % 4096`).
    pub in_page_offset: u16,
    /// Exact unpadded asset payload length in bytes.
    pub payload_byte_len: u32,
    /// 49-bit page-aligned Ampere GDDR6 destination VA.
    pub target_vram_va: u64,
    /// 48-bit starting NVMe logical block address.
    pub start_lba: u64,
    /// NVMe namespace sector size (`512` or `4096`).
    pub sector_size: u16,
    /// Target NVIDIA copy engine class (`0xC7B5` = `AMPERE_DMA_COPY_B`).
    pub copy_engine_class: u32,
    /// Hardware PKU key (`1..=15`) verified RO-sealed (`WD=1, AD=0`).
    pub pku_key: u8,
    /// GPUDirect transfer hints (`GDS_FLAG_*`).
    pub flags: u8,
}

impl GpuDirectHandoff {
    /// Validate all GPUDirect Storage hardware bounds, alignments, and flags.
    pub fn validate(&self) -> Result<(), ArenaError> {
        PkuPerm::validate_slab_key(self.pku_key)?;
        if self.loan_object == 0
            || self.copy_engine_class != AMPERE_DMA_COPY_B_CLASS
            || (self.flags & !GDS_FLAGS_VALID_MASK) != 0
            || (self.sector_size != 512 && self.sector_size != 4096)
            || self.offset % GDS_PAGE_BYTES != 0
            || self.byte_len % GDS_PAGE_BYTES != 0
            || self.byte_len < GDS_MIN_TRANSFER_BYTES
            || self.byte_len > GDS_MAX_TRANSFER_BYTES
            || self.start_lba > GDS_MAX_LBA
            || self.target_vram_va == 0
            || self.target_vram_va % GDS_PAGE_BYTES != 0
            || (self.in_page_offset as u64) >= GDS_PAGE_BYTES
        {
            return Err(ArenaError::InvalidGdsTransfer);
        }
        let loan_end = self
            .offset
            .checked_add(self.byte_len)
            .ok_or(ArenaError::InvalidGdsTransfer)?;
        if loan_end > GDS_MAX_LOAN_WINDOW_BYTES {
            return Err(ArenaError::InvalidGdsTransfer);
        }
        let vram_last = self
            .target_vram_va
            .checked_add(self.byte_len - 1)
            .ok_or(ArenaError::InvalidGdsTransfer)?;
        if vram_last > MAX_GPU_VA {
            return Err(ArenaError::InvalidGdsTransfer);
        }
        Ok(())
    }

    /// Encode this GPUDirect handoff into the canonical 3x`u64` PDX message words.
    pub fn encode_pdx_words(&self) -> Result<[u64; 3], ArenaError> {
        self.validate()?;
        let offset_pages = self.offset / GDS_PAGE_BYTES;
        let len_pages = self.byte_len / GDS_PAGE_BYTES;
        if offset_pages > (u16::MAX as u64) || len_pages == 0 || len_pages > 16_384 {
            return Err(ArenaError::InvalidGdsTransfer);
        }
        let sector_4k: u64 = if self.sector_size == 4096 { 1 } else { 0 };
        let arg0 = ((self.loan_object as u64) << 32)
            | (offset_pages << 16)
            | ((len_pages - 1) << 2)
            | (sector_4k << 1);
        let arg1 = self.target_vram_va;
        let arg2 = ((GDS_WIRE_VERSION_V1 as u64) << 56)
            | ((self.flags as u64) << 48)
            | (self.start_lba & GDS_MAX_LBA);
        Ok([arg0, arg1, arg2])
    }

    /// Decode the 3x`u64` PDX wire words back into `(loan_object, offset, byte_len, target_vram_va, start_lba, sector_size, flags)`.
    pub fn decode_pdx_words(words: [u64; 3]) -> Result<(u32, u64, u64, u64, u64, u16, u8), ArenaError> {
        let [arg0, arg1, arg2] = words;
        if (arg0 & 1) != 0 {
            return Err(ArenaError::InvalidGdsTransfer);
        }
        let version = (arg2 >> 56) as u8;
        if version != GDS_WIRE_VERSION_V1 {
            return Err(ArenaError::InvalidGdsTransfer);
        }
        let flags = ((arg2 >> 48) & 0xFF) as u8;
        if (flags & !GDS_FLAGS_VALID_MASK) != 0 {
            return Err(ArenaError::InvalidGdsTransfer);
        }
        let loan_object = (arg0 >> 32) as u32;
        if loan_object == 0 {
            return Err(ArenaError::InvalidGdsTransfer);
        }
        let offset_pages = (arg0 >> 16) & 0xFFFF;
        let len_pages = ((arg0 >> 2) & 0x3FFF) + 1;
        let sector_size = if ((arg0 >> 1) & 1) == 1 { 4096 } else { 512 };
        let offset = offset_pages * GDS_PAGE_BYTES;
        let byte_len = len_pages * GDS_PAGE_BYTES;
        let start_lba = arg2 & GDS_MAX_LBA;
        if arg1 == 0
            || arg1 % GDS_PAGE_BYTES != 0
            || byte_len < GDS_MIN_TRANSFER_BYTES
            || byte_len > GDS_MAX_TRANSFER_BYTES
            || offset.checked_add(byte_len).map_or(true, |end| end > GDS_MAX_LOAN_WINDOW_BYTES)
            || arg1.checked_add(byte_len - 1).map_or(true, |end| end > MAX_GPU_VA)
        {
            return Err(ArenaError::InvalidGdsTransfer);
        }
        Ok((loan_object, offset, byte_len, arg1, start_lba, sector_size, flags))
    }
}

// ============================================================================
// PKU-Protected Asset Slab & Content-Addressed `AssetArena`
// ============================================================================

#[inline]
const fn align_up_usize(value: usize, align: usize) -> Option<usize> {
    let rem = value % align;
    if rem == 0 {
        Some(value)
    } else {
        value.checked_add(align - rem)
    }
}

#[inline]
const fn align_up_u64(value: u64, align: u64) -> Option<u64> {
    let rem = value % align;
    if rem == 0 {
        Some(value)
    } else {
        value.checked_add(align - rem)
    }
}

/// Configuration for one PKU-protected GPU asset slab.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SlabConfig {
    /// Hardware PKU key (`1..=15`) protecting this slab.
    pub pku_key: u8,
    /// Maximum slab byte capacity (must be non-zero, 64B-aligned, and `<= 128 MiB`).
    pub capacity: usize,
    /// 4 KiB-aligned base 49-bit Ampere GPU virtual address for VRAM backing.
    pub base_gpu_va: u64,
    /// Non-zero `dma_lend` staging loan object ID for GPUDirect Storage handoff.
    pub dma_loan_object: u32,
}

impl SlabConfig {
    pub fn validate(&self) -> Result<(), ArenaError> {
        PkuPerm::validate_slab_key(self.pku_key)?;
        if self.capacity == 0
            || self.capacity % CACHE_LINE_BYTES != 0
            || (self.capacity as u64) > GDS_MAX_LOAN_WINDOW_BYTES
            || self.base_gpu_va == 0
            || self.base_gpu_va % GDS_PAGE_BYTES != 0
            || self.dma_loan_object == 0
        {
            return Err(ArenaError::InvalidSlabConfig);
        }
        let end_va = self
            .base_gpu_va
            .checked_add(self.capacity as u64 - 1)
            .ok_or(ArenaError::InvalidSlabConfig)?;
        if end_va > MAX_GPU_VA {
            return Err(ArenaError::InvalidSlabConfig);
        }
        Ok(())
    }
}

/// Contiguous 64B-aligned PKU-protected slab backing vertex, index, or texture assets.
#[derive(Clone, Debug)]
pub struct PkuAssetSlab {
    kind: SlabKind,
    pku_key: u8,
    perm: PkuPerm,
    base_gpu_va: u64,
    dma_loan_object: u32,
    capacity: usize,
    data: Vec<u8>,
}

impl PkuAssetSlab {
    pub fn new(kind: SlabKind, cfg: SlabConfig) -> Result<Self, ArenaError> {
        cfg.validate()?;
        Ok(Self {
            kind,
            pku_key: cfg.pku_key,
            perm: PkuPerm::ReadWrite,
            base_gpu_va: cfg.base_gpu_va,
            dma_loan_object: cfg.dma_loan_object,
            capacity: cfg.capacity,
            data: Vec::new(),
        })
    }

    #[inline]
    pub const fn kind(&self) -> SlabKind {
        self.kind
    }

    #[inline]
    pub const fn pku_key(&self) -> u8 {
        self.pku_key
    }

    #[inline]
    pub const fn perm(&self) -> PkuPerm {
        self.perm
    }

    #[inline]
    pub const fn is_ro_sealed(&self) -> bool {
        matches!(self.perm, PkuPerm::ReadOnlySealed)
    }

    #[inline]
    pub const fn base_gpu_va(&self) -> u64 {
        self.base_gpu_va
    }

    #[inline]
    pub const fn dma_loan_object(&self) -> u32 {
        self.dma_loan_object
    }

    #[inline]
    pub fn used_bytes(&self) -> usize {
        self.data.len()
    }

    #[inline]
    pub const fn capacity(&self) -> usize {
        self.capacity
    }

    /// Append a 64B cache-line-aligned payload while the slab is in `ReadWrite` staging mode.
    ///
    /// Returns `(slab_offset, gpu_va)` on success. Fails closed if the slab is already
    /// RO-sealed (`WD=1, AD=0`) or revoked (`AD=1, WD=1`).
    pub fn append_aligned(&mut self, payload: &[u8]) -> Result<(u32, u64), ArenaError> {
        match self.perm {
            PkuPerm::ReadOnlySealed => return Err(ArenaError::SlabSealed),
            PkuPerm::Denied => return Err(ArenaError::SlabRevoked),
            PkuPerm::ReadWrite => {}
        }
        if payload.is_empty() {
            return Err(ArenaError::EmptyPayload);
        }
        let aligned_start =
            align_up_usize(self.data.len(), CACHE_LINE_BYTES).ok_or(ArenaError::SlabCapacityExceeded)?;
        let end = aligned_start
            .checked_add(payload.len())
            .ok_or(ArenaError::SlabCapacityExceeded)?;
        if end > self.capacity || aligned_start > (u32::MAX as usize) || payload.len() > (u32::MAX as usize) {
            return Err(ArenaError::SlabCapacityExceeded);
        }
        let gpu_va = self
            .base_gpu_va
            .checked_add(aligned_start as u64)
            .ok_or(ArenaError::SlabCapacityExceeded)?;
        if gpu_va
            .checked_add(payload.len() as u64 - 1)
            .map_or(true, |last| last > MAX_GPU_VA)
        {
            return Err(ArenaError::SlabCapacityExceeded);
        }
        if aligned_start > self.data.len() {
            self.data.resize(aligned_start, 0);
        }
        self.data.extend_from_slice(payload);
        Ok((aligned_start as u32, gpu_va))
    }

    /// Transition this slab to RO-sealed (`WD=1, AD=0`) and return the updated `PKRU` value.
    pub fn seal_ro(&mut self, current_pkru: u32) -> Result<u32, ArenaError> {
        if matches!(self.perm, PkuPerm::Denied) {
            return Err(ArenaError::SlabRevoked);
        }
        self.perm = PkuPerm::ReadOnlySealed;
        PkuPerm::ReadOnlySealed.apply_to_pkru(current_pkru, self.pku_key)
    }

    /// Revoke all access to this slab (`AD=1, WD=1`) and return the updated `PKRU` value.
    pub fn revoke(&mut self, current_pkru: u32) -> Result<u32, ArenaError> {
        self.perm = PkuPerm::Denied;
        PkuPerm::Denied.apply_to_pkru(current_pkru, self.pku_key)
    }

    /// Borrow a zero-copy slice of a stored asset payload (rejected if slab is revoked).
    pub fn slice(&self, offset: u32, byte_len: u32) -> Result<&[u8], ArenaError> {
        if matches!(self.perm, PkuPerm::Denied) {
            return Err(ArenaError::SlabRevoked);
        }
        let start = offset as usize;
        let end = start
            .checked_add(byte_len as usize)
            .ok_or(ArenaError::AssetNotFound)?;
        self.data.get(start..end).ok_or(ArenaError::AssetNotFound)
    }
}

/// Configuration for [`AssetArena`]'s three dedicated PKU slabs (vertex, index, texture).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AssetArenaConfig {
    pub vertex: SlabConfig,
    pub index: SlabConfig,
    pub texture: SlabConfig,
}

impl Default for AssetArenaConfig {
    fn default() -> Self {
        Self {
            vertex: SlabConfig {
                pku_key: 4,
                capacity: 16 * 1024 * 1024,
                base_gpu_va: 0x0000_0010_0000_0000,
                dma_loan_object: 101,
            },
            index: SlabConfig {
                pku_key: 5,
                capacity: 8 * 1024 * 1024,
                base_gpu_va: 0x0000_0010_1000_0000,
                dma_loan_object: 102,
            },
            texture: SlabConfig {
                pku_key: 6,
                capacity: 64 * 1024 * 1024,
                base_gpu_va: 0x0000_0010_2000_0000,
                dma_loan_object: 103,
            },
        }
    }
}

/// Content-addressed pair of vertex and index digests returned when ingesting a [`MeshData`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MeshAssetBundle {
    pub vertex_digest: ContentDigest,
    pub index_digest: ContentDigest,
    pub vertex_count: u32,
    pub triangle_count: u32,
}

/// Telemetry snapshot of [`AssetArena`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ArenaStats {
    pub asset_count: usize,
    pub dedup_hits: u64,
    pub vertex_bytes_used: usize,
    pub vertex_capacity: usize,
    pub index_bytes_used: usize,
    pub index_capacity: usize,
    pub texture_bytes_used: usize,
    pub texture_capacity: usize,
    pub all_ro_sealed: bool,
}

/// Content-addressed `hash://blake3:` GPU mesh & texture arena backed by
/// RO-sealed PKU (`WD=1, AD=0`) vertex, index, and texture slabs for zero-copy
/// GPUDirect Storage (`0xC7B5` CE2) handoff.
#[derive(Clone, Debug)]
pub struct AssetArena {
    vertex_slab: PkuAssetSlab,
    index_slab: PkuAssetSlab,
    texture_slab: PkuAssetSlab,
    descriptors: BTreeMap<ContentDigest, GpuAssetDescriptor>,
    aliases: BTreeMap<String, ContentDigest>,
    dedup_hits: u64,
}

impl AssetArena {
    /// Construct a new [`AssetArena`] with distinct validated PKU keys for vertex, index, and texture slabs.
    pub fn new(config: AssetArenaConfig) -> Result<Self, ArenaError> {
        if config.vertex.pku_key == config.index.pku_key
            || config.vertex.pku_key == config.texture.pku_key
        {
            return Err(ArenaError::DuplicateSlabKey(config.vertex.pku_key));
        }
        if config.index.pku_key == config.texture.pku_key {
            return Err(ArenaError::DuplicateSlabKey(config.index.pku_key));
        }
        Ok(Self {
            vertex_slab: PkuAssetSlab::new(SlabKind::Vertex, config.vertex)?,
            index_slab: PkuAssetSlab::new(SlabKind::Index, config.index)?,
            texture_slab: PkuAssetSlab::new(SlabKind::Texture, config.texture)?,
            descriptors: BTreeMap::new(),
            aliases: BTreeMap::new(),
            dedup_hits: 0,
        })
    }

    /// Construct an arena with default RTX 3070 GA104 slab geometry (PKU keys 4, 5, 6).
    pub fn with_defaults() -> Self {
        Self::new(AssetArenaConfig::default()).expect("default AssetArenaConfig is valid")
    }

    fn slab(&self, kind: SlabKind) -> &PkuAssetSlab {
        match kind {
            SlabKind::Vertex => &self.vertex_slab,
            SlabKind::Index => &self.index_slab,
            SlabKind::Texture => &self.texture_slab,
        }
    }

    fn slab_mut(&mut self, kind: SlabKind) -> &mut PkuAssetSlab {
        match kind {
            SlabKind::Vertex => &mut self.vertex_slab,
            SlabKind::Index => &mut self.index_slab,
            SlabKind::Texture => &mut self.texture_slab,
        }
    }

    /// Insert raw packed vertex bytes into the vertex PKU slab, deduplicating by BLAKE3 digest.
    pub fn insert_vertex_bytes(
        &mut self,
        bytes: &[u8],
        vertex_count: u32,
        stride: u16,
    ) -> Result<ContentDigest, ArenaError> {
        if bytes.is_empty() || vertex_count == 0 || stride == 0 {
            return Err(ArenaError::InvalidVertexLayout);
        }
        let expected = (vertex_count as usize)
            .checked_mul(stride as usize)
            .ok_or(ArenaError::InvalidVertexLayout)?;
        if expected != bytes.len() {
            return Err(ArenaError::InvalidVertexLayout);
        }
        self.insert_slab_asset(
            SlabKind::Vertex,
            AssetKind::VertexBuffer,
            bytes,
            vertex_count,
            stride,
            1,
            TextureFormat::None,
        )
    }

    /// Insert little-endian `u32` triangle indices into the index PKU slab, deduplicating by BLAKE3 digest.
    pub fn insert_index_u32(&mut self, indices: &[u32]) -> Result<ContentDigest, ArenaError> {
        if indices.is_empty() {
            return Err(ArenaError::EmptyPayload);
        }
        let mut raw = Vec::with_capacity(indices.len() * 4);
        for &idx in indices {
            raw.extend_from_slice(&idx.to_le_bytes());
        }
        self.insert_slab_asset(
            SlabKind::Index,
            AssetKind::IndexBuffer,
            &raw,
            indices.len() as u32,
            4,
            1,
            TextureFormat::None,
        )
    }

    /// Pack a [`MeshData`] (positions + fan-triangulated faces) directly into the
    /// content-addressed vertex & index PKU slabs without touching POSIX storage.
    pub fn insert_mesh_data(&mut self, mesh: &MeshData) -> Result<MeshAssetBundle, ArenaError> {
        if mesh.positions.is_empty() || mesh.faces.is_empty() {
            return Err(ArenaError::InvalidMeshTopology);
        }
        let vert_count = u32::try_from(mesh.positions.len()).map_err(|_| ArenaError::InvalidMeshTopology)?;
        let mut vertex_bytes = Vec::with_capacity(mesh.positions.len() * 12);
        for p in &mesh.positions {
            vertex_bytes.extend_from_slice(&p.x.to_le_bytes());
            vertex_bytes.extend_from_slice(&p.y.to_le_bytes());
            vertex_bytes.extend_from_slice(&p.z.to_le_bytes());
        }

        let mut indices = Vec::new();
        let mut triangle_count: u32 = 0;
        for face in &mesh.faces {
            if face.len() < 3 {
                return Err(ArenaError::InvalidMeshTopology);
            }
            for &v in face {
                if v >= vert_count {
                    return Err(ArenaError::InvalidMeshTopology);
                }
            }
            let v0 = face[0];
            for tri in face[1..].windows(2) {
                indices.push(v0);
                indices.push(tri[0]);
                indices.push(tri[1]);
                triangle_count = triangle_count
                    .checked_add(1)
                    .ok_or(ArenaError::InvalidMeshTopology)?;
            }
        }

        let vertex_digest = self.insert_vertex_bytes(&vertex_bytes, vert_count, 12)?;
        let index_digest = self.insert_index_u32(&indices)?;
        Ok(MeshAssetBundle {
            vertex_digest,
            index_digest,
            vertex_count: vert_count,
            triangle_count,
        })
    }

    /// Insert a 2D texture into the texture PKU slab, validating exact byte length and
    /// deduplicating by BLAKE3 digest.
    pub fn insert_texture(
        &mut self,
        width: u16,
        height: u16,
        format: TextureFormat,
        pixels: &[u8],
    ) -> Result<ContentDigest, ArenaError> {
        let expected = format.expected_byte_len(width, height)?;
        if pixels.len() != expected {
            return Err(ArenaError::InvalidTextureByteLen);
        }
        let texels = (width as u32)
            .checked_mul(height as u32)
            .ok_or(ArenaError::InvalidTextureDimensions)?;
        self.insert_slab_asset(
            SlabKind::Texture,
            AssetKind::Texture2D,
            pixels,
            texels,
            width,
            height,
            format,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn insert_slab_asset(
        &mut self,
        slab_kind: SlabKind,
        asset_kind: AssetKind,
        payload: &[u8],
        element_count: u32,
        width_or_stride: u16,
        height_or_mips: u16,
        texture_format: TextureFormat,
    ) -> Result<ContentDigest, ArenaError> {
        if payload.is_empty() {
            return Err(ArenaError::EmptyPayload);
        }
        let digest = ContentDigest::hash(payload);
        if let Some(existing) = self.descriptors.get(&digest) {
            // Ensure slab isn't revoked and metadata is compatible before counting dedup hit.
            if existing.is_revoked() {
                return Err(ArenaError::SlabRevoked);
            }
            if existing.slab_kind == slab_kind as u8 && existing.byte_len as usize == payload.len() {
                self.dedup_hits = self.dedup_hits.saturating_add(1);
                return Ok(digest);
            }
        }

        let (slab_offset, gpu_va, pku_key, dma_loan_object) = {
            let slab = self.slab_mut(slab_kind);
            let (off, va) = slab.append_aligned(payload)?;
            (off, va, slab.pku_key(), slab.dma_loan_object())
        };

        let flags = ((texture_format as u8) << DESC_FORMAT_SHIFT) | DESC_FLAG_GDS_READY;
        let desc = GpuAssetDescriptor {
            digest: digest.0,
            gpu_va,
            slab_offset,
            byte_len: payload.len() as u32,
            element_count,
            width_or_stride,
            height_or_mips,
            dma_loan_object,
            asset_kind: asset_kind as u8,
            slab_kind: slab_kind as u8,
            pku_key,
            flags,
        };
        self.descriptors.insert(digest, desc);
        Ok(digest)
    }

    /// Bind a human-readable logical label (e.g. `"hero_albedo"`) to an existing asset digest.
    /// Rejects POSIX paths as aliases to keep scene naming clean.
    pub fn bind_alias(&mut self, label: &str, digest: ContentDigest) -> Result<(), ArenaError> {
        if label.is_empty() || label.starts_with('/') || label.contains("..") || label.contains('\\') {
            return Err(ArenaError::PosixPathRejected);
        }
        if !self.descriptors.contains_key(&digest) {
            return Err(ArenaError::AssetNotFound);
        }
        self.aliases.insert(String::from(label), digest);
        Ok(())
    }

    /// Resolve a logical alias to its [`ContentDigest`].
    pub fn resolve_alias(&self, label: &str) -> Option<ContentDigest> {
        self.aliases.get(label).copied()
    }

    /// Look up a 64B [`GpuAssetDescriptor`] by [`ContentDigest`].
    pub fn lookup_digest(&self, digest: &ContentDigest) -> Option<&GpuAssetDescriptor> {
        self.descriptors.get(digest)
    }

    /// Look up a 64B [`GpuAssetDescriptor`] by canonical `hash://blake3:<hex>` URI.
    ///
    /// Rejects POSIX paths with [`ArenaError::PosixPathRejected`].
    pub fn lookup_uri(&self, uri: &str) -> Result<&GpuAssetDescriptor, ArenaError> {
        let digest = ContentDigest::from_uri(uri)?;
        self.descriptors.get(&digest).ok_or(ArenaError::AssetNotFound)
    }

    /// Borrow an asset's raw bytes directly from its PKU slab with zero CPU copies.
    pub fn read_asset_zero_copy(&self, digest: &ContentDigest) -> Result<&[u8], ArenaError> {
        let desc = self.descriptors.get(digest).ok_or(ArenaError::AssetNotFound)?;
        let kind = desc.slab_kind().ok_or(ArenaError::AssetNotFound)?;
        self.slab(kind).slice(desc.slab_offset, desc.byte_len)
    }

    /// Recompute BLAKE3 over the backing slab bytes and verify it matches `digest`.
    pub fn verify_asset_integrity(&self, digest: &ContentDigest) -> Result<bool, ArenaError> {
        let slice = self.read_asset_zero_copy(digest)?;
        Ok(ContentDigest::hash(slice) == *digest)
    }

    /// RO-seal all three PKU slabs (`WD=1, AD=0`) and mark every descriptor `DESC_FLAG_RO_SEALED`.
    ///
    /// Returns the updated hardware `PKRU` register value where the vertex, index,
    /// and texture PKU keys all carry `WD=1, AD=0`.
    pub fn seal_all_ro(&mut self, current_pkru: u32) -> Result<u32, ArenaError> {
        let pkru = self.vertex_slab.seal_ro(current_pkru)?;
        let pkru = self.index_slab.seal_ro(pkru)?;
        let pkru = self.texture_slab.seal_ro(pkru)?;
        for desc in self.descriptors.values_mut() {
            if !desc.is_revoked() {
                desc.set_state_flag(DESC_FLAG_RO_SEALED);
            }
        }
        Ok(pkru)
    }

    /// Revoke a single PKU slab (`AD=1, WD=1`) and mark its descriptors revoked.
    pub fn revoke_slab(&mut self, kind: SlabKind, current_pkru: u32) -> Result<u32, ArenaError> {
        let pkru = self.slab_mut(kind).revoke(current_pkru)?;
        for desc in self.descriptors.values_mut() {
            if desc.slab_kind == kind as u8 {
                desc.clear_state_flag(DESC_FLAG_RO_SEALED | DESC_FLAG_VRAM_RESIDENT);
                desc.set_state_flag(DESC_FLAG_REVOKED);
            }
        }
        Ok(pkru)
    }

    /// Prepare a zero-copy GPUDirect Storage (`0xC7B5` CE2) transfer descriptor for `digest`.
    ///
    /// Enforces that the backing PKU slab is RO-sealed (`WD=1, AD=0`) and rounds the
    /// `dma_lend` window + target GPU VA out to 4 KiB hardware page boundaries while
    /// preserving `in_page_offset` and `payload_byte_len`.
    pub fn prepare_gds_handoff(
        &self,
        digest: &ContentDigest,
        start_lba: u64,
        sector_size: u16,
        flags: u8,
    ) -> Result<GpuDirectHandoff, ArenaError> {
        let desc = self.descriptors.get(digest).ok_or(ArenaError::AssetNotFound)?;
        let kind = desc.slab_kind().ok_or(ArenaError::AssetNotFound)?;
        let slab = self.slab(kind);
        match slab.perm() {
            PkuPerm::ReadOnlySealed => {}
            PkuPerm::ReadWrite => return Err(ArenaError::NotRoSealed),
            PkuPerm::Denied => return Err(ArenaError::SlabRevoked),
        }
        if !desc.is_ro_sealed() {
            return Err(ArenaError::NotRoSealed);
        }
        let raw_off = desc.slab_offset as u64;
        let aligned_off = raw_off & !(GDS_PAGE_BYTES - 1);
        let in_page_offset = (raw_off - aligned_off) as u16;
        let span = (in_page_offset as u64)
            .checked_add(desc.byte_len as u64)
            .ok_or(ArenaError::InvalidGdsTransfer)?;
        let transfer_len = align_up_u64(span, GDS_PAGE_BYTES)
            .ok_or(ArenaError::InvalidGdsTransfer)?
            .max(GDS_MIN_TRANSFER_BYTES);
        let target_vram_va = slab
            .base_gpu_va()
            .checked_add(aligned_off)
            .ok_or(ArenaError::InvalidGdsTransfer)?;

        let handoff = GpuDirectHandoff {
            digest: *digest,
            loan_object: desc.dma_loan_object,
            offset: aligned_off,
            byte_len: transfer_len,
            in_page_offset,
            payload_byte_len: desc.byte_len,
            target_vram_va,
            start_lba,
            sector_size,
            copy_engine_class: AMPERE_DMA_COPY_B_CLASS,
            pku_key: desc.pku_key,
            flags,
        };
        handoff.validate()?;
        Ok(handoff)
    }

    /// Mark an RO-sealed asset as confirmed resident in GPU VRAM after CE2 fence completion.
    pub fn mark_vram_resident(&mut self, digest: &ContentDigest) -> Result<(), ArenaError> {
        let desc = self.descriptors.get_mut(digest).ok_or(ArenaError::AssetNotFound)?;
        if desc.is_revoked() {
            return Err(ArenaError::SlabRevoked);
        }
        if !desc.is_ro_sealed() {
            return Err(ArenaError::NotRoSealed);
        }
        desc.set_state_flag(DESC_FLAG_VRAM_RESIDENT);
        Ok(())
    }

    /// Snapshot current slab usage, deduplication hits, and RO-seal state.
    pub fn stats(&self) -> ArenaStats {
        ArenaStats {
            asset_count: self.descriptors.len(),
            dedup_hits: self.dedup_hits,
            vertex_bytes_used: self.vertex_slab.used_bytes(),
            vertex_capacity: self.vertex_slab.capacity(),
            index_bytes_used: self.index_slab.used_bytes(),
            index_capacity: self.index_slab.capacity(),
            texture_bytes_used: self.texture_slab.used_bytes(),
            texture_capacity: self.texture_slab.capacity(),
            all_ro_sealed: self.vertex_slab.is_ro_sealed()
                && self.index_slab.is_ro_sealed()
                && self.texture_slab.is_ro_sealed(),
        }
    }

    /// Inspect a specific PKU slab's metadata.
    pub fn slab_info(&self, kind: SlabKind) -> &PkuAssetSlab {
        self.slab(kind)
    }
}

// ============================================================================
// `LanTileOffload`: Capability-Gated Work-Stealing GPU Tile Scheduler
// ============================================================================

/// Errors returned by [`RenderTilePacket`] and [`LanTileOffload`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OffloadError {
    /// Tile packet or GPU node lacks `CAP_RIGHT_GPU_COMPUTE`.
    MissingGpuComputeCap,
    /// Capability token has expired relative to the current monotonic tick.
    CapTokenExpired,
    /// Wire buffer too small or invalid magic/version.
    InvalidPacketWire,
    /// Tile or frame geometry (`width`, `height`, `tile_size`, `spp`, `bounces`) is invalid.
    InvalidTileGeometry,
    /// Node profile configuration is invalid (e.g. zero throughput, zero concurrency, wrong locality).
    InvalidNodeProfile,
    /// Attempted to register a duplicate [`GpuNodeId`].
    DuplicateNode(GpuNodeId),
    /// Referenced [`GpuNodeId`] is not registered in the scheduler.
    UnknownNode(GpuNodeId),
    /// Tile completion arrived for an unknown tile or from a peer that lost its lease (stale).
    StaleCompletion,
    /// Duplicate tile ID already pending or in-flight.
    DuplicateTileId(u32),
}

impl fmt::Display for OffloadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingGpuComputeCap => f.write_str("missing CAP_RIGHT_GPU_COMPUTE capability right"),
            Self::CapTokenExpired => f.write_str("GPU compute capability token has expired"),
            Self::InvalidPacketWire => f.write_str("invalid RenderTilePacket wire frame"),
            Self::InvalidTileGeometry => f.write_str("invalid render tile or frame dimensions"),
            Self::InvalidNodeProfile => f.write_str("invalid GPU node profile"),
            Self::DuplicateNode(id) => write!(f, "duplicate GPU node id {}", id.0),
            Self::UnknownNode(id) => write!(f, "unknown GPU node id {}", id.0),
            Self::StaleCompletion => f.write_str("stale or mismatched tile completion"),
            Self::DuplicateTileId(id) => write!(f, "duplicate tile id {id}"),
        }
    }
}

/// Identifier of a GPU compute node participating in [`LanTileOffload`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct GpuNodeId(pub u16);

impl GpuNodeId {
    /// Canonical local GPU identifier (always `0`).
    pub const LOCAL: Self = Self(0);
}

/// Capability token carried inside every [`RenderTilePacket`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ComputeCapToken {
    pub cap_id: u64,
    pub subject_pd: u32,
    pub rights: u64,
    /// Monotonic expiry timestamp in milliseconds (`0` = no expiry).
    pub expires_tick_ms: u64,
}

impl ComputeCapToken {
    /// Construct a compute capability token granting `CAP_RIGHT_GPU_COMPUTE`
    /// plus optional additional rights (e.g. `CAP_RIGHT_LAN_OFFLOAD`).
    pub const fn new_gpu_compute(cap_id: u64, subject_pd: u32, extra_rights: u64, expires_tick_ms: u64) -> Self {
        Self {
            cap_id,
            subject_pd,
            rights: CAP_RIGHT_GPU_COMPUTE | extra_rights,
            expires_tick_ms,
        }
    }

    /// Validate that this token holds `CAP_RIGHT_GPU_COMPUTE` and is live at `now_ms`.
    pub const fn validate_gpu_compute(&self, now_ms: u64) -> Result<(), OffloadError> {
        if (self.rights & CAP_RIGHT_GPU_COMPUTE) == 0 {
            return Err(OffloadError::MissingGpuComputeCap);
        }
        if self.expires_tick_ms != 0 && now_ms > self.expires_tick_ms {
            return Err(OffloadError::CapTokenExpired);
        }
        Ok(())
    }
}

/// Screen-space rectangle of a render tile.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TileRect {
    pub x: u16,
    pub y: u16,
    pub width: u16,
    pub height: u16,
}

impl TileRect {
    #[inline]
    pub const fn pixel_count(&self) -> u64 {
        (self.width as u64) * (self.height as u64)
    }

    #[inline]
    pub const fn result_bytes(&self) -> u64 {
        self.pixel_count() * TILE_RESULT_BYTES_PER_PIXEL
    }
}

/// Capability-gated (`CAP_RIGHT_GPU_COMPUTE`) tile dispatch packet referencing
/// scene geometry/textures exclusively by BLAKE3 [`ContentDigest`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RenderTilePacket {
    pub tile_id: u32,
    pub frame_id: u64,
    pub rect: TileRect,
    pub samples_per_pixel: u32,
    pub max_bounces: u16,
    pub scene_digest: ContentDigest,
    pub cap_token: ComputeCapToken,
}

impl RenderTilePacket {
    /// Construct a validated tile packet.
    pub fn new(
        tile_id: u32,
        frame_id: u64,
        rect: TileRect,
        samples_per_pixel: u32,
        max_bounces: u16,
        scene_digest: ContentDigest,
        cap_token: ComputeCapToken,
        now_ms: u64,
    ) -> Result<Self, OffloadError> {
        cap_token.validate_gpu_compute(now_ms)?;
        if rect.width == 0 || rect.height == 0 || samples_per_pixel == 0 || max_bounces == 0 {
            return Err(OffloadError::InvalidTileGeometry);
        }
        Ok(Self {
            tile_id,
            frame_id,
            rect,
            samples_per_pixel,
            max_bounces,
            scene_digest,
            cap_token,
        })
    }

    /// Deterministic integer ray workload estimate (`width * height * spp * max_bounces`).
    #[inline]
    pub const fn estimated_rays(&self) -> u64 {
        self.rect
            .pixel_count()
            .saturating_mul(self.samples_per_pixel as u64)
            .saturating_mul(self.max_bounces as u64)
    }

    /// Encode this packet into a fixed 88-byte little-endian LAN wire frame.
    pub fn encode_wire(&self, now_ms: u64) -> Result<[u8; TILE_PACKET_WIRE_BYTES], OffloadError> {
        self.cap_token.validate_gpu_compute(now_ms)?;
        if self.rect.width == 0
            || self.rect.height == 0
            || self.samples_per_pixel == 0
            || self.max_bounces == 0
        {
            return Err(OffloadError::InvalidTileGeometry);
        }
        let mut buf = [0u8; TILE_PACKET_WIRE_BYTES];
        buf[0..4].copy_from_slice(&TILE_PACKET_MAGIC.to_le_bytes());
        buf[4..6].copy_from_slice(&TILE_PACKET_VERSION.to_le_bytes());
        buf[6..8].copy_from_slice(&self.max_bounces.to_le_bytes());
        buf[8..12].copy_from_slice(&self.tile_id.to_le_bytes());
        buf[12..16].copy_from_slice(&self.samples_per_pixel.to_le_bytes());
        buf[16..24].copy_from_slice(&self.frame_id.to_le_bytes());
        buf[24..26].copy_from_slice(&self.rect.x.to_le_bytes());
        buf[26..28].copy_from_slice(&self.rect.y.to_le_bytes());
        buf[28..30].copy_from_slice(&self.rect.width.to_le_bytes());
        buf[30..32].copy_from_slice(&self.rect.height.to_le_bytes());
        buf[32..64].copy_from_slice(&self.scene_digest.0);
        buf[64..72].copy_from_slice(&self.cap_token.cap_id.to_le_bytes());
        buf[72..76].copy_from_slice(&self.cap_token.subject_pd.to_le_bytes());
        buf[76..80].copy_from_slice(&0u32.to_le_bytes()); // reserved
        buf[80..88].copy_from_slice(&self.cap_token.rights.to_le_bytes());
        Ok(buf)
    }

    /// Decode an 88-byte wire frame and enforce `CAP_RIGHT_GPU_COMPUTE`.
    pub fn decode_wire(buf: &[u8], expires_tick_ms: u64, now_ms: u64) -> Result<Self, OffloadError> {
        if buf.len() != TILE_PACKET_WIRE_BYTES {
            return Err(OffloadError::InvalidPacketWire);
        }
        let magic = u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]);
        let version = u16::from_le_bytes([buf[4], buf[5]]);
        let reserved = u32::from_le_bytes([buf[76], buf[77], buf[78], buf[79]]);
        if magic != TILE_PACKET_MAGIC || version != TILE_PACKET_VERSION || reserved != 0 {
            return Err(OffloadError::InvalidPacketWire);
        }
        let max_bounces = u16::from_le_bytes([buf[6], buf[7]]);
        let tile_id = u32::from_le_bytes([buf[8], buf[9], buf[10], buf[11]]);
        let samples_per_pixel = u32::from_le_bytes([buf[12], buf[13], buf[14], buf[15]]);
        let frame_id = u64::from_le_bytes([
            buf[16], buf[17], buf[18], buf[19], buf[20], buf[21], buf[22], buf[23],
        ]);
        let rect = TileRect {
            x: u16::from_le_bytes([buf[24], buf[25]]),
            y: u16::from_le_bytes([buf[26], buf[27]]),
            width: u16::from_le_bytes([buf[28], buf[29]]),
            height: u16::from_le_bytes([buf[30], buf[31]]),
        };
        let mut digest = [0u8; 32];
        digest.copy_from_slice(&buf[32..64]);
        let cap_id = u64::from_le_bytes([
            buf[64], buf[65], buf[66], buf[67], buf[68], buf[69], buf[70], buf[71],
        ]);
        let subject_pd = u32::from_le_bytes([buf[72], buf[73], buf[74], buf[75]]);
        let rights = u64::from_le_bytes([
            buf[80], buf[81], buf[82], buf[83], buf[84], buf[85], buf[86], buf[87],
        ]);
        let cap_token = ComputeCapToken {
            cap_id,
            subject_pd,
            rights,
            expires_tick_ms,
        };
        Self::new(
            tile_id,
            frame_id,
            rect,
            samples_per_pixel,
            max_bounces,
            ContentDigest(digest),
            cap_token,
            now_ms,
        )
    }
}

/// Static + dynamic capabilities of a local GPU or remote LAN peer GPU.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GpuNodeProfile {
    pub id: GpuNodeId,
    pub label: String,
    pub is_local: bool,
    /// Integer compute throughput in thousands of rays per millisecond (`1 kray/ms == 1 ray/us`).
    pub throughput_krays_per_ms: u32,
    /// Round-trip LAN latency in microseconds (`0` for local GPU).
    pub lan_rtt_us: u32,
    /// Effective LAN link bandwidth in Mbps for tile pixel return (`0` ignored for local GPU).
    pub lan_bandwidth_mbps: u32,
    /// Maximum concurrent tiles allowed in-flight on this GPU.
    pub max_in_flight: u16,
    /// Per-tile timeout in milliseconds before automatic local fallback triggers (remote peers).
    pub peer_timeout_ms: u64,
    /// Capability rights held by this node (must include `CAP_RIGHT_GPU_COMPUTE`).
    pub cap_rights: u64,
}

impl GpuNodeProfile {
    /// Canonical local profile for the Alienware `x17` R1 RTX 3070 (`GA104`) primary GPU.
    pub fn x17_rtx3070_local() -> Self {
        Self {
            id: GpuNodeId::LOCAL,
            label: String::from("x17-rtx3070-ga104"),
            is_local: true,
            throughput_krays_per_ms: 850,
            lan_rtt_us: 0,
            lan_bandwidth_mbps: 0,
            max_in_flight: 4,
            peer_timeout_ms: 0,
            cap_rights: CAP_RIGHT_GPU_COMPUTE | CAP_RIGHT_VRAM_RO_MAP,
        }
    }

    /// Canonical LAN offload profile for an ASUS `TUF A14` peer over wired/Wi-Fi LAN.
    pub fn tuf_a14_lan_peer(id: GpuNodeId, lan_rtt_us: u32, lan_bandwidth_mbps: u32) -> Self {
        Self {
            id,
            label: String::from("tuf-a14-lan-peer"),
            is_local: false,
            throughput_krays_per_ms: 700,
            lan_rtt_us,
            lan_bandwidth_mbps,
            max_in_flight: 4,
            peer_timeout_ms: 250,
            cap_rights: CAP_RIGHT_GPU_COMPUTE | CAP_RIGHT_VRAM_RO_MAP | CAP_RIGHT_LAN_OFFLOAD,
        }
    }

    fn validate(&self, expect_local: bool) -> Result<(), OffloadError> {
        if self.is_local != expect_local
            || self.throughput_krays_per_ms == 0
            || self.max_in_flight == 0
        {
            return Err(OffloadError::InvalidNodeProfile);
        }
        if expect_local && self.id != GpuNodeId::LOCAL {
            return Err(OffloadError::InvalidNodeProfile);
        }
        if !expect_local && (self.id == GpuNodeId::LOCAL || self.lan_bandwidth_mbps == 0 || self.peer_timeout_ms == 0) {
            return Err(OffloadError::InvalidNodeProfile);
        }
        Ok(())
    }
}

/// Availability state of a GPU node.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PeerHealth {
    Online,
    /// Peer timed out and is quarantined until `until_ms` (or an explicit heartbeat).
    TimedOut { until_ms: u64 },
}

/// Deterministic integer microsecond cost breakdown for routing a tile to a GPU node.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RoutingEstimate {
    pub node: GpuNodeId,
    pub queued_us: u64,
    pub compute_us: u64,
    pub net_us: u64,
    pub total_cost_us: u64,
}

/// Result of dispatching or stealing a tile onto a GPU node.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TileAssignment {
    pub packet: RenderTilePacket,
    pub assigned_node: GpuNodeId,
    pub estimated_cost_us: u64,
    pub deadline_ms: u64,
    pub attempt: u8,
    pub stolen: bool,
    pub local_fallback: bool,
}

/// Recorded event when a remote LAN peer timed out and its tile fell back to the local GPU.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TimeoutFallback {
    pub tile_id: u32,
    pub timed_out_peer: GpuNodeId,
    pub timed_out_at_ms: u64,
    pub peer_cooldown_until_ms: u64,
}

/// Recorded completion of a tile on a GPU node.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TileCompletion {
    pub tile_id: u32,
    pub frame_id: u64,
    pub node: GpuNodeId,
    pub elapsed_us: u64,
    pub completed_at_ms: u64,
    pub was_fallback: bool,
}

/// Cumulative counters for [`LanTileOffload`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OffloadStats {
    pub local_dispatches: u64,
    pub remote_dispatches: u64,
    pub work_steals: u64,
    pub timeout_fallbacks: u64,
    pub cap_rejections: u64,
    pub stale_completions: u64,
    pub completed_tiles: u64,
}

#[derive(Clone, Copy, Debug)]
struct PendingTile {
    packet: RenderTilePacket,
    force_local: bool,
    attempt: u8,
}

#[derive(Clone, Copy, Debug)]
struct InFlightLease {
    packet: RenderTilePacket,
    assigned_node: GpuNodeId,
    dispatched_at_ms: u64,
    deadline_ms: u64,
    attempt: u8,
    force_local: bool,
}

#[derive(Clone, Debug)]
struct NodeRuntime {
    profile: GpuNodeProfile,
    health: PeerHealth,
    in_flight_count: u16,
    in_flight_rays: u64,
}

impl NodeRuntime {
    fn new(profile: GpuNodeProfile) -> Self {
        Self {
            profile,
            health: PeerHealth::Online,
            in_flight_count: 0,
            in_flight_rays: 0,
        }
    }

    fn is_eligible(&self, now_ms: u64) -> bool {
        if (self.profile.cap_rights & CAP_RIGHT_GPU_COMPUTE) == 0 {
            return false;
        }
        if !self.profile.is_local && (self.profile.cap_rights & CAP_RIGHT_LAN_OFFLOAD) == 0 {
            return false;
        }
        if self.in_flight_count >= self.profile.max_in_flight {
            return false;
        }
        match self.health {
            PeerHealth::Online => true,
            PeerHealth::TimedOut { until_ms } => now_ms >= until_ms,
        }
    }

    /// Pure integer microsecond cost estimate for running `packet` on this node.
    fn estimate_cost(&self, packet: &RenderTilePacket) -> RoutingEstimate {
        let rate = self.profile.throughput_krays_per_ms as u64; // 1 kray/ms == 1 ray/us
        let tile_rays = packet.estimated_rays();
        let queued_us = ceil_div_u64(self.in_flight_rays, rate);
        let compute_us = ceil_div_u64(tile_rays, rate);
        let net_us = if self.profile.is_local {
            0
        } else {
            let bits = packet.rect.result_bytes().saturating_mul(8);
            let tx_us = ceil_div_u64(bits, self.profile.lan_bandwidth_mbps as u64);
            (self.profile.lan_rtt_us as u64).saturating_add(tx_us)
        };
        let total_cost_us = queued_us.saturating_add(compute_us).saturating_add(net_us);
        RoutingEstimate {
            node: self.profile.id,
            queued_us,
            compute_us,
            net_us,
            total_cost_us,
        }
    }
}

#[inline]
const fn ceil_div_u64(num: u64, den: u64) -> u64 {
    if num == 0 {
        0
    } else {
        num / den + if num % den != 0 { 1 } else { 0 }
    }
}

/// Work-stealing GPU tile offload scheduler with deterministic integer cost routing
/// (`x17 <-> TUF A14`) and automatic local GPU fallback on peer timeout.
#[derive(Clone, Debug)]
pub struct LanTileOffload {
    nodes: BTreeMap<GpuNodeId, NodeRuntime>,
    pending: VecDeque<PendingTile>,
    in_flight: BTreeMap<u32, InFlightLease>,
    completed: Vec<TileCompletion>,
    peer_cooldown_ms: u64,
    stats: OffloadStats,
}

impl LanTileOffload {
    /// Create a scheduler anchored on `local_node` (must have `id == GpuNodeId::LOCAL` and `is_local == true`).
    pub fn new(local_node: GpuNodeProfile) -> Result<Self, OffloadError> {
        local_node.validate(true)?;
        if (local_node.cap_rights & CAP_RIGHT_GPU_COMPUTE) == 0 {
            return Err(OffloadError::MissingGpuComputeCap);
        }
        let mut nodes = BTreeMap::new();
        nodes.insert(GpuNodeId::LOCAL, NodeRuntime::new(local_node));
        Ok(Self {
            nodes,
            pending: VecDeque::new(),
            in_flight: BTreeMap::new(),
            completed: Vec::new(),
            peer_cooldown_ms: DEFAULT_PEER_COOLDOWN_MS,
            stats: OffloadStats::default(),
        })
    }

    /// Override the cooldown duration (ms) applied to a peer after a tile timeout.
    pub fn set_peer_cooldown_ms(&mut self, cooldown_ms: u64) {
        self.peer_cooldown_ms = cooldown_ms;
    }

    /// Register a remote LAN GPU peer (e.g. ASUS `TUF A14`).
    pub fn register_peer(&mut self, peer: GpuNodeProfile) -> Result<(), OffloadError> {
        peer.validate(false)?;
        if (peer.cap_rights & CAP_RIGHT_GPU_COMPUTE) == 0 {
            self.stats.cap_rejections += 1;
            return Err(OffloadError::MissingGpuComputeCap);
        }
        if self.nodes.contains_key(&peer.id) {
            return Err(OffloadError::DuplicateNode(peer.id));
        }
        self.nodes.insert(peer.id, NodeRuntime::new(peer));
        Ok(())
    }

    /// Compute the deterministic integer microsecond cost estimate for running `packet` on `node`.
    pub fn estimate_node_cost(&self, node: GpuNodeId, packet: &RenderTilePacket) -> Option<RoutingEstimate> {
        self.nodes.get(&node).map(|rt| rt.estimate_cost(packet))
    }

    /// Enqueue a single capability-verified [`RenderTilePacket`].
    pub fn enqueue_tile(&mut self, packet: RenderTilePacket, now_ms: u64) -> Result<(), OffloadError> {
        if let Err(err) = packet.cap_token.validate_gpu_compute(now_ms) {
            self.stats.cap_rejections += 1;
            return Err(err);
        }
        if packet.rect.width == 0
            || packet.rect.height == 0
            || packet.samples_per_pixel == 0
            || packet.max_bounces == 0
        {
            return Err(OffloadError::InvalidTileGeometry);
        }
        if self.in_flight.contains_key(&packet.tile_id)
            || self.pending.iter().any(|t| t.packet.tile_id == packet.tile_id)
        {
            return Err(OffloadError::DuplicateTileId(packet.tile_id));
        }
        self.pending.push_back(PendingTile {
            packet,
            force_local: false,
            attempt: 0,
        });
        Ok(())
    }

    /// Subdivide a `width x height` render frame into `tile_size x tile_size` tiles and enqueue all packets.
    #[allow(clippy::too_many_arguments)]
    pub fn enqueue_frame_tiles(
        &mut self,
        frame_id: u64,
        width: u16,
        height: u16,
        tile_size: u16,
        samples_per_pixel: u32,
        max_bounces: u16,
        scene_digest: ContentDigest,
        cap_token: ComputeCapToken,
        now_ms: u64,
    ) -> Result<usize, OffloadError> {
        if let Err(err) = cap_token.validate_gpu_compute(now_ms) {
            self.stats.cap_rejections += 1;
            return Err(err);
        }
        if width == 0 || height == 0 || tile_size == 0 || samples_per_pixel == 0 || max_bounces == 0 {
            return Err(OffloadError::InvalidTileGeometry);
        }
        let mut count = 0usize;
        let mut y = 0u16;
        let mut next_tile_id = ((frame_id as u32) & 0xFFFF) << 16;
        while y < height {
            let th = tile_size.min(height - y);
            let mut x = 0u16;
            while x < width {
                let tw = tile_size.min(width - x);
                let pkt = RenderTilePacket::new(
                    next_tile_id,
                    frame_id,
                    TileRect { x, y, width: tw, height: th },
                    samples_per_pixel,
                    max_bounces,
                    scene_digest,
                    cap_token,
                    now_ms,
                )?;
                self.enqueue_tile(pkt, now_ms)?;
                next_tile_id = next_tile_id.wrapping_add(1);
                count += 1;
                x = x.saturating_add(tile_size);
            }
            y = y.saturating_add(tile_size);
        }
        Ok(count)
    }

    /// Reclaim any remote in-flight tiles whose peer deadline has expired, placing the
    /// timed-out peer into cooldown and pinning the tile to the local GPU at the front of the queue.
    pub fn reap_timed_out_peers(&mut self, now_ms: u64) -> Vec<TimeoutFallback> {
        let mut expired_ids = Vec::new();
        for (&tile_id, lease) in &self.in_flight {
            if lease.assigned_node != GpuNodeId::LOCAL && now_ms >= lease.deadline_ms {
                expired_ids.push(tile_id);
            }
        }
        let mut events = Vec::with_capacity(expired_ids.len());
        for tile_id in expired_ids {
            if let Some(lease) = self.in_flight.remove(&tile_id) {
                let cooldown_until = now_ms.saturating_add(self.peer_cooldown_ms);
                if let Some(rt) = self.nodes.get_mut(&lease.assigned_node) {
                    rt.in_flight_count = rt.in_flight_count.saturating_sub(1);
                    rt.in_flight_rays = rt.in_flight_rays.saturating_sub(lease.packet.estimated_rays());
                    rt.health = PeerHealth::TimedOut {
                        until_ms: cooldown_until,
                    };
                }
                self.pending.push_front(PendingTile {
                    packet: lease.packet,
                    force_local: true,
                    attempt: lease.attempt,
                });
                self.stats.timeout_fallbacks += 1;
                events.push(TimeoutFallback {
                    tile_id,
                    timed_out_peer: lease.assigned_node,
                    timed_out_at_ms: now_ms,
                    peer_cooldown_until_ms: cooldown_until,
                });
            }
        }
        events
    }

    /// Pick the minimum-cost eligible node for `pending` using deterministic integer routing.
    fn pick_best_node(&self, pending: &PendingTile, now_ms: u64) -> Option<RoutingEstimate> {
        let mut best: Option<(RoutingEstimate, bool)> = None;
        for rt in self.nodes.values() {
            if pending.force_local && !rt.profile.is_local {
                continue;
            }
            if !rt.is_eligible(now_ms) {
                continue;
            }
            let est = rt.estimate_cost(&pending.packet);
            let is_local = rt.profile.is_local;
            let better = match best {
                None => true,
                Some((cur, cur_local)) => {
                    if est.total_cost_us != cur.total_cost_us {
                        est.total_cost_us < cur.total_cost_us
                    } else if is_local != cur_local {
                        is_local
                    } else {
                        est.node < cur.node
                    }
                }
            };
            if better {
                best = Some((est, is_local));
            }
        }
        best.map(|(est, _)| est)
    }

    fn assign_to_node(
        &mut self,
        pending: PendingTile,
        est: RoutingEstimate,
        now_ms: u64,
        stolen: bool,
    ) -> TileAssignment {
        let attempt = pending.attempt.saturating_add(1);
        let rt = self.nodes.get_mut(&est.node).expect("chosen node exists");
        if matches!(rt.health, PeerHealth::TimedOut { until_ms } if now_ms >= until_ms) {
            rt.health = PeerHealth::Online;
        }
        rt.in_flight_count += 1;
        rt.in_flight_rays = rt.in_flight_rays.saturating_add(pending.packet.estimated_rays());
        let deadline_ms = if rt.profile.is_local {
            u64::MAX
        } else {
            now_ms.saturating_add(rt.profile.peer_timeout_ms)
        };
        let is_local = rt.profile.is_local;

        self.in_flight.insert(
            pending.packet.tile_id,
            InFlightLease {
                packet: pending.packet,
                assigned_node: est.node,
                dispatched_at_ms: now_ms,
                deadline_ms,
                attempt,
                force_local: pending.force_local,
            },
        );
        if is_local {
            self.stats.local_dispatches += 1;
        } else {
            self.stats.remote_dispatches += 1;
        }
        if stolen {
            self.stats.work_steals += 1;
        }

        TileAssignment {
            packet: pending.packet,
            assigned_node: est.node,
            estimated_cost_us: est.total_cost_us,
            deadline_ms,
            attempt,
            stolen,
            local_fallback: pending.force_local,
        }
    }

    /// Reap timed-out peers and dispatch the next pending tile to the lowest-cost eligible GPU.
    pub fn schedule_next(&mut self, now_ms: u64) -> Option<TileAssignment> {
        let _ = self.reap_timed_out_peers(now_ms);
        for idx in 0..self.pending.len() {
            let candidate = self.pending[idx];
            if candidate.packet.cap_token.validate_gpu_compute(now_ms).is_err() {
                self.pending.remove(idx);
                self.stats.cap_rejections += 1;
                return self.schedule_next(now_ms);
            }
            if let Some(est) = self.pick_best_node(&candidate, now_ms) {
                let item = self.pending.remove(idx).expect("index in bounds");
                return Some(self.assign_to_node(item, est, now_ms, false));
            }
        }
        None
    }

    /// Work-stealing entry point for an idle GPU (`thief`) with free capacity.
    ///
    /// 1. First steals from the tail of the pending queue (classic Chase-Lev LIFO/FIFO split).
    /// 2. If no pending tiles remain, steals an in-flight straggler from a slower/overloaded
    ///    remote peer iff `thief` is strictly faster than the victim's remaining cost estimate.
    pub fn steal_work(&mut self, thief: GpuNodeId, now_ms: u64) -> Option<TileAssignment> {
        let _ = self.reap_timed_out_peers(now_ms);
        let thief_rt = self.nodes.get(&thief)?;
        if !thief_rt.is_eligible(now_ms) {
            return None;
        }
        let thief_is_local = thief_rt.profile.is_local;

        // 1. Steal from the back of the pending queue (respecting `force_local`).
        for rev_idx in (0..self.pending.len()).rev() {
            let candidate = self.pending[rev_idx];
            if candidate.force_local && !thief_is_local {
                continue;
            }
            if candidate.packet.cap_token.validate_gpu_compute(now_ms).is_err() {
                self.pending.remove(rev_idx);
                self.stats.cap_rejections += 1;
                continue;
            }
            let est = self.nodes.get(&thief)?.estimate_cost(&candidate.packet);
            let item = self.pending.remove(rev_idx)?;
            return Some(self.assign_to_node(item, est, now_ms, true));
        }

        // 2. Steal an in-flight straggler from a slower/heavily queued remote peer if strictly faster.
        let mut best_victim: Option<(u32, RoutingEstimate, u64)> = None;
        for (&tile_id, lease) in &self.in_flight {
            if lease.assigned_node == thief {
                continue;
            }
            if lease.force_local && !thief_is_local {
                continue;
            }
            if lease.packet.cap_token.validate_gpu_compute(now_ms).is_err() {
                continue;
            }
            let victim_rt = match self.nodes.get(&lease.assigned_node) {
                Some(v) => v,
                None => continue,
            };
            let elapsed_us = now_ms.saturating_sub(lease.dispatched_at_ms).saturating_mul(1_000);
            let victim_total_us = victim_rt.estimate_cost(&lease.packet).total_cost_us;
            let victim_remaining_us = victim_total_us.saturating_sub(elapsed_us);
            let thief_est = self.nodes.get(&thief)?.estimate_cost(&lease.packet);
            if thief_est.total_cost_us < victim_remaining_us {
                let gain = victim_remaining_us - thief_est.total_cost_us;
                let pick = match best_victim {
                    None => true,
                    Some((cur_id, _, cur_gain)) => gain > cur_gain || (gain == cur_gain && tile_id < cur_id),
                };
                if pick {
                    best_victim = Some((tile_id, thief_est, gain));
                }
            }
        }

        if let Some((victim_tile_id, thief_est, _)) = best_victim {
            let lease = self.in_flight.remove(&victim_tile_id)?;
            if let Some(victim_rt) = self.nodes.get_mut(&lease.assigned_node) {
                victim_rt.in_flight_count = victim_rt.in_flight_count.saturating_sub(1);
                victim_rt.in_flight_rays = victim_rt
                    .in_flight_rays
                    .saturating_sub(lease.packet.estimated_rays());
            }
            let pending = PendingTile {
                packet: lease.packet,
                force_local: lease.force_local || thief_is_local,
                attempt: lease.attempt,
            };
            return Some(self.assign_to_node(pending, thief_est, now_ms, true));
        }

        None
    }

    /// Record completion of `tile_id` by `node`.
    ///
    /// Rejects stale completions from a remote peer whose tile timed out or was stolen.
    pub fn complete_tile(
        &mut self,
        tile_id: u32,
        node: GpuNodeId,
        elapsed_us: u64,
        now_ms: u64,
    ) -> Result<TileCompletion, OffloadError> {
        let lease = match self.in_flight.get(&tile_id) {
            Some(l) if l.assigned_node == node => *l,
            _ => {
                self.stats.stale_completions += 1;
                return Err(OffloadError::StaleCompletion);
            }
        };
        self.in_flight.remove(&tile_id);
        if let Some(rt) = self.nodes.get_mut(&node) {
            rt.in_flight_count = rt.in_flight_count.saturating_sub(1);
            rt.in_flight_rays = rt.in_flight_rays.saturating_sub(lease.packet.estimated_rays());
            rt.health = PeerHealth::Online;
        }
        let completion = TileCompletion {
            tile_id,
            frame_id: lease.packet.frame_id,
            node,
            elapsed_us,
            completed_at_ms: now_ms,
            was_fallback: lease.force_local && lease.attempt > 1,
        };
        self.completed.push(completion);
        self.stats.completed_tiles += 1;
        Ok(completion)
    }

    /// Update a remote peer's RTT using a deterministic integer EWMA `(3 * old + new) / 4`
    /// and restore it to [`PeerHealth::Online`].
    pub fn record_peer_heartbeat(
        &mut self,
        peer: GpuNodeId,
        measured_rtt_us: u32,
        _now_ms: u64,
    ) -> Result<(), OffloadError> {
        let rt = self.nodes.get_mut(&peer).ok_or(OffloadError::UnknownNode(peer))?;
        if !rt.profile.is_local {
            let smoothed = ((rt.profile.lan_rtt_us as u64) * 3 + (measured_rtt_us as u64)) / 4;
            rt.profile.lan_rtt_us = smoothed as u32;
            rt.health = PeerHealth::Online;
        }
        Ok(())
    }

    pub fn pending_count(&self) -> usize {
        self.pending.len()
    }

    pub fn in_flight_count(&self) -> usize {
        self.in_flight.len()
    }

    pub fn completed_tiles(&self) -> &[TileCompletion] {
        &self.completed
    }

    pub fn peer_health(&self, node: GpuNodeId) -> Option<PeerHealth> {
        self.nodes.get(&node).map(|rt| rt.health)
    }

    pub fn stats(&self) -> OffloadStats {
        self.stats
    }
}

// ============================================================================
// Comprehensive Host Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::Vec3;
    use alloc::vec;

    fn blake3_pattern_251(len: usize) -> Vec<u8> {
        (0..len).map(|i| (i % 251) as u8).collect()
    }

    #[test]
    fn blake3_matches_official_test_vectors() {
        // Official BLAKE3-256 test vectors (empty, "abc", single chunk, and multi-chunk Merkle trees up to 100 KiB).
        assert_eq!(
            ContentDigest::hash(b"").to_hex(),
            "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262"
        );
        assert_eq!(
            ContentDigest::hash(b"abc").to_hex(),
            "6437b3ac38465133ffb63b75273a8db548c558465d79db03fd359c6cd5bd9d85"
        );
        assert_eq!(
            ContentDigest::hash(&blake3_pattern_251(1)).to_hex(),
            "2d3adedff11b61f14c886e35afa036736dcd87a74d27b5c1510225d0f592e213"
        );
        assert_eq!(
            ContentDigest::hash(&blake3_pattern_251(64)).to_hex(),
            "4eed7141ea4a5cd4b788606bd23f46e212af9cacebacdc7d1f4c6dc7f2511b98"
        );
        assert_eq!(
            ContentDigest::hash(&blake3_pattern_251(1024)).to_hex(),
            "42214739f095a406f3fc83deb889744ac00df831c10daa55189b5d121c855af7"
        );
        assert_eq!(
            ContentDigest::hash(&blake3_pattern_251(1025)).to_hex(),
            "d00278ae47eb27b34faecf67b4fe263f82d5412916c1ffd97c8cb7fb814b8444"
        );
        assert_eq!(
            ContentDigest::hash(&blake3_pattern_251(2048)).to_hex(),
            "e776b6028c7cd22a4d0ba182a8bf62205d2ef576467e838ed6f2529b85fba24a"
        );
        assert_eq!(
            ContentDigest::hash(&blake3_pattern_251(2049)).to_hex(),
            "5f4d72f40d7a5f82b15ca2b2e44b1de3c2ef86c426c95c1af0b6879522563030"
        );
        assert_eq!(
            ContentDigest::hash(&blake3_pattern_251(3072)).to_hex(),
            "b98cb0ff3623be03326b373de6b9095218513e64f1ee2edd2525c7ad1e5cffd2"
        );
        assert_eq!(
            ContentDigest::hash(&blake3_pattern_251(102_400)).to_hex(),
            "bc3e3d41a1146b069abffad3c0d44860cf664390afce4d9661f7902e7943e085"
        );
    }

    #[test]
    fn content_uri_roundtrip_and_posix_path_rejection() {
        let d = ContentDigest::hash(b"polyamour-mesh-v1");
        let uri = d.to_uri();
        assert!(uri.starts_with("hash://blake3:"));
        assert_eq!(uri.len(), HASH_URI_PREFIX.len() + 64);
        assert_eq!(ContentDigest::from_uri(&uri).unwrap(), d);

        // Strictly reject POSIX paths and file:// URLs.
        assert_eq!(ContentDigest::from_uri("/home/user/model.glb"), Err(ArenaError::PosixPathRejected));
        assert_eq!(ContentDigest::from_uri("./textures/albedo.png"), Err(ArenaError::PosixPathRejected));
        assert_eq!(ContentDigest::from_uri("../secret.blend"), Err(ArenaError::PosixPathRejected));
        assert_eq!(ContentDigest::from_uri("file:///tmp/mesh.obj"), Err(ArenaError::PosixPathRejected));
        assert_eq!(ContentDigest::from_uri("C:\\assets\\cube.glb"), Err(ArenaError::PosixPathRejected));

        // Reject malformed or non-canonical hash URIs.
        assert_eq!(ContentDigest::from_uri("hash://sha256:abcd"), Err(ArenaError::InvalidHashUri));
        assert_eq!(ContentDigest::from_uri("hash://blake3:abcd"), Err(ArenaError::InvalidHashUri));
        let upper = format!("{HASH_URI_PREFIX}{}", d.to_hex().to_uppercase());
        assert_eq!(ContentDigest::from_uri(&upper), Err(ArenaError::InvalidHashUri));
    }

    #[test]
    fn gpu_asset_descriptor_is_exact_64b_cache_line_aligned() {
        assert_eq!(core::mem::size_of::<GpuAssetDescriptor>(), 64);
        assert_eq!(core::mem::align_of::<GpuAssetDescriptor>(), 64);
    }

    #[test]
    fn pku_ro_sealing_bits_enforce_wd1_ad0_on_valid_keys() {
        // Key 0 (kernel/default) and >15 must fail closed.
        assert_eq!(PkuPerm::ReadOnlySealed.apply_to_pkru(0, 0), Err(ArenaError::InvalidPkuKey(0)));
        assert_eq!(PkuPerm::ReadOnlySealed.apply_to_pkru(0, 16), Err(ArenaError::InvalidPkuKey(16)));
        assert!(!PkuPerm::is_ro_sealed(0xFFFF_FFFF, 0));

        // Start from SexOS SecureDefault PKRU (key 0 accessible, keys 1..15 denied).
        let mut pkru: u32 = 0xFFFF_FFFC;
        for key in [4u8, 5u8, 6u8] {
            assert_eq!(PkuPerm::decode_from_pkru(pkru, key).unwrap(), PkuPerm::Denied);
            // Staging phase: AD=0, WD=0
            pkru = PkuPerm::ReadWrite.apply_to_pkru(pkru, key).unwrap();
            assert_eq!(PkuPerm::decode_from_pkru(pkru, key).unwrap(), PkuPerm::ReadWrite);
            assert!(!PkuPerm::is_ro_sealed(pkru, key));

            // RO-seal phase: AD=0, WD=1 -> 2-bit pair 0b10
            pkru = PkuPerm::ReadOnlySealed.apply_to_pkru(pkru, key).unwrap();
            assert!(PkuPerm::is_ro_sealed(pkru, key));
            assert_eq!(PkuPerm::decode_from_pkru(pkru, key).unwrap(), PkuPerm::ReadOnlySealed);
            let pair = (pkru >> ((key as u32) * 2)) & 0b11;
            assert_eq!(pair, 0b10, "expected WD=1, AD=0 for PKU key {key}");
        }
        // Key 0 must remain untouched (0b00).
        assert_eq!(pkru & 0b11, 0b00);
    }

    #[test]
    fn asset_arena_ingest_dedup_seal_and_gds_handoff() {
        let mut arena = AssetArena::with_defaults();

        // Ingest a quad mesh (triangulated into 2 triangles -> 6 indices).
        let quad = MeshData::from_pydata(
            &[
                Vec3::new(-1.0, -1.0, 0.0),
                Vec3::new(1.0, -1.0, 0.0),
                Vec3::new(1.0, 1.0, 0.0),
                Vec3::new(-1.0, 1.0, 0.0),
            ],
            &[],
            &[vec![0, 1, 2, 3]],
        )
        .unwrap();

        let bundle1 = arena.insert_mesh_data(&quad).unwrap();
        assert_eq!(bundle1.vertex_count, 4);
        assert_eq!(bundle1.triangle_count, 2);

        let used_after_first = arena.stats();
        assert_eq!(used_after_first.asset_count, 2);
        assert_eq!(used_after_first.dedup_hits, 0);

        // Re-inserting identical mesh hits BLAKE3 content dedup with 0 additional slab bytes.
        let bundle2 = arena.insert_mesh_data(&quad).unwrap();
        assert_eq!(bundle1, bundle2);
        let used_after_dedup = arena.stats();
        assert_eq!(used_after_dedup.dedup_hits, 2);
        assert_eq!(used_after_dedup.vertex_bytes_used, used_after_first.vertex_bytes_used);
        assert_eq!(used_after_dedup.index_bytes_used, used_after_first.index_bytes_used);

        // Ingest a 4x4 RGBA8 sRGB texture (64 bytes) and a second distinct texture to verify 64B alignment.
        let tex_a = vec![0xAAu8; 4 * 4 * 4];
        let tex_b = vec![0x55u8; 3 * 3 * 4]; // 36 bytes -> next insert must be 64B-aligned
        let tex_c = vec![0x77u8; 2 * 2 * 4]; // 16 bytes
        let d_a = arena.insert_texture(4, 4, TextureFormat::Rgba8Srgb, &tex_a).unwrap();
        let d_b = arena.insert_texture(3, 3, TextureFormat::Rgba8Unorm, &tex_b).unwrap();
        let d_c = arena.insert_texture(2, 2, TextureFormat::Rgba8Unorm, &tex_c).unwrap();
        assert_eq!(arena.lookup_digest(&d_a).unwrap().slab_offset % 64, 0);
        assert_eq!(arena.lookup_digest(&d_b).unwrap().slab_offset % 64, 0);
        assert_eq!(arena.lookup_digest(&d_c).unwrap().slab_offset % 64, 0);
        assert_eq!(arena.lookup_digest(&d_a).unwrap().texture_format(), Some(TextureFormat::Rgba8Srgb));

        // Alias + URI lookup (POSIX path rejected).
        arena.bind_alias("hero_albedo", d_a).unwrap();
        assert_eq!(arena.resolve_alias("hero_albedo"), Some(d_a));
        assert_eq!(arena.bind_alias("/etc/passwd", d_a), Err(ArenaError::PosixPathRejected));
        assert_eq!(arena.lookup_uri("/mnt/tex.png"), Err(ArenaError::PosixPathRejected));
        let desc_a = *arena.lookup_uri(&d_a.to_uri()).unwrap();
        assert_eq!(desc_a.digest(), d_a);
        assert!(!desc_a.is_ro_sealed());

        // GPUDirect handoff MUST fail before RO-sealing (WD=1, AD=0).
        assert_eq!(
            arena.prepare_gds_handoff(&d_a, 1024, 4096, GDS_FLAG_CE2_ASYNC),
            Err(ArenaError::NotRoSealed)
        );

        // Seal all slabs RO (WD=1, AD=0) and verify PKRU bits.
        let sealed_pkru = arena.seal_all_ro(0xFFFF_FFFC).unwrap();
        assert!(PkuPerm::is_ro_sealed(sealed_pkru, 4));
        assert!(PkuPerm::is_ro_sealed(sealed_pkru, 5));
        assert!(PkuPerm::is_ro_sealed(sealed_pkru, 6));
        assert!(arena.stats().all_ro_sealed);

        // Post-seal writes MUST fail closed with SlabSealed.
        assert_eq!(
            arena.insert_texture(2, 2, TextureFormat::Rgba8Unorm, &[1u8; 16]),
            Err(ArenaError::SlabSealed)
        );

        // Zero-copy read + BLAKE3 integrity verification succeed on RO-sealed slab.
        assert_eq!(arena.read_asset_zero_copy(&d_a).unwrap(), tex_a.as_slice());
        assert!(arena.verify_asset_integrity(&d_a).unwrap());
        assert!(arena.verify_asset_integrity(&bundle1.vertex_digest).unwrap());
        assert!(arena.verify_asset_integrity(&bundle1.index_digest).unwrap());

        // Prepare GPUDirect Storage handoff (0xC7B5 CE2) and round-trip 3x u64 PDX words.
        let handoff = arena
            .prepare_gds_handoff(
                &d_c,
                0x0000_0000_0008_4200,
                4096,
                GDS_FLAG_CE2_ASYNC | GDS_FLAG_FENCE_AFTER,
            )
            .unwrap();
        assert_eq!(handoff.copy_engine_class, AMPERE_DMA_COPY_B_CLASS);
        assert_eq!(handoff.pku_key, 6);
        assert_eq!(handoff.offset % GDS_PAGE_BYTES, 0);
        assert_eq!(handoff.byte_len, GDS_MIN_TRANSFER_BYTES);
        assert_eq!(handoff.payload_byte_len, 16);
        assert_eq!(handoff.in_page_offset, 128); // d_a (64B) + d_b (36B padded to 64B) = 128

        let words = handoff.encode_pdx_words().unwrap();
        let (loan, off, len, va, lba, sec, flags) = GpuDirectHandoff::decode_pdx_words(words).unwrap();
        assert_eq!(loan, handoff.loan_object);
        assert_eq!(off, handoff.offset);
        assert_eq!(len, handoff.byte_len);
        assert_eq!(va, handoff.target_vram_va);
        assert_eq!(lba, handoff.start_lba);
        assert_eq!(sec, 4096);
        assert_eq!(flags, GDS_FLAG_CE2_ASYNC | GDS_FLAG_FENCE_AFTER);

        // Mark VRAM resident after CE2 fence.
        arena.mark_vram_resident(&d_c).unwrap();
        assert!(arena.lookup_digest(&d_c).unwrap().is_vram_resident());

        // Revoking the texture slab sets AD=1, WD=1 and blocks subsequent reads/handoffs.
        let revoked_pkru = arena.revoke_slab(SlabKind::Texture, sealed_pkru).unwrap();
        assert_eq!(PkuPerm::decode_from_pkru(revoked_pkru, 6).unwrap(), PkuPerm::Denied);
        assert!(arena.lookup_digest(&d_c).unwrap().is_revoked());
        assert_eq!(arena.read_asset_zero_copy(&d_c), Err(ArenaError::SlabRevoked));
        assert_eq!(
            arena.prepare_gds_handoff(&d_c, 100, 4096, GDS_FLAG_CE2_ASYNC),
            Err(ArenaError::SlabRevoked)
        );
    }

    #[test]
    fn tile_packet_wire_codec_and_cap_right_gpu_compute_enforcement() {
        let scene = ContentDigest::hash(b"scene-root-v1");
        let valid_cap = ComputeCapToken::new_gpu_compute(77, 12, CAP_RIGHT_LAN_OFFLOAD, 10_000);
        let pkt = RenderTilePacket::new(
            42,
            9,
            TileRect { x: 64, y: 128, width: 64, height: 64 },
            32,
            8,
            scene,
            valid_cap,
            1_000,
        )
        .unwrap();
        assert_eq!(pkt.estimated_rays(), 64 * 64 * 32 * 8);

        let wire = pkt.encode_wire(1_000).unwrap();
        let decoded = RenderTilePacket::decode_wire(&wire, 10_000, 1_000).unwrap();
        assert_eq!(decoded, pkt);

        // Expired capability fails closed.
        assert_eq!(
            RenderTilePacket::decode_wire(&wire, 10_000, 10_001),
            Err(OffloadError::CapTokenExpired)
        );

        // Missing CAP_RIGHT_GPU_COMPUTE fails closed both at construction and wire decode.
        let bad_cap = ComputeCapToken {
            cap_id: 78,
            subject_pd: 12,
            rights: CAP_RIGHT_VRAM_RO_MAP, // missing CAP_RIGHT_GPU_COMPUTE
            expires_tick_ms: 0,
        };
        assert_eq!(
            RenderTilePacket::new(
                43,
                9,
                TileRect { x: 0, y: 0, width: 32, height: 32 },
                16,
                4,
                scene,
                bad_cap,
                0,
            ),
            Err(OffloadError::MissingGpuComputeCap)
        );

        let mut tampered_wire = wire;
        tampered_wire[80..88].copy_from_slice(&CAP_RIGHT_VRAM_RO_MAP.to_le_bytes());
        assert_eq!(
            RenderTilePacket::decode_wire(&tampered_wire, 0, 0),
            Err(OffloadError::MissingGpuComputeCap)
        );

        // Corrupted magic rejected.
        let mut bad_magic = wire;
        bad_magic[0] ^= 0xFF;
        assert_eq!(
            RenderTilePacket::decode_wire(&bad_magic, 0, 0),
            Err(OffloadError::InvalidPacketWire)
        );
    }

    #[test]
    fn lan_tile_offload_deterministic_cost_routing_x17_and_tuf_a14() {
        let mut sched = LanTileOffload::new(GpuNodeProfile::x17_rtx3070_local()).unwrap();
        let tuf_id = GpuNodeId(1);
        // 2.5GbE LAN link between x17 and TUF A14 (450 us RTT, 2500 Mbps).
        sched
            .register_peer(GpuNodeProfile::tuf_a14_lan_peer(tuf_id, 450, 2500))
            .unwrap();

        let scene = ContentDigest::hash(b"x17-tuf-scene");
        let cap = ComputeCapToken::new_gpu_compute(1, 3, CAP_RIGHT_LAN_OFFLOAD, 0);

        // Enqueue 4 heavy path-traced tiles (64x64 @ 128 spp x 8 bounces = 4,194,304 rays each).
        for i in 0..4u32 {
            let pkt = RenderTilePacket::new(
                i,
                1,
                TileRect { x: (i as u16) * 64, y: 0, width: 64, height: 64 },
                128,
                8,
                scene,
                cap,
                0,
            )
            .unwrap();
            sched.enqueue_tile(pkt, 0).unwrap();
        }

        // Tile 0: local x17 has 0 queue & 0 LAN RTT -> strictly cheaper than remote TUF A14.
        let a0 = sched.schedule_next(10).unwrap();
        assert_eq!(a0.assigned_node, GpuNodeId::LOCAL);
        assert!(!a0.local_fallback);

        // Tile 1: x17 now has ~4,935 us queued compute; TUF A14 has 0 queue + ~5,992 us compute + ~660 us LAN ->
        // local total (~9,870 us) > TUF A14 total (~6,652 us), so deterministic router spills Tile 1 to TUF A14!
        let a1 = sched.schedule_next(10).unwrap();
        assert_eq!(a1.assigned_node, tuf_id);

        // Tile 2: x17 queued (~4,935) + compute (~4,935) = ~9,870 us vs TUF queued (~5,992) + compute (~5,992) + net (~660) = ~12,644 us -> routes back to x17!
        let a2 = sched.schedule_next(10).unwrap();
        assert_eq!(a2.assigned_node, GpuNodeId::LOCAL);

        // Tile 3: x17 now has 2 queued (~9,870 + 4,935 = 14,805 us) vs TUF 1 queued (~12,644 us) -> spills to TUF A14!
        let a3 = sched.schedule_next(10).unwrap();
        assert_eq!(a3.assigned_node, tuf_id);

        assert_eq!(sched.stats().local_dispatches, 2);
        assert_eq!(sched.stats().remote_dispatches, 2);
    }

    #[test]
    fn lan_tile_offload_peer_timeout_triggers_automatic_local_fallback_and_rejects_stale() {
        let mut sched = LanTileOffload::new(GpuNodeProfile::x17_rtx3070_local()).unwrap();
        let tuf_id = GpuNodeId(1);
        let mut tuf = GpuNodeProfile::tuf_a14_lan_peer(tuf_id, 300, 2500);
        tuf.peer_timeout_ms = 200;
        sched.register_peer(tuf).unwrap();
        sched.set_peer_cooldown_ms(1_000);

        let scene = ContentDigest::hash(b"timeout-scene");
        let cap = ComputeCapToken::new_gpu_compute(9, 4, CAP_RIGHT_LAN_OFFLOAD, 0);

        for i in 0..2u32 {
            let pkt = RenderTilePacket::new(
                100 + i,
                7,
                TileRect { x: (i as u16) * 64, y: 0, width: 64, height: 64 },
                128,
                8,
                scene,
                cap,
                0,
            )
            .unwrap();
            sched.enqueue_tile(pkt, 0).unwrap();
        }

        let a_local = sched.schedule_next(50).unwrap();
        assert_eq!(a_local.assigned_node, GpuNodeId::LOCAL);
        let a_remote = sched.schedule_next(50).unwrap();
        assert_eq!(a_remote.assigned_node, tuf_id);
        assert_eq!(a_remote.deadline_ms, 250);

        // Advance past peer deadline (250 ms): automatic fallback reclaims tile 101 & quarantines TUF A14.
        let fallbacks = sched.reap_timed_out_peers(250);
        assert_eq!(fallbacks.len(), 1);
        assert_eq!(fallbacks[0].tile_id, 101);
        assert_eq!(fallbacks[0].timed_out_peer, tuf_id);
        assert_eq!(
            sched.peer_health(tuf_id),
            Some(PeerHealth::TimedOut { until_ms: 1_250 })
        );

        // Next schedule_next dispatches tile 101 on LOCAL GPU with `local_fallback = true`.
        let reassigned = sched.schedule_next(251).unwrap();
        assert_eq!(reassigned.packet.tile_id, 101);
        assert_eq!(reassigned.assigned_node, GpuNodeId::LOCAL);
        assert!(reassigned.local_fallback);
        assert_eq!(reassigned.attempt, 2);

        // Late response from the timed-out TUF A14 peer MUST be rejected as StaleCompletion.
        assert_eq!(
            sched.complete_tile(101, tuf_id, 210_000, 260),
            Err(OffloadError::StaleCompletion)
        );
        assert_eq!(sched.stats().stale_completions, 1);

        // Local GPU completes both tiles cleanly.
        let c0 = sched.complete_tile(100, GpuNodeId::LOCAL, 4_900, 270).unwrap();
        let c1 = sched.complete_tile(101, GpuNodeId::LOCAL, 4_950, 275).unwrap();
        assert!(!c0.was_fallback);
        assert!(c1.was_fallback);
        assert_eq!(sched.in_flight_count(), 0);
        assert_eq!(sched.pending_count(), 0);

        // Heartbeat restores TUF A14 to Online with deterministic integer EWMA RTT: (3*300 + 700)/4 = 400.
        sched.record_peer_heartbeat(tuf_id, 700, 300).unwrap();
        assert_eq!(sched.peer_health(tuf_id), Some(PeerHealth::Online));
    }

    #[test]
    fn lan_tile_offload_work_stealing_from_pending_and_slow_straggler() {
        let mut sched = LanTileOffload::new(GpuNodeProfile::x17_rtx3070_local()).unwrap();
        let slow_peer = GpuNodeId(2);
        sched
            .register_peer(GpuNodeProfile {
                id: slow_peer,
                label: String::from("slow-lan-node"),
                is_local: false,
                throughput_krays_per_ms: 100, // 8.5x slower than x17
                lan_rtt_us: 1_000,
                lan_bandwidth_mbps: 1_000,
                max_in_flight: 2,
                peer_timeout_ms: 5_000,
                cap_rights: CAP_RIGHT_GPU_COMPUTE | CAP_RIGHT_LAN_OFFLOAD,
            })
            .unwrap();

        let scene = ContentDigest::hash(b"work-steal-scene");
        let cap = ComputeCapToken::new_gpu_compute(55, 8, CAP_RIGHT_LAN_OFFLOAD, 0);

        // Enqueue a 128x128 frame as 4x (64x64) tiles.
        let count = sched
            .enqueue_frame_tiles(1, 128, 128, 64, 64, 4, scene, cap, 0)
            .unwrap();
        assert_eq!(count, 4);

        // Slow peer steals the tail pending tile while x17 is still idle? First let x17 take tiles 0..3.
        let t0 = sched.schedule_next(0).unwrap();
        assert_eq!(t0.assigned_node, GpuNodeId::LOCAL);
        // Slow peer steals from tail of pending queue (tile 3).
        let stolen_pending = sched.steal_work(slow_peer, 1).unwrap();
        assert_eq!(stolen_pending.assigned_node, slow_peer);
        assert!(stolen_pending.stolen);
        assert_eq!(stolen_pending.packet.tile_id, (1 << 16) + 3);

        // Finish remaining pending tiles on x17.
        let t1 = sched.schedule_next(2).unwrap();
        let t2 = sched.schedule_next(2).unwrap();
        assert_eq!(t1.assigned_node, GpuNodeId::LOCAL);
        assert_eq!(t2.assigned_node, GpuNodeId::LOCAL);
        assert_eq!(sched.pending_count(), 0);

        // x17 rapidly completes its 3 tiles and becomes idle.
        sched.complete_tile(t0.packet.tile_id, GpuNodeId::LOCAL, 1_200, 4).unwrap();
        sched.complete_tile(t1.packet.tile_id, GpuNodeId::LOCAL, 1_200, 5).unwrap();
        sched.complete_tile(t2.packet.tile_id, GpuNodeId::LOCAL, 1_200, 6).unwrap();

        // Idle x17 now steals the straggler tile from `slow_peer` because local cost (~1,234 us)
        // is strictly less than slow_peer's remaining cost (~10,486 us - 5,000 us = ~5,486 us).
        let stolen_straggler = sched.steal_work(GpuNodeId::LOCAL, 6).unwrap();
        assert_eq!(stolen_straggler.assigned_node, GpuNodeId::LOCAL);
        assert_eq!(stolen_straggler.packet.tile_id, stolen_pending.packet.tile_id);
        assert!(stolen_straggler.stolen);
        assert_eq!(sched.stats().work_steals, 2);

        // Complete stolen straggler locally -> entire frame finished!
        sched
            .complete_tile(stolen_straggler.packet.tile_id, GpuNodeId::LOCAL, 1_250, 8)
            .unwrap();
        assert_eq!(sched.completed_tiles().len(), 4);
        assert_eq!(sched.in_flight_count(), 0);
    }

    #[test]
    fn arena_config_and_slab_bounds_fail_closed() {
        let mut cfg = AssetArenaConfig::default();
        cfg.index.pku_key = cfg.vertex.pku_key;
        assert_eq!(AssetArena::new(cfg).unwrap_err(), ArenaError::DuplicateSlabKey(4));

        let mut bad_va = AssetArenaConfig::default();
        bad_va.vertex.base_gpu_va = 0x1001; // not 4 KiB page aligned
        assert_eq!(AssetArena::new(bad_va).unwrap_err(), ArenaError::InvalidSlabConfig);

        // Tight 128-byte vertex slab rejects overflow cleanly.
        let mut small = AssetArenaConfig::default();
        small.vertex.capacity = 128;
        let mut arena = AssetArena::new(small).unwrap();
        let d1 = arena.insert_vertex_bytes(&[1u8; 72], 6, 12).unwrap();
        assert_eq!(arena.lookup_digest(&d1).unwrap().slab_offset, 0);
        // Next 64B-aligned offset is 128 -> cannot fit 12 more bytes!
        assert_eq!(
            arena.insert_vertex_bytes(&[2u8; 12], 1, 12),
            Err(ArenaError::SlabCapacityExceeded)
        );
        // Invalid texture length & format rejected.
        assert_eq!(
            arena.insert_texture(4, 4, TextureFormat::Rgba8Srgb, &[0u8; 12]),
            Err(ArenaError::InvalidTextureByteLen)
        );
        assert_eq!(
            arena.insert_texture(4, 4, TextureFormat::None, &[0u8; 64]),
            Err(ArenaError::InvalidTextureFormat)
        );
        // BC7 4x4 block compression = 16 bytes for a 4x4 texture.
        let bc7 = arena.insert_texture(4, 4, TextureFormat::Bc7Unorm, &[0xAB; 16]).unwrap();
        assert_eq!(arena.lookup_digest(&bc7).unwrap().texture_format(), Some(TextureFormat::Bc7Unorm));
    }

    #[test]
    fn gds_handoff_rejects_invalid_lba_sector_and_flags() {
        let mut arena = AssetArena::with_defaults();
        let d = arena.insert_index_u32(&[0, 1, 2, 0, 2, 3]).unwrap();
        arena.seal_all_ro(0xFFFF_FFFC).unwrap();

        // Unknown flag bits rejected.
        assert_eq!(
            arena.prepare_gds_handoff(&d, 64, 4096, 0x80),
            Err(ArenaError::InvalidGdsTransfer)
        );
        // LBA > 48-bit ceiling rejected.
        assert_eq!(
            arena.prepare_gds_handoff(&d, GDS_MAX_LBA + 1, 4096, GDS_FLAG_CE2_ASYNC),
            Err(ArenaError::InvalidGdsTransfer)
        );
        // Unsupported sector size rejected.
        assert_eq!(
            arena.prepare_gds_handoff(&d, 64, 1024, GDS_FLAG_CE2_ASYNC),
            Err(ArenaError::InvalidGdsTransfer)
        );
    }

    #[test]
    fn end_to_end_frame_completes_when_lan_peer_drops_mid_frame() {
        let mut sched = LanTileOffload::new(GpuNodeProfile::x17_rtx3070_local()).unwrap();
        let tuf_id = GpuNodeId(1);
        let mut tuf = GpuNodeProfile::tuf_a14_lan_peer(tuf_id, 350, 2500);
        tuf.peer_timeout_ms = 100;
        sched.register_peer(tuf).unwrap();

        let scene = ContentDigest::hash(b"full-frame-resilience");
        let cap = ComputeCapToken::new_gpu_compute(33, 5, CAP_RIGHT_LAN_OFFLOAD, 0);
        let total = sched
            .enqueue_frame_tiles(2, 256, 128, 64, 64, 8, scene, cap, 0)
            .unwrap();
        assert_eq!(total, 8);

        let mut now_ms = 0u64;
        // Dispatch initial wave across x17 and TUF A14.
        let mut wave = Vec::new();
        while let Some(a) = sched.schedule_next(now_ms) {
            wave.push(a);
        }
        assert!(wave.iter().any(|a| a.assigned_node == GpuNodeId::LOCAL));
        assert!(wave.iter().any(|a| a.assigned_node == tuf_id));

        // Simulate TUF A14 going silent while x17 completes its tiles and absorbs fallback tiles.
        let mut guard = 0;
        while sched.completed_tiles().len() < total {
            guard += 1;
            assert!(guard < 64, "scheduler failed to drain frame");
            now_ms += 60;
            // Complete any currently in-flight local tiles.
            let local_ids: Vec<u32> = sched
                .in_flight
                .iter()
                .filter(|(_, l)| l.assigned_node == GpuNodeId::LOCAL)
                .map(|(&id, _)| id)
                .collect();
            for id in local_ids {
                sched.complete_tile(id, GpuNodeId::LOCAL, 2_500, now_ms).unwrap();
            }
            // Schedule next wave (automatically reaps timed-out TUF A14 tiles to local GPU).
            while sched.schedule_next(now_ms).is_some() {}
        }

        assert_eq!(sched.completed_tiles().len(), total);
        assert_eq!(sched.pending_count(), 0);
        assert_eq!(sched.in_flight_count(), 0);
        assert!(sched.stats().timeout_fallbacks >= 1);
    }
}
