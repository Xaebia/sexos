#![no_std]
#![forbid(unsafe_code)]

//! Zero-Deserialization PKU-Sealed Shared-Heap Arenas (`sex-pku-arena`).
//!
//! Because SexOS executes protection domains (PDs) inside a shared single address
//! space isolated by hardware x86-64 Protection Keys for Userspace (PKU), a
//! producer PD can bump-allocate structured records (DOM trees, Vulkan draw
//! command lists, decoded audio PCM frames, LLM KV-cache descriptors, or raw
//! aligned blobs) into a PKU-keyed arena, permanently seal the arena read-only
//! with an IEEE 802.3 CRC32 integrity tag and a strictly read-only PKRU bitmask
//! (`WD=1, AD=0` for `pku_key`), and pass a compact [`SealedArenaHandle`] over
//! IPC. Consumer PDs read records directly out of the sealed memory via
//! [`SealedArenaView`] with **0 bytes copied and 0 deserialization**.

extern crate alloc;

use alloc::vec;
use alloc::vec::Vec;
use core::cell::Cell;
use core::str;

/// Minimum assignable x86-64 PKU key for an isolated arena (key 0 is default/shared).
pub const MIN_PKU_KEY: u8 = 1;
/// Maximum x86-64 PKU key (hardware supports 16 keys: 0..=15).
pub const MAX_PKU_KEY: u8 = 15;

/// Fixed 16-byte on-wire header size preceding every record.
pub const RECORD_HEADER_SIZE: usize = 16;
/// Required alignment of every record header inside the arena backing buffer.
pub const RECORD_HEADER_ALIGN: usize = 8;
/// Maximum power-of-two alignment supported for a single record payload (4 KiB page).
pub const MAX_RECORD_ALIGN: usize = 4096;
/// Maximum arena backing buffer capacity (64 MiB).
pub const MAX_ARENA_CAPACITY: usize = 64 * 1024 * 1024;

/// Magic tag `"PKUR"` stored in every record header to detect structural corruption.
pub const RECORD_MAGIC: u32 = 0x504B_5552;

/// Fixed header sizes (in bytes) for structured record payloads.
pub const DOM_NODE_FIXED_SIZE: usize = 32;
pub const VULKAN_DRAW_CMD_FIXED_SIZE: usize = 32;
pub const AUDIO_PCM_FRAME_FIXED_SIZE: usize = 24;
pub const LLM_KV_DESCRIPTOR_FIXED_SIZE: usize = 40;

/// IEEE 802.3 CRC-32 reflected polynomial (`0xEDB8_8320`).
const CRC32_POLY: u32 = 0xEDB8_8320;

/// Compile-time 256-entry IEEE 802.3 CRC-32 lookup table (pure integer, `+soft-float` safe).
const CRC32_TABLE: [u32; 256] = {
    let mut table = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut crc = i as u32;
        let mut bit = 0usize;
        while bit < 8 {
            if (crc & 1) != 0 {
                crc = (crc >> 1) ^ CRC32_POLY;
            } else {
                crc >>= 1;
            }
            bit += 1;
        }
        table[i] = crc;
        i += 1;
    }
    table
};

/// Computes the standard IEEE 802.3 CRC-32 checksum over `bytes`.
///
/// Check value: `crc32_ieee(b"123456789") == 0xCBF4_3926`.
pub fn crc32_ieee(bytes: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    let mut i = 0usize;
    while i < bytes.len() {
        let idx = ((crc ^ (bytes[i] as u32)) & 0xFF) as usize;
        crc = (crc >> 8) ^ CRC32_TABLE[idx];
        i += 1;
    }
    !crc
}

/// Validates that `pku_key` is in `1..=15`.
#[inline]
pub fn validate_pku_key(pku_key: u8) -> Result<u8, ArenaError> {
    if (MIN_PKU_KEY..=MAX_PKU_KEY).contains(&pku_key) {
        Ok(pku_key)
    } else {
        Err(ArenaError::InvalidPkuKey(pku_key))
    }
}

/// Computes the least-privilege x86-64 `PKRU` bitmask granting strictly
/// **read-only** (`AD=0, WD=1`) access to `pku_key` (`1..=15`) while denying
/// all access (`AD=1, WD=1`) to every other protection key.
///
/// In x86-64 PKU (Intel SDM Vol. 3A §4.6.2), each key `k` occupies bits
/// `[2*k + 1 : 2*k]`:
/// - bit `2*k` = `AD` (Access Disable: `0` = reads allowed, `1` = all access denied)
/// - bit `2*k + 1` = `WD` (Write Disable: `0` = writes allowed if `AD=0`, `1` = writes denied)
pub fn reader_pkru_mask(pku_key: u8) -> Result<u32, ArenaError> {
    let key = validate_pku_key(pku_key)?;
    let ad_bit = 1u32 << ((key as u32) * 2);
    // Start with all keys AD=1, WD=1 (u32::MAX), then clear ONLY AD for `key`.
    Ok(u32::MAX & !ad_bit)
}

/// Merges strictly read-only (`AD=0, WD=1`) access for `pku_key` into an
/// existing reader PD's `base_pkru` without modifying any other key's bits.
/// Even if `base_pkru` previously allowed writes to `pku_key`, `WD` is forced to `1`.
pub fn apply_reader_pkru(base_pkru: u32, pku_key: u8) -> Result<u32, ArenaError> {
    let key = validate_pku_key(pku_key)?;
    let shift = (key as u32) * 2;
    let ad_bit = 1u32 << shift;
    let wd_bit = 1u32 << (shift + 1);
    Ok((base_pkru & !ad_bit) | wd_bit)
}

/// Computes the owner read-write (`AD=0, WD=0`) `PKRU` mask for `pku_key`
/// while denying all other keys (`AD=1, WD=1`).
pub fn owner_rw_pkru_mask(pku_key: u8) -> Result<u32, ArenaError> {
    let key = validate_pku_key(pku_key)?;
    let pair_mask = 0b11u32 << ((key as u32) * 2);
    Ok(u32::MAX & !pair_mask)
}

/// Returns the fully revoked `PKRU` mask (`AD=1, WD=1` for all 16 keys).
#[inline]
pub const fn revoked_pkru_mask() -> u32 {
    u32::MAX
}

/// Returns `true` iff `pkru` allows reads for `pku_key` (`AD == 0`).
#[inline]
pub fn pkru_allows_read(pkru: u32, pku_key: u8) -> bool {
    if pku_key > MAX_PKU_KEY {
        return false;
    }
    let ad_bit = 1u32 << ((pku_key as u32) * 2);
    (pkru & ad_bit) == 0
}

/// Returns `true` iff `pkru` allows writes for `pku_key` (`AD == 0 && WD == 0`).
#[inline]
pub fn pkru_allows_write(pkru: u32, pku_key: u8) -> bool {
    if pku_key > MAX_PKU_KEY {
        return false;
    }
    let pair_mask = 0b11u32 << ((pku_key as u32) * 2);
    (pkru & pair_mask) == 0
}

/// Returns `true` iff `pkru` grants strictly read-only (`AD == 0 && WD == 1`)
/// access to `pku_key` (`1..=15`) AND does not grant write access to `pku_key`.
#[inline]
pub fn pkru_is_read_only(pkru: u32, pku_key: u8) -> bool {
    if !(MIN_PKU_KEY..=MAX_PKU_KEY).contains(&pku_key) {
        return false;
    }
    let shift = (pku_key as u32) * 2;
    ((pkru >> shift) & 0b11) == 0b10
}

/// Aligns `offset` up to the next multiple of `align` (which must be a power of two).
#[inline]
fn align_up(offset: usize, align: usize) -> Option<usize> {
    let mask = align.checked_sub(1)?;
    offset.checked_add(mask).map(|v| v & !mask)
}

/// Computes `log2(align)` for a valid power-of-two alignment in `1..=MAX_RECORD_ALIGN`.
#[inline]
fn align_to_log2(align: usize) -> Result<u8, ArenaError> {
    if align == 0 || !align.is_power_of_two() || align > MAX_RECORD_ALIGN {
        return Err(ArenaError::InvalidAlignment(align));
    }
    Ok(align.trailing_zeros() as u8)
}

/// Lifecycle state of a PKU shared-heap arena.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ArenaState {
    /// Producer owns exclusive read-write access and may append records.
    Mutable,
    /// Arena is permanently sealed read-only; CRC32 & reader PKRU mask are active.
    SealedReadOnly,
    /// Arena generation has been revoked; new readers are refused and reclamation is allowed.
    Revoked,
}

/// Typed record categories stored in a zero-deserialization PKU arena.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum ArenaRecordKind {
    DomNode = 1,
    VulkanDrawCmd = 2,
    AudioPcmFrame = 3,
    LlmKvDescriptor = 4,
    RawBytes = 5,
}

impl ArenaRecordKind {
    /// Converts a raw on-wire discriminant into an [`ArenaRecordKind`].
    pub fn from_u8(v: u8) -> Result<Self, ArenaError> {
        match v {
            1 => Ok(Self::DomNode),
            2 => Ok(Self::VulkanDrawCmd),
            3 => Ok(Self::AudioPcmFrame),
            4 => Ok(Self::LlmKvDescriptor),
            5 => Ok(Self::RawBytes),
            other => Err(ArenaError::CorruptRecordKind(other)),
        }
    }
}

/// Errors returned by PKU arena allocation, sealing, validation, and reader-lease operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ArenaError {
    /// PKU key was outside the valid isolated range `1..=15`.
    InvalidPkuKey(u8),
    /// Generation number must be non-zero.
    InvalidGeneration,
    /// Base virtual address was zero or not 8-byte aligned.
    InvalidBaseAddress(u64),
    /// Backing capacity was smaller than [`RECORD_HEADER_SIZE`] or exceeded [`MAX_ARENA_CAPACITY`].
    InvalidCapacity(usize),
    /// Requested alignment was not a power of two in `1..=MAX_RECORD_ALIGN`.
    InvalidAlignment(usize),
    /// Backing buffer did not have enough remaining bytes for the record.
    OutOfCapacity { needed: usize, available: usize },
    /// Mutation or re-sealing attempted after [`PkuArenaBuilder::seal_read_only`].
    AlreadySealed,
    /// Reader attempted to open a view before the arena was sealed.
    NotSealed,
    /// Operation refused because the arena generation has been revoked.
    Revoked,
    /// Handle generation does not match the arena's current generation.
    StaleGeneration { expected: u64, found: u64 },
    /// Handle metadata (`owner_pd`, `pku_key`, `base_vaddr`, `used_bytes`, `record_count`) mismatched.
    HandleMismatch,
    /// Handle's `reader_pkru_mask` did not enforce strictly read-only (`AD=0, WD=1`) access.
    UnsafePkruMask(u32),
    /// IEEE 802.3 CRC32 verification failed (tampering or memory corruption detected).
    CrcMismatch { expected: u32, actual: u32 },
    /// Arena cannot be reclaimed while active readers still hold leases.
    ReadersStillActive(u32),
    /// Too many concurrent readers (`u32::MAX` overflow).
    TooManyReaders,
    /// Attempted to release a lease with a mismatched generation or when `active_readers == 0`.
    InvalidLease,
    /// Generation counter reached `u64::MAX` and cannot wrap safely.
    GenerationOverflow,
    /// Record header magic mismatch during zero-copy cursor traversal.
    CorruptRecordMagic(u32),
    /// Unknown record kind discriminant in header.
    CorruptRecordKind(u8),
    /// Record header or payload bounds extended past the sealed arena length.
    CorruptRecordBounds,
    /// Record payload alignment invariant violated.
    CorruptRecordAlignment,
    /// Structured record payload was shorter than its fixed header size.
    TruncatedPayload {
        kind: ArenaRecordKind,
        expected_min: usize,
        actual: usize,
    },
    /// Inline UTF-8 text inside a DOM node was not valid UTF-8.
    InvalidUtf8,
}

/// Receipt returned after writing a record into a [`PkuArenaBuilder`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RecordHandle {
    /// Zero-based record index within the arena.
    pub index: u32,
    /// Byte offset of the 16-byte record header from the start of the arena buffer.
    pub header_offset: u32,
    /// Aligned byte offset of the record payload from the start of the arena buffer.
    pub payload_offset: u32,
    /// Byte length of the record payload.
    pub payload_len: u32,
    /// Direct shared-address-space virtual address of the payload (`base_vaddr + payload_offset`).
    pub payload_vaddr: u64,
    /// Record kind tag.
    pub kind: ArenaRecordKind,
}

/// Immutable IPC capability descriptor produced by [`PkuArenaBuilder::seal_read_only`].
///
/// Passing this 64-byte value across protection domains transfers read-only
/// access to the entire structured arena with 0 bytes copied and 0 deserialization.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SealedArenaHandle {
    /// Protection domain ID of the producer that built and sealed the arena.
    pub owner_pd: u32,
    /// Hardware PKU key (`1..=15`) protecting the arena's backing pages.
    pub pku_key: u8,
    /// Monotonic arena generation (prevents use-after-reclaim / ABA).
    pub generation: u64,
    /// Base virtual address of the arena in SexOS's shared address space.
    pub base_vaddr: u64,
    /// Number of valid sealed bytes (`0..=capacity`).
    pub used_bytes: usize,
    /// Total backing buffer capacity in bytes.
    pub capacity: usize,
    /// Total number of records written before sealing.
    pub record_count: u32,
    /// IEEE 802.3 CRC32 over `&buf[..used_bytes]`.
    pub crc32: u32,
    /// Exact x86-64 `PKRU` bitmask granting strictly read-only (`AD=0, WD=1`) access to `pku_key`.
    pub reader_pkru_mask: u32,
}

/// Cross-PD reader lease token tracking an active remote reader on a sealed arena.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReaderLease {
    /// Reader protection domain ID.
    pub reader_pd: u32,
    /// Arena generation bound to this lease.
    pub generation: u64,
}

// ---------------------------------------------------------------------------
// Typed structured records (writer-side descriptors)
// ---------------------------------------------------------------------------

/// Structured DOM tree node written into a sealed arena (`ArenaRecordKind::DomNode`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DomNodeRecord {
    pub node_id: u64,
    pub parent_id: u64,
    pub tag_id: u32,
    pub flags: u32,
    pub first_child_offset: u32,
    pub next_sibling_offset: u32,
}

/// Structured Vulkan draw command written into a sealed arena (`ArenaRecordKind::VulkanDrawCmd`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VulkanDrawCmdRecord {
    pub pipeline_id: u64,
    pub vertex_count: u32,
    pub instance_count: u32,
    pub first_vertex: u32,
    pub first_instance: u32,
    pub push_const_offset: u32,
}

/// Structured decoded audio PCM frame descriptor (`ArenaRecordKind::AudioPcmFrame`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AudioPcmFrameRecord {
    pub pts_ns: u64,
    pub sample_rate_hz: u32,
    pub channels: u16,
    pub bits_per_sample: u16,
    pub frame_count: u32,
    pub format_flags: u32,
}

/// Structured LLM KV-cache tensor descriptor (`ArenaRecordKind::LlmKvDescriptor`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LlmKvDescriptorRecord {
    pub layer_index: u32,
    pub head_count: u32,
    pub head_dim: u32,
    pub seq_len: u32,
    pub key_vaddr: u64,
    pub value_vaddr: u64,
    pub quant_bits: u16,
    pub kv_flags: u16,
    pub byte_stride: u32,
}

// ---------------------------------------------------------------------------
// Zero-copy, zero-deserialization reader-side references
// ---------------------------------------------------------------------------

#[inline]
fn read_u16_le(buf: &[u8], offset: usize) -> u16 {
    u16::from_le_bytes([buf[offset], buf[offset + 1]])
}

#[inline]
fn read_u32_le(buf: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes([
        buf[offset],
        buf[offset + 1],
        buf[offset + 2],
        buf[offset + 3],
    ])
}

#[inline]
fn read_u64_le(buf: &[u8], offset: usize) -> u64 {
    u64::from_le_bytes([
        buf[offset],
        buf[offset + 1],
        buf[offset + 2],
        buf[offset + 3],
        buf[offset + 4],
        buf[offset + 5],
        buf[offset + 6],
        buf[offset + 7],
    ])
}

/// Zero-copy view of a `DomNode` record directly inside the sealed arena buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DomNodeRef<'a> {
    payload: &'a [u8],
    payload_offset: u32,
    payload_vaddr: u64,
    flags: u16,
}

impl<'a> DomNodeRef<'a> {
    #[inline]
    pub fn node_id(&self) -> u64 {
        read_u64_le(self.payload, 0)
    }

    #[inline]
    pub fn parent_id(&self) -> u64 {
        read_u64_le(self.payload, 8)
    }

    #[inline]
    pub fn tag_id(&self) -> u32 {
        read_u32_le(self.payload, 16)
    }

    #[inline]
    pub fn node_flags(&self) -> u32 {
        read_u32_le(self.payload, 20)
    }

    #[inline]
    pub fn first_child_offset(&self) -> u32 {
        read_u32_le(self.payload, 24)
    }

    #[inline]
    pub fn next_sibling_offset(&self) -> u32 {
        read_u32_le(self.payload, 28)
    }

    /// Returns the zero-copy inline text/attribute bytes directly referencing the arena.
    #[inline]
    pub fn text_bytes(&self) -> &'a [u8] {
        &self.payload[DOM_NODE_FIXED_SIZE..]
    }

    /// Interprets the zero-copy inline text bytes as UTF-8 without copying.
    #[inline]
    pub fn text_str(&self) -> Result<&'a str, ArenaError> {
        str::from_utf8(self.text_bytes()).map_err(|_| ArenaError::InvalidUtf8)
    }

    #[inline]
    pub fn payload_offset(&self) -> u32 {
        self.payload_offset
    }

    #[inline]
    pub fn payload_vaddr(&self) -> u64 {
        self.payload_vaddr
    }

    #[inline]
    pub fn record_flags(&self) -> u16 {
        self.flags
    }
}

/// Zero-copy view of a `VulkanDrawCmd` record directly inside the sealed arena buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VulkanDrawCmdRef<'a> {
    payload: &'a [u8],
    payload_offset: u32,
    payload_vaddr: u64,
    flags: u16,
}

impl<'a> VulkanDrawCmdRef<'a> {
    #[inline]
    pub fn pipeline_id(&self) -> u64 {
        read_u64_le(self.payload, 0)
    }

    #[inline]
    pub fn vertex_count(&self) -> u32 {
        read_u32_le(self.payload, 8)
    }

    #[inline]
    pub fn instance_count(&self) -> u32 {
        read_u32_le(self.payload, 12)
    }

    #[inline]
    pub fn first_vertex(&self) -> u32 {
        read_u32_le(self.payload, 16)
    }

    #[inline]
    pub fn first_instance(&self) -> u32 {
        read_u32_le(self.payload, 20)
    }

    #[inline]
    pub fn push_const_offset(&self) -> u32 {
        read_u32_le(self.payload, 24)
    }

    #[inline]
    pub fn push_const_len(&self) -> u32 {
        read_u32_le(self.payload, 28)
    }

    /// Returns the zero-copy inline push-constant bytes directly referencing the arena.
    #[inline]
    pub fn push_constants(&self) -> &'a [u8] {
        &self.payload[VULKAN_DRAW_CMD_FIXED_SIZE..]
    }

    #[inline]
    pub fn payload_offset(&self) -> u32 {
        self.payload_offset
    }

    #[inline]
    pub fn payload_vaddr(&self) -> u64 {
        self.payload_vaddr
    }

    #[inline]
    pub fn record_flags(&self) -> u16 {
        self.flags
    }
}

/// Zero-copy view of an `AudioPcmFrame` record directly inside the sealed arena buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AudioPcmFrameRef<'a> {
    payload: &'a [u8],
    payload_offset: u32,
    payload_vaddr: u64,
    flags: u16,
}

impl<'a> AudioPcmFrameRef<'a> {
    #[inline]
    pub fn pts_ns(&self) -> u64 {
        read_u64_le(self.payload, 0)
    }

    #[inline]
    pub fn sample_rate_hz(&self) -> u32 {
        read_u32_le(self.payload, 8)
    }

    #[inline]
    pub fn channels(&self) -> u16 {
        read_u16_le(self.payload, 12)
    }

    #[inline]
    pub fn bits_per_sample(&self) -> u16 {
        read_u16_le(self.payload, 14)
    }

    #[inline]
    pub fn frame_count(&self) -> u32 {
        read_u32_le(self.payload, 16)
    }

    #[inline]
    pub fn format_flags(&self) -> u32 {
        read_u32_le(self.payload, 20)
    }

    /// Returns the zero-copy interleaved PCM sample bytes directly referencing the arena.
    #[inline]
    pub fn samples_bytes(&self) -> &'a [u8] {
        &self.payload[AUDIO_PCM_FRAME_FIXED_SIZE..]
    }

    #[inline]
    pub fn payload_offset(&self) -> u32 {
        self.payload_offset
    }

    #[inline]
    pub fn payload_vaddr(&self) -> u64 {
        self.payload_vaddr
    }

    #[inline]
    pub fn record_flags(&self) -> u16 {
        self.flags
    }
}

/// Zero-copy view of an `LlmKvDescriptor` record directly inside the sealed arena buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LlmKvDescriptorRef<'a> {
    payload: &'a [u8],
    payload_offset: u32,
    payload_vaddr: u64,
    flags: u16,
}

impl<'a> LlmKvDescriptorRef<'a> {
    #[inline]
    pub fn layer_index(&self) -> u32 {
        read_u32_le(self.payload, 0)
    }

    #[inline]
    pub fn head_count(&self) -> u32 {
        read_u32_le(self.payload, 4)
    }

    #[inline]
    pub fn head_dim(&self) -> u32 {
        read_u32_le(self.payload, 8)
    }

    #[inline]
    pub fn seq_len(&self) -> u32 {
        read_u32_le(self.payload, 12)
    }

    #[inline]
    pub fn key_vaddr(&self) -> u64 {
        read_u64_le(self.payload, 16)
    }

    #[inline]
    pub fn value_vaddr(&self) -> u64 {
        read_u64_le(self.payload, 24)
    }

    #[inline]
    pub fn quant_bits(&self) -> u16 {
        read_u16_le(self.payload, 32)
    }

    #[inline]
    pub fn kv_flags(&self) -> u16 {
        read_u16_le(self.payload, 34)
    }

    #[inline]
    pub fn byte_stride(&self) -> u32 {
        read_u32_le(self.payload, 36)
    }

    #[inline]
    pub fn payload_offset(&self) -> u32 {
        self.payload_offset
    }

    #[inline]
    pub fn payload_vaddr(&self) -> u64 {
        self.payload_vaddr
    }

    #[inline]
    pub fn record_flags(&self) -> u16 {
        self.flags
    }
}

/// Zero-copy view of a `RawBytes` record directly inside the sealed arena buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RawBytesRef<'a> {
    payload: &'a [u8],
    payload_offset: u32,
    payload_vaddr: u64,
    flags: u16,
}

impl<'a> RawBytesRef<'a> {
    #[inline]
    pub fn as_bytes(&self) -> &'a [u8] {
        self.payload
    }

    #[inline]
    pub fn payload_offset(&self) -> u32 {
        self.payload_offset
    }

    #[inline]
    pub fn payload_vaddr(&self) -> u64 {
        self.payload_vaddr
    }

    #[inline]
    pub fn record_flags(&self) -> u16 {
        self.flags
    }
}

/// Zero-copy typed record yielded by [`SealedArenaView::next_record`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ArenaRecordRef<'a> {
    DomNode(DomNodeRef<'a>),
    VulkanDrawCmd(VulkanDrawCmdRef<'a>),
    AudioPcmFrame(AudioPcmFrameRef<'a>),
    LlmKvDescriptor(LlmKvDescriptorRef<'a>),
    RawBytes(RawBytesRef<'a>),
}

impl<'a> ArenaRecordRef<'a> {
    pub fn kind(&self) -> ArenaRecordKind {
        match self {
            Self::DomNode(_) => ArenaRecordKind::DomNode,
            Self::VulkanDrawCmd(_) => ArenaRecordKind::VulkanDrawCmd,
            Self::AudioPcmFrame(_) => ArenaRecordKind::AudioPcmFrame,
            Self::LlmKvDescriptor(_) => ArenaRecordKind::LlmKvDescriptor,
            Self::RawBytes(_) => ArenaRecordKind::RawBytes,
        }
    }

    pub fn payload_offset(&self) -> u32 {
        match self {
            Self::DomNode(r) => r.payload_offset,
            Self::VulkanDrawCmd(r) => r.payload_offset,
            Self::AudioPcmFrame(r) => r.payload_offset,
            Self::LlmKvDescriptor(r) => r.payload_offset,
            Self::RawBytes(r) => r.payload_offset,
        }
    }

    pub fn payload_vaddr(&self) -> u64 {
        match self {
            Self::DomNode(r) => r.payload_vaddr,
            Self::VulkanDrawCmd(r) => r.payload_vaddr,
            Self::AudioPcmFrame(r) => r.payload_vaddr,
            Self::LlmKvDescriptor(r) => r.payload_vaddr,
            Self::RawBytes(r) => r.payload_vaddr,
        }
    }

    pub fn raw_payload(&self) -> &'a [u8] {
        match self {
            Self::DomNode(r) => r.payload,
            Self::VulkanDrawCmd(r) => r.payload,
            Self::AudioPcmFrame(r) => r.payload,
            Self::LlmKvDescriptor(r) => r.payload,
            Self::RawBytes(r) => r.payload,
        }
    }
}

// ---------------------------------------------------------------------------
// PkuArenaBuilder
// ---------------------------------------------------------------------------

/// Producer-side bump allocator over a bounded PKU-keyed backing buffer.
///
/// Records are written sequentially with strict alignment and bounds checking.
/// Calling [`PkuArenaBuilder::seal_read_only`] permanently freezes the arena
/// for the current generation, computes its IEEE 802.3 CRC32 integrity tag and
/// least-privilege read-only PKRU mask (`AD=0, WD=1`), and refuses any further
/// writes with [`ArenaError::AlreadySealed`].
pub struct PkuArenaBuilder {
    owner_pd: u32,
    pku_key: u8,
    generation: u64,
    base_vaddr: u64,
    state: ArenaState,
    buf: Vec<u8>,
    cursor: usize,
    record_count: u32,
    sealed_crc32: u32,
    active_readers: Cell<u32>,
}

impl PkuArenaBuilder {
    /// Creates a new mutable PKU-keyed arena with a zeroed backing buffer of `capacity` bytes.
    pub fn new(
        owner_pd: u32,
        pku_key: u8,
        generation: u64,
        base_vaddr: u64,
        capacity: usize,
    ) -> Result<Self, ArenaError> {
        let pku_key = validate_pku_key(pku_key)?;
        if generation == 0 {
            return Err(ArenaError::InvalidGeneration);
        }
        if base_vaddr == 0 || (base_vaddr % (RECORD_HEADER_ALIGN as u64)) != 0 {
            return Err(ArenaError::InvalidBaseAddress(base_vaddr));
        }
        if !(RECORD_HEADER_SIZE..=MAX_ARENA_CAPACITY).contains(&capacity) {
            return Err(ArenaError::InvalidCapacity(capacity));
        }

        Ok(Self {
            owner_pd,
            pku_key,
            generation,
            base_vaddr,
            state: ArenaState::Mutable,
            buf: vec![0u8; capacity],
            cursor: 0,
            record_count: 0,
            sealed_crc32: 0,
            active_readers: Cell::new(0),
        })
    }

    #[inline]
    pub fn owner_pd(&self) -> u32 {
        self.owner_pd
    }

    #[inline]
    pub fn pku_key(&self) -> u8 {
        self.pku_key
    }

    #[inline]
    pub fn generation(&self) -> u64 {
        self.generation
    }

    #[inline]
    pub fn base_vaddr(&self) -> u64 {
        self.base_vaddr
    }

    #[inline]
    pub fn state(&self) -> ArenaState {
        self.state
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        self.buf.len()
    }

    #[inline]
    pub fn used_bytes(&self) -> usize {
        self.cursor
    }

    #[inline]
    pub fn remaining_bytes(&self) -> usize {
        self.buf.len().saturating_sub(self.cursor)
    }

    #[inline]
    pub fn record_count(&self) -> u32 {
        self.record_count
    }

    #[inline]
    pub fn active_readers(&self) -> u32 {
        self.active_readers.get()
    }

    /// Returns the immutable sealed byte slice once the arena is sealed read-only.
    pub fn as_sealed_bytes(&self) -> Result<&[u8], ArenaError> {
        match self.state {
            ArenaState::SealedReadOnly => Ok(&self.buf[..self.cursor]),
            ArenaState::Mutable => Err(ArenaError::NotSealed),
            ArenaState::Revoked => Err(ArenaError::Revoked),
        }
    }

    fn ensure_mutable(&self) -> Result<(), ArenaError> {
        match self.state {
            ArenaState::Mutable => Ok(()),
            ArenaState::SealedReadOnly => Err(ArenaError::AlreadySealed),
            ArenaState::Revoked => Err(ArenaError::Revoked),
        }
    }

    /// Reserves aligned header + payload space, writes the 16-byte record header,
    /// invokes `fill_payload` to populate the payload bytes in-place, and commits
    /// the bump cursor atomically (no partial state on capacity/alignment failure).
    fn write_record_in_place<F>(
        &mut self,
        kind: ArenaRecordKind,
        align: usize,
        flags: u16,
        payload_len: usize,
        fill_payload: F,
    ) -> Result<RecordHandle, ArenaError>
    where
        F: FnOnce(&mut [u8]),
    {
        self.ensure_mutable()?;
        let align_log2 = align_to_log2(align)?;

        let header_offset = align_up(self.cursor, RECORD_HEADER_ALIGN).ok_or(
            ArenaError::OutOfCapacity {
                needed: usize::MAX,
                available: self.remaining_bytes(),
            },
        )?;
        let header_end = header_offset
            .checked_add(RECORD_HEADER_SIZE)
            .ok_or(ArenaError::OutOfCapacity {
                needed: usize::MAX,
                available: self.remaining_bytes(),
            })?;
        let payload_offset = align_up(header_end, align).ok_or(ArenaError::OutOfCapacity {
            needed: usize::MAX,
            available: self.remaining_bytes(),
        })?;
        let end_offset = payload_offset
            .checked_add(payload_len)
            .ok_or(ArenaError::OutOfCapacity {
                needed: usize::MAX,
                available: self.remaining_bytes(),
            })?;

        if end_offset > self.buf.len() {
            return Err(ArenaError::OutOfCapacity {
                needed: end_offset.saturating_sub(self.cursor),
                available: self.remaining_bytes(),
            });
        }

        let header_offset_u32 = u32::try_from(header_offset).map_err(|_| {
            ArenaError::OutOfCapacity {
                needed: end_offset.saturating_sub(self.cursor),
                available: self.remaining_bytes(),
            }
        })?;
        let payload_offset_u32 = u32::try_from(payload_offset).map_err(|_| {
            ArenaError::OutOfCapacity {
                needed: end_offset.saturating_sub(self.cursor),
                available: self.remaining_bytes(),
            }
        })?;
        let payload_len_u32 = u32::try_from(payload_len).map_err(|_| {
            ArenaError::OutOfCapacity {
                needed: end_offset.saturating_sub(self.cursor),
                available: self.remaining_bytes(),
            }
        })?;

        // Zero any alignment padding between previous cursor and payload start.
        for b in &mut self.buf[self.cursor..payload_offset] {
            *b = 0;
        }

        // Write 16-byte record header.
        let hdr = &mut self.buf[header_offset..header_offset + RECORD_HEADER_SIZE];
        hdr[0..4].copy_from_slice(&RECORD_MAGIC.to_le_bytes());
        hdr[4] = kind as u8;
        hdr[5] = align_log2;
        hdr[6..8].copy_from_slice(&flags.to_le_bytes());
        hdr[8..12].copy_from_slice(&payload_offset_u32.to_le_bytes());
        hdr[12..16].copy_from_slice(&payload_len_u32.to_le_bytes());

        // Populate payload bytes directly inside the arena buffer.
        fill_payload(&mut self.buf[payload_offset..end_offset]);

        let index = self.record_count;
        self.cursor = end_offset;
        self.record_count = self.record_count.saturating_add(1);

        Ok(RecordHandle {
            index,
            header_offset: header_offset_u32,
            payload_offset: payload_offset_u32,
            payload_len: payload_len_u32,
            payload_vaddr: self.base_vaddr.wrapping_add(payload_offset as u64),
            kind,
        })
    }

    /// Writes a typed record with an arbitrary payload slice and explicit alignment.
    pub fn write_record(
        &mut self,
        kind: ArenaRecordKind,
        align: usize,
        flags: u16,
        payload: &[u8],
    ) -> Result<RecordHandle, ArenaError> {
        self.write_record_in_place(kind, align, flags, payload.len(), |dst| {
            dst.copy_from_slice(payload);
        })
    }

    /// Writes an 8-byte aligned [`DomNodeRecord`] with inline UTF-8 text/attribute bytes.
    pub fn write_dom_node(
        &mut self,
        node: &DomNodeRecord,
        text: &[u8],
    ) -> Result<RecordHandle, ArenaError> {
        let total_len = DOM_NODE_FIXED_SIZE
            .checked_add(text.len())
            .ok_or(ArenaError::OutOfCapacity {
                needed: usize::MAX,
                available: self.remaining_bytes(),
            })?;
        self.write_record_in_place(ArenaRecordKind::DomNode, 8, 0, total_len, |dst| {
            dst[0..8].copy_from_slice(&node.node_id.to_le_bytes());
            dst[8..16].copy_from_slice(&node.parent_id.to_le_bytes());
            dst[16..20].copy_from_slice(&node.tag_id.to_le_bytes());
            dst[20..24].copy_from_slice(&node.flags.to_le_bytes());
            dst[24..28].copy_from_slice(&node.first_child_offset.to_le_bytes());
            dst[28..32].copy_from_slice(&node.next_sibling_offset.to_le_bytes());
            dst[DOM_NODE_FIXED_SIZE..].copy_from_slice(text);
        })
    }

    /// Writes an 8-byte aligned [`VulkanDrawCmdRecord`] with optional inline push constants.
    pub fn write_vulkan_draw_cmd(
        &mut self,
        cmd: &VulkanDrawCmdRecord,
        push_constants: &[u8],
    ) -> Result<RecordHandle, ArenaError> {
        let push_len_u32 = u32::try_from(push_constants.len()).map_err(|_| {
            ArenaError::OutOfCapacity {
                needed: push_constants.len(),
                available: self.remaining_bytes(),
            }
        })?;
        let total_len = VULKAN_DRAW_CMD_FIXED_SIZE
            .checked_add(push_constants.len())
            .ok_or(ArenaError::OutOfCapacity {
                needed: usize::MAX,
                available: self.remaining_bytes(),
            })?;
        self.write_record_in_place(ArenaRecordKind::VulkanDrawCmd, 8, 0, total_len, |dst| {
            dst[0..8].copy_from_slice(&cmd.pipeline_id.to_le_bytes());
            dst[8..12].copy_from_slice(&cmd.vertex_count.to_le_bytes());
            dst[12..16].copy_from_slice(&cmd.instance_count.to_le_bytes());
            dst[16..20].copy_from_slice(&cmd.first_vertex.to_le_bytes());
            dst[20..24].copy_from_slice(&cmd.first_instance.to_le_bytes());
            dst[24..28].copy_from_slice(&cmd.push_const_offset.to_le_bytes());
            dst[28..32].copy_from_slice(&push_len_u32.to_le_bytes());
            dst[VULKAN_DRAW_CMD_FIXED_SIZE..].copy_from_slice(push_constants);
        })
    }

    /// Writes an [`AudioPcmFrameRecord`] with inline PCM samples aligned to `align` (at least 8).
    pub fn write_audio_pcm_frame(
        &mut self,
        frame: &AudioPcmFrameRecord,
        samples: &[u8],
        align: usize,
    ) -> Result<RecordHandle, ArenaError> {
        if align < 8 {
            return Err(ArenaError::InvalidAlignment(align));
        }
        let total_len = AUDIO_PCM_FRAME_FIXED_SIZE
            .checked_add(samples.len())
            .ok_or(ArenaError::OutOfCapacity {
                needed: usize::MAX,
                available: self.remaining_bytes(),
            })?;
        self.write_record_in_place(ArenaRecordKind::AudioPcmFrame, align, 0, total_len, |dst| {
            dst[0..8].copy_from_slice(&frame.pts_ns.to_le_bytes());
            dst[8..12].copy_from_slice(&frame.sample_rate_hz.to_le_bytes());
            dst[12..14].copy_from_slice(&frame.channels.to_le_bytes());
            dst[14..16].copy_from_slice(&frame.bits_per_sample.to_le_bytes());
            dst[16..20].copy_from_slice(&frame.frame_count.to_le_bytes());
            dst[20..24].copy_from_slice(&frame.format_flags.to_le_bytes());
            dst[AUDIO_PCM_FRAME_FIXED_SIZE..].copy_from_slice(samples);
        })
    }

    /// Writes an 8-byte aligned [`LlmKvDescriptorRecord`].
    pub fn write_llm_kv_descriptor(
        &mut self,
        desc: &LlmKvDescriptorRecord,
    ) -> Result<RecordHandle, ArenaError> {
        self.write_record_in_place(
            ArenaRecordKind::LlmKvDescriptor,
            8,
            0,
            LLM_KV_DESCRIPTOR_FIXED_SIZE,
            |dst| {
                dst[0..4].copy_from_slice(&desc.layer_index.to_le_bytes());
                dst[4..8].copy_from_slice(&desc.head_count.to_le_bytes());
                dst[8..12].copy_from_slice(&desc.head_dim.to_le_bytes());
                dst[12..16].copy_from_slice(&desc.seq_len.to_le_bytes());
                dst[16..24].copy_from_slice(&desc.key_vaddr.to_le_bytes());
                dst[24..32].copy_from_slice(&desc.value_vaddr.to_le_bytes());
                dst[32..34].copy_from_slice(&desc.quant_bits.to_le_bytes());
                dst[34..36].copy_from_slice(&desc.kv_flags.to_le_bytes());
                dst[36..40].copy_from_slice(&desc.byte_stride.to_le_bytes());
            },
        )
    }

    /// Writes an arbitrarily aligned raw byte slice (`ArenaRecordKind::RawBytes`).
    pub fn write_raw_bytes(
        &mut self,
        align: usize,
        data: &[u8],
    ) -> Result<RecordHandle, ArenaError> {
        self.write_record(ArenaRecordKind::RawBytes, align, 0, data)
    }

    /// Permanently transitions the arena from [`ArenaState::Mutable`] to
    /// [`ArenaState::SealedReadOnly`], computes the IEEE 802.3 CRC32 integrity
    /// seal and the exact read-only `PKRU` bitmask (`AD=0, WD=1` for `pku_key`),
    /// and returns a [`SealedArenaHandle`].
    ///
    /// Any subsequent write or second seal attempt returns [`ArenaError::AlreadySealed`].
    pub fn seal_read_only(&mut self) -> Result<SealedArenaHandle, ArenaError> {
        self.ensure_mutable()?;
        let crc32 = crc32_ieee(&self.buf[..self.cursor]);
        let pkru = reader_pkru_mask(self.pku_key)?;
        self.sealed_crc32 = crc32;
        self.state = ArenaState::SealedReadOnly;

        Ok(SealedArenaHandle {
            owner_pd: self.owner_pd,
            pku_key: self.pku_key,
            generation: self.generation,
            base_vaddr: self.base_vaddr,
            used_bytes: self.cursor,
            capacity: self.buf.len(),
            record_count: self.record_count,
            crc32,
            reader_pkru_mask: pkru,
        })
    }

    fn validate_handle(&self, handle: &SealedArenaHandle) -> Result<(), ArenaError> {
        match self.state {
            ArenaState::Mutable => return Err(ArenaError::NotSealed),
            ArenaState::Revoked => return Err(ArenaError::Revoked),
            ArenaState::SealedReadOnly => {}
        }
        if handle.generation != self.generation {
            return Err(ArenaError::StaleGeneration {
                expected: self.generation,
                found: handle.generation,
            });
        }
        if handle.owner_pd != self.owner_pd
            || handle.pku_key != self.pku_key
            || handle.base_vaddr != self.base_vaddr
            || handle.used_bytes != self.cursor
            || handle.capacity != self.buf.len()
            || handle.record_count != self.record_count
        {
            return Err(ArenaError::HandleMismatch);
        }
        if !pkru_is_read_only(handle.reader_pkru_mask, handle.pku_key) {
            return Err(ArenaError::UnsafePkruMask(handle.reader_pkru_mask));
        }
        let actual_crc = crc32_ieee(&self.buf[..self.cursor]);
        if actual_crc != handle.crc32 || actual_crc != self.sealed_crc32 {
            return Err(ArenaError::CrcMismatch {
                expected: handle.crc32,
                actual: actual_crc,
            });
        }
        Ok(())
    }

    /// Opens a zero-copy, zero-deserialization [`SealedArenaView`] borrowing the
    /// sealed arena directly and incrementing `active_readers`. Dropping the
    /// view automatically releases its reader lease.
    pub fn open_view<'a>(
        &'a self,
        handle: &SealedArenaHandle,
    ) -> Result<SealedArenaView<'a>, ArenaError> {
        self.validate_handle(handle)?;
        let next_readers = self
            .active_readers
            .get()
            .checked_add(1)
            .ok_or(ArenaError::TooManyReaders)?;
        self.active_readers.set(next_readers);

        Ok(SealedArenaView {
            buf: &self.buf[..self.cursor],
            handle: *handle,
            cursor: 0,
            records_read: 0,
            bytes_copied: 0,
            lease_counter: Some(&self.active_readers),
        })
    }

    /// Acquires a non-borrowing cross-PD IPC reader lease on this sealed arena.
    /// The arena cannot be reclaimed until all IPC leases are released or the
    /// arena generation is explicitly revoked via [`PkuArenaBuilder::revoke`].
    pub fn acquire_ipc_lease(
        &self,
        reader_pd: u32,
        handle: &SealedArenaHandle,
    ) -> Result<ReaderLease, ArenaError> {
        self.validate_handle(handle)?;
        let next_readers = self
            .active_readers
            .get()
            .checked_add(1)
            .ok_or(ArenaError::TooManyReaders)?;
        self.active_readers.set(next_readers);
        Ok(ReaderLease {
            reader_pd,
            generation: self.generation,
        })
    }

    /// Releases a previously acquired cross-PD [`ReaderLease`].
    pub fn release_ipc_lease(&self, lease: ReaderLease) -> Result<(), ArenaError> {
        if lease.generation != self.generation {
            return Err(ArenaError::StaleGeneration {
                expected: self.generation,
                found: lease.generation,
            });
        }
        let cur = self.active_readers.get();
        if cur == 0 {
            return Err(ArenaError::InvalidLease);
        }
        self.active_readers.set(cur - 1);
        Ok(())
    }

    /// Returns `true` iff the arena backing memory can be safely reclaimed or reused.
    ///
    /// A sealed arena with `active_readers > 0` CANNOT be reclaimed unless its
    /// generation has been revoked.
    #[inline]
    pub fn can_reclaim(&self) -> bool {
        match self.state {
            ArenaState::Mutable => true,
            ArenaState::SealedReadOnly => self.active_readers.get() == 0,
            ArenaState::Revoked => true,
        }
    }

    /// Explicitly revokes the current generation (corresponding to revoking the
    /// hardware PKU key across reader PDs), blocking any new readers and
    /// allowing safe reclamation.
    pub fn revoke(&mut self) -> Result<(), ArenaError> {
        if self.state == ArenaState::Revoked {
            return Err(ArenaError::Revoked);
        }
        self.state = ArenaState::Revoked;
        Ok(())
    }

    /// Reclaims and scrubs the arena backing buffer for the next generation.
    ///
    /// Refuses with [`ArenaError::ReadersStillActive`] if the arena is still
    /// [`ArenaState::SealedReadOnly`] with `active_readers > 0`. On success,
    /// zeroes all previously used bytes, advances `generation` by 1, resets
    /// `active_readers` to 0, and transitions back to [`ArenaState::Mutable`].
    pub fn reclaim_for_next_generation(&mut self) -> Result<u64, ArenaError> {
        if !self.can_reclaim() {
            return Err(ArenaError::ReadersStillActive(self.active_readers.get()));
        }
        let next_gen = self
            .generation
            .checked_add(1)
            .ok_or(ArenaError::GenerationOverflow)?;
        for b in &mut self.buf[..self.cursor] {
            *b = 0;
        }
        self.generation = next_gen;
        self.cursor = 0;
        self.record_count = 0;
        self.sealed_crc32 = 0;
        self.active_readers.set(0);
        self.state = ArenaState::Mutable;
        Ok(next_gen)
    }
}

// ---------------------------------------------------------------------------
// SealedArenaView (zero-copy, zero-deserialization cursor)
// ---------------------------------------------------------------------------

/// Zero-copy, zero-deserialization reader cursor over a PKU-sealed arena.
///
/// Every record read returns typed references directly borrowing the sealed
/// backing slice (`bytes_copied() == 0`). When created via
/// [`PkuArenaBuilder::open_view`], dropping the view automatically decrements
/// the arena's `active_readers` lease counter.
pub struct SealedArenaView<'a> {
    buf: &'a [u8],
    handle: SealedArenaHandle,
    cursor: usize,
    records_read: u32,
    bytes_copied: usize,
    lease_counter: Option<&'a Cell<u32>>,
}

impl<'a> SealedArenaView<'a> {
    /// Opens a standalone zero-copy view over a raw sealed byte slice (e.g., mapped
    /// directly in a consumer PD's shared address space) after verifying PKRU
    /// read-only mask, bounds, and IEEE 802.3 CRC32 integrity.
    pub fn from_buffer(buf: &'a [u8], handle: &SealedArenaHandle) -> Result<Self, ArenaError> {
        let _ = validate_pku_key(handle.pku_key)?;
        if handle.generation == 0 {
            return Err(ArenaError::InvalidGeneration);
        }
        if handle.base_vaddr == 0 || (handle.base_vaddr % (RECORD_HEADER_ALIGN as u64)) != 0 {
            return Err(ArenaError::InvalidBaseAddress(handle.base_vaddr));
        }
        if !pkru_is_read_only(handle.reader_pkru_mask, handle.pku_key) {
            return Err(ArenaError::UnsafePkruMask(handle.reader_pkru_mask));
        }
        if handle.used_bytes > buf.len() || handle.used_bytes > handle.capacity {
            return Err(ArenaError::CorruptRecordBounds);
        }
        let sealed = &buf[..handle.used_bytes];
        let actual_crc = crc32_ieee(sealed);
        if actual_crc != handle.crc32 {
            return Err(ArenaError::CrcMismatch {
                expected: handle.crc32,
                actual: actual_crc,
            });
        }

        Ok(Self {
            buf: sealed,
            handle: *handle,
            cursor: 0,
            records_read: 0,
            bytes_copied: 0,
            lease_counter: None,
        })
    }

    /// Total bytes copied by this view — structurally guaranteed to remain `0`.
    #[inline]
    pub fn bytes_copied(&self) -> usize {
        self.bytes_copied
    }

    #[inline]
    pub fn handle(&self) -> &SealedArenaHandle {
        &self.handle
    }

    #[inline]
    pub fn records_read(&self) -> u32 {
        self.records_read
    }

    #[inline]
    pub fn remaining_records(&self) -> u32 {
        self.handle.record_count.saturating_sub(self.records_read)
    }

    /// Rewinds the cursor back to the first record without copying any bytes.
    #[inline]
    pub fn reset(&mut self) {
        self.cursor = 0;
        self.records_read = 0;
    }

    /// Re-verifies the IEEE 802.3 CRC32 integrity of the sealed buffer on demand.
    pub fn verify_integrity(&self) -> Result<(), ArenaError> {
        let actual = crc32_ieee(self.buf);
        if actual != self.handle.crc32 {
            Err(ArenaError::CrcMismatch {
                expected: self.handle.crc32,
                actual,
            })
        } else {
            Ok(())
        }
    }

    /// Advances the cursor and returns the next typed zero-copy record directly
    /// borrowing the sealed arena memory.
    pub fn next_record(&mut self) -> Result<Option<ArenaRecordRef<'a>>, ArenaError> {
        if self.records_read >= self.handle.record_count {
            return Ok(None);
        }

        let header_offset =
            align_up(self.cursor, RECORD_HEADER_ALIGN).ok_or(ArenaError::CorruptRecordBounds)?;
        let header_end = header_offset
            .checked_add(RECORD_HEADER_SIZE)
            .ok_or(ArenaError::CorruptRecordBounds)?;
        if header_end > self.buf.len() {
            return Err(ArenaError::CorruptRecordBounds);
        }

        let hdr = &self.buf[header_offset..header_end];
        let magic = read_u32_le(hdr, 0);
        if magic != RECORD_MAGIC {
            return Err(ArenaError::CorruptRecordMagic(magic));
        }
        let kind = ArenaRecordKind::from_u8(hdr[4])?;
        let align_log2 = hdr[5];
        if align_log2 > 12 {
            return Err(ArenaError::CorruptRecordAlignment);
        }
        let align = 1usize << (align_log2 as usize);
        let flags = read_u16_le(hdr, 6);
        let payload_offset_u32 = read_u32_le(hdr, 8);
        let payload_len_u32 = read_u32_le(hdr, 12);

        let payload_offset = payload_offset_u32 as usize;
        let payload_len = payload_len_u32 as usize;

        let expected_payload_offset =
            align_up(header_end, align).ok_or(ArenaError::CorruptRecordBounds)?;
        if payload_offset != expected_payload_offset || (payload_offset % align) != 0 {
            return Err(ArenaError::CorruptRecordAlignment);
        }

        let payload_end = payload_offset
            .checked_add(payload_len)
            .ok_or(ArenaError::CorruptRecordBounds)?;
        if payload_end > self.buf.len() {
            return Err(ArenaError::CorruptRecordBounds);
        }

        let payload = &self.buf[payload_offset..payload_end];
        let payload_vaddr = self
            .handle
            .base_vaddr
            .wrapping_add(payload_offset as u64);

        let record = match kind {
            ArenaRecordKind::DomNode => {
                if payload.len() < DOM_NODE_FIXED_SIZE {
                    return Err(ArenaError::TruncatedPayload {
                        kind,
                        expected_min: DOM_NODE_FIXED_SIZE,
                        actual: payload.len(),
                    });
                }
                ArenaRecordRef::DomNode(DomNodeRef {
                    payload,
                    payload_offset: payload_offset_u32,
                    payload_vaddr,
                    flags,
                })
            }
            ArenaRecordKind::VulkanDrawCmd => {
                if payload.len() < VULKAN_DRAW_CMD_FIXED_SIZE {
                    return Err(ArenaError::TruncatedPayload {
                        kind,
                        expected_min: VULKAN_DRAW_CMD_FIXED_SIZE,
                        actual: payload.len(),
                    });
                }
                let expected_push_len = read_u32_le(payload, 28) as usize;
                if VULKAN_DRAW_CMD_FIXED_SIZE.saturating_add(expected_push_len) != payload.len() {
                    return Err(ArenaError::CorruptRecordBounds);
                }
                ArenaRecordRef::VulkanDrawCmd(VulkanDrawCmdRef {
                    payload,
                    payload_offset: payload_offset_u32,
                    payload_vaddr,
                    flags,
                })
            }
            ArenaRecordKind::AudioPcmFrame => {
                if payload.len() < AUDIO_PCM_FRAME_FIXED_SIZE {
                    return Err(ArenaError::TruncatedPayload {
                        kind,
                        expected_min: AUDIO_PCM_FRAME_FIXED_SIZE,
                        actual: payload.len(),
                    });
                }
                ArenaRecordRef::AudioPcmFrame(AudioPcmFrameRef {
                    payload,
                    payload_offset: payload_offset_u32,
                    payload_vaddr,
                    flags,
                })
            }
            ArenaRecordKind::LlmKvDescriptor => {
                if payload.len() < LLM_KV_DESCRIPTOR_FIXED_SIZE {
                    return Err(ArenaError::TruncatedPayload {
                        kind,
                        expected_min: LLM_KV_DESCRIPTOR_FIXED_SIZE,
                        actual: payload.len(),
                    });
                }
                ArenaRecordRef::LlmKvDescriptor(LlmKvDescriptorRef {
                    payload,
                    payload_offset: payload_offset_u32,
                    payload_vaddr,
                    flags,
                })
            }
            ArenaRecordKind::RawBytes => ArenaRecordRef::RawBytes(RawBytesRef {
                payload,
                payload_offset: payload_offset_u32,
                payload_vaddr,
                flags,
            }),
        };

        self.cursor = payload_end;
        self.records_read += 1;
        Ok(Some(record))
    }

    /// Explicitly releases this view (equivalent to `drop(self)`).
    #[inline]
    pub fn release(self) {
        drop(self);
    }
}

impl<'a> Drop for SealedArenaView<'a> {
    fn drop(&mut self) {
        if let Some(counter) = self.lease_counter {
            counter.set(counter.get().saturating_sub(1));
        }
    }
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    const BASE_VADDR: u64 = 0x0000_4000_0000_0000;

    #[test]
    fn crc32_ieee_802_3_standard_vector() {
        assert_eq!(crc32_ieee(b"123456789"), 0xCBF4_3926);
        assert_eq!(crc32_ieee(b""), 0x0000_0000);
        assert_ne!(crc32_ieee(b"SexOS PKU"), crc32_ieee(b"SexOS pku"));
    }

    #[test]
    fn pkru_reader_mask_is_strictly_read_only_for_all_valid_keys() {
        for key in MIN_PKU_KEY..=MAX_PKU_KEY {
            let mask = reader_pkru_mask(key).expect("valid PKU key");
            assert!(pkru_is_read_only(mask, key), "key {} must be read-only", key);
            assert!(pkru_allows_read(mask, key), "key {} must allow read", key);
            assert!(!pkru_allows_write(mask, key), "key {} must NEVER allow write", key);

            // Every other key 0..=15 must have AD=1, WD=1 (no read, no write).
            for other in 0u8..=MAX_PKU_KEY {
                if other != key {
                    assert!(
                        !pkru_allows_read(mask, other),
                        "key {} mask leaked read to key {}",
                        key,
                        other
                    );
                    assert!(
                        !pkru_allows_write(mask, other),
                        "key {} mask leaked write to key {}",
                        key,
                        other
                    );
                }
            }
        }
        assert_eq!(reader_pkru_mask(0), Err(ArenaError::InvalidPkuKey(0)));
        assert_eq!(reader_pkru_mask(16), Err(ArenaError::InvalidPkuKey(16)));
    }

    #[test]
    fn pkru_apply_reader_mask_clears_write_even_if_base_had_rw() {
        // Start with owner RW for key 5 and key 3.
        let base = owner_rw_pkru_mask(5).unwrap() & owner_rw_pkru_mask(3).unwrap();
        assert!(pkru_allows_write(base, 5));
        assert!(pkru_allows_write(base, 3));

        // Applying reader mask for key 5 must force key 5 to AD=0, WD=1 without touching key 3.
        let merged = apply_reader_pkru(base, 5).unwrap();
        assert!(pkru_is_read_only(merged, 5));
        assert!(!pkru_allows_write(merged, 5));
        assert!(pkru_allows_write(merged, 3));

        // Revoked mask denies everything.
        let rev = revoked_pkru_mask();
        for k in 0..=MAX_PKU_KEY {
            assert!(!pkru_allows_read(rev, k));
            assert!(!pkru_allows_write(rev, k));
        }
    }

    #[test]
    fn builder_validation_rejects_invalid_params() {
        assert_eq!(
            PkuArenaBuilder::new(1, 0, 1, BASE_VADDR, 1024).err(),
            Some(ArenaError::InvalidPkuKey(0))
        );
        assert_eq!(
            PkuArenaBuilder::new(1, 16, 1, BASE_VADDR, 1024).err(),
            Some(ArenaError::InvalidPkuKey(16))
        );
        assert_eq!(
            PkuArenaBuilder::new(1, 3, 0, BASE_VADDR, 1024).err(),
            Some(ArenaError::InvalidGeneration)
        );
        assert_eq!(
            PkuArenaBuilder::new(1, 3, 1, 0, 1024).err(),
            Some(ArenaError::InvalidBaseAddress(0))
        );
        assert_eq!(
            PkuArenaBuilder::new(1, 3, 1, BASE_VADDR + 4, 1024).err(),
            Some(ArenaError::InvalidBaseAddress(BASE_VADDR + 4))
        );
        assert_eq!(
            PkuArenaBuilder::new(1, 3, 1, BASE_VADDR, 8).err(),
            Some(ArenaError::InvalidCapacity(8))
        );
    }

    #[test]
    fn bump_allocation_and_strict_alignment() {
        let mut arena = PkuArenaBuilder::new(42, 7, 1, BASE_VADDR, 16384).unwrap();
        let aligns = [1usize, 8, 16, 64, 256, 4096];

        for (i, &align) in aligns.iter().enumerate() {
            let data = [0xA0u8 + (i as u8); 5];
            let rec = arena.write_raw_bytes(align, &data).unwrap();
            assert_eq!(rec.index, i as u32);
            assert_eq!(rec.header_offset as usize % RECORD_HEADER_ALIGN, 0);
            assert_eq!(rec.payload_offset as usize % align, 0);
            assert_eq!(rec.payload_len, 5);
            assert_eq!(rec.payload_vaddr, BASE_VADDR + rec.payload_offset as u64);
        }

        let handle = arena.seal_read_only().unwrap();
        let mut view = arena.open_view(&handle).unwrap();
        assert_eq!(view.bytes_copied(), 0);
        for (i, &align) in aligns.iter().enumerate() {
            let r = view.next_record().unwrap().unwrap();
            assert_eq!(r.payload_offset() as usize % align, 0);
            match r {
                ArenaRecordRef::RawBytes(raw) => {
                    assert_eq!(raw.as_bytes(), &[0xA0u8 + (i as u8); 5]);
                }
                _ => panic!("expected RawBytes"),
            }
        }
        assert_eq!(view.next_record().unwrap(), None);
        assert_eq!(view.bytes_copied(), 0);
    }

    #[test]
    fn invalid_alignment_rejected() {
        let mut arena = PkuArenaBuilder::new(1, 2, 1, BASE_VADDR, 4096).unwrap();
        assert_eq!(
            arena.write_raw_bytes(0, b"abc"),
            Err(ArenaError::InvalidAlignment(0))
        );
        assert_eq!(
            arena.write_raw_bytes(3, b"abc"),
            Err(ArenaError::InvalidAlignment(3))
        );
        assert_eq!(
            arena.write_raw_bytes(24, b"abc"),
            Err(ArenaError::InvalidAlignment(24))
        );
        assert_eq!(
            arena.write_raw_bytes(8192, b"abc"),
            Err(ArenaError::InvalidAlignment(8192))
        );
        assert_eq!(arena.used_bytes(), 0);
        assert_eq!(arena.record_count(), 0);
    }

    #[test]
    fn capacity_bounds_enforced_without_partial_write() {
        let mut arena = PkuArenaBuilder::new(1, 4, 1, BASE_VADDR, 64).unwrap();
        let first = arena.write_raw_bytes(8, &[1, 2, 3, 4]).unwrap();
        assert_eq!(first.payload_offset, 16);
        let used_before = arena.used_bytes();
        let count_before = arena.record_count();

        // Trying to write 48 bytes exceeds remaining 44 bytes.
        let err = arena.write_raw_bytes(8, &[0xFF; 48]).unwrap_err();
        assert!(matches!(err, ArenaError::OutOfCapacity { .. }));
        assert_eq!(arena.used_bytes(), used_before);
        assert_eq!(arena.record_count(), count_before);

        // Arena can still be sealed cleanly with the first record intact.
        let handle = arena.seal_read_only().unwrap();
        let mut view = arena.open_view(&handle).unwrap();
        match view.next_record().unwrap().unwrap() {
            ArenaRecordRef::RawBytes(r) => assert_eq!(r.as_bytes(), &[1, 2, 3, 4]),
            _ => panic!("expected RawBytes"),
        }
        assert_eq!(view.next_record().unwrap(), None);
    }

    #[test]
    fn post_seal_mutation_refused() {
        let mut arena = PkuArenaBuilder::new(7, 9, 1, BASE_VADDR, 4096).unwrap();
        arena.write_raw_bytes(8, b"immutable").unwrap();
        let _handle = arena.seal_read_only().unwrap();
        assert_eq!(arena.state(), ArenaState::SealedReadOnly);

        let dom = DomNodeRecord {
            node_id: 1,
            parent_id: 0,
            tag_id: 10,
            flags: 0,
            first_child_offset: 0,
            next_sibling_offset: 0,
        };
        let draw = VulkanDrawCmdRecord {
            pipeline_id: 1,
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
            push_const_offset: 0,
        };
        let pcm = AudioPcmFrameRecord {
            pts_ns: 1000,
            sample_rate_hz: 48_000,
            channels: 2,
            bits_per_sample: 16,
            frame_count: 4,
            format_flags: 0,
        };
        let kv = LlmKvDescriptorRecord {
            layer_index: 0,
            head_count: 32,
            head_dim: 128,
            seq_len: 512,
            key_vaddr: BASE_VADDR + 0x1000,
            value_vaddr: BASE_VADDR + 0x2000,
            quant_bits: 8,
            kv_flags: 0,
            byte_stride: 4096,
        };

        assert_eq!(arena.write_dom_node(&dom, b"x"), Err(ArenaError::AlreadySealed));
        assert_eq!(
            arena.write_vulkan_draw_cmd(&draw, b""),
            Err(ArenaError::AlreadySealed)
        );
        assert_eq!(
            arena.write_audio_pcm_frame(&pcm, &[0; 16], 16),
            Err(ArenaError::AlreadySealed)
        );
        assert_eq!(
            arena.write_llm_kv_descriptor(&kv),
            Err(ArenaError::AlreadySealed)
        );
        assert_eq!(
            arena.write_raw_bytes(8, b"more"),
            Err(ArenaError::AlreadySealed)
        );
        assert_eq!(arena.seal_read_only(), Err(ArenaError::AlreadySealed));
    }

    #[test]
    fn zero_copy_dom_node_read() {
        let mut arena = PkuArenaBuilder::new(10, 3, 1, BASE_VADDR, 4096).unwrap();
        let child_rec = arena
            .write_dom_node(
                &DomNodeRecord {
                    node_id: 2,
                    parent_id: 1,
                    tag_id: 42,
                    flags: 0x03,
                    first_child_offset: 0,
                    next_sibling_offset: 0,
                },
                b"Hello SexOS DOM",
            )
            .unwrap();
        let root_rec = arena
            .write_dom_node(
                &DomNodeRecord {
                    node_id: 1,
                    parent_id: 0,
                    tag_id: 1,
                    flags: 0x01,
                    first_child_offset: child_rec.payload_offset,
                    next_sibling_offset: 0,
                },
                b"<html>",
            )
            .unwrap();

        let handle = arena.seal_read_only().unwrap();
        let backing = arena.as_sealed_bytes().unwrap();
        let backing_start = backing.as_ptr() as usize;
        let backing_end = backing_start + backing.len();

        let mut view = arena.open_view(&handle).unwrap();
        assert_eq!(view.bytes_copied(), 0);

        let r0 = view.next_record().unwrap().unwrap();
        match r0 {
            ArenaRecordRef::DomNode(n) => {
                assert_eq!(n.node_id(), 2);
                assert_eq!(n.parent_id(), 1);
                assert_eq!(n.tag_id(), 42);
                assert_eq!(n.node_flags(), 0x03);
                assert_eq!(n.text_str().unwrap(), "Hello SexOS DOM");
                assert_eq!(n.payload_vaddr(), child_rec.payload_vaddr);
                // Verify pointer points directly into the sealed backing buffer (true zero-copy).
                let ptr = n.text_bytes().as_ptr() as usize;
                assert!(ptr >= backing_start && ptr < backing_end);
            }
            _ => panic!("expected DomNode"),
        }

        let r1 = view.next_record().unwrap().unwrap();
        match r1 {
            ArenaRecordRef::DomNode(n) => {
                assert_eq!(n.node_id(), 1);
                assert_eq!(n.first_child_offset(), child_rec.payload_offset);
                assert_eq!(n.text_str().unwrap(), "<html>");
                assert_eq!(n.payload_vaddr(), root_rec.payload_vaddr);
            }
            _ => panic!("expected DomNode"),
        }

        assert_eq!(view.next_record().unwrap(), None);
        assert_eq!(view.bytes_copied(), 0);
    }

    #[test]
    fn zero_copy_vulkan_draw_cmd_read() {
        let mut arena = PkuArenaBuilder::new(20, 6, 1, BASE_VADDR, 4096).unwrap();
        let push = [0x11u8, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88];
        let rec = arena
            .write_vulkan_draw_cmd(
                &VulkanDrawCmdRecord {
                    pipeline_id: 0xDEAD_BEEF_CAFE_0001,
                    vertex_count: 3600,
                    instance_count: 4,
                    first_vertex: 12,
                    first_instance: 0,
                    push_const_offset: 16,
                },
                &push,
            )
            .unwrap();

        let handle = arena.seal_read_only().unwrap();
        let mut view = arena.open_view(&handle).unwrap();
        match view.next_record().unwrap().unwrap() {
            ArenaRecordRef::VulkanDrawCmd(cmd) => {
                assert_eq!(cmd.pipeline_id(), 0xDEAD_BEEF_CAFE_0001);
                assert_eq!(cmd.vertex_count(), 3600);
                assert_eq!(cmd.instance_count(), 4);
                assert_eq!(cmd.first_vertex(), 12);
                assert_eq!(cmd.first_instance(), 0);
                assert_eq!(cmd.push_const_offset(), 16);
                assert_eq!(cmd.push_const_len(), 8);
                assert_eq!(cmd.push_constants(), &push);
                assert_eq!(cmd.payload_vaddr(), rec.payload_vaddr);
            }
            _ => panic!("expected VulkanDrawCmd"),
        }
        assert_eq!(view.bytes_copied(), 0);
    }

    #[test]
    fn zero_copy_audio_pcm_frame_read() {
        let mut arena = PkuArenaBuilder::new(30, 11, 1, BASE_VADDR, 4096).unwrap();
        let samples = [0x00u8, 0x7F, 0x00, 0x80, 0x34, 0x12, 0x78, 0x56];
        let rec = arena
            .write_audio_pcm_frame(
                &AudioPcmFrameRecord {
                    pts_ns: 987_654_321,
                    sample_rate_hz: 48_000,
                    channels: 2,
                    bits_per_sample: 16,
                    frame_count: 2,
                    format_flags: 0x01,
                },
                &samples,
                64,
            )
            .unwrap();
        assert_eq!(rec.payload_offset as usize % 64, 0);

        let handle = arena.seal_read_only().unwrap();
        let mut view = arena.open_view(&handle).unwrap();
        match view.next_record().unwrap().unwrap() {
            ArenaRecordRef::AudioPcmFrame(f) => {
                assert_eq!(f.pts_ns(), 987_654_321);
                assert_eq!(f.sample_rate_hz(), 48_000);
                assert_eq!(f.channels(), 2);
                assert_eq!(f.bits_per_sample(), 16);
                assert_eq!(f.frame_count(), 2);
                assert_eq!(f.format_flags(), 0x01);
                assert_eq!(f.samples_bytes(), &samples);
            }
            _ => panic!("expected AudioPcmFrame"),
        }
        assert_eq!(view.bytes_copied(), 0);
    }

    #[test]
    fn zero_copy_llm_kv_descriptor_read() {
        let mut arena = PkuArenaBuilder::new(40, 14, 1, BASE_VADDR, 4096).unwrap();
        for layer in 0u32..4 {
            arena
                .write_llm_kv_descriptor(&LlmKvDescriptorRecord {
                    layer_index: layer,
                    head_count: 32,
                    head_dim: 128,
                    seq_len: 2048,
                    key_vaddr: BASE_VADDR + 0x0010_0000 + (layer as u64) * 0x1_0000,
                    value_vaddr: BASE_VADDR + 0x0020_0000 + (layer as u64) * 0x1_0000,
                    quant_bits: 4,
                    kv_flags: 0x0002,
                    byte_stride: 16_384,
                })
                .unwrap();
        }

        let handle = arena.seal_read_only().unwrap();
        let mut view = arena.open_view(&handle).unwrap();
        for layer in 0u32..4 {
            match view.next_record().unwrap().unwrap() {
                ArenaRecordRef::LlmKvDescriptor(kv) => {
                    assert_eq!(kv.layer_index(), layer);
                    assert_eq!(kv.head_count(), 32);
                    assert_eq!(kv.head_dim(), 128);
                    assert_eq!(kv.seq_len(), 2048);
                    assert_eq!(
                        kv.key_vaddr(),
                        BASE_VADDR + 0x0010_0000 + (layer as u64) * 0x1_0000
                    );
                    assert_eq!(
                        kv.value_vaddr(),
                        BASE_VADDR + 0x0020_0000 + (layer as u64) * 0x1_0000
                    );
                    assert_eq!(kv.quant_bits(), 4);
                    assert_eq!(kv.kv_flags(), 0x0002);
                    assert_eq!(kv.byte_stride(), 16_384);
                }
                _ => panic!("expected LlmKvDescriptor"),
            }
        }
        assert_eq!(view.next_record().unwrap(), None);
        assert_eq!(view.bytes_copied(), 0);
    }

    #[test]
    fn mixed_record_stream_and_cursor_reset() {
        let mut arena = PkuArenaBuilder::new(5, 2, 1, BASE_VADDR, 4096).unwrap();
        arena
            .write_dom_node(
                &DomNodeRecord {
                    node_id: 1,
                    parent_id: 0,
                    tag_id: 2,
                    flags: 0,
                    first_child_offset: 0,
                    next_sibling_offset: 0,
                },
                b"div",
            )
            .unwrap();
        arena
            .write_vulkan_draw_cmd(
                &VulkanDrawCmdRecord {
                    pipeline_id: 7,
                    vertex_count: 6,
                    instance_count: 1,
                    first_vertex: 0,
                    first_instance: 0,
                    push_const_offset: 0,
                },
                b"",
            )
            .unwrap();
        arena
            .write_audio_pcm_frame(
                &AudioPcmFrameRecord {
                    pts_ns: 42,
                    sample_rate_hz: 44_100,
                    channels: 1,
                    bits_per_sample: 16,
                    frame_count: 1,
                    format_flags: 0,
                },
                &[1, 2],
                8,
            )
            .unwrap();
        arena
            .write_llm_kv_descriptor(&LlmKvDescriptorRecord {
                layer_index: 9,
                head_count: 8,
                head_dim: 64,
                seq_len: 128,
                key_vaddr: BASE_VADDR + 0x100,
                value_vaddr: BASE_VADDR + 0x200,
                quant_bits: 16,
                kv_flags: 0,
                byte_stride: 1024,
            })
            .unwrap();
        arena.write_raw_bytes(16, b"tail").unwrap();

        let handle = arena.seal_read_only().unwrap();
        let mut view = arena.open_view(&handle).unwrap();
        let expected = [
            ArenaRecordKind::DomNode,
            ArenaRecordKind::VulkanDrawCmd,
            ArenaRecordKind::AudioPcmFrame,
            ArenaRecordKind::LlmKvDescriptor,
            ArenaRecordKind::RawBytes,
        ];

        for pass in 0..2 {
            assert_eq!(view.remaining_records(), 5);
            for &exp in &expected {
                let rec = view.next_record().unwrap().unwrap();
                assert_eq!(rec.kind(), exp);
            }
            assert_eq!(view.remaining_records(), 0);
            assert_eq!(view.next_record().unwrap(), None);
            assert_eq!(view.bytes_copied(), 0);
            if pass == 0 {
                view.reset();
            }
        }
    }

    #[test]
    fn crc32_tamper_detection_on_payload_bitflip() {
        let mut arena = PkuArenaBuilder::new(1, 5, 1, BASE_VADDR, 1024).unwrap();
        arena.write_raw_bytes(8, b"integrity-protected payload").unwrap();
        let handle = arena.seal_read_only().unwrap();

        let mut tampered = arena.as_sealed_bytes().unwrap().to_vec();
        let last = tampered.len() - 1;
        tampered[last] ^= 0x01; // Flip a single bit in payload.

        let err = SealedArenaView::from_buffer(&tampered, &handle).err();
        assert!(matches!(err, Some(ArenaError::CrcMismatch { .. })));
    }

    #[test]
    fn crc32_tamper_detection_on_header_bitflip() {
        let mut arena = PkuArenaBuilder::new(1, 5, 1, BASE_VADDR, 1024).unwrap();
        arena.write_raw_bytes(8, b"header-protected").unwrap();
        let handle = arena.seal_read_only().unwrap();

        let mut tampered = arena.as_sealed_bytes().unwrap().to_vec();
        tampered[4] ^= 0x01; // Flip bit in record kind byte of header.

        let err = SealedArenaView::from_buffer(&tampered, &handle).err();
        assert!(matches!(err, Some(ArenaError::CrcMismatch { .. })));
    }

    #[test]
    fn unsafe_pkru_mask_rejected_by_view() {
        let mut arena = PkuArenaBuilder::new(1, 8, 1, BASE_VADDR, 1024).unwrap();
        arena.write_raw_bytes(8, b"readonly").unwrap();
        let handle = arena.seal_read_only().unwrap();

        // Forge a handle whose PKRU mask grants write access (AD=0, WD=0) for key 8.
        let mut forged_rw = handle;
        forged_rw.reader_pkru_mask = owner_rw_pkru_mask(8).unwrap();
        assert_eq!(
            arena.open_view(&forged_rw).err(),
            Some(ArenaError::UnsafePkruMask(forged_rw.reader_pkru_mask))
        );
        assert_eq!(
            SealedArenaView::from_buffer(arena.as_sealed_bytes().unwrap(), &forged_rw).err(),
            Some(ArenaError::UnsafePkruMask(forged_rw.reader_pkru_mask))
        );

        // Forge a handle whose PKRU mask denies even reads (AD=1, WD=1).
        let mut forged_denied = handle;
        forged_denied.reader_pkru_mask = revoked_pkru_mask();
        assert_eq!(
            arena.open_view(&forged_denied).err(),
            Some(ArenaError::UnsafePkruMask(forged_denied.reader_pkru_mask))
        );
    }

    #[test]
    fn open_view_refused_before_seal() {
        let arena = PkuArenaBuilder::new(1, 2, 1, BASE_VADDR, 1024).unwrap();
        let dummy = SealedArenaHandle {
            owner_pd: 1,
            pku_key: 2,
            generation: 1,
            base_vaddr: BASE_VADDR,
            used_bytes: 0,
            capacity: 1024,
            record_count: 0,
            crc32: 0,
            reader_pkru_mask: reader_pkru_mask(2).unwrap(),
        };
        assert_eq!(arena.open_view(&dummy).err(), Some(ArenaError::NotSealed));
        assert_eq!(arena.as_sealed_bytes(), Err(ArenaError::NotSealed));
    }

    #[test]
    fn stale_generation_refused_after_reclaim() {
        let mut arena = PkuArenaBuilder::new(1, 6, 1, BASE_VADDR, 1024).unwrap();
        arena.write_raw_bytes(8, b"gen1").unwrap();
        let gen1_handle = arena.seal_read_only().unwrap();

        // Reclaim to generation 2 and seal fresh data.
        let gen2 = arena.reclaim_for_next_generation().unwrap();
        assert_eq!(gen2, 2);
        arena.write_raw_bytes(8, b"gen2").unwrap();
        let gen2_handle = arena.seal_read_only().unwrap();

        // Old generation 1 handle must be rejected.
        assert_eq!(
            arena.open_view(&gen1_handle).err(),
            Some(ArenaError::StaleGeneration {
                expected: 2,
                found: 1,
            })
        );

        // New generation 2 handle works cleanly.
        let mut view = arena.open_view(&gen2_handle).unwrap();
        match view.next_record().unwrap().unwrap() {
            ArenaRecordRef::RawBytes(r) => assert_eq!(r.as_bytes(), b"gen2"),
            _ => panic!("expected RawBytes"),
        }
    }

    #[test]
    fn reader_lease_blocks_reclaim_until_released() {
        let mut arena = PkuArenaBuilder::new(1, 10, 1, BASE_VADDR, 1024).unwrap();
        arena.write_raw_bytes(8, b"shared").unwrap();
        let handle = arena.seal_read_only().unwrap();

        // Part A: scoped SealedArenaView RAII leases.
        {
            let v1 = arena.open_view(&handle).unwrap();
            assert_eq!(arena.active_readers(), 1);
            assert!(!arena.can_reclaim());

            let v2 = arena.open_view(&handle).unwrap();
            assert_eq!(arena.active_readers(), 2);
            assert!(!arena.can_reclaim());

            v1.release();
            assert_eq!(arena.active_readers(), 1);
            assert!(!arena.can_reclaim());

            drop(v2);
            assert_eq!(arena.active_readers(), 0);
            assert!(arena.can_reclaim());
        }

        // Part B: cross-PD IPC leases blocking reclaim_for_next_generation at runtime.
        let lease_a = arena.acquire_ipc_lease(101, &handle).unwrap();
        let lease_b = arena.acquire_ipc_lease(102, &handle).unwrap();
        assert_eq!(arena.active_readers(), 2);
        assert_eq!(
            arena.reclaim_for_next_generation(),
            Err(ArenaError::ReadersStillActive(2))
        );

        arena.release_ipc_lease(lease_a).unwrap();
        assert_eq!(
            arena.reclaim_for_next_generation(),
            Err(ArenaError::ReadersStillActive(1))
        );

        arena.release_ipc_lease(lease_b).unwrap();
        assert_eq!(arena.active_readers(), 0);
        assert_eq!(arena.reclaim_for_next_generation(), Ok(2));
    }

    #[test]
    fn revocation_allows_reclaim_and_blocks_new_readers() {
        let mut arena = PkuArenaBuilder::new(1, 12, 1, BASE_VADDR, 1024).unwrap();
        arena.write_raw_bytes(8, b"secret-frame").unwrap();
        let handle = arena.seal_read_only().unwrap();

        let _stalled_reader = arena.acquire_ipc_lease(200, &handle).unwrap();
        assert!(!arena.can_reclaim());
        assert_eq!(
            arena.reclaim_for_next_generation(),
            Err(ArenaError::ReadersStillActive(1))
        );

        // Revoking the arena generation allows reclamation even with a stalled reader.
        arena.revoke().unwrap();
        assert_eq!(arena.state(), ArenaState::Revoked);
        assert_eq!(arena.open_view(&handle).err(), Some(ArenaError::Revoked));
        assert!(arena.can_reclaim());

        let new_gen = arena.reclaim_for_next_generation().unwrap();
        assert_eq!(new_gen, 2);
        assert_eq!(arena.state(), ArenaState::Mutable);
        assert_eq!(arena.active_readers(), 0);
        assert_eq!(arena.used_bytes(), 0);
    }

    #[test]
    fn empty_arena_seal_and_view() {
        let mut arena = PkuArenaBuilder::new(3, 15, 1, BASE_VADDR, 256).unwrap();
        let handle = arena.seal_read_only().unwrap();
        assert_eq!(handle.used_bytes, 0);
        assert_eq!(handle.record_count, 0);
        assert_eq!(handle.crc32, 0);
        assert!(pkru_is_read_only(handle.reader_pkru_mask, 15));

        let mut view = arena.open_view(&handle).unwrap();
        assert_eq!(view.remaining_records(), 0);
        assert_eq!(view.next_record().unwrap(), None);
        assert_eq!(view.bytes_copied(), 0);
        assert_eq!(view.verify_integrity(), Ok(()));
    }

    #[test]
    fn handle_mismatch_detection() {
        let mut arena = PkuArenaBuilder::new(9, 4, 1, BASE_VADDR, 1024).unwrap();
        arena.write_raw_bytes(8, b"abc").unwrap();
        let handle = arena.seal_read_only().unwrap();

        let mut bad_pd = handle;
        bad_pd.owner_pd = 999;
        assert_eq!(arena.open_view(&bad_pd).err(), Some(ArenaError::HandleMismatch));

        let mut bad_key = handle;
        bad_key.pku_key = 5;
        assert_eq!(arena.open_view(&bad_key).err(), Some(ArenaError::HandleMismatch));

        let mut bad_vaddr = handle;
        bad_vaddr.base_vaddr = BASE_VADDR + 0x1000;
        assert_eq!(
            arena.open_view(&bad_vaddr).err(),
            Some(ArenaError::HandleMismatch)
        );

        let mut bad_count = handle;
        bad_count.record_count = 99;
        assert_eq!(
            arena.open_view(&bad_count).err(),
            Some(ArenaError::HandleMismatch)
        );
    }
}
