// SPDX-License-Identifier: GPL-3.0-only
//! Pure `#![no_std]` (`core`-only), `#![forbid(unsafe_code)]`, zero-copy
//! `SXP9` NIC-to-PKU DMA fast path for `sexnet`.
//!
//! Combines three SexOS non-POSIX primitives in one bounded module:
//! 1. **IOMMU-Lent 4 KiB-Aligned RX/TX DMA Rings (`SYS_DMA = 90`):**
//!    Tracks up to [`MAX_LOANS`] (`64`) concurrent DMA loans within the
//!    [`DMA_WINDOW_BYTES`] (`128 MiB`) per-service device window, enforcing
//!    4 KiB page alignment, clean teardown via `OP_RETURN`/`OP_RETURN_CLIENT`,
//!    and permanent quarantine if an IOMMU flush returns [`DMA_ERR_UNCERTAIN`].
//! 2. **In-Place 8-Byte-Aligned `SXP9` Validation + PKU Ownership Flip:**
//!    Validates `SXP9` (`0x3950_5853`) 32-byte `FrameHeader` and 16-byte
//!    `OpHeader` chains directly inside NIC DMA buffers (`0` payload copies),
//!    then computes hardware `PKRU` permissions (`WD0 == 1` always preserved)
//!    to flip buffer ownership to the target protection domain.
//! 3. **Per-Core Generation-Tagged Capability Cache & O(1) Membrane Revocation:**
//!    Direct-mapped per-core capability caches bound to a bounded-depth
//!    [`MembraneRegistry`] (`MAX_MEMBRANE_DEPTH = 8`) so revoking a root or
//!    intermediate membrane invalidates all derived capabilities across all
//!    cores in strict `O(1)` time.

#![forbid(unsafe_code)]

use core::fmt;

// ============================================================================
// SYS_DMA = 90 Constants & Contracts (matching crates/sex-pdx/src/dma_lend.rs)
// ============================================================================

/// Syscall number for IOMMU page lending (`sex_pdx::dma_lend::SYS_DMA`).
pub const SYS_DMA: u64 = 90;

/// `SYS_DMA` operation: query IOMMU active state, domain, faults, pages lent.
pub const DMA_OP_INFO: u64 = 0;
/// `SYS_DMA` operation: lend service region pages to service's devices.
pub const DMA_OP_LEND: u64 = 1;
/// `SYS_DMA` operation: return a device-lent DMA address and flush IOMMU.
pub const DMA_OP_RETURN: u64 = 2;
/// `SYS_DMA` operation: lend a waiting client's offered heap pages.
pub const DMA_OP_LEND_CLIENT: u64 = 3;
/// `SYS_DMA` operation: return a client-lent DMA address.
pub const DMA_OP_RETURN_CLIENT: u64 = 4;
/// `SYS_DMA` operation: client offers heap pages for direct DMA.
pub const DMA_OP_OFFER: u64 = 5;

/// Device may read from the lent memory (TX path).
pub const DEVICE_READ: u64 = 1;
/// Device may write into the lent memory (RX path).
pub const DEVICE_WRITE: u64 = 2;

/// Kernel error code: capability or permission denied.
pub const DMA_ERR_DENIED: u64 = u64::MAX;
/// Kernel error code: no active IOMMU translates this service's devices.
pub const DMA_ERR_NO_IOMMU: u64 = u64::MAX - 1;
/// Kernel error code: service loan table (`MAX_LOANS`) or 128 MiB window full.
pub const DMA_ERR_EXHAUSTED: u64 = u64::MAX - 2;
/// Kernel error code: IOMMU flush unconfirmed; device address must NEVER be reused.
pub const DMA_ERR_UNCERTAIN: u64 = u64::MAX - 3;

/// Maximum simultaneous IOMMU loans per service (`sex_pdx::dma_lend::MAX_LOANS`).
pub const MAX_LOANS: usize = 64;

/// Maximum per-service IOMMU device-address window (`128 MiB`).
pub const DMA_WINDOW_BYTES: u64 = 128 * 1024 * 1024;

/// Standard 4 KiB DMA page size in bytes.
pub const DMA_PAGE_SIZE: usize = 4096;

/// Bitmask for 4 KiB DMA page-alignment checks.
pub const DMA_PAGE_MASK: u64 = (DMA_PAGE_SIZE as u64) - 1;

// ============================================================================
// SXP9 Wire Constants & Headers (matching apps/kaleidoscope/src/x9_bridge.rs)
// ============================================================================

/// Little-endian magic `"SXP9"` (`0x3950_5853`).
pub const SXP_MAGIC: u32 = 0x3950_5853;

/// Current `SXP9` protocol major version.
pub const SXP_VERSION: u8 = 1;

/// Fixed byte length of [`FrameHeader`].
pub const FRAME_HEADER_LEN: usize = 32;

/// Fixed byte length of [`OpHeader`].
pub const OP_HEADER_LEN: usize = 16;

/// Maximum pipelined operations permitted inside a single compound `SXP9` frame.
pub const MAX_COMPOUND_OPS: u16 = 32;

/// `SXP9` frame flag bits.
pub mod sxp_flags {
    pub const COMPOUND: u8 = 0x01;
    pub const RESPONSE: u8 = 0x02;
    pub const PKU_HANDOFF: u8 = 0x04;
    pub const STREAM_PUSH: u8 = 0x08;
    pub const ENCRYPTED: u8 = 0x10;
    pub const COMPRESSED: u8 = 0x20;
}

/// Core `SXP9` operation codes.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Opcode {
    Attach = 0x01,
    Walk = 0x02,
    Mount = 0x03,
    Read = 0x04,
    Write = 0x05,
    StreamSub = 0x06,
    StreamData = 0x07,
    CapGrant = 0x08,
    HashFetch = 0x09,
    HashChunk = 0x0A,
    Clunk = 0x0B,
    Stat = 0x0C,
    HashPut = 0x0D,
    Error = 0xFF,
}

impl Opcode {
    /// Decode a wire opcode byte into a known [`Opcode`].
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0x01 => Some(Self::Attach),
            0x02 => Some(Self::Walk),
            0x03 => Some(Self::Mount),
            0x04 => Some(Self::Read),
            0x05 => Some(Self::Write),
            0x06 => Some(Self::StreamSub),
            0x07 => Some(Self::StreamData),
            0x08 => Some(Self::CapGrant),
            0x09 => Some(Self::HashFetch),
            0x0A => Some(Self::HashChunk),
            0x0B => Some(Self::Clunk),
            0x0C => Some(Self::Stat),
            0x0D => Some(Self::HashPut),
            0xFF => Some(Self::Error),
            _ => None,
        }
    }
}

/// 32-byte, 8-byte aligned `SXP9` frame header.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FrameHeader {
    pub magic: u32,
    pub version: u8,
    pub flags: u8,
    pub op_count: u16,
    pub payload_len: u32,
    pub pku_domain: u32,
    pub session_id: u64,
    pub seq: u64,
}

const _: () = assert!(core::mem::size_of::<FrameHeader>() == FRAME_HEADER_LEN);
const _: () = assert!(core::mem::align_of::<FrameHeader>() == 8);

impl FrameHeader {
    /// Decode and validate the fixed 32-byte `SXP9` frame header from `src`.
    pub fn read_from(src: &[u8]) -> Result<Self, FastPathError> {
        if src.len() < FRAME_HEADER_LEN {
            return Err(FastPathError::TruncatedFrame);
        }
        let magic = u32::from_le_bytes([src[0], src[1], src[2], src[3]]);
        if magic != SXP_MAGIC {
            return Err(FastPathError::BadMagic(magic));
        }
        let version = src[4];
        if version != SXP_VERSION {
            return Err(FastPathError::UnsupportedVersion(version));
        }
        let flags = src[5];
        let op_count = u16::from_le_bytes([src[6], src[7]]);
        if op_count == 0 || op_count > MAX_COMPOUND_OPS {
            return Err(FastPathError::InvalidOpCount(op_count));
        }
        let payload_len = u32::from_le_bytes([src[8], src[9], src[10], src[11]]);
        let pku_domain = u32::from_le_bytes([src[12], src[13], src[14], src[15]]);
        let session_id = u64::from_le_bytes([
            src[16], src[17], src[18], src[19], src[20], src[21], src[22], src[23],
        ]);
        let seq = u64::from_le_bytes([
            src[24], src[25], src[26], src[27], src[28], src[29], src[30], src[31],
        ]);
        Ok(Self {
            magic,
            version,
            flags,
            op_count,
            payload_len,
            pku_domain,
            session_id,
            seq,
        })
    }

    /// Encode this `FrameHeader` into the first 32 bytes of `dst`.
    pub fn write_to(&self, dst: &mut [u8]) -> Result<(), FastPathError> {
        if dst.len() < FRAME_HEADER_LEN {
            return Err(FastPathError::TruncatedFrame);
        }
        dst[0..4].copy_from_slice(&self.magic.to_le_bytes());
        dst[4] = self.version;
        dst[5] = self.flags;
        dst[6..8].copy_from_slice(&self.op_count.to_le_bytes());
        dst[8..12].copy_from_slice(&self.payload_len.to_le_bytes());
        dst[12..16].copy_from_slice(&self.pku_domain.to_le_bytes());
        dst[16..24].copy_from_slice(&self.session_id.to_le_bytes());
        dst[24..32].copy_from_slice(&self.seq.to_le_bytes());
        Ok(())
    }
}

/// 16-byte, 4-byte aligned operation header inside a compound `SXP9` frame.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OpHeader {
    pub opcode: u8,
    pub op_flags: u8,
    pub status: u16,
    pub fid: u32,
    pub body_len: u32,
    pub reserved: u32,
}

const _: () = assert!(core::mem::size_of::<OpHeader>() == OP_HEADER_LEN);
const _: () = assert!(core::mem::align_of::<OpHeader>() == 4);

impl OpHeader {
    /// Decode and validate a 16-byte `SXP9` operation header from `src`.
    pub fn read_from(src: &[u8]) -> Result<Self, FastPathError> {
        if src.len() < OP_HEADER_LEN {
            return Err(FastPathError::TruncatedOpHeader);
        }
        let opcode = src[0];
        if Opcode::from_u8(opcode).is_none() {
            return Err(FastPathError::UnknownOpcode(opcode));
        }
        Ok(Self {
            opcode,
            op_flags: src[1],
            status: u16::from_le_bytes([src[2], src[3]]),
            fid: u32::from_le_bytes([src[4], src[5], src[6], src[7]]),
            body_len: u32::from_le_bytes([src[8], src[9], src[10], src[11]]),
            reserved: u32::from_le_bytes([src[12], src[13], src[14], src[15]]),
        })
    }

    /// Encode this `OpHeader` into the first 16 bytes of `dst`.
    pub fn write_to(&self, dst: &mut [u8]) -> Result<(), FastPathError> {
        if dst.len() < OP_HEADER_LEN {
            return Err(FastPathError::TruncatedOpHeader);
        }
        dst[0] = self.opcode;
        dst[1] = self.op_flags;
        dst[2..4].copy_from_slice(&self.status.to_le_bytes());
        dst[4..8].copy_from_slice(&self.fid.to_le_bytes());
        dst[8..12].copy_from_slice(&self.body_len.to_le_bytes());
        dst[12..16].copy_from_slice(&self.reserved.to_le_bytes());
        Ok(())
    }
}

/// Round `len` up to the next 8-byte alignment boundary.
#[inline]
pub const fn align8(len: usize) -> Option<usize> {
    match len.checked_add(7) {
        Some(v) => Some(v & !7),
        None => None,
    }
}

// ============================================================================
// PKU Protection Keys & Ownership Constants
// ============================================================================

/// Total hardware protection keys in x86_64 MPK (`0..=15`).
pub const MAX_PKU_KEYS: usize = 16;

/// Protection key `0` is permanently reserved for the kernel / shared RO.
pub const KERNEL_SHARED_RO_KEY: u8 = 0;

/// PKRU Access Disable bit (`AD`).
pub const PKRU_AD_BIT: u32 = 0b01;
/// PKRU Write Disable bit (`WD`).
pub const PKRU_WD_BIT: u32 = 0b10;

/// Per-key 2-bit PKRU value: read + write (`AD=0, WD=0`).
pub const PKRU_READ_WRITE: u32 = 0b00;
/// Per-key 2-bit PKRU value: read-only (`AD=0, WD=1`).
pub const PKRU_READ_ONLY: u32 = PKRU_WD_BIT;
/// Per-key 2-bit PKRU value: access + write denied (`AD=1, WD=1`).
pub const PKRU_NO_ACCESS: u32 = PKRU_AD_BIT | PKRU_WD_BIT;
/// Full 32-bit PKRU mask denying every key.
pub const PKRU_ALL_DENIED: u32 = 0xFFFF_FFFF;

// ============================================================================
// Capability Membrane & Per-Core Generation-Tagged Cache Constants
// ============================================================================

/// Maximum depth of a derived sub-membrane (`0` = root, up to `8`).
pub const MAX_MEMBRANE_DEPTH: u8 = 8;

/// Fixed capacity of membranes tracked in [`MembraneRegistry`].
pub const MAX_MEMBRANES: usize = 128;

/// Maximum logical cores supported by [`PerCoreCapCache`].
pub const MAX_CORES: usize = 64;

/// Default direct-mapped cache slots per core (power of 2).
pub const DEFAULT_CORE_CACHE_SLOTS: usize = 64;

/// Initial generation assigned to newly issued cache capabilities.
pub const INITIAL_CAP_GENERATION: u32 = 1;

/// Permanently retired generation preventing ABA wrap-around.
pub const RETIRED_CAP_GENERATION: u32 = u32::MAX;

/// Capability rights bitmask constants.
pub mod cap_rights {
    pub const NONE: u64 = 0;
    pub const READ: u64 = 1 << 0;
    pub const WRITE: u64 = 1 << 1;
    pub const EXEC: u64 = 1 << 2;
    pub const GRANT: u64 = 1 << 3;
    pub const DMA_RX: u64 = 1 << 4;
    pub const DMA_TX: u64 = 1 << 5;
    pub const REVOKE: u64 = 1 << 6;
    pub const ALL: u64 = READ | WRITE | EXEC | GRANT | DMA_RX | DMA_TX | REVOKE;
}

// ============================================================================
// Unified Errors
// ============================================================================

/// Errors returned by the `sexnet` NIC-to-PKU DMA `SXP9` fast path.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FastPathError {
    // DMA / IOMMU errors
    NoIommu,
    DmaDenied,
    LoanBudgetExhausted,
    DmaWindowExhausted,
    UncertainFlush,
    DmaSyscallFailed(u64),
    UnalignedDmaOffsetOrSize,
    InvalidDescriptorIndex,
    InvalidDescriptorState,
    DuplicateDeviceAddress,
    ZeroDeviceAddress,
    DescriptorBufferTooSmall,

    // Wire / SXP9 errors
    UnalignedDmaBuffer,
    TruncatedFrame,
    TruncatedOpHeader,
    BadMagic(u32),
    UnsupportedVersion(u8),
    InvalidOpCount(u16),
    UnknownOpcode(u8),
    PayloadLengthOverflow,
    TrailingPayloadBytes,
    SessionMismatch { expected: u64, got: u64 },

    // PKU errors
    ReservedPkuKeyZero,
    PkuKeyOutOfRange,
    PkuDomainMismatch { expected: u32, got: u32 },

    // Capability / Membrane errors
    MembraneTableFull,
    UnknownMembrane,
    MembraneRevoked,
    MembraneDepthExceeded,
    RightsEscalation,
    InvalidCoreId,
    InvalidCacheGeneration,
    CapCacheMiss,
    CapGenerationMismatch,
    CapExpired,
    InsufficientRights,
}

impl fmt::Display for FastPathError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

// ============================================================================
// 4 KiB-Aligned DMA Buffer & SYS_DMA = 90 Loan Tracking
// ============================================================================

/// Compile-time 4 KiB-aligned DMA buffer backing for zero-copy NIC I/O.
#[repr(C, align(4096))]
#[derive(Clone, Copy)]
pub struct PageAlignedDmaBuf<const N: usize> {
    pub bytes: [u8; N],
}

impl<const N: usize> PageAlignedDmaBuf<N> {
    /// Construct a zero-initialized 4 KiB-aligned DMA buffer.
    pub const fn zeroed() -> Self {
        Self { bytes: [0u8; N] }
    }

    /// Borrow the full underlying byte slice.
    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        &self.bytes
    }

    /// Borrow a mutable byte slice for NIC / test fixture writes.
    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        &mut self.bytes
    }

    /// Returns `true` if the backing pointer is aligned to 4 KiB (`4096` B).
    #[inline]
    pub fn is_page_aligned(&self) -> bool {
        (self.bytes.as_ptr() as usize) & (DMA_PAGE_SIZE - 1) == 0
    }
}

/// Kernel `SYS_DMA = 90` `OP_INFO` reply.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct DmaInfo {
    pub active: bool,
    pub domain: u64,
    pub faults: u64,
    pub pages_lent: u64,
}

/// Kernel `SYS_DMA = 90` `OP_LEND` / `OP_LEND_CLIENT` reply.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DmaLoanReply {
    pub device_address: u64,
    pub pages: u64,
}

/// Abstract `SYS_DMA = 90` transport so the ring tracker operates identically
/// against the live SexOS kernel (`sex_pdx::dma_lend`) and host test doubles.
pub trait DmaLendTransport {
    fn info(&self) -> DmaInfo;
    fn lend(
        &mut self,
        slot: u64,
        offset: u64,
        bytes: u64,
        access: u64,
    ) -> Result<DmaLoanReply, u64>;
    fn give_back(&mut self, device_address: u64) -> Result<u64, u64>;
    fn lend_client(
        &mut self,
        slot: u64,
        client_pd: u32,
        va: u64,
        bytes: u64,
    ) -> Result<DmaLoanReply, u64>;
    fn give_back_client(&mut self, slot: u64, device_address: u64) -> Result<u64, u64>;
}

/// Live SexOS `SYS_DMA = 90` bridge wired directly to `sex_pdx::dma_lend`.
#[cfg(target_os = "none")]
#[derive(Debug, Default, Clone, Copy)]
pub struct SexPdxDmaBridge;

#[cfg(target_os = "none")]
impl DmaLendTransport for SexPdxDmaBridge {
    fn info(&self) -> DmaInfo {
        let i = sex_pdx::dma_lend::info();
        DmaInfo {
            active: i.active,
            domain: i.domain,
            faults: i.faults,
            pages_lent: i.pages_lent,
        }
    }

    fn lend(
        &mut self,
        slot: u64,
        offset: u64,
        bytes: u64,
        access: u64,
    ) -> Result<DmaLoanReply, u64> {
        sex_pdx::dma_lend::lend(slot, offset, bytes, access).map(|l| DmaLoanReply {
            device_address: l.device_address,
            pages: l.pages,
        })
    }

    fn give_back(&mut self, device_address: u64) -> Result<u64, u64> {
        sex_pdx::dma_lend::give_back(device_address)
    }

    fn lend_client(
        &mut self,
        slot: u64,
        client_pd: u32,
        va: u64,
        bytes: u64,
    ) -> Result<DmaLoanReply, u64> {
        sex_pdx::dma_lend::lend_client(slot, client_pd, va, bytes).map(|l| DmaLoanReply {
            device_address: l.device_address,
            pages: l.pages,
        })
    }

    fn give_back_client(&mut self, slot: u64, device_address: u64) -> Result<u64, u64> {
        sex_pdx::dma_lend::give_back_client(slot, device_address)
    }
}

fn map_dma_errno(err: u64) -> FastPathError {
    match err {
        DMA_ERR_DENIED => FastPathError::DmaDenied,
        DMA_ERR_NO_IOMMU => FastPathError::NoIommu,
        DMA_ERR_EXHAUSTED => FastPathError::LoanBudgetExhausted,
        DMA_ERR_UNCERTAIN => FastPathError::UncertainFlush,
        other => FastPathError::DmaSyscallFailed(other),
    }
}

/// Direction of an IOMMU-lent DMA ring descriptor.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RingDirection {
    Rx = 0,
    Tx = 1,
}

/// Lifecycle state of a single DMA ring descriptor / IOMMU loan.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DescriptorState {
    Free = 0,
    LentToDevice = 1,
    PkuGranted = 2,
    /// IOMMU flush returned `UNCERTAIN`; device address must NEVER be reused.
    RetiredUncertain = 3,
}

/// 64-byte cache-line-aligned RX/TX IOMMU DMA ring descriptor.
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DmaRingDescriptor {
    pub device_address: u64,
    pub region_slot: u64,
    pub region_offset: u64,
    pub client_va: u64,
    pub seq: u64,
    pub byte_len: u32,
    pub pages: u32,
    pub pku_domain: u32,
    pub client_pd: u32,
    pub generation: u32,
    pub access_flags: u8,
    pub state: u8,
    pub direction: u8,
    pub is_client_loan: u8,
}

const _: () = assert!(core::mem::size_of::<DmaRingDescriptor>() == 64);
const _: () = assert!(core::mem::align_of::<DmaRingDescriptor>() == 64);

impl DmaRingDescriptor {
    /// Empty descriptor slot.
    pub const fn empty() -> Self {
        Self {
            device_address: 0,
            region_slot: 0,
            region_offset: 0,
            client_va: 0,
            seq: 0,
            byte_len: 0,
            pages: 0,
            pku_domain: 0,
            client_pd: 0,
            generation: 1,
            access_flags: 0,
            state: DescriptorState::Free as u8,
            direction: RingDirection::Rx as u8,
            is_client_loan: 0,
        }
    }

    /// Decode descriptor lifecycle state.
    #[inline]
    pub const fn descriptor_state(&self) -> DescriptorState {
        match self.state {
            0 => DescriptorState::Free,
            1 => DescriptorState::LentToDevice,
            2 => DescriptorState::PkuGranted,
            _ => DescriptorState::RetiredUncertain,
        }
    }

    /// Decode ring direction.
    #[inline]
    pub const fn ring_direction(&self) -> RingDirection {
        if self.direction == RingDirection::Tx as u8 {
            RingDirection::Tx
        } else {
            RingDirection::Rx
        }
    }
}

/// Pure integer telemetry counters for the `sexnet` NIC-to-PKU DMA fast path.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DmaFastTelemetry {
    pub loans_issued: u64,
    pub loans_returned: u64,
    pub loans_quarantined: u64,
    pub loans_rejected_budget: u64,
    pub rx_frames_validated: u64,
    pub rx_frames_rejected: u64,
    pub tx_frames_prepared: u64,
    pub pku_flips_granted: u64,
    pub bytes_zero_copied: u64,
    pub cap_cache_hits: u64,
    pub cap_cache_misses: u64,
    pub membrane_revocations: u64,
}

/// Bounded `MAX_LOANS = 64` IOMMU DMA ring & loan tracker (`SYS_DMA = 90`).
pub struct IommuDmaRing {
    slots: [DmaRingDescriptor; MAX_LOANS],
    active_loans: usize,
    quarantined_loans: usize,
    lent_bytes: u64,
    next_seq: u64,
}

impl IommuDmaRing {
    /// Construct an empty `MAX_LOANS`-slot IOMMU DMA ring tracker.
    pub const fn new() -> Self {
        Self {
            slots: [DmaRingDescriptor::empty(); MAX_LOANS],
            active_loans: 0,
            quarantined_loans: 0,
            lent_bytes: 0,
            next_seq: 1,
        }
    }

    /// Number of currently live (non-free, non-quarantined) loans.
    #[inline]
    pub const fn active_loans(&self) -> usize {
        self.active_loans
    }

    /// Number of permanently quarantined loans (`UNCERTAIN` IOMMU flushes).
    #[inline]
    pub const fn quarantined_loans(&self) -> usize {
        self.quarantined_loans
    }

    /// Total occupied loan budget (`active + quarantined`, capped at [`MAX_LOANS`]).
    #[inline]
    pub const fn occupied_budget(&self) -> usize {
        self.active_loans + self.quarantined_loans
    }

    /// Total lent bytes currently mapped in the 128 MiB IOMMU window.
    #[inline]
    pub const fn lent_bytes(&self) -> u64 {
        self.lent_bytes
    }

    /// Read descriptor at `idx`.
    pub fn descriptor(&self, idx: usize) -> Result<&DmaRingDescriptor, FastPathError> {
        self.slots
            .get(idx)
            .ok_or(FastPathError::InvalidDescriptorIndex)
    }

    fn validate_page_aligned_range(offset: u64, bytes: u64) -> Result<(), FastPathError> {
        if bytes == 0 || (offset & DMA_PAGE_MASK) != 0 || (bytes & DMA_PAGE_MASK) != 0 {
            return Err(FastPathError::UnalignedDmaOffsetOrSize);
        }
        Ok(())
    }

    fn find_free_slot(&self) -> Result<usize, FastPathError> {
        if self.occupied_budget() >= MAX_LOANS {
            return Err(FastPathError::LoanBudgetExhausted);
        }
        for (idx, desc) in self.slots.iter().enumerate() {
            if desc.descriptor_state() == DescriptorState::Free {
                return Ok(idx);
            }
        }
        Err(FastPathError::LoanBudgetExhausted)
    }

    fn ensure_unique_device_addr(&self, dev_addr: u64, pages: u64) -> Result<(), FastPathError> {
        if dev_addr == 0 || (dev_addr & DMA_PAGE_MASK) != 0 {
            return Err(FastPathError::ZeroDeviceAddress);
        }
        let new_bytes = pages
            .checked_mul(DMA_PAGE_SIZE as u64)
            .ok_or(FastPathError::DmaWindowExhausted)?;
        let new_end = dev_addr
            .checked_add(new_bytes)
            .ok_or(FastPathError::DmaWindowExhausted)?;

        for desc in &self.slots {
            if desc.descriptor_state() == DescriptorState::Free {
                continue;
            }
            let existing_bytes = (desc.pages as u64).saturating_mul(DMA_PAGE_SIZE as u64);
            let existing_end = desc.device_address.saturating_add(existing_bytes);
            if dev_addr < existing_end && new_end > desc.device_address {
                return Err(FastPathError::DuplicateDeviceAddress);
            }
        }
        Ok(())
    }

    fn check_window_budget(&self, bytes: u64) -> Result<(), FastPathError> {
        let next_total = self
            .lent_bytes
            .checked_add(bytes)
            .ok_or(FastPathError::DmaWindowExhausted)?;
        if next_total > DMA_WINDOW_BYTES {
            return Err(FastPathError::DmaWindowExhausted);
        }
        Ok(())
    }

    fn record_loan(
        &mut self,
        idx: usize,
        reply: DmaLoanReply,
        region_slot: u64,
        region_offset: u64,
        client_va: u64,
        bytes: u64,
        access_flags: u32,
        client_pd: u32,
        direction: RingDirection,
        is_client_loan: bool,
    ) -> Result<usize, FastPathError> {
        if reply.pages == 0 || reply.pages > (u32::MAX as u64) {
            return Err(FastPathError::DmaWindowExhausted);
        }
        self.ensure_unique_device_addr(reply.device_address, reply.pages)?;

        let seq = self.next_seq;
        self.next_seq = self.next_seq.saturating_add(1);
        let next_gen = self.slots[idx].generation.wrapping_add(1).max(1);
        self.slots[idx] = DmaRingDescriptor {
            device_address: reply.device_address,
            region_slot,
            region_offset,
            client_va,
            seq,
            byte_len: bytes as u32,
            pages: reply.pages as u32,
            pku_domain: 0,
            client_pd,
            generation: next_gen,
            access_flags: access_flags as u8,
            state: DescriptorState::LentToDevice as u8,
            direction: direction as u8,
            is_client_loan: if is_client_loan { 1 } else { 0 },
        };
        self.active_loans += 1;
        self.lent_bytes += bytes;
        Ok(idx)
    }

    /// Lend 4 KiB-aligned RX/TX DMA pages via `SYS_DMA = 90` (`OP_LEND`).
    pub fn lend_region_pages<T: DmaLendTransport>(
        &mut self,
        transport: &mut T,
        region_slot: u64,
        offset: u64,
        bytes: u64,
        direction: RingDirection,
        telemetry: &mut DmaFastTelemetry,
    ) -> Result<usize, FastPathError> {
        Self::validate_page_aligned_range(offset, bytes)?;
        if bytes > u32::MAX as u64 {
            return Err(FastPathError::DmaWindowExhausted);
        }
        let info = transport.info();
        if !info.active {
            return Err(FastPathError::NoIommu);
        }
        if let Err(e) = self.check_window_budget(bytes) {
            telemetry.loans_rejected_budget += 1;
            return Err(e);
        }
        let idx = match self.find_free_slot() {
            Ok(i) => i,
            Err(e) => {
                telemetry.loans_rejected_budget += 1;
                return Err(e);
            }
        };

        let access = match direction {
            RingDirection::Rx => DEVICE_WRITE,
            RingDirection::Tx => DEVICE_READ,
        };
        let reply = transport
            .lend(region_slot, offset, bytes, access)
            .map_err(|e| {
                let mapped = map_dma_errno(e);
                if mapped == FastPathError::LoanBudgetExhausted {
                    telemetry.loans_rejected_budget += 1;
                }
                mapped
            })?;

        let slot = self.record_loan(
            idx,
            reply,
            region_slot,
            offset,
            0,
            bytes,
            access as u32,
            0,
            direction,
            false,
        )?;
        telemetry.loans_issued += 1;
        Ok(slot)
    }

    /// Lend a waiting client's 4 KiB-aligned heap pages via `SYS_DMA = 90` (`OP_LEND_CLIENT`).
    pub fn lend_client_pages<T: DmaLendTransport>(
        &mut self,
        transport: &mut T,
        region_slot: u64,
        client_pd: u32,
        client_va: u64,
        bytes: u64,
        telemetry: &mut DmaFastTelemetry,
    ) -> Result<usize, FastPathError> {
        Self::validate_page_aligned_range(client_va, bytes)?;
        if bytes > u32::MAX as u64 {
            return Err(FastPathError::DmaWindowExhausted);
        }
        let info = transport.info();
        if !info.active {
            return Err(FastPathError::NoIommu);
        }
        if let Err(e) = self.check_window_budget(bytes) {
            telemetry.loans_rejected_budget += 1;
            return Err(e);
        }
        let idx = match self.find_free_slot() {
            Ok(i) => i,
            Err(e) => {
                telemetry.loans_rejected_budget += 1;
                return Err(e);
            }
        };

        let reply = transport
            .lend_client(region_slot, client_pd, client_va, bytes)
            .map_err(|e| {
                let mapped = map_dma_errno(e);
                if mapped == FastPathError::LoanBudgetExhausted {
                    telemetry.loans_rejected_budget += 1;
                }
                mapped
            })?;

        let slot = self.record_loan(
            idx,
            reply,
            region_slot,
            0,
            client_va,
            bytes,
            DEVICE_WRITE as u32,
            client_pd,
            RingDirection::Rx,
            true,
        )?;
        telemetry.loans_issued += 1;
        Ok(slot)
    }

    /// Return a descriptor's IOMMU loan (`OP_RETURN` or `OP_RETURN_CLIENT`).
    ///
    /// If the kernel returns `DMA_ERR_UNCERTAIN`, the slot is permanently
    /// quarantined (`RetiredUncertain`) so its device address is never reused.
    pub fn return_loan<T: DmaLendTransport>(
        &mut self,
        transport: &mut T,
        idx: usize,
        telemetry: &mut DmaFastTelemetry,
    ) -> Result<u64, FastPathError> {
        let desc = *self
            .slots
            .get(idx)
            .ok_or(FastPathError::InvalidDescriptorIndex)?;
        match desc.descriptor_state() {
            DescriptorState::LentToDevice | DescriptorState::PkuGranted => {}
            DescriptorState::Free | DescriptorState::RetiredUncertain => {
                return Err(FastPathError::InvalidDescriptorState);
            }
        }

        let res = if desc.is_client_loan != 0 {
            transport.give_back_client(desc.region_slot, desc.device_address)
        } else {
            transport.give_back(desc.device_address)
        };

        match res {
            Ok(pages) => {
                let next_gen = desc.generation.wrapping_add(1).max(1);
                self.slots[idx] = DmaRingDescriptor::empty();
                self.slots[idx].generation = next_gen;
                self.active_loans -= 1;
                self.lent_bytes = self.lent_bytes.saturating_sub(desc.byte_len as u64);
                telemetry.loans_returned += 1;
                Ok(pages)
            }
            Err(DMA_ERR_UNCERTAIN) => {
                self.slots[idx].state = DescriptorState::RetiredUncertain as u8;
                self.active_loans -= 1;
                self.quarantined_loans += 1;
                telemetry.loans_quarantined += 1;
                Err(FastPathError::UncertainFlush)
            }
            Err(code) => Err(map_dma_errno(code)),
        }
    }

    /// Return every active loan on teardown; returns the first error if any
    /// loan returned `Uncertain` (still continuing teardown of remaining slots).
    pub fn teardown_all<T: DmaLendTransport>(
        &mut self,
        transport: &mut T,
        telemetry: &mut DmaFastTelemetry,
    ) -> Result<usize, FastPathError> {
        let mut returned = 0usize;
        let mut first_err: Option<FastPathError> = None;
        for idx in 0..MAX_LOANS {
            let state = self.slots[idx].descriptor_state();
            if matches!(
                state,
                DescriptorState::LentToDevice | DescriptorState::PkuGranted
            ) {
                match self.return_loan(transport, idx, telemetry) {
                    Ok(_) => returned += 1,
                    Err(e) if first_err.is_none() => first_err = Some(e),
                    Err(_) => {}
                }
            }
        }
        match first_err {
            Some(e) => Err(e),
            None => Ok(returned),
        }
    }

    fn mark_pku_granted(&mut self, idx: usize, pku_domain: u32) -> Result<(), FastPathError> {
        let desc = self
            .slots
            .get_mut(idx)
            .ok_or(FastPathError::InvalidDescriptorIndex)?;
        if desc.descriptor_state() != DescriptorState::LentToDevice {
            return Err(FastPathError::InvalidDescriptorState);
        }
        desc.pku_domain = pku_domain;
        desc.state = DescriptorState::PkuGranted as u8;
        Ok(())
    }
}

// ============================================================================
// In-Place 8-Byte-Aligned SXP9 Validation & PKU Ownership Flip
// ============================================================================

/// Zero-copy borrowed view of one operation inside a validated `SXP9` frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OpView<'a> {
    pub header: OpHeader,
    pub body: &'a [u8],
}

/// Zero-copy validated view of an `SXP9` frame directly inside a NIC DMA buffer.
#[derive(Debug, Clone, Copy)]
pub struct ValidatedDmaFrame<'a> {
    pub header: FrameHeader,
    payload: &'a [u8],
}

impl<'a> ValidatedDmaFrame<'a> {
    /// Total validated byte length (`32 + payload_len`).
    #[inline]
    pub const fn frame_len(&self) -> usize {
        FRAME_HEADER_LEN + self.payload.len()
    }

    /// Borrow the raw validated payload bytes in-place (`0` copies).
    #[inline]
    pub const fn payload(&self) -> &'a [u8] {
        self.payload
    }

    /// Return a zero-allocation iterator over every operation in this frame.
    #[inline]
    pub const fn ops(&self) -> OpIter<'a> {
        OpIter {
            payload: self.payload,
            cursor: 0,
            remaining: self.header.op_count,
        }
    }
}

/// Zero-allocation iterator over validated operations inside [`ValidatedDmaFrame`].
pub struct OpIter<'a> {
    payload: &'a [u8],
    cursor: usize,
    remaining: u16,
}

impl<'a> Iterator for OpIter<'a> {
    type Item = OpView<'a>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.remaining == 0 {
            return None;
        }
        let op_end = self.cursor.checked_add(OP_HEADER_LEN)?;
        if op_end > self.payload.len() {
            return None;
        }
        let header = OpHeader::read_from(&self.payload[self.cursor..op_end]).ok()?;
        self.cursor = op_end;
        let body_len = header.body_len as usize;
        let padded = align8(body_len)?;
        let next_cursor = self.cursor.checked_add(padded)?;
        if next_cursor > self.payload.len() {
            return None;
        }
        let body = &self.payload[self.cursor..self.cursor + body_len];
        self.cursor = next_cursor;
        self.remaining -= 1;
        Some(OpView { header, body })
    }
}

/// Validate an `SXP9` frame strictly in-place inside an 8-byte-aligned DMA buffer.
///
/// Guarantees zero payload copies and verifies:
/// 1. `dma_buf` base pointer is 8-byte aligned.
/// 2. Valid 32-byte `FrameHeader` (`SXP_MAGIC`, `SXP_VERSION == 1`, `1..=32` ops).
/// 3. Neither `expected_pku` nor `header.pku_domain` is reserved key `0` or `> 15`,
///    and `header.pku_domain == expected_pku`.
/// 4. Every 16-byte `OpHeader` and 8-byte-padded body fits inside `payload_len`
///    with zero trailing unparsed bytes.
pub fn validate_sxp9_dma_in_place<'a>(
    dma_buf: &'a [u8],
    expected_pku: u32,
) -> Result<ValidatedDmaFrame<'a>, FastPathError> {
    if !(dma_buf.as_ptr() as usize).is_multiple_of(core::mem::align_of::<FrameHeader>()) {
        return Err(FastPathError::UnalignedDmaBuffer);
    }

    let header = FrameHeader::read_from(dma_buf)?;

    if expected_pku == KERNEL_SHARED_RO_KEY as u32 || header.pku_domain == KERNEL_SHARED_RO_KEY as u32
    {
        return Err(FastPathError::ReservedPkuKeyZero);
    }
    if expected_pku >= MAX_PKU_KEYS as u32 || header.pku_domain >= MAX_PKU_KEYS as u32 {
        return Err(FastPathError::PkuKeyOutOfRange);
    }
    if header.pku_domain != expected_pku {
        return Err(FastPathError::PkuDomainMismatch {
            expected: expected_pku,
            got: header.pku_domain,
        });
    }

    let payload_len = header.payload_len as usize;
    let total = FRAME_HEADER_LEN
        .checked_add(payload_len)
        .ok_or(FastPathError::PayloadLengthOverflow)?;
    if dma_buf.len() < total {
        return Err(FastPathError::TruncatedFrame);
    }
    let payload = &dma_buf[FRAME_HEADER_LEN..total];

    let mut cursor = 0usize;
    let mut seen = 0u16;
    while seen < header.op_count {
        let op_end = cursor
            .checked_add(OP_HEADER_LEN)
            .ok_or(FastPathError::PayloadLengthOverflow)?;
        if op_end > payload.len() {
            return Err(FastPathError::TruncatedOpHeader);
        }
        let op = OpHeader::read_from(&payload[cursor..op_end])?;
        cursor = op_end;
        let padded = align8(op.body_len as usize).ok_or(FastPathError::PayloadLengthOverflow)?;
        let next = cursor
            .checked_add(padded)
            .ok_or(FastPathError::PayloadLengthOverflow)?;
        if next > payload.len() {
            return Err(FastPathError::TruncatedFrame);
        }
        cursor = next;
        seen += 1;
    }

    if cursor != payload.len() {
        return Err(FastPathError::TrailingPayloadBytes);
    }

    Ok(ValidatedDmaFrame { header, payload })
}

/// Compute the 32-bit x86_64 `PKRU` value granting RW to `owned_key` and RO
/// (`WD=1, AD=0`) to any key set in `shared_ro_mask`.
///
/// Key `0` (`KERNEL_SHARED_RO_KEY`) is NEVER granted write access, even if bit `0`
/// is set in `shared_ro_mask`.
pub const fn compute_domain_pkru(
    owned_key: u8,
    shared_ro_mask: u16,
) -> Result<u32, FastPathError> {
    if owned_key == KERNEL_SHARED_RO_KEY {
        return Err(FastPathError::ReservedPkuKeyZero);
    }
    if (owned_key as usize) >= MAX_PKU_KEYS {
        return Err(FastPathError::PkuKeyOutOfRange);
    }

    let mut pkru: u32 = PKRU_ALL_DENIED;
    let mut k: u8 = 0;
    while (k as usize) < MAX_PKU_KEYS {
        let shift = (k as u32) * 2;
        if k == owned_key {
            pkru &= !(0b11u32 << shift);
        } else if (shared_ro_mask & (1u16 << k)) != 0 {
            pkru = (pkru & !(0b11u32 << shift)) | (PKRU_READ_ONLY << shift);
        }
        k += 1;
    }
    Ok(pkru)
}

/// Returns `true` if `pkru` allows reading pages tagged with `key`.
#[inline]
pub const fn pkru_allows_read(pkru: u32, key: u8) -> bool {
    if (key as usize) >= MAX_PKU_KEYS {
        return false;
    }
    ((pkru >> ((key as u32) * 2)) & PKRU_AD_BIT) == 0
}

/// Returns `true` if `pkru` allows writing pages tagged with `key`.
#[inline]
pub const fn pkru_allows_write(pkru: u32, key: u8) -> bool {
    if (key as usize) >= MAX_PKU_KEYS {
        return false;
    }
    let bits = (pkru >> ((key as u32) * 2)) & 0b11;
    bits == PKRU_READ_WRITE
}

/// Ownership state of a NIC DMA page flipped to a target SexOS protection domain.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PkuPageOwnership {
    /// Target organ holds RW ownership (`AD=0, WD=0`); `sexnet` access disabled.
    TargetOrganReadWrite,
    /// Target organ holds sealed RO view (`AD=0, WD=1`); zero-copy shared read.
    TargetOrganReadOnly,
}

/// Authorization grant produced after in-place validation + PKU ownership flip.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PkuOwnershipGrant {
    pub descriptor_idx: usize,
    pub device_address: u64,
    pub target_domain: u8,
    pub target_pkru: u32,
    pub sexnet_revoked_pkru: u32,
    pub ownership: PkuPageOwnership,
    pub session_id: u64,
    pub seq: u64,
    pub op_count: u16,
    pub frame_len: usize,
    pub membrane_id: u16,
    pub membrane_generation: u64,
    pub cap_generation: u32,
    pub bytes_copied: usize,
}

/// Combined zero-copy handoff result returned by `sexnet` to a target domain.
pub struct ZeroCopyHandoff<'a> {
    pub frame: ValidatedDmaFrame<'a>,
    pub grant: PkuOwnershipGrant,
}

// ============================================================================
// Bounded-Depth Membrane Registry (O(1) Subtree Revocation)
// ============================================================================

/// A revocable capability membrane node in a bounded-depth hierarchy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Membrane {
    pub id: u16,
    pub generation: u64,
    pub active: bool,
    pub parent_id: Option<u16>,
    pub parent_generation: u64,
    pub max_rights: u64,
    pub pku_domain: u8,
    pub depth: u8,
}

impl Membrane {
    const fn empty(id: u16) -> Self {
        Self {
            id,
            generation: 0,
            active: false,
            parent_id: None,
            parent_generation: 0,
            max_rights: 0,
            pku_domain: 0,
            depth: 0,
        }
    }
}

/// Fixed-size `#![no_std]` membrane registry supporting strict `O(1)` revocation.
pub struct MembraneRegistry {
    slots: [Membrane; MAX_MEMBRANES],
}

impl MembraneRegistry {
    /// Construct an empty membrane registry.
    pub const fn new() -> Self {
        let mut slots = [Membrane::empty(0); MAX_MEMBRANES];
        let mut i = 0;
        while i < MAX_MEMBRANES {
            slots[i].id = i as u16;
            i += 1;
        }
        Self { slots }
    }

    fn alloc_slot(&self) -> Result<usize, FastPathError> {
        for (i, m) in self.slots.iter().enumerate() {
            if !m.active {
                return Ok(i);
            }
        }
        Err(FastPathError::MembraneTableFull)
    }

    fn validate_pku_key(pku_domain: u8) -> Result<(), FastPathError> {
        if pku_domain == KERNEL_SHARED_RO_KEY {
            return Err(FastPathError::ReservedPkuKeyZero);
        }
        if (pku_domain as usize) >= MAX_PKU_KEYS {
            return Err(FastPathError::PkuKeyOutOfRange);
        }
        Ok(())
    }

    /// Create a root membrane (`depth == 0`) bound to `pku_domain` and `max_rights`.
    pub fn create_root(
        &mut self,
        pku_domain: u8,
        max_rights: u64,
    ) -> Result<(u16, u64), FastPathError> {
        Self::validate_pku_key(pku_domain)?;
        let idx = self.alloc_slot()?;
        let next_gen = self.slots[idx].generation.wrapping_add(1).max(1);
        self.slots[idx] = Membrane {
            id: idx as u16,
            generation: next_gen,
            active: true,
            parent_id: None,
            parent_generation: 0,
            max_rights,
            pku_domain,
            depth: 0,
        };
        Ok((idx as u16, next_gen))
    }

    /// Derive an attenuated child membrane under `parent_id`.
    ///
    /// Rejects privilege escalation (`child_rights & !parent.max_rights != 0`)
    /// and depths exceeding [`MAX_MEMBRANE_DEPTH`].
    pub fn derive_sub_membrane(
        &mut self,
        parent_id: u16,
        parent_generation: u64,
        attenuated_rights: u64,
    ) -> Result<(u16, u64), FastPathError> {
        let parent = *self
            .slots
            .get(parent_id as usize)
            .ok_or(FastPathError::UnknownMembrane)?;
        if !parent.active || parent.generation != parent_generation {
            return Err(FastPathError::MembraneRevoked);
        }
        if parent.depth >= MAX_MEMBRANE_DEPTH {
            return Err(FastPathError::MembraneDepthExceeded);
        }
        if (attenuated_rights & !parent.max_rights) != 0 {
            return Err(FastPathError::RightsEscalation);
        }

        let idx = self.alloc_slot()?;
        let next_gen = self.slots[idx].generation.wrapping_add(1).max(1);
        self.slots[idx] = Membrane {
            id: idx as u16,
            generation: next_gen,
            active: true,
            parent_id: Some(parent.id),
            parent_generation: parent.generation,
            max_rights: attenuated_rights,
            pku_domain: parent.pku_domain,
            depth: parent.depth + 1,
        };
        Ok((idx as u16, next_gen))
    }

    /// Revoke a membrane in strict `O(1)` time without walking descendants.
    ///
    /// Increments `generation` and sets `active = false`. Any child membrane or
    /// cached capability referencing this membrane or its descendants fails
    /// bounded ancestor validation immediately.
    pub fn revoke_membrane(
        &mut self,
        membrane_id: u16,
        telemetry: &mut DmaFastTelemetry,
    ) -> Result<u64, FastPathError> {
        let slot = self
            .slots
            .get_mut(membrane_id as usize)
            .ok_or(FastPathError::UnknownMembrane)?;
        if !slot.active {
            return Err(FastPathError::MembraneRevoked);
        }
        slot.active = false;
        slot.generation = slot.generation.wrapping_add(1).max(1);
        telemetry.membrane_revocations += 1;
        Ok(slot.generation)
    }

    /// Validate a membrane and its bounded (`<= MAX_MEMBRANE_DEPTH`) ancestor chain.
    pub fn validate_chain(
        &self,
        membrane_id: u16,
        expected_gen: u64,
        required_rights: u64,
        pku_domain: u8,
    ) -> Result<(), FastPathError> {
        let mut cur_id = membrane_id;
        let mut cur_gen = expected_gen;

        for _hop in 0..=MAX_MEMBRANE_DEPTH {
            let m = self
                .slots
                .get(cur_id as usize)
                .ok_or(FastPathError::UnknownMembrane)?;
            if !m.active || m.generation != cur_gen {
                return Err(FastPathError::MembraneRevoked);
            }
            if m.pku_domain != pku_domain {
                return Err(FastPathError::PkuDomainMismatch {
                    expected: pku_domain as u32,
                    got: m.pku_domain as u32,
                });
            }
            if (m.max_rights & required_rights) != required_rights {
                return Err(FastPathError::InsufficientRights);
            }
            match m.parent_id {
                None => return Ok(()),
                Some(pid) => {
                    cur_id = pid;
                    cur_gen = m.parent_generation;
                }
            }
        }
        Err(FastPathError::MembraneDepthExceeded)
    }
}

// ============================================================================
// Per-Core Generation-Tagged Capability Cache
// ============================================================================

/// Single direct-mapped capability cache entry on a logical CPU core.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CapCacheEntry {
    pub valid: bool,
    pub pku_domain: u8,
    pub cap_generation: u32,
    pub membrane_id: u16,
    pub session_id: u64,
    pub membrane_generation: u64,
    pub rights_mask: u64,
    pub expires_at_secs: u64,
}

impl CapCacheEntry {
    const fn empty() -> Self {
        Self {
            valid: false,
            pku_domain: 0,
            cap_generation: 0,
            membrane_id: 0,
            session_id: 0,
            membrane_generation: 0,
            rights_mask: 0,
            expires_at_secs: 0,
        }
    }
}

/// Per-core direct-mapped, generation-tagged capability cache (`CORES <= 64`,
/// `SLOTS` power of two).
pub struct PerCoreCapCache<const CORES: usize, const SLOTS: usize> {
    tables: [[CapCacheEntry; SLOTS]; CORES],
}

impl<const CORES: usize, const SLOTS: usize> PerCoreCapCache<CORES, SLOTS> {
    const _CHECK_BOUNDS: () = {
        assert!(CORES > 0 && CORES <= MAX_CORES);
        assert!(SLOTS > 0 && SLOTS.is_power_of_two());
    };

    /// Construct an empty per-core capability cache.
    pub const fn new() -> Self {
        let () = Self::_CHECK_BOUNDS;
        Self {
            tables: [[CapCacheEntry::empty(); SLOTS]; CORES],
        }
    }

    #[inline]
    const fn slot_index(session_id: u64) -> usize {
        (session_id as usize) & (SLOTS - 1)
    }

    /// Install or refresh a generation-tagged capability entry on `core_id`.
    pub fn insert(
        &mut self,
        core_id: usize,
        entry: CapCacheEntry,
        membranes: &MembraneRegistry,
    ) -> Result<(), FastPathError> {
        if core_id >= CORES {
            return Err(FastPathError::InvalidCoreId);
        }
        if entry.cap_generation < INITIAL_CAP_GENERATION
            || entry.cap_generation >= RETIRED_CAP_GENERATION
        {
            return Err(FastPathError::InvalidCacheGeneration);
        }
        membranes.validate_chain(
            entry.membrane_id,
            entry.membrane_generation,
            entry.rights_mask,
            entry.pku_domain,
        )?;
        let slot = Self::slot_index(entry.session_id);
        let mut stored = entry;
        stored.valid = true;
        self.tables[core_id][slot] = stored;
        Ok(())
    }

    /// Look up and authorize `(session_id, cap_generation)` on `core_id` in `O(1)`.
    ///
    /// Lazily evicts any entry whose backing [`MembraneRegistry`] chain was
    /// revoked in `O(1)` on another core.
    pub fn authorize_fast(
        &mut self,
        core_id: usize,
        session_id: u64,
        expected_cap_gen: u32,
        required_rights: u64,
        target_pku: u8,
        now_secs: u64,
        membranes: &MembraneRegistry,
        telemetry: &mut DmaFastTelemetry,
    ) -> Result<CapCacheEntry, FastPathError> {
        if core_id >= CORES {
            return Err(FastPathError::InvalidCoreId);
        }
        let slot = Self::slot_index(session_id);
        let entry = self.tables[core_id][slot];

        if !entry.valid || entry.session_id != session_id {
            telemetry.cap_cache_misses += 1;
            return Err(FastPathError::CapCacheMiss);
        }
        if entry.cap_generation >= RETIRED_CAP_GENERATION
            || entry.cap_generation != expected_cap_gen
        {
            telemetry.cap_cache_misses += 1;
            return Err(FastPathError::CapGenerationMismatch);
        }
        if entry.pku_domain != target_pku {
            telemetry.cap_cache_misses += 1;
            return Err(FastPathError::PkuDomainMismatch {
                expected: target_pku as u32,
                got: entry.pku_domain as u32,
            });
        }
        if entry.expires_at_secs != 0 && now_secs > entry.expires_at_secs {
            self.tables[core_id][slot].valid = false;
            telemetry.cap_cache_misses += 1;
            return Err(FastPathError::CapExpired);
        }
        if (entry.rights_mask & required_rights) != required_rights {
            telemetry.cap_cache_misses += 1;
            return Err(FastPathError::InsufficientRights);
        }

        if let Err(err) = membranes.validate_chain(
            entry.membrane_id,
            entry.membrane_generation,
            required_rights,
            target_pku,
        ) {
            if err == FastPathError::MembraneRevoked {
                self.tables[core_id][slot].valid = false;
            }
            telemetry.cap_cache_misses += 1;
            return Err(err);
        }

        telemetry.cap_cache_hits += 1;
        Ok(entry)
    }

    /// Explicitly revoke and bump generation for one entry on `core_id` in `O(1)`.
    pub fn revoke_entry(&mut self, core_id: usize, session_id: u64) -> Result<u32, FastPathError> {
        if core_id >= CORES {
            return Err(FastPathError::InvalidCoreId);
        }
        let slot = Self::slot_index(session_id);
        let entry = &mut self.tables[core_id][slot];
        if !entry.valid || entry.session_id != session_id {
            return Err(FastPathError::CapCacheMiss);
        }
        entry.valid = false;
        entry.cap_generation = entry.cap_generation.saturating_add(1);
        Ok(entry.cap_generation)
    }
}

// ============================================================================
// Unified NIC-to-PKU Zero-Copy SXP9 Fast Path Coordinator
// ============================================================================

/// End-to-end `sexnet` NIC-to-PKU zero-copy `SXP9` fast path coordinator.
pub struct X9NicPkuFastPath<const CORES: usize, const SLOTS: usize> {
    pub dma_ring: IommuDmaRing,
    pub membranes: MembraneRegistry,
    pub cap_cache: PerCoreCapCache<CORES, SLOTS>,
    pub telemetry: DmaFastTelemetry,
    pub sexnet_pku_key: u8,
}

impl<const CORES: usize, const SLOTS: usize> X9NicPkuFastPath<CORES, SLOTS> {
    /// Construct a new fast-path coordinator with `sexnet`'s own PKU key (`1..=15`).
    pub const fn new(sexnet_pku_key: u8) -> Result<Self, FastPathError> {
        if sexnet_pku_key == KERNEL_SHARED_RO_KEY {
            return Err(FastPathError::ReservedPkuKeyZero);
        }
        if (sexnet_pku_key as usize) >= MAX_PKU_KEYS {
            return Err(FastPathError::PkuKeyOutOfRange);
        }
        Ok(Self {
            dma_ring: IommuDmaRing::new(),
            membranes: MembraneRegistry::new(),
            cap_cache: PerCoreCapCache::new(),
            telemetry: DmaFastTelemetry {
                loans_issued: 0,
                loans_returned: 0,
                loans_quarantined: 0,
                loans_rejected_budget: 0,
                rx_frames_validated: 0,
                rx_frames_rejected: 0,
                tx_frames_prepared: 0,
                pku_flips_granted: 0,
                bytes_zero_copied: 0,
                cap_cache_hits: 0,
                cap_cache_misses: 0,
                membrane_revocations: 0,
            },
            sexnet_pku_key,
        })
    }

    /// Lend 4 KiB-aligned NIC RX/TX DMA pages through `SYS_DMA = 90`.
    pub fn lend_dma_pages<T: DmaLendTransport>(
        &mut self,
        transport: &mut T,
        region_slot: u64,
        offset: u64,
        bytes: u64,
        direction: RingDirection,
    ) -> Result<usize, FastPathError> {
        self.dma_ring.lend_region_pages(
            transport,
            region_slot,
            offset,
            bytes,
            direction,
            &mut self.telemetry,
        )
    }

    /// Lend client-offered 4 KiB-aligned heap pages through `SYS_DMA = 90` (`OP_LEND_CLIENT`).
    pub fn lend_client_rx_pages<T: DmaLendTransport>(
        &mut self,
        transport: &mut T,
        region_slot: u64,
        client_pd: u32,
        client_va: u64,
        bytes: u64,
    ) -> Result<usize, FastPathError> {
        self.dma_ring.lend_client_pages(
            transport,
            region_slot,
            client_pd,
            client_va,
            bytes,
            &mut self.telemetry,
        )
    }

    /// Return a DMA loan via `SYS_DMA = 90` (`OP_RETURN` / `OP_RETURN_CLIENT`).
    pub fn return_dma_loan<T: DmaLendTransport>(
        &mut self,
        transport: &mut T,
        desc_idx: usize,
    ) -> Result<u64, FastPathError> {
        self.dma_ring
            .return_loan(transport, desc_idx, &mut self.telemetry)
    }

    /// Validate an incoming `SXP9` frame directly inside its 4 KiB-aligned
    /// NIC RX DMA buffer, verify per-core capability + membrane chain in `O(1)`,
    /// and issue a zero-copy PKU domain ownership flip (`0` payload copies).
    #[allow(clippy::too_many_arguments)]
    pub fn receive_and_handoff_rx<'a>(
        &mut self,
        core_id: usize,
        desc_idx: usize,
        rx_dma_buf: &'a [u8],
        session_id: u64,
        cap_gen: u32,
        required_rights: u64,
        target_pku: u8,
        shared_ro_mask: u16,
        ownership: PkuPageOwnership,
        now_secs: u64,
    ) -> Result<ZeroCopyHandoff<'a>, FastPathError> {
        if !(rx_dma_buf.as_ptr() as usize).is_multiple_of(DMA_PAGE_SIZE) {
            self.telemetry.rx_frames_rejected += 1;
            return Err(FastPathError::UnalignedDmaBuffer);
        }

        let desc = *self.dma_ring.descriptor(desc_idx)?;
        if desc.descriptor_state() != DescriptorState::LentToDevice
            || desc.ring_direction() != RingDirection::Rx
        {
            self.telemetry.rx_frames_rejected += 1;
            return Err(FastPathError::InvalidDescriptorState);
        }

        let cap = match self.cap_cache.authorize_fast(
            core_id,
            session_id,
            cap_gen,
            required_rights,
            target_pku,
            now_secs,
            &self.membranes,
            &mut self.telemetry,
        ) {
            Ok(c) => c,
            Err(e) => {
                self.telemetry.rx_frames_rejected += 1;
                return Err(e);
            }
        };

        let frame = match validate_sxp9_dma_in_place(rx_dma_buf, target_pku as u32) {
            Ok(f) => f,
            Err(e) => {
                self.telemetry.rx_frames_rejected += 1;
                return Err(e);
            }
        };

        if frame.header.session_id != session_id {
            self.telemetry.rx_frames_rejected += 1;
            return Err(FastPathError::SessionMismatch {
                expected: session_id,
                got: frame.header.session_id,
            });
        }

        if frame.frame_len() > desc.byte_len as usize {
            self.telemetry.rx_frames_rejected += 1;
            return Err(FastPathError::DescriptorBufferTooSmall);
        }

        let target_pkru = match ownership {
            PkuPageOwnership::TargetOrganReadWrite => {
                compute_domain_pkru(target_pku, shared_ro_mask)?
            }
            PkuPageOwnership::TargetOrganReadOnly => {
                // Target domain gets RO (`WD=1, AD=0`) on `target_pku`; no RW domain.
                compute_domain_pkru(target_pku, shared_ro_mask)?
                    | (PKRU_WD_BIT << ((target_pku as u32) * 2))
            }
        };

        // Sexnet drops both read and write access to `target_pku` upon ownership flip.
        let sexnet_base_pkru = compute_domain_pkru(self.sexnet_pku_key, 0)?;
        let sexnet_revoked_pkru =
            sexnet_base_pkru | (PKRU_NO_ACCESS << ((target_pku as u32) * 2));

        self.dma_ring.mark_pku_granted(desc_idx, target_pku as u32)?;

        let frame_len = frame.frame_len();
        self.telemetry.rx_frames_validated += 1;
        self.telemetry.pku_flips_granted += 1;
        self.telemetry.bytes_zero_copied += frame_len as u64;

        Ok(ZeroCopyHandoff {
            frame,
            grant: PkuOwnershipGrant {
                descriptor_idx: desc_idx,
                device_address: desc.device_address,
                target_domain: target_pku,
                target_pkru,
                sexnet_revoked_pkru,
                ownership,
                session_id,
                seq: frame.header.seq,
                op_count: frame.header.op_count,
                frame_len,
                membrane_id: cap.membrane_id,
                membrane_generation: cap.membrane_generation,
                cap_generation: cap.cap_generation,
                bytes_copied: 0,
            },
        })
    }

    /// Validate an outgoing `SXP9` frame in-place on a 4 KiB-aligned TX buffer
    /// and lend its pages via `SYS_DMA = 90` (`DEVICE_READ`) for zero-copy NIC TX.
    #[allow(clippy::too_many_arguments)]
    pub fn prepare_tx_zero_copy<'a, T: DmaLendTransport>(
        &mut self,
        transport: &mut T,
        core_id: usize,
        region_slot: u64,
        region_offset: u64,
        tx_dma_buf: &'a [u8],
        session_id: u64,
        cap_gen: u32,
        source_pku: u8,
        now_secs: u64,
    ) -> Result<(usize, ValidatedDmaFrame<'a>), FastPathError> {
        if !(tx_dma_buf.as_ptr() as usize).is_multiple_of(DMA_PAGE_SIZE) {
            return Err(FastPathError::UnalignedDmaBuffer);
        }

        self.cap_cache.authorize_fast(
            core_id,
            session_id,
            cap_gen,
            cap_rights::DMA_TX | cap_rights::WRITE,
            source_pku,
            now_secs,
            &self.membranes,
            &mut self.telemetry,
        )?;

        let frame = validate_sxp9_dma_in_place(tx_dma_buf, source_pku as u32)?;
        if frame.header.session_id != session_id {
            return Err(FastPathError::SessionMismatch {
                expected: session_id,
                got: frame.header.session_id,
            });
        }

        let lend_bytes = (tx_dma_buf.len() as u64) & !DMA_PAGE_MASK;
        if lend_bytes == 0 || frame.frame_len() > lend_bytes as usize {
            return Err(FastPathError::UnalignedDmaOffsetOrSize);
        }

        let idx = self.lend_dma_pages(
            transport,
            region_slot,
            region_offset,
            lend_bytes,
            RingDirection::Tx,
        )?;
        self.telemetry.tx_frames_prepared += 1;
        self.telemetry.bytes_zero_copied += frame.frame_len() as u64;
        Ok((idx, frame))
    }
}

// ============================================================================
// Host Unit Tests (runnable via `rustc --edition=2021 --test`)
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    struct MockDmaTransport {
        iommu_active: bool,
        next_dev_addr: u64,
        fail_uncertain_on_addr: Option<u64>,
        active_dev_addrs: [u64; MAX_LOANS],
        active_pages: [u64; MAX_LOANS],
        active_count: usize,
        lend_calls: u64,
        return_calls: u64,
        lend_client_calls: u64,
        return_client_calls: u64,
    }

    impl MockDmaTransport {
        fn new() -> Self {
            Self {
                iommu_active: true,
                next_dev_addr: 0x1000_0000,
                fail_uncertain_on_addr: None,
                active_dev_addrs: [0; MAX_LOANS],
                active_pages: [0; MAX_LOANS],
                active_count: 0,
                lend_calls: 0,
                return_calls: 0,
                lend_client_calls: 0,
                return_client_calls: 0,
            }
        }
    }

    impl DmaLendTransport for MockDmaTransport {
        fn info(&self) -> DmaInfo {
            DmaInfo {
                active: self.iommu_active,
                domain: 7,
                faults: 0,
                pages_lent: self.active_pages.iter().sum(),
            }
        }

        fn lend(
            &mut self,
            _slot: u64,
            offset: u64,
            bytes: u64,
            _access: u64,
        ) -> Result<DmaLoanReply, u64> {
            self.lend_calls += 1;
            if !self.iommu_active {
                return Err(DMA_ERR_NO_IOMMU);
            }
            if (offset & DMA_PAGE_MASK) != 0 || (bytes & DMA_PAGE_MASK) != 0 || bytes == 0 {
                return Err(DMA_ERR_DENIED);
            }
            if self.active_count >= MAX_LOANS {
                return Err(DMA_ERR_EXHAUSTED);
            }
            let pages = bytes / (DMA_PAGE_SIZE as u64);
            let addr = self.next_dev_addr;
            self.next_dev_addr += bytes;
            self.active_dev_addrs[self.active_count] = addr;
            self.active_pages[self.active_count] = pages;
            self.active_count += 1;
            Ok(DmaLoanReply {
                device_address: addr,
                pages,
            })
        }

        fn give_back(&mut self, device_address: u64) -> Result<u64, u64> {
            self.return_calls += 1;
            if self.fail_uncertain_on_addr == Some(device_address) {
                return Err(DMA_ERR_UNCERTAIN);
            }
            for i in 0..self.active_count {
                if self.active_dev_addrs[i] == device_address {
                    let pages = self.active_pages[i];
                    self.active_count -= 1;
                    self.active_dev_addrs[i] = self.active_dev_addrs[self.active_count];
                    self.active_pages[i] = self.active_pages[self.active_count];
                    self.active_dev_addrs[self.active_count] = 0;
                    self.active_pages[self.active_count] = 0;
                    return Ok(pages);
                }
            }
            Err(DMA_ERR_DENIED)
        }

        fn lend_client(
            &mut self,
            slot: u64,
            _client_pd: u32,
            va: u64,
            bytes: u64,
        ) -> Result<DmaLoanReply, u64> {
            self.lend_client_calls += 1;
            self.lend(slot, va, bytes, DEVICE_WRITE)
        }

        fn give_back_client(&mut self, _slot: u64, device_address: u64) -> Result<u64, u64> {
            self.return_client_calls += 1;
            self.give_back(device_address)
        }
    }

    fn write_compound_sxp9_frame(
        buf: &mut [u8],
        pku_domain: u32,
        session_id: u64,
        seq: u64,
        ops: &[(Opcode, u32, &[u8])],
    ) -> usize {
        let mut cursor = FRAME_HEADER_LEN;
        for &(opcode, fid, body) in ops {
            let op_hdr = OpHeader {
                opcode: opcode as u8,
                op_flags: 0,
                status: 0,
                fid,
                body_len: body.len() as u32,
                reserved: 0,
            };
            op_hdr.write_to(&mut buf[cursor..cursor + OP_HEADER_LEN]).unwrap();
            cursor += OP_HEADER_LEN;
            buf[cursor..cursor + body.len()].copy_from_slice(body);
            let padded = align8(body.len()).unwrap();
            for z in &mut buf[cursor + body.len()..cursor + padded] {
                *z = 0;
            }
            cursor += padded;
        }
        let payload_len = (cursor - FRAME_HEADER_LEN) as u32;
        let hdr = FrameHeader {
            magic: SXP_MAGIC,
            version: SXP_VERSION,
            flags: sxp_flags::COMPOUND | sxp_flags::PKU_HANDOFF,
            op_count: ops.len() as u16,
            payload_len,
            pku_domain,
            session_id,
            seq,
        };
        hdr.write_to(&mut buf[..FRAME_HEADER_LEN]).unwrap();
        cursor
    }

    #[test]
    fn zero_copy_nic_to_pku_handoff_and_teardown() {
        let mut transport = MockDmaTransport::new();
        let mut fast = X9NicPkuFastPath::<8, 32>::new(13).unwrap();

        let target_pku: u8 = 5;
        let session_id: u64 = 0xCAFE_BABE_0001;
        let (root_id, root_gen) = fast
            .membranes
            .create_root(target_pku, cap_rights::ALL)
            .unwrap();
        let (sub_id, sub_gen) = fast
            .membranes
            .derive_sub_membrane(root_id, root_gen, cap_rights::READ | cap_rights::DMA_RX)
            .unwrap();

        fast.cap_cache
            .insert(
                2,
                CapCacheEntry {
                    valid: true,
                    pku_domain: target_pku,
                    cap_generation: INITIAL_CAP_GENERATION,
                    membrane_id: sub_id,
                    session_id,
                    membrane_generation: sub_gen,
                    rights_mask: cap_rights::READ | cap_rights::DMA_RX,
                    expires_at_secs: 10_000,
                },
                &fast.membranes,
            )
            .unwrap();

        let desc_idx = fast
            .lend_dma_pages(&mut transport, 4, 0, 4096, RingDirection::Rx)
            .unwrap();

        let mut rx_buf = PageAlignedDmaBuf::<4096>::zeroed();
        assert!(rx_buf.is_page_aligned());

        let path_bytes = b"/share/scene.glb";
        let payload_bytes = b"GLB_HEADER_ZERO_COPY_TEST";
        let frame_len = write_compound_sxp9_frame(
            rx_buf.as_mut_slice(),
            target_pku as u32,
            session_id,
            77,
            &[
                (Opcode::Walk, 10, path_bytes),
                (Opcode::Read, 10, payload_bytes),
                (Opcode::Clunk, 10, b""),
            ],
        );

        let buf_start = rx_buf.as_slice().as_ptr() as usize;
        let buf_end = buf_start + rx_buf.as_slice().len();

        let handoff = fast
            .receive_and_handoff_rx(
                2,
                desc_idx,
                rx_buf.as_slice(),
                session_id,
                INITIAL_CAP_GENERATION,
                cap_rights::READ | cap_rights::DMA_RX,
                target_pku,
                0b0000_0001, // bit 0 requested RO; kernel key 0 must stay WD=1
                PkuPageOwnership::TargetOrganReadWrite,
                500,
            )
            .unwrap();

        assert_eq!(handoff.grant.bytes_copied, 0);
        assert_eq!(handoff.grant.target_domain, target_pku);
        assert_eq!(handoff.grant.frame_len, frame_len);
        assert_eq!(handoff.grant.op_count, 3);
        assert!(pkru_allows_read(handoff.grant.target_pkru, target_pku));
        assert!(pkru_allows_write(handoff.grant.target_pkru, target_pku));
        // Key 0 must NEVER be writable even when bit 0 is set in shared_ro_mask.
        assert!(pkru_allows_read(handoff.grant.target_pkru, 0));
        assert!(!pkru_allows_write(handoff.grant.target_pkru, 0));
        // Sexnet loses read and write access to target_pku upon flip.
        assert!(!pkru_allows_read(handoff.grant.sexnet_revoked_pkru, target_pku));
        assert!(!pkru_allows_write(handoff.grant.sexnet_revoked_pkru, target_pku));

        // Verify zero-copy pointer provenance: every OpView borrows directly from rx_buf!
        let mut ops = handoff.frame.ops();
        let op0 = ops.next().unwrap();
        let op1 = ops.next().unwrap();
        let op2 = ops.next().unwrap();
        assert!(ops.next().is_none());
        assert_eq!(op0.body, path_bytes);
        assert_eq!(op1.body, payload_bytes);
        assert!(op2.body.is_empty());

        let op1_ptr = op1.body.as_ptr() as usize;
        assert!(op1_ptr >= buf_start && op1_ptr + op1.body.len() <= buf_end);

        // Return DMA loan cleanly through SYS_DMA = 90.
        let returned_pages = fast.return_dma_loan(&mut transport, desc_idx).unwrap();
        assert_eq!(returned_pages, 1);
        assert_eq!(fast.dma_ring.active_loans(), 0);
        assert_eq!(fast.telemetry.loans_returned, 1);
        assert_eq!(fast.telemetry.pku_flips_granted, 1);
        assert_eq!(fast.telemetry.bytes_zero_copied, frame_len as u64);
    }

    #[test]
    fn client_loan_and_tx_zero_copy_paths() {
        let mut transport = MockDmaTransport::new();
        let mut fast = X9NicPkuFastPath::<4, 16>::new(13).unwrap();
        let source_pku = 6u8;
        let session_id = 42u64;

        let (m_id, m_gen) = fast
            .membranes
            .create_root(source_pku, cap_rights::ALL)
            .unwrap();
        fast.cap_cache
            .insert(
                0,
                CapCacheEntry {
                    valid: true,
                    pku_domain: source_pku,
                    cap_generation: INITIAL_CAP_GENERATION,
                    membrane_id: m_id,
                    session_id,
                    membrane_generation: m_gen,
                    rights_mask: cap_rights::ALL,
                    expires_at_secs: 0,
                },
                &fast.membranes,
            )
            .unwrap();

        let client_desc = fast
            .lend_client_rx_pages(&mut transport, 12, 99, 0x4000_0000, 4096)
            .unwrap();
        assert_eq!(transport.lend_client_calls, 1);
        assert!(fast.dma_ring.descriptor(client_desc).unwrap().is_client_loan == 1);

        let mut tx_buf = PageAlignedDmaBuf::<4096>::zeroed();
        write_compound_sxp9_frame(
            tx_buf.as_mut_slice(),
            source_pku as u32,
            session_id,
            1,
            &[(Opcode::Stat, 3, b"meta")],
        );
        let (tx_desc, tx_frame) = fast
            .prepare_tx_zero_copy(
                &mut transport,
                0,
                4,
                8192,
                tx_buf.as_slice(),
                session_id,
                INITIAL_CAP_GENERATION,
                source_pku,
                100,
            )
            .unwrap();
        assert_eq!(tx_frame.header.op_count, 1);
        assert_eq!(
            fast.dma_ring.descriptor(tx_desc).unwrap().ring_direction(),
            RingDirection::Tx
        );

        let torn_down = fast.dma_ring.teardown_all(&mut transport, &mut fast.telemetry).unwrap();
        assert_eq!(torn_down, 2);
        assert_eq!(transport.return_client_calls, 1);
        assert_eq!(fast.dma_ring.active_loans(), 0);
    }

    #[test]
    fn malformed_sxp9_frames_and_alignment_rejected() {
        let mut raw = PageAlignedDmaBuf::<4096>::zeroed();
        let len = write_compound_sxp9_frame(
            raw.as_mut_slice(),
            4,
            0x1122,
            1,
            &[(Opcode::Read, 1, b"hello")],
        );

        // 1. Unaligned slice (offset by 1 byte -> non-8-byte aligned)
        assert_eq!(
            validate_sxp9_dma_in_place(&raw.as_slice()[1..], 4).unwrap_err(),
            FastPathError::UnalignedDmaBuffer
        );

        // 2. Bad magic
        let mut bad_magic = raw;
        bad_magic.as_mut_slice()[0] = 0xAA;
        assert!(matches!(
            validate_sxp9_dma_in_place(bad_magic.as_slice(), 4),
            Err(FastPathError::BadMagic(_))
        ));

        // 3. Unsupported version
        let mut bad_ver = raw;
        bad_ver.as_mut_slice()[4] = 99;
        assert_eq!(
            validate_sxp9_dma_in_place(bad_ver.as_slice(), 4).unwrap_err(),
            FastPathError::UnsupportedVersion(99)
        );

        // 4. Zero op_count and exceeding MAX_COMPOUND_OPS
        let mut zero_ops = raw;
        zero_ops.as_mut_slice()[6..8].copy_from_slice(&0u16.to_le_bytes());
        assert_eq!(
            validate_sxp9_dma_in_place(zero_ops.as_slice(), 4).unwrap_err(),
            FastPathError::InvalidOpCount(0)
        );
        let mut too_many_ops = raw;
        too_many_ops.as_mut_slice()[6..8]
            .copy_from_slice(&(MAX_COMPOUND_OPS + 1).to_le_bytes());
        assert_eq!(
            validate_sxp9_dma_in_place(too_many_ops.as_slice(), 4).unwrap_err(),
            FastPathError::InvalidOpCount(MAX_COMPOUND_OPS + 1)
        );

        // 5. Reserved PKU key 0, out-of-range > 15, and PKU domain mismatch
        assert_eq!(
            validate_sxp9_dma_in_place(raw.as_slice(), 0).unwrap_err(),
            FastPathError::ReservedPkuKeyZero
        );
        assert_eq!(
            validate_sxp9_dma_in_place(raw.as_slice(), 16).unwrap_err(),
            FastPathError::PkuKeyOutOfRange
        );
        assert_eq!(
            validate_sxp9_dma_in_place(raw.as_slice(), 7).unwrap_err(),
            FastPathError::PkuDomainMismatch { expected: 7, got: 4 }
        );

        // 6. Unknown opcode inside payload
        let mut bad_opcode = raw;
        bad_opcode.as_mut_slice()[FRAME_HEADER_LEN] = 0xEE;
        assert_eq!(
            validate_sxp9_dma_in_place(bad_opcode.as_slice(), 4).unwrap_err(),
            FastPathError::UnknownOpcode(0xEE)
        );

        // 7. Trailing unparsed payload bytes (payload_len inflated by 8)
        let mut trailing = raw;
        let orig_payload_len = (len - FRAME_HEADER_LEN) as u32;
        trailing.as_mut_slice()[8..12].copy_from_slice(&(orig_payload_len + 8).to_le_bytes());
        assert_eq!(
            validate_sxp9_dma_in_place(trailing.as_slice(), 4).unwrap_err(),
            FastPathError::TrailingPayloadBytes
        );

        // 8. Truncated buffer
        assert_eq!(
            validate_sxp9_dma_in_place(&raw.as_slice()[..len - 1], 4).unwrap_err(),
            FastPathError::TruncatedFrame
        );
    }

    #[test]
    fn loan_limit_max_loans_and_uncertain_quarantine_enforced() {
        let mut transport = MockDmaTransport::new();
        let mut fast = X9NicPkuFastPath::<4, 16>::new(13).unwrap();

        // Non-4KiB offset or size must be rejected immediately.
        assert_eq!(
            fast.lend_dma_pages(&mut transport, 1, 512, 4096, RingDirection::Rx)
                .unwrap_err(),
            FastPathError::UnalignedDmaOffsetOrSize
        );
        assert_eq!(
            fast.lend_dma_pages(&mut transport, 1, 0, 2048, RingDirection::Rx)
                .unwrap_err(),
            FastPathError::UnalignedDmaOffsetOrSize
        );

        // Fill all MAX_LOANS = 64 slots.
        let mut indices = [0usize; MAX_LOANS];
        for i in 0..MAX_LOANS {
            let dir = if i % 2 == 0 {
                RingDirection::Rx
            } else {
                RingDirection::Tx
            };
            indices[i] = fast
                .lend_dma_pages(&mut transport, 1, (i as u64) * 4096, 4096, dir)
                .unwrap();
        }
        assert_eq!(fast.dma_ring.active_loans(), MAX_LOANS);

        // 65th loan must fail with LoanBudgetExhausted.
        assert_eq!(
            fast.lend_dma_pages(&mut transport, 1, 64 * 4096, 4096, RingDirection::Rx)
                .unwrap_err(),
            FastPathError::LoanBudgetExhausted
        );
        assert_eq!(fast.telemetry.loans_rejected_budget, 1);

        // Returning slot 0 frees 1 budget slot; re-lend into it so all 64 slots
        // are occupied again before testing UNCERTAIN quarantine.
        fast.return_dma_loan(&mut transport, indices[0]).unwrap();
        assert_eq!(fast.dma_ring.active_loans(), MAX_LOANS - 1);
        let reused_slot = fast
            .lend_dma_pages(&mut transport, 1, 65 * 4096, 4096, RingDirection::Rx)
            .unwrap();
        assert_eq!(reused_slot, indices[0]);
        assert_eq!(fast.dma_ring.active_loans(), MAX_LOANS);

        // Slot 1 suffers an UNCERTAIN flush: it is permanently quarantined and
        // still occupies 1 unit of the 64-loan budget so the address is never reused.
        let bad_addr = fast.dma_ring.descriptor(indices[1]).unwrap().device_address;
        transport.fail_uncertain_on_addr = Some(bad_addr);
        assert_eq!(
            fast.return_dma_loan(&mut transport, indices[1]).unwrap_err(),
            FastPathError::UncertainFlush
        );
        assert_eq!(fast.dma_ring.active_loans(), MAX_LOANS - 1);
        assert_eq!(fast.dma_ring.quarantined_loans(), 1);
        assert_eq!(fast.dma_ring.occupied_budget(), MAX_LOANS);
        assert_eq!(
            fast.dma_ring.descriptor(indices[1]).unwrap().descriptor_state(),
            DescriptorState::RetiredUncertain
        );

        // Re-returning a quarantined slot must fail; acquiring another loan fails
        // because 63 active + 1 quarantined == MAX_LOANS.
        assert_eq!(
            fast.return_dma_loan(&mut transport, indices[1]).unwrap_err(),
            FastPathError::InvalidDescriptorState
        );
        assert_eq!(
            fast.lend_dma_pages(&mut transport, 1, 70 * 4096, 4096, RingDirection::Rx)
                .unwrap_err(),
            FastPathError::LoanBudgetExhausted
        );

        // Inactive IOMMU must refuse loans cleanly.
        let mut no_iommu_transport = MockDmaTransport::new();
        no_iommu_transport.iommu_active = false;
        let mut fast2 = X9NicPkuFastPath::<2, 8>::new(13).unwrap();
        assert_eq!(
            fast2
                .lend_dma_pages(&mut no_iommu_transport, 1, 0, 4096, RingDirection::Rx)
                .unwrap_err(),
            FastPathError::NoIommu
        );
    }

    #[test]
    fn target_organ_ro_pku_flip_window_limit_and_depth_guard() {
        let mut transport = MockDmaTransport::new();
        let mut fast = X9NicPkuFastPath::<4, 16>::new(13).unwrap();
        let target_pku = 8u8;
        let session_id = 0xDEAD_BEEF_1234;

        // Exceeding 128 MiB DMA window must be rejected.
        assert_eq!(
            fast.lend_dma_pages(
                &mut transport,
                1,
                0,
                DMA_WINDOW_BYTES + 4096,
                RingDirection::Rx
            )
            .unwrap_err(),
            FastPathError::DmaWindowExhausted
        );

        // Membrane depth exceeding MAX_MEMBRANE_DEPTH = 8 must be rejected.
        let (mut cur_id, mut cur_gen) = fast.membranes.create_root(target_pku, cap_rights::ALL).unwrap();
        for _ in 0..MAX_MEMBRANE_DEPTH {
            let (next_id, next_gen) = fast
                .membranes
                .derive_sub_membrane(cur_id, cur_gen, cap_rights::READ | cap_rights::DMA_RX)
                .unwrap();
            cur_id = next_id;
            cur_gen = next_gen;
        }
        assert_eq!(
            fast.membranes
                .derive_sub_membrane(cur_id, cur_gen, cap_rights::READ)
                .unwrap_err(),
            FastPathError::MembraneDepthExceeded
        );

        fast.cap_cache
            .insert(
                1,
                CapCacheEntry {
                    valid: true,
                    pku_domain: target_pku,
                    cap_generation: INITIAL_CAP_GENERATION,
                    membrane_id: cur_id,
                    session_id,
                    membrane_generation: cur_gen,
                    rights_mask: cap_rights::READ | cap_rights::DMA_RX,
                    expires_at_secs: 1000,
                },
                &fast.membranes,
            )
            .unwrap();

        let desc_idx = fast
            .lend_dma_pages(&mut transport, 2, 0, 4096, RingDirection::Rx)
            .unwrap();
        let mut rx_buf = PageAlignedDmaBuf::<4096>::zeroed();
        write_compound_sxp9_frame(
            rx_buf.as_mut_slice(),
            target_pku as u32,
            session_id,
            9,
            &[(Opcode::HashChunk, 1, b"chunk-bytes")],
        );

        let handoff = fast
            .receive_and_handoff_rx(
                1,
                desc_idx,
                rx_buf.as_slice(),
                session_id,
                INITIAL_CAP_GENERATION,
                cap_rights::READ | cap_rights::DMA_RX,
                target_pku,
                0,
                PkuPageOwnership::TargetOrganReadOnly,
                200,
            )
            .unwrap();

        assert!(pkru_allows_read(handoff.grant.target_pkru, target_pku));
        assert!(!pkru_allows_write(handoff.grant.target_pkru, target_pku));
        assert!(!pkru_allows_write(handoff.grant.target_pkru, 0));

        // Explicit per-entry O(1) revocation invalidates core 1 immediately.
        let bumped_gen = fast.cap_cache.revoke_entry(1, session_id).unwrap();
        assert_eq!(bumped_gen, INITIAL_CAP_GENERATION + 1);
        assert_eq!(
            fast.cap_cache
                .authorize_fast(
                    1,
                    session_id,
                    INITIAL_CAP_GENERATION,
                    cap_rights::READ,
                    target_pku,
                    200,
                    &fast.membranes,
                    &mut fast.telemetry,
                )
                .unwrap_err(),
            FastPathError::CapCacheMiss
        );
    }

    #[test]
    fn per_core_cap_cache_and_o1_membrane_revocation() {
        let mut fast = X9NicPkuFastPath::<8, 32>::new(13).unwrap();
        let pku = 3u8;

        let (root_id, root_gen) = fast.membranes.create_root(pku, cap_rights::ALL).unwrap();
        let (child_id, child_gen) = fast
            .membranes
            .derive_sub_membrane(root_id, root_gen, cap_rights::READ | cap_rights::DMA_RX)
            .unwrap();

        // Escalation above parent rights must be rejected.
        assert_eq!(
            fast.membranes
                .derive_sub_membrane(child_id, child_gen, cap_rights::READ | cap_rights::WRITE)
                .unwrap_err(),
            FastPathError::RightsEscalation
        );

        // Cache derived capability on two cores (core 0 and core 5).
        let entry = CapCacheEntry {
            valid: true,
            pku_domain: pku,
            cap_generation: INITIAL_CAP_GENERATION,
            membrane_id: child_id,
            session_id: 9001,
            membrane_generation: child_gen,
            rights_mask: cap_rights::READ | cap_rights::DMA_RX,
            expires_at_secs: 500,
        };
        fast.cap_cache.insert(0, entry, &fast.membranes).unwrap();
        fast.cap_cache.insert(5, entry, &fast.membranes).unwrap();

        assert!(fast
            .cap_cache
            .authorize_fast(
                0,
                9001,
                INITIAL_CAP_GENERATION,
                cap_rights::READ,
                pku,
                250,
                &fast.membranes,
                &mut fast.telemetry,
            )
            .is_ok());

        // Stale generation or expired timestamp must fail.
        assert_eq!(
            fast.cap_cache
                .authorize_fast(
                    0,
                    9001,
                    INITIAL_CAP_GENERATION + 1,
                    cap_rights::READ,
                    pku,
                    250,
                    &fast.membranes,
                    &mut fast.telemetry,
                )
                .unwrap_err(),
            FastPathError::CapGenerationMismatch
        );

        // O(1) root membrane revocation invalidates BOTH cores' cached child entries
        // without walking per-core tables!
        fast.membranes
            .revoke_membrane(root_id, &mut fast.telemetry)
            .unwrap();
        assert_eq!(fast.telemetry.membrane_revocations, 1);

        assert_eq!(
            fast.cap_cache
                .authorize_fast(
                    0,
                    9001,
                    INITIAL_CAP_GENERATION,
                    cap_rights::READ,
                    pku,
                    250,
                    &fast.membranes,
                    &mut fast.telemetry,
                )
                .unwrap_err(),
            FastPathError::MembraneRevoked
        );
        assert_eq!(
            fast.cap_cache
                .authorize_fast(
                    5,
                    9001,
                    INITIAL_CAP_GENERATION,
                    cap_rights::READ,
                    pku,
                    250,
                    &fast.membranes,
                    &mut fast.telemetry,
                )
                .unwrap_err(),
            FastPathError::MembraneRevoked
        );

        // Re-allocating the recycled root membrane slot gets a higher generation,
        // so the old child membrane remains permanently unusable.
        let (reused_id, reused_gen) = fast.membranes.create_root(pku, cap_rights::ALL).unwrap();
        assert_eq!(reused_id, root_id);
        assert!(reused_gen > root_gen);
        assert_eq!(
            fast.membranes
                .validate_chain(child_id, child_gen, cap_rights::READ, pku)
                .unwrap_err(),
            FastPathError::MembraneRevoked
        );
    }
}
