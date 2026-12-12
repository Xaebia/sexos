//! Zero-copy SASOS control-plane ring & RO-sealed payload arena (`cabaret-proto::sasos_ring`).
//!
//! Replaces loopback TCP `:4455` (OBS WebSocket v5) and stdio line-RPC pipes (`cabaret-ops`)
//! on same-host SexOS by pairing lock-free cache-line-aligned (`#[repr(C, align(64))]`)
//! single-producer / single-consumer ring descriptors (matching `sex-pdx::uiir` ordering) with
//! RO-sealed IEEE 802.3 CRC32 + PKRU-gated payload arenas (matching `sex-pku-arena`).
//!
//! Legacy OBS WebSocket v5 (`:4455`) and `cabaret-ops` line-RPC remain intact as explicit
//! remote/compatibility fallbacks while [`ControlTransportMode::SasosRing`] is preferred for
//! same-host control.

use alloc::format;
use alloc::string::{String, ToString};
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::fmt;
use core::sync::atomic::{AtomicU32, AtomicU64, Ordering};

use crate::json::JsonVal;
use crate::obs_ws::{ObsRequest, ObsResponse, ObsResponseData, ObsWsError};
use crate::script_rpc::{ScriptAction, ScriptRpcError, ScriptRpcMessage};

/// Hardware cache-line size (64 bytes on x86-64 and ARM64).
pub const CACHE_LINE_SIZE: usize = 64;

/// Minimum assignable x86-64 PKU key for isolated arenas (`1..=15`; key 0 is default/shared).
pub const MIN_PKU_KEY: u8 = 1;
/// Maximum x86-64 PKU key.
pub const MAX_PKU_KEY: u8 = 15;

/// Magic tag identifying a Cabaret SASOS control ring (`"CABCSOSR"`).
pub const CONTROL_RING_MAGIC: u64 = 0x5243_534F_5342_4143;
/// Wire version of the Cabaret SASOS control ring.
pub const CONTROL_RING_VERSION: u32 = 1;

/// Magic tag `"PKUR"` stored in every RO-sealed payload arena record header.
pub const CONTROL_ARENA_MAGIC: u32 = 0x504B_5552;
/// Fixed 16-byte on-wire record header size preceding every payload record.
pub const CONTROL_ARENA_HEADER_SIZE: usize = 16;
/// Required alignment of every record header in the payload arena.
pub const CONTROL_ARENA_HEADER_ALIGN: usize = 8;
/// Maximum capacity of a single control payload arena (16 MiB).
pub const MAX_CONTROL_ARENA_CAPACITY: usize = 16 * 1024 * 1024;
/// Default per-slot control payload arena capacity (4 KiB page).
pub const DEFAULT_SLOT_ARENA_BYTES: usize = 4096;

/// Default depth of a lock-free control ring (power of two).
pub const DEFAULT_CONTROL_RING_CAPACITY: usize = 64;
/// Maximum supported ring capacity (matching SexOS 256-entry ring convention).
pub const MAX_CONTROL_RING_CAPACITY: usize = 256;
/// Number of rotating RO-sealed payload arenas per direction in [`SasosControlEndpoint`].
pub const DEFAULT_ARENA_POOL_LEN: usize = 8;

/// IEEE 802.3 CRC-32 reflected polynomial (`0xEDB8_8320`).
const CRC32_POLY: u32 = 0xEDB8_8320;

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

/// Validates that `pku_key` is within `1..=15`.
#[inline]
pub fn validate_pku_key(pku_key: u8) -> Result<u8, SasosControlError> {
    if (MIN_PKU_KEY..=MAX_PKU_KEY).contains(&pku_key) {
        Ok(pku_key)
    } else {
        Err(SasosControlError::InvalidPkuKey(pku_key))
    }
}

/// Computes the least-privilege x86-64 `PKRU` bitmask granting strictly
/// read-only (`AD=0, WD=1`) access to `pku_key` while denying all other keys.
pub fn reader_pkru_mask(pku_key: u8) -> Result<u32, SasosControlError> {
    let key = validate_pku_key(pku_key)?;
    let ad_bit = 1u32 << ((key as u32) * 2);
    Ok(u32::MAX & !ad_bit)
}

/// Returns `true` iff `pkru` grants strictly read-only (`AD=0, WD=1`) access to `pku_key`.
#[inline]
pub fn pkru_is_read_only(pkru: u32, pku_key: u8) -> bool {
    if !(MIN_PKU_KEY..=MAX_PKU_KEY).contains(&pku_key) {
        return false;
    }
    let shift = (pku_key as u32) * 2;
    ((pkru >> shift) & 0b11) == 0b10
}

/// Returns the fully revoked `PKRU` mask (`AD=1, WD=1` for all 16 keys).
#[inline]
pub const fn revoked_pkru_mask() -> u32 {
    u32::MAX
}

/// Preferred transport mode for Cabaret control plane operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ControlTransportMode {
    /// Zero-copy SASOS control ring + RO-sealed payload arena (preferred same-host path).
    SasosRing,
    /// Legacy/remote OBS WebSocket v5 JSON protocol over TCP `:4455`.
    ObsWebSocket4455,
    /// Legacy out-of-process `cabaret-ops` JSON line-RPC over stdio pipes.
    ScriptLineRpcPipe,
}

impl ControlTransportMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SasosRing => "sasos-ring",
            Self::ObsWebSocket4455 => "obs-ws-v5",
            Self::ScriptLineRpcPipe => "cabaret-ops-pipe",
        }
    }

    pub fn from_str(s: &str) -> Option<Self> {
        match s {
            "sasos-ring" | "sasos" | "ring" => Some(Self::SasosRing),
            "obs-ws-v5" | "obs-ws" | "ws" | "4455" => Some(Self::ObsWebSocket4455),
            "cabaret-ops-pipe" | "pipe" | "stdio" => Some(Self::ScriptLineRpcPipe),
            _ => None,
        }
    }
}

/// Selects the active control transport, preferring [`ControlTransportMode::SasosRing`]
/// on same-host SexOS unless an explicit legacy fallback mode is requested.
#[inline]
pub const fn select_preferred_transport(
    same_host: bool,
    sasos_available: bool,
    explicit_override: Option<ControlTransportMode>,
) -> ControlTransportMode {
    if let Some(mode) = explicit_override {
        return mode;
    }
    if same_host && sasos_available {
        ControlTransportMode::SasosRing
    } else {
        ControlTransportMode::ObsWebSocket4455
    }
}

/// Descriptor flags stored in [`ControlRingDescriptor::flags`].
pub mod control_flags {
    /// Command/response fits completely inside the 64-byte descriptor (`arena_len == 0`).
    pub const INLINE_ONLY: u16 = 1 << 0;
    /// Payload resides in an accompanying RO-sealed [`ControlPayloadArena`].
    pub const HAS_SEALED_ARENA: u16 = 1 << 1;
    /// Descriptor represents a completion/response rather than a submission/request.
    pub const IS_RESPONSE: u16 = 1 << 2;
    /// Script batch should execute atomically with snapshot rollback on failure.
    pub const ATOMIC_BATCH: u16 = 1 << 3;
    /// Same-host PD capability verified by BOOT/PDX (no `:4455` SHA-256 challenge needed).
    pub const LOCAL_PD_CAP_VERIFIED: u16 = 1 << 4;
}

/// Compact 16-bit opcodes carried in [`ControlRingDescriptor::opcode`].
#[repr(u16)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ControlOpCode {
    Nop = 0,
    GetVersion = 1,
    GetSceneList = 2,
    SetCurrentProgramScene = 3,
    SetCurrentPreviewScene = 4,
    GetStudioModeEnabled = 5,
    SetStudioModeEnabled = 6,
    TriggerStudioModeTransition = 7,
    GetInputList = 8,
    GetInputMute = 9,
    SetInputMute = 10,
    ToggleInputMute = 11,
    GetInputVolume = 12,
    SetInputVolume = 13,
    GetSceneItemList = 14,
    SetSceneItemEnabled = 15,
    SetSceneItemTransform = 16,
    GetStreamStatus = 17,
    StartStream = 18,
    StopStream = 19,
    ToggleStream = 20,
    GetRecordStatus = 21,
    StartRecord = 22,
    StopRecord = 23,
    ToggleRecordPause = 24,
    SaveReplayBuffer = 25,
    GetVirtualCamStatus = 26,
    ToggleVirtualCam = 27,
    GetSourceFilterList = 28,
    SetSourceFilterEnabled = 29,
    CustomObs = 30,
    ScriptBatch = 31,
    ScriptBatchResult = 32,
    PresentationNextStep = 33,
    PresentationPrevStep = 34,
    PresentationGetState = 35,
    ObsResponse = 36,
}

impl ControlOpCode {
    pub const fn from_u16(raw: u16) -> Option<Self> {
        match raw {
            0 => Some(Self::Nop),
            1 => Some(Self::GetVersion),
            2 => Some(Self::GetSceneList),
            3 => Some(Self::SetCurrentProgramScene),
            4 => Some(Self::SetCurrentPreviewScene),
            5 => Some(Self::GetStudioModeEnabled),
            6 => Some(Self::SetStudioModeEnabled),
            7 => Some(Self::TriggerStudioModeTransition),
            8 => Some(Self::GetInputList),
            9 => Some(Self::GetInputMute),
            10 => Some(Self::SetInputMute),
            11 => Some(Self::ToggleInputMute),
            12 => Some(Self::GetInputVolume),
            13 => Some(Self::SetInputVolume),
            14 => Some(Self::GetSceneItemList),
            15 => Some(Self::SetSceneItemEnabled),
            16 => Some(Self::SetSceneItemTransform),
            17 => Some(Self::GetStreamStatus),
            18 => Some(Self::StartStream),
            19 => Some(Self::StopStream),
            20 => Some(Self::ToggleStream),
            21 => Some(Self::GetRecordStatus),
            22 => Some(Self::StartRecord),
            23 => Some(Self::StopRecord),
            24 => Some(Self::ToggleRecordPause),
            25 => Some(Self::SaveReplayBuffer),
            26 => Some(Self::GetVirtualCamStatus),
            27 => Some(Self::ToggleVirtualCam),
            28 => Some(Self::GetSourceFilterList),
            29 => Some(Self::SetSourceFilterEnabled),
            30 => Some(Self::CustomObs),
            31 => Some(Self::ScriptBatch),
            32 => Some(Self::ScriptBatchResult),
            33 => Some(Self::PresentationNextStep),
            34 => Some(Self::PresentationPrevStep),
            35 => Some(Self::PresentationGetState),
            36 => Some(Self::ObsResponse),
            _ => None,
        }
    }

    pub const fn from_obs_request(req: &ObsRequest) -> Self {
        match req {
            ObsRequest::GetVersion => Self::GetVersion,
            ObsRequest::GetSceneList => Self::GetSceneList,
            ObsRequest::SetCurrentProgramScene { .. } => Self::SetCurrentProgramScene,
            ObsRequest::SetCurrentPreviewScene { .. } => Self::SetCurrentPreviewScene,
            ObsRequest::GetStudioModeEnabled => Self::GetStudioModeEnabled,
            ObsRequest::SetStudioModeEnabled { .. } => Self::SetStudioModeEnabled,
            ObsRequest::TriggerStudioModeTransition => Self::TriggerStudioModeTransition,
            ObsRequest::GetInputList { .. } => Self::GetInputList,
            ObsRequest::GetInputMute { .. } => Self::GetInputMute,
            ObsRequest::SetInputMute { .. } => Self::SetInputMute,
            ObsRequest::ToggleInputMute { .. } => Self::ToggleInputMute,
            ObsRequest::GetInputVolume { .. } => Self::GetInputVolume,
            ObsRequest::SetInputVolume { .. } => Self::SetInputVolume,
            ObsRequest::GetSceneItemList { .. } => Self::GetSceneItemList,
            ObsRequest::SetSceneItemEnabled { .. } => Self::SetSceneItemEnabled,
            ObsRequest::SetSceneItemTransform { .. } => Self::SetSceneItemTransform,
            ObsRequest::GetStreamStatus => Self::GetStreamStatus,
            ObsRequest::StartStream => Self::StartStream,
            ObsRequest::StopStream => Self::StopStream,
            ObsRequest::ToggleStream => Self::ToggleStream,
            ObsRequest::GetRecordStatus => Self::GetRecordStatus,
            ObsRequest::StartRecord => Self::StartRecord,
            ObsRequest::StopRecord => Self::StopRecord,
            ObsRequest::ToggleRecordPause => Self::ToggleRecordPause,
            ObsRequest::SaveReplayBuffer => Self::SaveReplayBuffer,
            ObsRequest::GetVirtualCamStatus => Self::GetVirtualCamStatus,
            ObsRequest::ToggleVirtualCam => Self::ToggleVirtualCam,
            ObsRequest::GetSourceFilterList { .. } => Self::GetSourceFilterList,
            ObsRequest::SetSourceFilterEnabled { .. } => Self::SetSourceFilterEnabled,
            ObsRequest::Custom { .. } => Self::CustomObs,
        }
    }
}

/// Errors returned by SASOS control ring and RO-sealed payload arena operations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SasosControlError {
    InvalidPkuKey(u8),
    InvalidGeneration,
    InvalidBaseAddress(u64),
    InvalidCapacity(usize),
    RingFull,
    RingUninitialized,
    Order { expected: u64, got: u64 },
    EpochRegressed { current: u64, got: u64 },
    SequenceExhausted,
    OutOfArenaCapacity { needed: usize, available: usize },
    AlreadySealed,
    NotSealed,
    Revoked,
    StaleGeneration { expected: u64, found: u64 },
    HandleMismatch,
    UnsafePkruMask(u32),
    CrcMismatch { expected: u32, actual: u32 },
    ReadersStillActive(u32),
    TooManyReaders,
    InvalidLease,
    GenerationOverflow,
    CorruptRecordMagic(u32),
    CorruptRecordBounds,
    UnknownOpCode(u16),
    BufferTooShort,
    InvalidPayload(String),
}

impl fmt::Display for SasosControlError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidPkuKey(k) => write!(f, "invalid PKU key {k} (expected 1..=15)"),
            Self::InvalidGeneration => f.write_str("generation must be non-zero"),
            Self::InvalidBaseAddress(a) => write!(f, "invalid base address 0x{a:x}"),
            Self::InvalidCapacity(c) => write!(f, "invalid capacity {c}"),
            Self::RingFull => f.write_str("control ring is full"),
            Self::RingUninitialized => f.write_str("control ring is uninitialized"),
            Self::Order { expected, got } => {
                write!(f, "control ring sequence out of order: expected {expected}, got {got}")
            }
            Self::EpochRegressed { current, got } => {
                write!(f, "control ring epoch regressed: current {current}, got {got}")
            }
            Self::SequenceExhausted => f.write_str("control ring sequence space exhausted"),
            Self::OutOfArenaCapacity { needed, available } => {
                write!(f, "control payload arena full: needed {needed}, available {available}")
            }
            Self::AlreadySealed => f.write_str("control payload arena already sealed read-only"),
            Self::NotSealed => f.write_str("control payload arena is not sealed"),
            Self::Revoked => f.write_str("control payload arena generation was revoked"),
            Self::StaleGeneration { expected, found } => {
                write!(f, "stale arena generation: expected {expected}, found {found}")
            }
            Self::HandleMismatch => f.write_str("sealed payload handle metadata mismatch"),
            Self::UnsafePkruMask(mask) => {
                write!(f, "unsafe PKRU mask 0x{mask:08x}: expected strictly read-only AD=0,WD=1")
            }
            Self::CrcMismatch { expected, actual } => {
                write!(f, "CRC32 mismatch: expected 0x{expected:08x}, got 0x{actual:08x}")
            }
            Self::ReadersStillActive(n) => {
                write!(f, "cannot reclaim sealed arena while {n} readers hold active leases")
            }
            Self::TooManyReaders => f.write_str("active reader count overflow"),
            Self::InvalidLease => f.write_str("invalid reader lease"),
            Self::GenerationOverflow => f.write_str("arena generation overflow"),
            Self::CorruptRecordMagic(m) => write!(f, "corrupt record magic 0x{m:08x}"),
            Self::CorruptRecordBounds => f.write_str("corrupt record bounds"),
            Self::UnknownOpCode(op) => write!(f, "unknown control opcode {op}"),
            Self::BufferTooShort => f.write_str("descriptor byte buffer shorter than 64 bytes"),
            Self::InvalidPayload(msg) => write!(f, "invalid control payload: {msg}"),
        }
    }
}

impl From<ObsWsError> for SasosControlError {
    fn from(err: ObsWsError) -> Self {
        Self::InvalidPayload(format!("{err}"))
    }
}

impl From<ScriptRpcError> for SasosControlError {
    fn from(err: ScriptRpcError) -> Self {
        Self::InvalidPayload(format!("{err}"))
    }
}

/// Cache-line-aligned ring header written exclusively by the producer (`#[repr(C, align(64))]`).
#[repr(C, align(64))]
pub struct ControlRingHeader {
    pub magic: AtomicU64,
    pub version: AtomicU32,
    pub capacity: u32,
    pub producer_pd: u32,
    pub consumer_pd: u32,
    pub pku_key: u8,
    _pad0: [u8; 3],
    _pad1: u32,
    pub epoch: AtomicU64,
    pub committed: AtomicU64,
    _reserved: [u64; 2],
}

/// Cache-line-aligned consumer cursor page written exclusively by the consumer (`#[repr(C, align(64))]`).
#[repr(C, align(64))]
pub struct ControlRingCursor {
    pub consumed: AtomicU64,
    pub rejected: AtomicU64,
    _reserved: [u64; 6],
}

/// Exact 64-byte cache-line-aligned control descriptor (`#[repr(C, align(64))]`).
///
/// Mirrors `sex-pdx::uiir::Record` ordering (`sequence`, `epoch`) paired with
/// `sex-pku-arena` zero-copy RO payload references (`arena_offset`, `arena_len`,
/// `integrity` carrying CRC32 + `reader_pkru_mask`).
#[repr(C, align(64))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ControlRingDescriptor {
    pub sequence: u64,
    pub epoch: u64,
    pub opcode: u16,
    pub flags: u16,
    pub status_code: u32,
    pub correlation_id: u64,
    pub arena_offset: u32,
    pub arena_len: u32,
    pub arg0: u64,
    pub arg1: u64,
    pub integrity: u64,
}

/// Cache-line-aligned atomic backing slot for one [`ControlRingDescriptor`].
#[repr(C, align(64))]
pub struct ControlRingSlot {
    words: [AtomicU64; 8],
}

const _: () = assert!(core::mem::size_of::<ControlRingHeader>() == CACHE_LINE_SIZE);
const _: () = assert!(core::mem::align_of::<ControlRingHeader>() == CACHE_LINE_SIZE);
const _: () = assert!(core::mem::size_of::<ControlRingCursor>() == CACHE_LINE_SIZE);
const _: () = assert!(core::mem::align_of::<ControlRingCursor>() == CACHE_LINE_SIZE);
const _: () = assert!(core::mem::size_of::<ControlRingDescriptor>() == CACHE_LINE_SIZE);
const _: () = assert!(core::mem::align_of::<ControlRingDescriptor>() == CACHE_LINE_SIZE);
const _: () = assert!(core::mem::size_of::<ControlRingSlot>() == CACHE_LINE_SIZE);
const _: () = assert!(core::mem::align_of::<ControlRingSlot>() == CACHE_LINE_SIZE);

impl ControlRingSlot {
    fn zeroed() -> Self {
        Self {
            words: [
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
            ],
        }
    }

    fn store_relaxed(&self, desc: &ControlRingDescriptor) {
        let words = desc.to_words();
        for (slot_w, val) in self.words.iter().zip(words.iter()) {
            slot_w.store(*val, Ordering::Relaxed);
        }
    }

    fn load_relaxed(&self) -> ControlRingDescriptor {
        let mut words = [0u64; 8];
        for (dst, slot_w) in words.iter_mut().zip(self.words.iter()) {
            *dst = slot_w.load(Ordering::Relaxed);
        }
        ControlRingDescriptor::from_words(words)
    }
}

impl ControlRingDescriptor {
    /// Packs CRC-32 and `reader_pkru_mask` into the 64-bit `integrity` field.
    #[inline]
    pub const fn pack_integrity(crc32: u32, reader_pkru_mask: u32) -> u64 {
        (crc32 as u64) | ((reader_pkru_mask as u64) << 32)
    }

    /// Extracts the IEEE 802.3 CRC-32 tag from `integrity`.
    #[inline]
    pub const fn crc32(&self) -> u32 {
        self.integrity as u32
    }

    /// Extracts the `PKRU` read-only bitmask from `integrity`.
    #[inline]
    pub const fn reader_pkru_mask(&self) -> u32 {
        (self.integrity >> 32) as u32
    }

    /// Encodes the descriptor into eight 64-bit little-endian-equivalent words.
    #[inline]
    pub const fn to_words(&self) -> [u64; 8] {
        let w2 = (self.opcode as u64)
            | ((self.flags as u64) << 16)
            | ((self.status_code as u64) << 32);
        let w4 = (self.arena_offset as u64) | ((self.arena_len as u64) << 32);
        [
            self.sequence,
            self.epoch,
            w2,
            self.correlation_id,
            w4,
            self.arg0,
            self.arg1,
            self.integrity,
        ]
    }

    /// Decodes eight 64-bit words into a [`ControlRingDescriptor`].
    #[inline]
    pub const fn from_words(words: [u64; 8]) -> Self {
        Self {
            sequence: words[0],
            epoch: words[1],
            opcode: words[2] as u16,
            flags: (words[2] >> 16) as u16,
            status_code: (words[2] >> 32) as u32,
            correlation_id: words[3],
            arena_offset: words[4] as u32,
            arena_len: (words[4] >> 32) as u32,
            arg0: words[5],
            arg1: words[6],
            integrity: words[7],
        }
    }

    /// Serializes the descriptor into an exact 64-byte little-endian frame.
    pub fn to_bytes(&self) -> [u8; CACHE_LINE_SIZE] {
        let mut out = [0u8; CACHE_LINE_SIZE];
        for (i, word) in self.to_words().iter().enumerate() {
            out[i * 8..(i + 1) * 8].copy_from_slice(&word.to_le_bytes());
        }
        out
    }

    /// Deserializes an exact 64-byte little-endian frame into a [`ControlRingDescriptor`].
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, SasosControlError> {
        if bytes.len() < CACHE_LINE_SIZE {
            return Err(SasosControlError::BufferTooShort);
        }
        let mut words = [0u64; 8];
        for (i, w) in words.iter_mut().enumerate() {
            let off = i * 8;
            *w = u64::from_le_bytes([
                bytes[off],
                bytes[off + 1],
                bytes[off + 2],
                bytes[off + 3],
                bytes[off + 4],
                bytes[off + 5],
                bytes[off + 6],
                bytes[off + 7],
            ]);
        }
        Ok(Self::from_words(words))
    }
}

/// Shared memory region backing one lock-free UiIR-ordered SPSC control ring.
pub struct ControlRingRegion {
    header: ControlRingHeader,
    cursor: ControlRingCursor,
    slots: Vec<ControlRingSlot>,
}

impl ControlRingRegion {
    /// Creates a new initialized control ring region with power-of-two `capacity` in `2..=256`.
    pub fn new(
        producer_pd: u32,
        consumer_pd: u32,
        pku_key: u8,
        capacity: usize,
    ) -> Result<Arc<Self>, SasosControlError> {
        let pku_key = validate_pku_key(pku_key)?;
        if !capacity.is_power_of_two() || !(2..=MAX_CONTROL_RING_CAPACITY).contains(&capacity) {
            return Err(SasosControlError::InvalidCapacity(capacity));
        }
        let mut slots = Vec::with_capacity(capacity);
        for _ in 0..capacity {
            slots.push(ControlRingSlot::zeroed());
        }
        Ok(Arc::new(Self {
            header: ControlRingHeader {
                magic: AtomicU64::new(CONTROL_RING_MAGIC),
                version: AtomicU32::new(CONTROL_RING_VERSION),
                capacity: capacity as u32,
                producer_pd,
                consumer_pd,
                pku_key,
                _pad0: [0; 3],
                _pad1: 0,
                epoch: AtomicU64::new(0),
                committed: AtomicU64::new(0),
                _reserved: [0; 2],
            },
            cursor: ControlRingCursor {
                consumed: AtomicU64::new(0),
                rejected: AtomicU64::new(0),
                _reserved: [0; 6],
            },
            slots,
        }))
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        self.slots.len()
    }

    #[inline]
    pub fn pku_key(&self) -> u8 {
        self.header.pku_key
    }

    #[inline]
    pub fn committed(&self) -> u64 {
        self.header.committed.load(Ordering::Acquire)
    }

    #[inline]
    pub fn consumed(&self) -> u64 {
        self.cursor.consumed.load(Ordering::Acquire)
    }

    #[inline]
    pub fn epoch(&self) -> u64 {
        self.header.epoch.load(Ordering::Acquire)
    }
}

/// Producer endpoint for a [`ControlRingRegion`] (`sex-pdx::uiir::Producer` semantics).
#[derive(Clone)]
pub struct ControlRingProducer {
    region: Arc<ControlRingRegion>,
    next: u64,
    epoch: u64,
}

impl ControlRingProducer {
    pub fn attach(region: Arc<ControlRingRegion>) -> Self {
        let next = region.header.committed.load(Ordering::Relaxed) + 1;
        let epoch = region.header.epoch.load(Ordering::Relaxed);
        Self { region, next, epoch }
    }

    /// Stages a descriptor in the current uncommitted epoch.
    #[allow(clippy::too_many_arguments)]
    pub fn stage(
        &mut self,
        opcode: ControlOpCode,
        flags: u16,
        status_code: u32,
        correlation_id: u64,
        arena_offset: u32,
        arena_len: u32,
        arg0: u64,
        arg1: u64,
        integrity: u64,
    ) -> Result<ControlRingDescriptor, SasosControlError> {
        if self.next.checked_add(1).is_none() {
            return Err(SasosControlError::SequenceExhausted);
        }
        let consumed = self.region.cursor.consumed.load(Ordering::Acquire);
        let committed = self.region.header.committed.load(Ordering::Relaxed);
        let consumed = consumed.min(committed);
        let cap = self.region.capacity() as u64;
        if self.next - consumed > cap {
            return Err(SasosControlError::RingFull);
        }
        let desc = ControlRingDescriptor {
            sequence: self.next,
            epoch: self.epoch + 1,
            opcode: opcode as u16,
            flags,
            status_code,
            correlation_id,
            arena_offset,
            arena_len,
            arg0,
            arg1,
            integrity,
        };
        let slot_idx = ((self.next - 1) % cap) as usize;
        self.region.slots[slot_idx].store_relaxed(&desc);
        self.next += 1;
        Ok(desc)
    }

    /// Commits all staged descriptors as one atomic UiIR epoch with `Ordering::Release`.
    pub fn commit(&mut self) -> u64 {
        let last = self.next - 1;
        let committed = self.region.header.committed.load(Ordering::Relaxed);
        if last == committed {
            return self.epoch;
        }
        self.epoch += 1;
        self.region.header.epoch.store(self.epoch, Ordering::Relaxed);
        self.region.header.committed.store(last, Ordering::Release);
        self.epoch
    }

    /// Stages and immediately commits a single descriptor.
    #[allow(clippy::too_many_arguments)]
    pub fn push_and_commit(
        &mut self,
        opcode: ControlOpCode,
        flags: u16,
        status_code: u32,
        correlation_id: u64,
        arena_offset: u32,
        arena_len: u32,
        arg0: u64,
        arg1: u64,
        integrity: u64,
    ) -> Result<ControlRingDescriptor, SasosControlError> {
        let desc = self.stage(
            opcode,
            flags,
            status_code,
            correlation_id,
            arena_offset,
            arena_len,
            arg0,
            arg1,
            integrity,
        )?;
        self.commit();
        Ok(desc)
    }

    pub fn staged(&self) -> u64 {
        self.next - 1 - self.region.header.committed.load(Ordering::Relaxed)
    }
}

/// Consumer endpoint for a [`ControlRingRegion`] (`sex-pdx::uiir::Consumer` semantics).
#[derive(Clone)]
pub struct ControlRingConsumer {
    region: Arc<ControlRingRegion>,
    expected: u64,
    epoch: u64,
}

impl ControlRingConsumer {
    pub fn attach(region: Arc<ControlRingRegion>) -> Self {
        let expected = region.cursor.consumed.load(Ordering::Relaxed) + 1;
        Self {
            region,
            expected,
            epoch: 0,
        }
    }

    /// Polls the next committed descriptor, enforcing contiguous sequence and non-decreasing epoch.
    pub fn poll(&mut self) -> Result<Option<ControlRingDescriptor>, SasosControlError> {
        let hdr = &self.region.header;
        if hdr.magic.load(Ordering::Acquire) != CONTROL_RING_MAGIC {
            return Ok(None);
        }
        if hdr.version.load(Ordering::Relaxed) != CONTROL_RING_VERSION {
            return Err(SasosControlError::RingUninitialized);
        }
        let committed = hdr.committed.load(Ordering::Acquire);
        if self.expected > committed {
            return Ok(None);
        }
        let cap = self.region.capacity() as u64;
        let slot_idx = ((self.expected - 1) % cap) as usize;
        let desc = self.region.slots[slot_idx].load_relaxed();
        if desc.sequence != self.expected {
            self.region.cursor.rejected.fetch_add(1, Ordering::Relaxed);
            return Err(SasosControlError::Order {
                expected: self.expected,
                got: desc.sequence,
            });
        }
        if desc.epoch < self.epoch {
            self.region.cursor.rejected.fetch_add(1, Ordering::Relaxed);
            return Err(SasosControlError::EpochRegressed {
                current: self.epoch,
                got: desc.epoch,
            });
        }
        self.epoch = desc.epoch;
        self.region
            .cursor
            .consumed
            .store(self.expected, Ordering::Release);
        self.expected += 1;
        Ok(Some(desc))
    }

    pub fn consumed(&self) -> u64 {
        self.expected - 1
    }

    pub fn epoch(&self) -> u64 {
        self.epoch
    }
}

// ---------------------------------------------------------------------------
// RO-Sealed Control Payload Arena (sex-pku-arena semantics)
// ---------------------------------------------------------------------------

/// Lifecycle state of an RO-sealed control payload arena.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PayloadArenaState {
    Mutable,
    SealedReadOnly,
    Revoked,
}

/// Receipt returned when writing a payload record into [`ControlPayloadArena`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PayloadRecordHandle {
    pub index: u32,
    pub header_offset: u32,
    pub payload_offset: u32,
    pub payload_len: u32,
}

/// Cross-PD reader lease token tracking an active remote reader on a sealed payload arena.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PayloadReaderLease {
    pub reader_pd: u32,
    pub generation: u64,
}

/// Immutable capability descriptor emitted by [`ControlPayloadArena::seal_read_only`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SealedPayloadHandle {
    pub owner_pd: u32,
    pub pku_key: u8,
    pub generation: u64,
    pub base_vaddr: u64,
    pub used_bytes: usize,
    pub capacity: usize,
    pub record_count: u32,
    pub crc32: u32,
    pub reader_pkru_mask: u32,
}

/// Zero-copy read-only payload arena matching `sex-pku-arena` sealing and lease semantics.
pub struct ControlPayloadArena {
    owner_pd: u32,
    pku_key: u8,
    generation: u64,
    base_vaddr: u64,
    state: PayloadArenaState,
    buf: Vec<u8>,
    cursor: usize,
    record_count: u32,
    sealed_crc32: u32,
    active_readers: Arc<AtomicU32>,
}

impl Clone for ControlPayloadArena {
    fn clone(&self) -> Self {
        Self {
            owner_pd: self.owner_pd,
            pku_key: self.pku_key,
            generation: self.generation,
            base_vaddr: self.base_vaddr,
            state: self.state,
            buf: self.buf.clone(),
            cursor: self.cursor,
            record_count: self.record_count,
            sealed_crc32: self.sealed_crc32,
            active_readers: Arc::new(AtomicU32::new(0)),
        }
    }
}

#[inline]
fn align_up_8(offset: usize) -> Option<usize> {
    offset.checked_add(CONTROL_ARENA_HEADER_ALIGN - 1).map(|v| v & !(CONTROL_ARENA_HEADER_ALIGN - 1))
}

impl ControlPayloadArena {
    /// Creates a mutable PKU-keyed control payload arena.
    pub fn new(
        owner_pd: u32,
        pku_key: u8,
        generation: u64,
        base_vaddr: u64,
        capacity: usize,
    ) -> Result<Self, SasosControlError> {
        let pku_key = validate_pku_key(pku_key)?;
        if generation == 0 {
            return Err(SasosControlError::InvalidGeneration);
        }
        if base_vaddr == 0 || (base_vaddr % (CONTROL_ARENA_HEADER_ALIGN as u64)) != 0 {
            return Err(SasosControlError::InvalidBaseAddress(base_vaddr));
        }
        if !(CONTROL_ARENA_HEADER_SIZE..=MAX_CONTROL_ARENA_CAPACITY).contains(&capacity) {
            return Err(SasosControlError::InvalidCapacity(capacity));
        }
        Ok(Self {
            owner_pd,
            pku_key,
            generation,
            base_vaddr,
            state: PayloadArenaState::Mutable,
            buf: vec![0u8; capacity],
            cursor: 0,
            record_count: 0,
            sealed_crc32: 0,
            active_readers: Arc::new(AtomicU32::new(0)),
        })
    }

    pub fn generation(&self) -> u64 {
        self.generation
    }

    pub fn pku_key(&self) -> u8 {
        self.pku_key
    }

    pub fn state(&self) -> PayloadArenaState {
        self.state
    }

    pub fn capacity(&self) -> usize {
        self.buf.len()
    }

    pub fn used_bytes(&self) -> usize {
        self.cursor
    }

    pub fn active_readers(&self) -> u32 {
        self.active_readers.load(Ordering::Acquire)
    }

    pub fn can_reclaim(&self) -> bool {
        match self.state {
            PayloadArenaState::Mutable => true,
            PayloadArenaState::SealedReadOnly => self.active_readers() == 0,
            PayloadArenaState::Revoked => true,
        }
    }

    fn ensure_mutable(&self) -> Result<(), SasosControlError> {
        match self.state {
            PayloadArenaState::Mutable => Ok(()),
            PayloadArenaState::SealedReadOnly => Err(SasosControlError::AlreadySealed),
            PayloadArenaState::Revoked => Err(SasosControlError::Revoked),
        }
    }

    /// Writes an 8-byte aligned payload record directly into the arena backing buffer.
    pub fn write_payload(
        &mut self,
        flags: u16,
        payload: &[u8],
    ) -> Result<PayloadRecordHandle, SasosControlError> {
        self.ensure_mutable()?;
        let header_offset = align_up_8(self.cursor).ok_or(SasosControlError::OutOfArenaCapacity {
            needed: usize::MAX,
            available: self.buf.len().saturating_sub(self.cursor),
        })?;
        let payload_offset = header_offset
            .checked_add(CONTROL_ARENA_HEADER_SIZE)
            .ok_or(SasosControlError::OutOfArenaCapacity {
                needed: usize::MAX,
                available: self.buf.len().saturating_sub(self.cursor),
            })?;
        let end_offset = payload_offset
            .checked_add(payload.len())
            .ok_or(SasosControlError::OutOfArenaCapacity {
                needed: usize::MAX,
                available: self.buf.len().saturating_sub(self.cursor),
            })?;
        if end_offset > self.buf.len() {
            return Err(SasosControlError::OutOfArenaCapacity {
                needed: end_offset.saturating_sub(self.cursor),
                available: self.buf.len().saturating_sub(self.cursor),
            });
        }
        let header_offset_u32 = u32::try_from(header_offset).map_err(|_| {
            SasosControlError::OutOfArenaCapacity {
                needed: end_offset,
                available: self.buf.len().saturating_sub(self.cursor),
            }
        })?;
        let payload_offset_u32 = u32::try_from(payload_offset).map_err(|_| {
            SasosControlError::OutOfArenaCapacity {
                needed: end_offset,
                available: self.buf.len().saturating_sub(self.cursor),
            }
        })?;
        let payload_len_u32 = u32::try_from(payload.len()).map_err(|_| {
            SasosControlError::OutOfArenaCapacity {
                needed: payload.len(),
                available: self.buf.len().saturating_sub(self.cursor),
            }
        })?;

        self.buf[self.cursor..payload_offset].fill(0);
        let hdr = &mut self.buf[header_offset..payload_offset];
        hdr[0..4].copy_from_slice(&CONTROL_ARENA_MAGIC.to_le_bytes());
        hdr[4..6].copy_from_slice(&1u16.to_le_bytes());
        hdr[6..8].copy_from_slice(&flags.to_le_bytes());
        hdr[8..12].copy_from_slice(&payload_offset_u32.to_le_bytes());
        hdr[12..16].copy_from_slice(&payload_len_u32.to_le_bytes());
        self.buf[payload_offset..end_offset].copy_from_slice(payload);

        let index = self.record_count;
        self.cursor = end_offset;
        self.record_count = self.record_count.saturating_add(1);
        Ok(PayloadRecordHandle {
            index,
            header_offset: header_offset_u32,
            payload_offset: payload_offset_u32,
            payload_len: payload_len_u32,
        })
    }

    /// Permanently seals this generation read-only with IEEE 802.3 CRC-32 and `PKRU` `AD=0, WD=1`.
    pub fn seal_read_only(&mut self) -> Result<SealedPayloadHandle, SasosControlError> {
        self.ensure_mutable()?;
        let crc32 = crc32_ieee(&self.buf[..self.cursor]);
        let reader_pkru = reader_pkru_mask(self.pku_key)?;
        self.sealed_crc32 = crc32;
        self.state = PayloadArenaState::SealedReadOnly;
        Ok(SealedPayloadHandle {
            owner_pd: self.owner_pd,
            pku_key: self.pku_key,
            generation: self.generation,
            base_vaddr: self.base_vaddr,
            used_bytes: self.cursor,
            capacity: self.buf.len(),
            record_count: self.record_count,
            crc32,
            reader_pkru_mask: reader_pkru,
        })
    }

    /// Validates `handle` and opens a zero-copy RO view borrowing the sealed buffer directly.
    pub fn open_view<'a>(
        &'a self,
        handle: &SealedPayloadHandle,
    ) -> Result<SealedPayloadView<'a>, SasosControlError> {
        self.validate_handle(handle)?;
        let prev = self.active_readers.fetch_add(1, Ordering::AcqRel);
        if prev == u32::MAX {
            self.active_readers.fetch_sub(1, Ordering::Release);
            return Err(SasosControlError::TooManyReaders);
        }
        Ok(SealedPayloadView {
            buf: &self.buf[..self.cursor],
            handle: *handle,
            bytes_copied: 0,
            lease_counter: Some(&self.active_readers),
        })
    }

    /// Acquires a non-borrowing cross-PD reader lease on this sealed arena.
    pub fn acquire_ipc_lease(
        &self,
        reader_pd: u32,
        handle: &SealedPayloadHandle,
    ) -> Result<PayloadReaderLease, SasosControlError> {
        self.validate_handle(handle)?;
        let prev = self.active_readers.fetch_add(1, Ordering::AcqRel);
        if prev == u32::MAX {
            self.active_readers.fetch_sub(1, Ordering::Release);
            return Err(SasosControlError::TooManyReaders);
        }
        Ok(PayloadReaderLease {
            reader_pd,
            generation: self.generation,
        })
    }

    /// Releases a previously acquired cross-PD [`PayloadReaderLease`].
    pub fn release_ipc_lease(&self, lease: PayloadReaderLease) -> Result<(), SasosControlError> {
        if lease.generation != self.generation {
            return Err(SasosControlError::StaleGeneration {
                expected: self.generation,
                found: lease.generation,
            });
        }
        let mut cur = self.active_readers.load(Ordering::Acquire);
        loop {
            if cur == 0 {
                return Err(SasosControlError::InvalidLease);
            }
            match self.active_readers.compare_exchange_weak(
                cur,
                cur - 1,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return Ok(()),
                Err(next) => cur = next,
            }
        }
    }

    /// Opens a zero-copy RO view validated only by descriptor CRC-32 + PKRU mask + active state.
    pub fn open_view_by_integrity<'a>(
        &'a self,
        expected_crc32: u32,
        expected_pkru_mask: u32,
        expected_generation: u64,
    ) -> Result<SealedPayloadView<'a>, SasosControlError> {
        let handle = SealedPayloadHandle {
            owner_pd: self.owner_pd,
            pku_key: self.pku_key,
            generation: expected_generation,
            base_vaddr: self.base_vaddr,
            used_bytes: self.cursor,
            capacity: self.buf.len(),
            record_count: self.record_count,
            crc32: expected_crc32,
            reader_pkru_mask: expected_pkru_mask,
        };
        self.open_view(&handle)
    }

    fn validate_handle(&self, handle: &SealedPayloadHandle) -> Result<(), SasosControlError> {
        match self.state {
            PayloadArenaState::Mutable => return Err(SasosControlError::NotSealed),
            PayloadArenaState::Revoked => return Err(SasosControlError::Revoked),
            PayloadArenaState::SealedReadOnly => {}
        }
        if handle.generation != self.generation {
            return Err(SasosControlError::StaleGeneration {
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
            return Err(SasosControlError::HandleMismatch);
        }
        if !pkru_is_read_only(handle.reader_pkru_mask, handle.pku_key) {
            return Err(SasosControlError::UnsafePkruMask(handle.reader_pkru_mask));
        }
        let actual_crc = crc32_ieee(&self.buf[..self.cursor]);
        if actual_crc != handle.crc32 || actual_crc != self.sealed_crc32 {
            return Err(SasosControlError::CrcMismatch {
                expected: handle.crc32,
                actual: actual_crc,
            });
        }
        Ok(())
    }

    /// Revokes the current arena generation, refusing all new reader views.
    pub fn revoke(&mut self) -> Result<(), SasosControlError> {
        if self.state == PayloadArenaState::Revoked {
            return Err(SasosControlError::Revoked);
        }
        self.state = PayloadArenaState::Revoked;
        Ok(())
    }

    /// Reclaims and scrubs the arena for the next generation once `active_readers == 0`.
    pub fn reclaim_for_next_generation(&mut self) -> Result<u64, SasosControlError> {
        if !self.can_reclaim() {
            return Err(SasosControlError::ReadersStillActive(self.active_readers()));
        }
        let next_gen = self
            .generation
            .checked_add(1)
            .ok_or(SasosControlError::GenerationOverflow)?;
        self.buf[..self.cursor].fill(0);
        self.generation = next_gen;
        self.cursor = 0;
        self.record_count = 0;
        self.sealed_crc32 = 0;
        self.active_readers.store(0, Ordering::Release);
        self.state = PayloadArenaState::Mutable;
        Ok(next_gen)
    }

    /// Grows capacity (when mutable or reclaimable) to fit a larger payload without leaking prior bytes.
    pub fn ensure_capacity(&mut self, min_bytes: usize) -> Result<(), SasosControlError> {
        if min_bytes <= self.buf.len() {
            return Ok(());
        }
        if min_bytes > MAX_CONTROL_ARENA_CAPACITY {
            return Err(SasosControlError::InvalidCapacity(min_bytes));
        }
        if self.state != PayloadArenaState::Mutable {
            let _ = self.reclaim_for_next_generation()?;
        }
        self.buf.resize(min_bytes, 0);
        Ok(())
    }
}

/// Zero-copy read-only view over a sealed [`ControlPayloadArena`].
pub struct SealedPayloadView<'a> {
    buf: &'a [u8],
    handle: SealedPayloadHandle,
    bytes_copied: usize,
    lease_counter: Option<&'a AtomicU32>,
}

impl<'a> SealedPayloadView<'a> {
    pub fn handle(&self) -> &SealedPayloadHandle {
        &self.handle
    }

    /// Always `0` — reads borrow the sealed buffer directly.
    #[inline]
    pub fn bytes_copied(&self) -> usize {
        self.bytes_copied
    }

    /// Borrows the exact payload slice `[offset .. offset + len]` with zero copy.
    pub fn slice(&self, offset: u32, len: u32) -> Result<&'a [u8], SasosControlError> {
        let start = offset as usize;
        let end = start
            .checked_add(len as usize)
            .ok_or(SasosControlError::CorruptRecordBounds)?;
        if end > self.buf.len() {
            return Err(SasosControlError::CorruptRecordBounds);
        }
        if start >= CONTROL_ARENA_HEADER_SIZE {
            let hdr_start = start - CONTROL_ARENA_HEADER_SIZE;
            let magic = u32::from_le_bytes([
                self.buf[hdr_start],
                self.buf[hdr_start + 1],
                self.buf[hdr_start + 2],
                self.buf[hdr_start + 3],
            ]);
            if magic != CONTROL_ARENA_MAGIC {
                return Err(SasosControlError::CorruptRecordMagic(magic));
            }
        }
        Ok(&self.buf[start..end])
    }

    /// Borrows a UTF-8 string slice `[offset .. offset + len]` directly from the sealed arena.
    pub fn str_slice(&self, offset: u32, len: u32) -> Result<&'a str, SasosControlError> {
        let bytes = self.slice(offset, len)?;
        core::str::from_utf8(bytes)
            .map_err(|_| SasosControlError::InvalidPayload(String::from("invalid UTF-8")))
    }
}

impl Drop for SealedPayloadView<'_> {
    fn drop(&mut self) {
        if let Some(counter) = self.lease_counter {
            counter.fetch_sub(1, Ordering::Release);
        }
    }
}

// ---------------------------------------------------------------------------
// Paired Bidirectional SASOS Control Endpoint (SQ + CQ + Rotating RO Arenas)
// ---------------------------------------------------------------------------

#[derive(Clone)]
struct ArenaPool {
    arenas: Vec<ControlPayloadArena>,
}

impl ArenaPool {
    fn new(owner_pd: u32, pku_key: u8, base_vaddr: u64, count: usize) -> Result<Self, SasosControlError> {
        let mut arenas = Vec::with_capacity(count);
        for i in 0..count {
            let vaddr = base_vaddr + (i as u64) * 0x10_0000;
            arenas.push(ControlPayloadArena::new(
                owner_pd,
                pku_key,
                1,
                vaddr,
                DEFAULT_SLOT_ARENA_BYTES,
            )?);
        }
        Ok(Self { arenas })
    }

    fn write_and_seal(
        &mut self,
        seq: u64,
        payload: &[u8],
    ) -> Result<(usize, PayloadRecordHandle, SealedPayloadHandle), SasosControlError> {
        let idx = (seq as usize) % self.arenas.len();
        let arena = &mut self.arenas[idx];
        if arena.state() != PayloadArenaState::Mutable {
            arena.reclaim_for_next_generation()?;
        }
        let needed = CONTROL_ARENA_HEADER_SIZE + payload.len() + 16;
        arena.ensure_capacity(needed)?;
        let rec = arena.write_payload(0, payload)?;
        let sealed = arena.seal_read_only()?;
        Ok((idx, rec, sealed))
    }

    fn open_view(
        &self,
        slot_idx: usize,
        desc: &ControlRingDescriptor,
    ) -> Result<SealedPayloadView<'_>, SasosControlError> {
        let arena = self
            .arenas
            .get(slot_idx)
            .ok_or(SasosControlError::CorruptRecordBounds)?;
        arena.open_view_by_integrity(desc.crc32(), desc.reader_pkru_mask(), desc.arg1)
    }
}

/// Decoded request yielded by [`SasosControlEndpoint::poll_request`].
#[derive(Debug, Clone, PartialEq)]
pub enum SasosControlCommand {
    Obs(ObsRequest),
    ScriptBatch {
        batch_id: String,
        atomic: bool,
        actions: Vec<ScriptAction>,
    },
    PresentationNextStep,
    PresentationPrevStep,
    PresentationGetState,
}

/// Decoded completion yielded by [`SasosControlEndpoint::poll_response`].
#[derive(Debug, Clone, PartialEq)]
pub enum SasosControlReply {
    Obs(ObsResponse),
    ScriptBatchResult(ScriptRpcMessage),
    PresentationState {
        slide_index: u32,
        total_slides: u32,
        step_index: u32,
        total_steps: u32,
        advanced: bool,
    },
}

/// Bidirectional zero-copy SASOS control channel replacing loopback TCP `:4455`
/// and stdio line-RPC pipes for same-host Cabaret control.
#[derive(Clone)]
pub struct SasosControlEndpoint {
    req_prod: ControlRingProducer,
    req_cons: ControlRingConsumer,
    resp_prod: ControlRingProducer,
    resp_cons: ControlRingConsumer,
    req_arenas: ArenaPool,
    resp_arenas: ArenaPool,
    pku_key: u8,
}

impl SasosControlEndpoint {
    /// Creates a new paired SQ/CQ SASOS control endpoint between `client_pd` and `server_pd`.
    pub fn new(
        client_pd: u32,
        server_pd: u32,
        pku_key: u8,
        capacity: usize,
    ) -> Result<Self, SasosControlError> {
        let req_region = ControlRingRegion::new(client_pd, server_pd, pku_key, capacity)?;
        let resp_region = ControlRingRegion::new(server_pd, client_pd, pku_key, capacity)?;
        Ok(Self {
            req_prod: ControlRingProducer::attach(req_region.clone()),
            req_cons: ControlRingConsumer::attach(req_region),
            resp_prod: ControlRingProducer::attach(resp_region.clone()),
            resp_cons: ControlRingConsumer::attach(resp_region),
            req_arenas: ArenaPool::new(client_pd, pku_key, 0x2000_0000, DEFAULT_ARENA_POOL_LEN)?,
            resp_arenas: ArenaPool::new(server_pd, pku_key, 0x3000_0000, DEFAULT_ARENA_POOL_LEN)?,
            pku_key,
        })
    }

    /// Creates an endpoint with default ring depth (`64` slots) and PKU key `3`.
    pub fn new_local() -> Self {
        Self::new(4, 2, 3, DEFAULT_CONTROL_RING_CAPACITY).expect("default SASOS control endpoint")
    }

    pub fn pku_key(&self) -> u8 {
        self.pku_key
    }

    pub fn transport_mode(&self) -> ControlTransportMode {
        ControlTransportMode::SasosRing
    }

    pub fn pending_requests(&self) -> u64 {
        self.req_prod
            .region
            .committed()
            .saturating_sub(self.req_cons.consumed())
    }

    pub fn pending_responses(&self) -> u64 {
        self.resp_prod
            .region
            .committed()
            .saturating_sub(self.resp_cons.consumed())
    }

    /// Submits an [`ObsRequest`] onto the zero-copy ring (inline when scalar; RO-sealed arena otherwise).
    pub fn submit_obs_request(
        &mut self,
        correlation_id: u64,
        req: &ObsRequest,
    ) -> Result<ControlRingDescriptor, SasosControlError> {
        let opcode = ControlOpCode::from_obs_request(req);
        let base_flags = control_flags::LOCAL_PD_CAP_VERIFIED;
        match req {
            ObsRequest::GetVersion
            | ObsRequest::GetSceneList
            | ObsRequest::GetStudioModeEnabled
            | ObsRequest::TriggerStudioModeTransition
            | ObsRequest::GetStreamStatus
            | ObsRequest::StartStream
            | ObsRequest::StopStream
            | ObsRequest::ToggleStream
            | ObsRequest::GetRecordStatus
            | ObsRequest::StartRecord
            | ObsRequest::StopRecord
            | ObsRequest::ToggleRecordPause
            | ObsRequest::SaveReplayBuffer
            | ObsRequest::GetVirtualCamStatus
            | ObsRequest::ToggleVirtualCam => self.req_prod.push_and_commit(
                opcode,
                base_flags | control_flags::INLINE_ONLY,
                0,
                correlation_id,
                0,
                0,
                0,
                0,
                0,
            ),
            ObsRequest::SetStudioModeEnabled {
                studio_mode_enabled,
            } => self.req_prod.push_and_commit(
                opcode,
                base_flags | control_flags::INLINE_ONLY,
                0,
                correlation_id,
                0,
                0,
                u64::from(*studio_mode_enabled),
                0,
                0,
            ),
            _ => {
                let mut obj = JsonVal::obj().with("requestType", req.request_type());
                if let Some(data) = req.request_data_json() {
                    obj.set("requestData", data);
                }
                let encoded = obj.to_json();
                self.submit_sealed_request(opcode, base_flags, correlation_id, encoded.as_bytes())
            }
        }
    }

    /// Submits an atomic or non-atomic `cabaret-ops` script batch without stdio pipes.
    pub fn submit_script_batch(
        &mut self,
        correlation_id: u64,
        batch_id: &str,
        atomic: bool,
        actions: &[ScriptAction],
    ) -> Result<ControlRingDescriptor, SasosControlError> {
        let msg = ScriptRpcMessage::BatchActions {
            batch_id: String::from(batch_id),
            atomic,
            actions: actions.to_vec(),
        };
        let encoded = msg.format_line();
        let extra = if atomic { control_flags::ATOMIC_BATCH } else { 0 };
        self.submit_sealed_request(
            ControlOpCode::ScriptBatch,
            control_flags::LOCAL_PD_CAP_VERIFIED | extra,
            correlation_id,
            encoded.as_bytes(),
        )
    }

    /// Submits a direct inline Burlesque presentation control command (`next`/`prev`/`state`).
    pub fn submit_presentation_cmd(
        &mut self,
        correlation_id: u64,
        opcode: ControlOpCode,
    ) -> Result<ControlRingDescriptor, SasosControlError> {
        match opcode {
            ControlOpCode::PresentationNextStep
            | ControlOpCode::PresentationPrevStep
            | ControlOpCode::PresentationGetState => self.req_prod.push_and_commit(
                opcode,
                control_flags::LOCAL_PD_CAP_VERIFIED | control_flags::INLINE_ONLY,
                0,
                correlation_id,
                0,
                0,
                0,
                0,
                0,
            ),
            other => Err(SasosControlError::UnknownOpCode(other as u16)),
        }
    }

    fn submit_sealed_request(
        &mut self,
        opcode: ControlOpCode,
        flags: u16,
        correlation_id: u64,
        bytes: &[u8],
    ) -> Result<ControlRingDescriptor, SasosControlError> {
        let next_seq = self.req_prod.next;
        let (pool_idx, rec, sealed) = self.req_arenas.write_and_seal(next_seq, bytes)?;
        let integrity =
            ControlRingDescriptor::pack_integrity(sealed.crc32, sealed.reader_pkru_mask);
        self.req_prod.push_and_commit(
            opcode,
            flags | control_flags::HAS_SEALED_ARENA,
            0,
            correlation_id,
            rec.payload_offset,
            rec.payload_len,
            pool_idx as u64,
            sealed.generation,
            integrity,
        )
    }

    /// Polls one command descriptor and decodes its inline args or zero-copy RO-sealed payload.
    pub fn poll_request(
        &mut self,
    ) -> Result<Option<(ControlRingDescriptor, SasosControlCommand)>, SasosControlError> {
        let Some(desc) = self.req_cons.poll()? else {
            return Ok(None);
        };
        let opcode = ControlOpCode::from_u16(desc.opcode)
            .ok_or(SasosControlError::UnknownOpCode(desc.opcode))?;
        let cmd = match opcode {
            ControlOpCode::GetVersion => SasosControlCommand::Obs(ObsRequest::GetVersion),
            ControlOpCode::GetSceneList => SasosControlCommand::Obs(ObsRequest::GetSceneList),
            ControlOpCode::GetStudioModeEnabled => {
                SasosControlCommand::Obs(ObsRequest::GetStudioModeEnabled)
            }
            ControlOpCode::SetStudioModeEnabled => {
                SasosControlCommand::Obs(ObsRequest::SetStudioModeEnabled {
                    studio_mode_enabled: desc.arg0 != 0,
                })
            }
            ControlOpCode::TriggerStudioModeTransition => {
                SasosControlCommand::Obs(ObsRequest::TriggerStudioModeTransition)
            }
            ControlOpCode::GetStreamStatus => SasosControlCommand::Obs(ObsRequest::GetStreamStatus),
            ControlOpCode::StartStream => SasosControlCommand::Obs(ObsRequest::StartStream),
            ControlOpCode::StopStream => SasosControlCommand::Obs(ObsRequest::StopStream),
            ControlOpCode::ToggleStream => SasosControlCommand::Obs(ObsRequest::ToggleStream),
            ControlOpCode::GetRecordStatus => SasosControlCommand::Obs(ObsRequest::GetRecordStatus),
            ControlOpCode::StartRecord => SasosControlCommand::Obs(ObsRequest::StartRecord),
            ControlOpCode::StopRecord => SasosControlCommand::Obs(ObsRequest::StopRecord),
            ControlOpCode::ToggleRecordPause => {
                SasosControlCommand::Obs(ObsRequest::ToggleRecordPause)
            }
            ControlOpCode::SaveReplayBuffer => {
                SasosControlCommand::Obs(ObsRequest::SaveReplayBuffer)
            }
            ControlOpCode::GetVirtualCamStatus => {
                SasosControlCommand::Obs(ObsRequest::GetVirtualCamStatus)
            }
            ControlOpCode::ToggleVirtualCam => {
                SasosControlCommand::Obs(ObsRequest::ToggleVirtualCam)
            }
            ControlOpCode::PresentationNextStep => SasosControlCommand::PresentationNextStep,
            ControlOpCode::PresentationPrevStep => SasosControlCommand::PresentationPrevStep,
            ControlOpCode::PresentationGetState => SasosControlCommand::PresentationGetState,
            ControlOpCode::ScriptBatch => {
                let view = self.req_arenas.open_view(desc.arg0 as usize, &desc)?;
                let line = view.str_slice(desc.arena_offset, desc.arena_len)?;
                match ScriptRpcMessage::parse_line(line)? {
                    ScriptRpcMessage::BatchActions {
                        batch_id,
                        atomic,
                        actions,
                    } => SasosControlCommand::ScriptBatch {
                        batch_id,
                        atomic,
                        actions,
                    },
                    _ => {
                        return Err(SasosControlError::InvalidPayload(String::from(
                            "expected BatchActions",
                        )))
                    }
                }
            }
            _ => {
                let view = self.req_arenas.open_view(desc.arg0 as usize, &desc)?;
                let json_str = view.str_slice(desc.arena_offset, desc.arena_len)?;
                let val = JsonVal::parse(json_str)
                    .map_err(|e| SasosControlError::InvalidPayload(format!("{e}")))?;
                let rt = val.get_str("requestType").ok_or_else(|| {
                    SasosControlError::InvalidPayload(String::from("missing requestType"))
                })?;
                let req = ObsRequest::from_parts(rt, val.get("requestData"))?;
                SasosControlCommand::Obs(req)
            }
        };
        Ok(Some((desc, cmd)))
    }

    /// Publishes an [`ObsResponse`] onto the completion ring.
    pub fn submit_obs_response(
        &mut self,
        correlation_id: u64,
        resp: &ObsResponse,
    ) -> Result<ControlRingDescriptor, SasosControlError> {
        if resp.status.result
            && resp.status.comment.is_none()
            && matches!(resp.data, ObsResponseData::Empty)
            && resp.request_type.len() <= 32
        {
            // Fast inline acknowledgment when payload is empty and comment is None.
            let next_seq = self.resp_prod.next;
            let obj = JsonVal::obj()
                .with("requestType", resp.request_type.as_str())
                .with("ok", true)
                .with("code", resp.status.code as u64);
            let encoded = obj.to_json();
            let (pool_idx, rec, sealed) =
                self.resp_arenas.write_and_seal(next_seq, encoded.as_bytes())?;
            let integrity =
                ControlRingDescriptor::pack_integrity(sealed.crc32, sealed.reader_pkru_mask);
            return self.resp_prod.push_and_commit(
                ControlOpCode::ObsResponse,
                control_flags::IS_RESPONSE
                    | control_flags::HAS_SEALED_ARENA
                    | control_flags::LOCAL_PD_CAP_VERIFIED,
                resp.status.code,
                correlation_id,
                rec.payload_offset,
                rec.payload_len,
                pool_idx as u64,
                sealed.generation,
                integrity,
            );
        }

        let mut obj = JsonVal::obj()
            .with("requestType", resp.request_type.as_str())
            .with("ok", resp.status.result)
            .with("code", resp.status.code as u64);
        if let Some(ref c) = resp.status.comment {
            obj.set("comment", JsonVal::Str(c.clone()));
        }
        if let Some(data) = resp.data.to_json_val() {
            obj.set("data", data);
        }
        let encoded = obj.to_json();
        let next_seq = self.resp_prod.next;
        let (pool_idx, rec, sealed) =
            self.resp_arenas.write_and_seal(next_seq, encoded.as_bytes())?;
        let integrity =
            ControlRingDescriptor::pack_integrity(sealed.crc32, sealed.reader_pkru_mask);
        self.resp_prod.push_and_commit(
            ControlOpCode::ObsResponse,
            control_flags::IS_RESPONSE
                | control_flags::HAS_SEALED_ARENA
                | control_flags::LOCAL_PD_CAP_VERIFIED,
            resp.status.code,
            correlation_id,
            rec.payload_offset,
            rec.payload_len,
            pool_idx as u64,
            sealed.generation,
            integrity,
        )
    }

    /// Publishes a [`ScriptRpcMessage::BatchResult`] onto the completion ring.
    pub fn submit_script_batch_result(
        &mut self,
        correlation_id: u64,
        msg: &ScriptRpcMessage,
    ) -> Result<ControlRingDescriptor, SasosControlError> {
        let encoded = msg.format_line();
        let next_seq = self.resp_prod.next;
        let (pool_idx, rec, sealed) =
            self.resp_arenas.write_and_seal(next_seq, encoded.as_bytes())?;
        let integrity =
            ControlRingDescriptor::pack_integrity(sealed.crc32, sealed.reader_pkru_mask);
        self.resp_prod.push_and_commit(
            ControlOpCode::ScriptBatchResult,
            control_flags::IS_RESPONSE
                | control_flags::HAS_SEALED_ARENA
                | control_flags::LOCAL_PD_CAP_VERIFIED,
            100,
            correlation_id,
            rec.payload_offset,
            rec.payload_len,
            pool_idx as u64,
            sealed.generation,
            integrity,
        )
    }

    /// Publishes an inline presentation step/state completion onto the completion ring (0 arena bytes).
    pub fn submit_presentation_state(
        &mut self,
        correlation_id: u64,
        slide_index: u32,
        total_slides: u32,
        step_index: u32,
        total_steps: u32,
        advanced: bool,
    ) -> Result<ControlRingDescriptor, SasosControlError> {
        let packed_a = (slide_index as u64) | ((total_slides as u64) << 32);
        let packed_b = (step_index as u64) | ((total_steps as u64) << 32);
        self.resp_prod.push_and_commit(
            ControlOpCode::PresentationGetState,
            control_flags::IS_RESPONSE
                | control_flags::INLINE_ONLY
                | control_flags::LOCAL_PD_CAP_VERIFIED,
            if advanced { 100 } else { 205 },
            correlation_id,
            0,
            u32::from(advanced),
            packed_a,
            packed_b,
            0,
        )
    }

    /// Polls one completion descriptor and decodes its reply using zero-copy RO arena reads.
    pub fn poll_response(
        &mut self,
    ) -> Result<Option<(ControlRingDescriptor, SasosControlReply)>, SasosControlError> {
        let Some(desc) = self.resp_cons.poll()? else {
            return Ok(None);
        };
        let opcode = ControlOpCode::from_u16(desc.opcode)
            .ok_or(SasosControlError::UnknownOpCode(desc.opcode))?;
        let reply = match opcode {
            ControlOpCode::PresentationGetState => SasosControlReply::PresentationState {
                slide_index: desc.arg0 as u32,
                total_slides: (desc.arg0 >> 32) as u32,
                step_index: desc.arg1 as u32,
                total_steps: (desc.arg1 >> 32) as u32,
                advanced: desc.arena_len != 0,
            },
            ControlOpCode::ScriptBatchResult => {
                let view = self.resp_arenas.open_view(desc.arg0 as usize, &desc)?;
                let line = view.str_slice(desc.arena_offset, desc.arena_len)?;
                let msg = ScriptRpcMessage::parse_line(line)?;
                SasosControlReply::ScriptBatchResult(msg)
            }
            ControlOpCode::ObsResponse => {
                let view = self.resp_arenas.open_view(desc.arg0 as usize, &desc)?;
                let json_str = view.str_slice(desc.arena_offset, desc.arena_len)?;
                let val = JsonVal::parse(json_str)
                    .map_err(|e| SasosControlError::InvalidPayload(format!("{e}")))?;
                let rt = val.get_str("requestType").ok_or_else(|| {
                    SasosControlError::InvalidPayload(String::from("missing requestType"))
                })?;
                let ok = val.get_bool("ok").unwrap_or(false);
                let code = val.get_u32("code").unwrap_or(desc.status_code);
                let comment = val.get_str("comment").map(ToString::to_string);
                let data = match val.get("data") {
                    Some(d) => ObsResponseData::from_parts(rt, Some(d))?,
                    None => ObsResponseData::Empty,
                };
                SasosControlReply::Obs(ObsResponse {
                    request_type: String::from(rt),
                    status: crate::obs_ws::ObsRequestStatus {
                        result: ok,
                        code,
                        comment,
                    },
                    data,
                })
            }
            other => return Err(SasosControlError::UnknownOpCode(other as u16)),
        };
        Ok(Some((desc, reply)))
    }
}
