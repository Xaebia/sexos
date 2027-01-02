// SPDX-License-Identifier: GPL-3.0-only
//! Singularity x RedLeaf linear Rust exchange-heap ownership handle (`ExchangePool`).
//!
//! Provides zero-allocation, zero-GC, **100% safe `#![no_std]` Rust** (`#![forbid(unsafe_code)]`)
//! linear slab ownership for zero-copy cross-domain buffer transfers over [`crate::SqRing`] and
//! [`crate::CqRing`]:
//!
//! - [`ExchangeHandle`]: Move-only (`!Copy`, `!Clone`, `#[must_use]`) linear ownership capability.
//!   Calling [`ExchangePool::transfer`] or [`ExchangePool::release`] consumes the handle by value,
//!   making use-after-transfer and double-release impossible at compile time. Fallible
//!   [`ExchangePool::try_transfer`], [`ExchangePool::try_transfer_with_len`], and
//!   [`ExchangePool::try_release`] return the unconsumed [`ExchangeHandle`] inside `Err((handle, err))`
//!   so error paths never leak a slab slot.
//! - [`ExchangePool`]: Fixed-capacity lock-free slab descriptor table (`const N: usize`) backed
//!   by 64-byte cache-line-aligned [`ExchangeDescriptor`] slots and a 48-bit-tagged O(1)
//!   lock-free freelist (eliminating ABA races without locks or heap allocation).
//! - [`ExchangePacket`]: Exact 16-byte `#[repr(C)]` wire descriptor carrying `(slot, dst_domain,
//!   pkey, generation, len)` ready to travel inside [`crate::Sqe`] / [`crate::Cqe`].
//! - [`ExchangePool::claim`]: Validates slot bounds, in-transit state, monotonic generation,
//!   target domain, PKU protection key, and payload length via a single atomic 64-bit CAS so
//!   forged, replayed, wrong-domain, and double-claimed packets are rejected lock-free.

#![forbid(unsafe_code)]

use core::fmt;
use core::sync::atomic::{AtomicU16, AtomicU32, AtomicU64, Ordering};

use crate::{sqe_flags, CachePadded, Cqe, Sqe};

/// Default fixed capacity of an [`ExchangePool`].
pub const DEFAULT_EXCHANGE_SLOTS: usize = 64;

/// Default byte stride between consecutive slab slots (`4 KiB` page).
pub const DEFAULT_SLOT_STRIDE: u32 = 4096;

/// Magic tag stored in [`Sqe::reserved`]`[4]` when an [`ExchangePacket`] is attached to an [`Sqe`].
pub const EXCHANGE_PACKET_SQE_MAGIC: u32 = 0x4558_4348; // "EXCH"

/// Sentinel slot index marking the end of the lock-free freelist.
const FREE_NONE: u16 = u16::MAX;

/// Slot lifecycle states packed into `ExchangeDescriptor::ctrl` bits `56..58`.
const STATE_FREE: u8 = 0;
const STATE_OWNED: u8 = 1;
const STATE_IN_TRANSIT: u8 = 2;
/// Exclusive transitional lock state acquired via CAS before mutating any descriptor metadata,
/// ensuring zero pre-CAS mutations on failure and zero post-publication mirror clobbering.
const STATE_TRANSITIONING: u8 = 3;

/// Runtime allocator for globally unique pool IDs (bit 63 set to stay disjoint from `with_slab`).
static NEXT_RUNTIME_POOL_ID: AtomicU64 = AtomicU64::new(1);

/// Lifecycle state of an [`ExchangeDescriptor`] slot.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SlotState {
    /// Slot is unallocated and available in the pool.
    Free = STATE_FREE,
    /// Slot is exclusively owned by a live [`ExchangeHandle`].
    Owned = STATE_OWNED,
    /// Slot was moved into an [`ExchangePacket`] awaiting [`ExchangePool::claim`].
    InTransit = STATE_IN_TRANSIT,
    /// Slot is mid-transition inside `transfer` or `release` (metadata update in progress).
    Transitioning = STATE_TRANSITIONING,
}

impl SlotState {
    #[inline]
    const fn from_bits(bits: u8) -> Self {
        match bits {
            STATE_OWNED => Self::Owned,
            STATE_IN_TRANSIT => Self::InTransit,
            STATE_TRANSITIONING => Self::Transitioning,
            _ => Self::Free,
        }
    }
}

/// Errors returned by [`ExchangePool::claim`], [`ExchangePool::try_transfer`],
/// [`ExchangePool::try_transfer_with_len`], or [`ExchangePool::try_release`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExchangeError {
    /// Handle was minted by a different [`ExchangePool`] instance or slab region.
    WrongPool {
        /// Pool identifier of the target [`ExchangePool`].
        expected: u64,
        /// Pool identifier carried by the presented [`ExchangeHandle`].
        actual: u64,
    },
    /// Packet or handle references a slot index outside `0..N`.
    InvalidSlot,
    /// Slot is not in the [`SlotState::InTransit`] state (e.g. free or never transferred).
    NotInTransit,
    /// Packet was already claimed by another concurrent consumer.
    AlreadyClaimed,
    /// Handle does not match a live [`SlotState::Owned`] descriptor in this pool.
    NotOwned,
    /// Packet or handle generation does not match the descriptor's live monotonic generation.
    StaleGeneration {
        /// Current authoritative generation in the pool descriptor.
        expected: u32,
        /// Generation presented by the packet or handle.
        actual: u32,
    },
    /// Caller domain or packet destination domain does not match the authorized domain.
    WrongDomain {
        /// Authoritative domain expected by the pool or caller.
        expected: u16,
        /// Mismatched domain presented by the caller or packet.
        actual: u16,
    },
    /// Packet PKU protection key does not match the descriptor's authorized key.
    PkeyMismatch {
        /// Authoritative protection key in the descriptor.
        expected: u8,
        /// Protection key presented by the packet.
        actual: u8,
    },
    /// Packet payload length does not match the descriptor's recorded length, or exceeds slab stride.
    LengthMismatch {
        /// Expected or maximum permitted length in bytes.
        expected: u32,
        /// Length presented by the packet or caller.
        actual: u32,
    },
}

impl fmt::Display for ExchangeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::WrongPool { expected, actual } => write!(
                f,
                "exchange handle belongs to a different pool (expected pool_id {expected:#x}, got {actual:#x})"
            ),
            Self::InvalidSlot => f.write_str("exchange slot index out of range"),
            Self::NotInTransit => f.write_str("exchange slot is not in transit"),
            Self::AlreadyClaimed => f.write_str("exchange packet was already claimed"),
            Self::NotOwned => f.write_str("exchange handle is not owned by this pool"),
            Self::StaleGeneration { expected, actual } => write!(
                f,
                "stale exchange generation (expected {expected}, got {actual})"
            ),
            Self::WrongDomain { expected, actual } => write!(
                f,
                "exchange domain mismatch (expected {expected}, got {actual})"
            ),
            Self::PkeyMismatch { expected, actual } => write!(
                f,
                "exchange PKU key mismatch (expected {expected}, got {actual})"
            ),
            Self::LengthMismatch { expected, actual } => write!(
                f,
                "exchange length mismatch (expected {expected}, got {actual})"
            ),
        }
    }
}

/// Derives a deterministic non-zero `pool_id` (bit 63 cleared) from a concrete slab region.
#[inline]
const fn derive_slab_pool_id(base_phys_or_offset: u64, slot_stride: u32) -> u64 {
    let mut z = base_phys_or_offset
        .wrapping_add(((slot_stride as u64) << 32) ^ 0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    let id = z & 0x7FFF_FFFF_FFFF_FFFF;
    if id == 0 {
        1
    } else {
        id
    }
}

/// Pack `(generation, domain, pkey, state)` into a single 64-bit atomic CAS word.
#[inline]
const fn pack_ctrl(generation: u32, domain: u16, pkey: u8, state: u8) -> u64 {
    (generation as u64)
        | ((domain as u64) << 32)
        | ((pkey as u64) << 48)
        | (((state & 0x03) as u64) << 56)
}

/// Unpack `(generation, domain, pkey, state)` from a 64-bit `ctrl` word.
#[inline]
const fn unpack_ctrl(ctrl: u64) -> (u32, u16, u8, u8) {
    let generation = ctrl as u32;
    let domain = (ctrl >> 32) as u16;
    let pkey = (ctrl >> 48) as u8;
    let state = ((ctrl >> 56) & 0x03) as u8;
    (generation, domain, pkey, state)
}

/// Advances a generation counter monotonically while skipping `0` (reserved as permanently invalid).
#[inline]
const fn next_nonzero_gen(prev: u32) -> u32 {
    let next = prev.wrapping_add(1);
    if next == 0 {
        1
    } else {
        next
    }
}

/// Packs `(tag: 32-bit, free_count: u16, head_slot: u16)` for the ABA-free lock-free freelist head.
///
/// Packing `free_count` alongside `head_slot` and a 32-bit monotonic ABA tag inside a single
/// `AtomicU64` lets `alloc` and `release` maintain exact live/free slot counts inside the
/// freelist CAS itself with ZERO extra `live_count` atomic RMWs or shared cache-line traffic.
#[inline]
const fn pack_freelist(tag: u32, free_len: u16, slot: u16) -> u64 {
    ((tag as u64) << 32) | ((free_len as u64) << 16) | (slot as u64)
}

#[inline]
const fn unpack_freelist_slot(packed: u64) -> u16 {
    packed as u16
}

#[inline]
const fn unpack_freelist_len(packed: u64) -> u16 {
    (packed >> 16) as u16
}

#[inline]
const fn unpack_freelist_tag(packed: u64) -> u32 {
    (packed >> 32) as u32
}

/// 64-byte cache-line-aligned descriptor for a single slot in an [`ExchangePool`].
///
/// Every slot occupies its own hardware cache line so concurrent ownership transfers across
/// independent slots never false-share. All metadata fields are mutated only while the slot is
/// exclusively held (pre-publication in `STATE_FREE` during `alloc` or in `STATE_TRANSITIONING`
/// during length-changing `transfer`/`release`) and never written after publishing `ctrl`.
#[repr(C, align(64))]
pub struct ExchangeDescriptor {
    /// Authoritative lock-free state word packing `(generation: u32, domain: u16, pkey: u8, state: u2)`.
    ctrl: AtomicU64,
    /// Physical address or shared-memory byte offset of this slot's buffer.
    phys_or_offset: AtomicU64,
    /// Active payload length in bytes.
    len: AtomicU32,
    /// Intrusive freelist next-slot index (`FREE_NONE` marks end of list).
    next_free: AtomicU16,
    /// Explicit padding to exact 64 bytes.
    _pad: [u8; 42],
}

impl ExchangeDescriptor {
    /// Creates an empty free descriptor (`generation = 0`, `state = Free`).
    #[inline]
    const fn empty() -> Self {
        Self {
            ctrl: AtomicU64::new(pack_ctrl(0, 0, 0, STATE_FREE)),
            phys_or_offset: AtomicU64::new(0),
            len: AtomicU32::new(0),
            next_free: AtomicU16::new(FREE_NONE),
            _pad: [0u8; 42],
        }
    }

    /// Current lifecycle state of this descriptor.
    #[inline]
    pub fn state(&self) -> SlotState {
        let (_, _, _, state) = unpack_ctrl(self.ctrl.load(Ordering::Acquire));
        SlotState::from_bits(state)
    }

    /// Current authoritative monotonic generation counter.
    #[inline]
    pub fn generation(&self) -> u32 {
        let (gen, _, _, _) = unpack_ctrl(self.ctrl.load(Ordering::Acquire));
        gen
    }

    /// Current owning (or authorized recipient) domain ID.
    #[inline]
    pub fn owner_domain(&self) -> u16 {
        let (_, domain, _, _) = unpack_ctrl(self.ctrl.load(Ordering::Acquire));
        domain
    }

    /// Current PKU protection key assigned to this slot.
    #[inline]
    pub fn pkey(&self) -> u8 {
        let (_, _, pkey, _) = unpack_ctrl(self.ctrl.load(Ordering::Acquire));
        pkey
    }

    /// Physical address or shared-memory offset of this slot's buffer.
    #[inline]
    pub fn phys_or_offset(&self) -> u64 {
        self.phys_or_offset.load(Ordering::Acquire)
    }

    /// Active payload length in bytes (`0` when [`Self::state`] is [`SlotState::Free`]).
    #[inline]
    pub fn len(&self) -> u32 {
        let (_, _, _, state) = unpack_ctrl(self.ctrl.load(Ordering::Acquire));
        if state == STATE_FREE {
            0
        } else {
            self.len.load(Ordering::Relaxed)
        }
    }

    /// Returns `true` if `len() == 0`.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Move-only (`!Copy`, `!Clone`) linear ownership handle for a single [`ExchangePool`] slot.
///
/// Rust's affine/move type system enforces single-owner transfer semantics at compile time:
/// once moved into [`ExchangePool::transfer`] or [`ExchangePool::release`], the originating
/// domain can never reference or double-transfer the handle again.
///
/// # Linear Drop Semantics (No Automatic Reclamation)
///
/// Because `ExchangeHandle` carries no borrow of its backing [`ExchangePool`] (allowing handles
/// to be stored in domain structs and moved freely across threads), dropping an `ExchangeHandle`
/// without consuming it via [`ExchangePool::transfer`], [`ExchangePool::try_transfer`],
/// [`ExchangePool::release`], or [`ExchangePool::try_release`] **permanently leaks** its slab
/// slot in the pool. Fallible methods return the unconsumed handle inside `Err((handle, err))`
/// so callers can retry or release it cleanly without leaking.
#[must_use = "dropping an ExchangeHandle without transfer() or release() permanently leaks its slab slot"]
#[derive(Debug, PartialEq, Eq)]
pub struct ExchangeHandle {
    pool_id: u64,
    slot: u16,
    owner_domain: u16,
    pkey: u8,
    generation: u32,
    phys_or_offset: u64,
    len: u32,
}

impl ExchangeHandle {
    /// Identifier of the owning [`ExchangePool`].
    #[inline]
    pub const fn pool_id(&self) -> u64 {
        self.pool_id
    }

    /// Backing slot index inside the owning [`ExchangePool`].
    #[inline]
    pub const fn slot(&self) -> u16 {
        self.slot
    }

    /// Monotonic generation stamped when this handle was allocated or transferred.
    #[inline]
    pub const fn generation(&self) -> u32 {
        self.generation
    }

    /// Domain ID that exclusively owns this buffer.
    #[inline]
    pub const fn owner_domain(&self) -> u16 {
        self.owner_domain
    }

    /// PKU protection key associated with this buffer.
    #[inline]
    pub const fn pkey(&self) -> u8 {
        self.pkey
    }

    /// Physical address or exchange-heap byte offset of this buffer.
    #[inline]
    pub const fn phys_or_offset(&self) -> u64 {
        self.phys_or_offset
    }

    /// Active payload byte length.
    #[inline]
    pub const fn len(&self) -> u32 {
        self.len
    }

    /// Returns `true` if the active payload length is zero.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }
}

/// Exact 16-byte `#[repr(C)]` in-transit exchange descriptor ready to push through
/// [`crate::SqRing`] or [`crate::CqRing`].
///
/// Carrying a packet confers **no** ownership until the authorized `dst_domain` atomically
/// redeems it via [`ExchangePool::claim`].
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ExchangePacket {
    /// Slot index in the backing [`ExchangePool`].
    pub slot: u16,
    /// Recipient domain authorized to redeem this packet via [`ExchangePool::claim`].
    pub dst_domain: u16,
    /// Target PKU protection key for the recipient domain.
    pub pkey: u8,
    /// Wire flags (reserved for zero-copy metadata; `0` by default).
    pub flags: u8,
    /// Reserved alignment padding (must be zero).
    pub reserved: u16,
    /// Monotonic generation stamped at [`ExchangePool::transfer`] time.
    pub generation: u32,
    /// Active payload length in bytes.
    pub len: u32,
}

impl ExchangePacket {
    /// Packs this 16-byte packet into two little-endian `u64` words with zero `unsafe`.
    #[inline]
    pub const fn to_words(self) -> (u64, u64) {
        let lo = (self.slot as u64)
            | ((self.dst_domain as u64) << 16)
            | ((self.pkey as u64) << 32)
            | ((self.flags as u64) << 40)
            | ((self.reserved as u64) << 48);
        let hi = (self.generation as u64) | ((self.len as u64) << 32);
        (lo, hi)
    }

    /// Reconstructs an [`ExchangePacket`] from two `u64` words produced by [`Self::to_words`].
    #[inline]
    pub const fn from_words(lo: u64, hi: u64) -> Self {
        Self {
            slot: lo as u16,
            dst_domain: (lo >> 16) as u16,
            pkey: (lo >> 32) as u8,
            flags: (lo >> 40) as u8,
            reserved: (lo >> 48) as u16,
            generation: hi as u32,
            len: (hi >> 32) as u32,
        }
    }

    /// Serializes this packet to 16 little-endian bytes with zero `unsafe`.
    #[inline]
    pub const fn to_bytes(self) -> [u8; 16] {
        let (lo, hi) = self.to_words();
        let a = lo.to_le_bytes();
        let b = hi.to_le_bytes();
        [
            a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], b[0], b[1], b[2], b[3], b[4], b[5],
            b[6], b[7],
        ]
    }

    /// Deserializes a packet from 16 little-endian bytes with zero `unsafe`.
    #[inline]
    pub const fn from_bytes(bytes: [u8; 16]) -> Self {
        let lo = u64::from_le_bytes([
            bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
        ]);
        let hi = u64::from_le_bytes([
            bytes[8], bytes[9], bytes[10], bytes[11], bytes[12], bytes[13], bytes[14], bytes[15],
        ]);
        Self::from_words(lo, hi)
    }

    /// Embeds this 16-byte packet into an [`Sqe`] (setting `ZERO_COPY | FIXED_BUF`,
    /// `buf_index = slot`, `personality = dst_domain`, `len = self.len`, and storing the
    /// exact 16-byte packet in `sqe.reserved[0..4]` tagged by `sqe.reserved[4]`).
    #[inline]
    pub const fn attach_to_sqe(self, mut sqe: Sqe) -> Sqe {
        let (lo, hi) = self.to_words();
        sqe.flags |= sqe_flags::ZERO_COPY | sqe_flags::FIXED_BUF;
        sqe.buf_index = self.slot;
        sqe.personality = self.dst_domain;
        sqe.len = self.len;
        sqe.reserved = [
            lo as u32,
            (lo >> 32) as u32,
            hi as u32,
            (hi >> 32) as u32,
            EXCHANGE_PACKET_SQE_MAGIC,
        ];
        sqe
    }

    /// Extracts an embedded [`ExchangePacket`] from an [`Sqe`] created with [`Self::attach_to_sqe`].
    #[inline]
    pub const fn from_sqe(sqe: &Sqe) -> Option<Self> {
        if sqe.reserved[4] != EXCHANGE_PACKET_SQE_MAGIC {
            return None;
        }
        let lo = (sqe.reserved[0] as u64) | ((sqe.reserved[1] as u64) << 32);
        let hi = (sqe.reserved[2] as u64) | ((sqe.reserved[3] as u64) << 32);
        Some(Self::from_words(lo, hi))
    }

    /// Encodes this 16-byte packet losslessly into a 16-byte [`Cqe`]
    /// (`user_data = lo`, `flags = generation`, `res = len as i32`).
    #[inline]
    pub const fn to_cqe(self) -> Cqe {
        let (lo, _) = self.to_words();
        Cqe::new(lo, self.len as i32, self.generation)
    }

    /// Decodes a [`Cqe`] produced by [`Self::to_cqe`] back into an [`ExchangePacket`].
    #[inline]
    pub const fn from_cqe(cqe: Cqe) -> Self {
        let hi = (cqe.flags as u64) | ((cqe.res as u32 as u64) << 32);
        Self::from_words(cqe.user_data, hi)
    }
}

/// Fixed-capacity `#![no_std]` lock-free exchange-heap pool (`const N: usize`).
///
/// Uses a **wait-free 64-bit atomic bitset** (`fetch_and` / `fetch_or`) for slots `0..min(N, 64)`
/// (zero CAS loops on release, zero pointer chasing, zero ABA, and single-instruction wait-free
/// batch alloc/release) seamlessly paired with an O(1) monotonic bump allocator + 32-bit-tagged
/// lock-free freelist for overflow slots `64..N` when `N > 64`. Zero heap allocations and
/// `#![forbid(unsafe_code)]`.
#[repr(C, align(64))]
pub struct ExchangePool<const N: usize = DEFAULT_EXCHANGE_SLOTS> {
    /// Pool identity tag verified on every `try_transfer*` / `try_release` to prevent
    /// cross-pool handle confusion.
    pool_id: u64,
    /// Base physical address or shared-memory offset for slot 0.
    base_phys_or_offset: u64,
    /// Byte stride between consecutive slots (`slot_offset = base + slot * slot_stride`).
    slot_stride: u32,
    /// Maximum permitted payload length per allocation (`u32::MAX` for unbounded logical pools).
    max_slot_len: u32,
    /// Wait-free free-slot bitset for slots `0..FAST_SLOTS` (`1` = free, `0` = allocated),
    /// cache-line isolated.
    fast_free_bits: CachePadded<AtomicU64>,
    /// Monotonic virgin-slot bump cursor for overflow slots `FAST_SLOTS..=N`, cache-line isolated.
    bump_allocated: CachePadded<AtomicU32>,
    /// Packed lock-free freelist head for overflow slots `64..N`
    /// `(tag: u32 << 32 | free_len: u16 << 16 | slot_or_none: u16)`, cache-line isolated.
    freelist_head: CachePadded<AtomicU64>,
    /// Fixed array of 64-byte cache-line-aligned slot descriptors.
    slots: [ExchangeDescriptor; N],
}

impl<const N: usize> ExchangePool<N> {
    const VALID_CAPACITY: () = {
        assert!(N > 0, "ExchangePool capacity N must be non-zero");
        assert!(
            N <= (FREE_NONE as usize),
            "ExchangePool capacity N must be <= 65535 (u16::MAX)"
        );
    };

    /// Number of slots backed by the wait-free 64-bit atomic bitset (`min(N, 64)`).
    const FAST_SLOTS: usize = if N < 64 { N } else { 64 };

    /// Initial bitmask with the lowest `FAST_SLOTS` bits set to `1` (free).
    const INITIAL_FAST_BITS: u64 = if N >= 64 {
        u64::MAX
    } else {
        (1u64 << N) - 1
    };

    /// Creates a new empty lock-free exchange pool starting at offset `0` with `4 KiB` stride,
    /// unrestricted descriptor `len` metadata, and default `pool_id = 0`.
    ///
    /// Suitable for a single `static` pool. When co-locating multiple independent pools in the
    /// same address space, construct each pool with [`Self::with_slab`], [`Self::with_pool_id`],
    /// [`Self::with_slab_and_id`], or [`Self::new_unique`] so cross-pool handle confusion is
    /// deterministically rejected with [`ExchangeError::WrongPool`].
    pub const fn new() -> Self {
        Self::with_pool_id(0)
    }

    /// Creates a new empty lock-free exchange pool with an explicit `pool_id`, `4 KiB` stride,
    /// and unrestricted descriptor `len` metadata. Suitable for multiple `static` pools.
    pub const fn with_pool_id(pool_id: u64) -> Self {
        let _ = Self::VALID_CAPACITY;
        Self {
            pool_id,
            base_phys_or_offset: 0,
            slot_stride: DEFAULT_SLOT_STRIDE,
            max_slot_len: u32::MAX,
            fast_free_bits: CachePadded::new(AtomicU64::new(Self::INITIAL_FAST_BITS)),
            bump_allocated: CachePadded::new(AtomicU32::new(Self::FAST_SLOTS as u32)),
            freelist_head: CachePadded::new(AtomicU64::new(pack_freelist(0, 0, FREE_NONE))),
            slots: [const { ExchangeDescriptor::empty() }; N],
        }
    }

    /// Creates a new empty lock-free exchange pool at runtime with a globally unique non-zero
    /// `pool_id` allocated atomically (disjoint from `with_slab` IDs).
    pub fn new_unique() -> Self {
        let seq = NEXT_RUNTIME_POOL_ID.fetch_add(1, Ordering::Relaxed);
        let pool_id = (1u64 << 63) | (seq & 0x7FFF_FFFF_FFFF_FFFF);
        Self::with_pool_id(pool_id)
    }

    /// Creates a pool mapped onto a concrete slab region `[base_phys_or_offset .. base + N * slot_stride)`,
    /// enforcing `len <= slot_stride` on every allocation and transfer, and deriving a distinct
    /// non-zero `pool_id` from `(base_phys_or_offset, slot_stride)`.
    pub const fn with_slab(base_phys_or_offset: u64, slot_stride: u32) -> Self {
        let pool_id = derive_slab_pool_id(base_phys_or_offset, slot_stride);
        Self::with_slab_and_id(pool_id, base_phys_or_offset, slot_stride)
    }

    /// Creates a concrete slab pool with an explicit caller-selected `pool_id`.
    pub const fn with_slab_and_id(
        pool_id: u64,
        base_phys_or_offset: u64,
        slot_stride: u32,
    ) -> Self {
        let _ = Self::VALID_CAPACITY;
        assert!(slot_stride > 0, "ExchangePool slot_stride must be non-zero");
        Self {
            pool_id,
            base_phys_or_offset,
            slot_stride,
            max_slot_len: slot_stride,
            fast_free_bits: CachePadded::new(AtomicU64::new(Self::INITIAL_FAST_BITS)),
            bump_allocated: CachePadded::new(AtomicU32::new(Self::FAST_SLOTS as u32)),
            freelist_head: CachePadded::new(AtomicU64::new(pack_freelist(0, 0, FREE_NONE))),
            slots: [const { ExchangeDescriptor::empty() }; N],
        }
    }

    /// Pool identity tag stamped on every [`ExchangeHandle`] allocated or claimed from this pool.
    #[inline]
    pub const fn pool_id(&self) -> u64 {
        self.pool_id
    }

    /// Total fixed slot capacity `N`.
    #[inline]
    pub const fn capacity(&self) -> usize {
        N
    }

    /// Base physical address or byte offset of slot 0.
    #[inline]
    pub const fn base_phys_or_offset(&self) -> u64 {
        self.base_phys_or_offset
    }

    /// Byte stride between adjacent slots.
    #[inline]
    pub const fn slot_stride(&self) -> u32 {
        self.slot_stride
    }

    /// Computes the physical address or byte offset backing `slot`.
    #[inline]
    pub const fn slot_offset(&self, slot: u16) -> u64 {
        self.base_phys_or_offset
            .wrapping_add((slot as u64).wrapping_mul(self.slot_stride as u64))
    }

    /// Current approximate number of live (`Owned` + `InTransit`) slots.
    #[inline]
    pub fn live_count(&self) -> usize {
        let fast_free = self.fast_free_bits.load(Ordering::Acquire).count_ones() as usize;
        let fast_live = Self::FAST_SLOTS.saturating_sub(fast_free);
        if N <= 64 {
            fast_live
        } else {
            let free_len =
                unpack_freelist_len(self.freelist_head.load(Ordering::Acquire)) as usize;
            let bumped = self.bump_allocated.load(Ordering::Acquire) as usize;
            let overflow_live = bumped
                .saturating_sub(Self::FAST_SLOTS)
                .saturating_sub(free_len);
            (fast_live + overflow_live).min(N)
        }
    }

    /// Current approximate number of free slots available for [`Self::alloc`].
    #[inline]
    pub fn free_count(&self) -> usize {
        N.saturating_sub(self.live_count())
    }

    /// Returns a read-only reference to descriptor `slot` for telemetry or verification.
    #[inline]
    pub fn slot_descriptor(&self, slot: u16) -> Option<&ExchangeDescriptor> {
        self.slots.get(slot as usize)
    }

    /// Allocates a free slot lock-free and returns an exclusively owned move-only
    /// [`ExchangeHandle`] tagged with `(pool_id, domain, pkey, len)`.
    ///
    /// Returns `None` if all `N` slots are currently allocated or `len > max_slot_len`.
    #[inline]
    pub fn alloc(&self, domain: u16, pkey: u8, len: u32) -> Option<ExchangeHandle> {
        if len > self.max_slot_len {
            return None;
        }
        // Fast path 1: O(1) wait-free 64-bit bitset claim for slots 0..min(N, 64).
        if let Some(slot) = self.claim_fast_bit() {
            return Some(self.init_claimed_slot(slot, domain, pkey, len));
        }
        if N <= 64 {
            return None;
        }
        // Overflow path (compile-time dead code when N <= 64): slots 64..N.
        if let Some(slot) = self.pop_freelist() {
            return Some(self.init_claimed_slot(slot, domain, pkey, len));
        }
        if (self.bump_allocated.load(Ordering::Relaxed) as usize) < N {
            if let Some(slot) = self.claim_virgin_slot() {
                return Some(self.init_claimed_slot(slot, domain, pkey, len));
            }
            return self
                .pop_freelist()
                .map(|slot| self.init_claimed_slot(slot, domain, pkey, len));
        }
        None
    }

    /// Allocates up to `out.len()` slots in a batch, claiming up to 64 fast slots in a single
    /// wait-free `fetch_and` (and contiguous overflow virgin slots in a single bump CAS).
    ///
    /// Returns the number of handles written into `out[..count]` (`Some(handle)`).
    pub fn alloc_batch(
        &self,
        domain: u16,
        pkey: u8,
        len: u32,
        out: &mut [Option<ExchangeHandle>],
    ) -> usize {
        if out.is_empty() || len > self.max_slot_len {
            return 0;
        }
        let want = out.len();
        let mut count = 0usize;

        // Fast path 1: claim up to `want` bits from the wait-free 64-bit bitset.
        let mut bits = self.fast_free_bits.load(Ordering::Relaxed);
        while count < want && bits != 0 {
            let need = want - count;
            let mut mask = 0u64;
            let mut rem = bits;
            let mut picked = 0usize;
            while picked < need && rem != 0 {
                let lsb = rem & rem.wrapping_neg();
                mask |= lsb;
                rem ^= lsb;
                picked += 1;
            }
            let prev = self.fast_free_bits.fetch_and(!mask, Ordering::Acquire);
            let mut won = prev & mask;
            while won != 0 {
                let slot = won.trailing_zeros() as u16;
                won &= won - 1;
                out[count] = Some(self.init_claimed_slot(slot, domain, pkey, len));
                count += 1;
            }
            bits = prev & !mask;
        }

        if N <= 64 || count >= want {
            return count;
        }

        // Overflow path for N > 64.
        while count < want {
            let Some(slot) = self.pop_freelist() else {
                break;
            };
            out[count] = Some(self.init_claimed_slot(slot, domain, pkey, len));
            count += 1;
        }

        if count < want && (self.bump_allocated.load(Ordering::Relaxed) as usize) < N {
            if let Some((start, claimed)) = self.claim_virgin_slots(want - count) {
                for offset in 0..claimed {
                    let slot = start.wrapping_add(offset as u16);
                    out[count] = Some(self.init_claimed_slot(slot, domain, pkey, len));
                    count += 1;
                }
            }
            while count < want {
                let Some(slot) = self.pop_freelist() else {
                    break;
                };
                out[count] = Some(self.init_claimed_slot(slot, domain, pkey, len));
                count += 1;
            }
        }

        count
    }

    #[inline(always)]
    fn claim_fast_bit(&self) -> Option<u16> {
        let mut bits = self.fast_free_bits.load(Ordering::Relaxed);
        while bits != 0 {
            let bit = bits.trailing_zeros();
            let mask = 1u64 << bit;
            let prev = self.fast_free_bits.fetch_and(!mask, Ordering::Acquire);
            if (prev & mask) != 0 {
                return Some(bit as u16);
            }
            bits = prev & !mask;
        }
        None
    }

    /// Consumes `handle` by move and transitions ownership into an in-transit 16-byte
    /// [`ExchangePacket`] addressed to `(to_domain, to_pkey)`.
    ///
    /// Use-after-transfer is rejected at compile time because `handle` is `!Copy` and moved.
    ///
    /// # Panics
    /// Panics if `handle` does not belong to this [`ExchangePool`]. Use [`Self::try_transfer`]
    /// for a fallible variant that returns the unconsumed handle on error.
    #[inline]
    pub fn transfer(
        &self,
        handle: ExchangeHandle,
        to_domain: u16,
        to_pkey: u8,
    ) -> ExchangePacket {
        self.try_transfer(handle, to_domain, to_pkey)
            .unwrap_or_else(|(_h, err)| panic!("ExchangeHandle transfer failed: {err}"))
    }

    /// Fallible version of [`Self::transfer`] that validates pool membership without panicking
    /// and returns `(handle, err)` untouched on any error so the slot is never leaked.
    #[inline]
    pub fn try_transfer(
        &self,
        handle: ExchangeHandle,
        to_domain: u16,
        to_pkey: u8,
    ) -> Result<ExchangePacket, (ExchangeHandle, ExchangeError)> {
        let len = handle.len;
        self.try_transfer_with_len(handle, to_domain, to_pkey, len)
    }

    /// Consumes `handle` by move, updates the active payload length to `len`, and emits an
    /// in-transit [`ExchangePacket`] for `(to_domain, to_pkey)`.
    ///
    /// On any validation or CAS failure (such as [`ExchangeError::LengthMismatch`] or
    /// [`ExchangeError::WrongPool`]), no descriptor field is mutated and the live unconsumed
    /// `handle` is returned inside `Err((handle, err))` so the caller can retry or release it.
    #[inline]
    pub fn try_transfer_with_len(
        &self,
        handle: ExchangeHandle,
        to_domain: u16,
        to_pkey: u8,
        len: u32,
    ) -> Result<ExchangePacket, (ExchangeHandle, ExchangeError)> {
        if handle.pool_id != self.pool_id {
            let err = ExchangeError::WrongPool {
                expected: self.pool_id,
                actual: handle.pool_id,
            };
            return Err((handle, err));
        }
        let Some(desc) = self.slots.get(handle.slot as usize) else {
            return Err((handle, ExchangeError::InvalidSlot));
        };
        if handle.phys_or_offset != self.slot_offset(handle.slot) {
            let err = ExchangeError::WrongPool {
                expected: self.pool_id,
                actual: handle.pool_id,
            };
            return Err((handle, err));
        }
        if len > self.max_slot_len {
            let err = ExchangeError::LengthMismatch {
                expected: self.max_slot_len,
                actual: len,
            };
            return Err((handle, err));
        }

        let expected = pack_ctrl(
            handle.generation,
            handle.owner_domain,
            handle.pkey,
            STATE_OWNED,
        );
        let tx_gen = next_nonzero_gen(handle.generation);
        let published = pack_ctrl(tx_gen, to_domain, to_pkey, STATE_IN_TRANSIT);

        if len == handle.len {
            // Fast path: `desc.len` already holds `handle.len`, so transition directly
            // from STATE_OWNED -> STATE_IN_TRANSIT in a SINGLE atomic CAS with zero
            // pre-CAS mutation and zero intermediate STATE_TRANSITIONING store.
            if let Err(obs) = desc.ctrl.compare_exchange(
                expected,
                published,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                let err = classify_owned_mismatch(obs, &handle);
                return Err((handle, err));
            }
        } else {
            let transitioning = pack_ctrl(
                handle.generation,
                handle.owner_domain,
                handle.pkey,
                STATE_TRANSITIONING,
            );
            // Acquire exclusive STATE_TRANSITIONING ownership via CAS BEFORE mutating
            // `desc.len`, guaranteeing zero pre-CAS mutation on failure.
            if let Err(obs) = desc.ctrl.compare_exchange(
                expected,
                transitioning,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                let err = classify_owned_mismatch(obs, &handle);
                return Err((handle, err));
            }
            desc.len.store(len, Ordering::Relaxed);
            // Single Release publication: no further reads or writes to `desc` occur after this.
            desc.ctrl.store(published, Ordering::Release);
        }

        Ok(ExchangePacket {
            slot: handle.slot,
            dst_domain: to_domain,
            pkey: to_pkey,
            flags: 0,
            reserved: 0,
            generation: tx_gen,
            len,
        })
    }

    /// Atomically redeems an in-transit [`ExchangePacket`] for `expected_domain`, returning
    /// an exclusively owned linear [`ExchangeHandle`].
    ///
    /// Rejects out-of-range slots, non-in-transit slots, stale/replayed generations, wrong
    /// recipient domains, tampered protection keys/lengths, and concurrent double-claims.
    #[inline]
    pub fn claim(
        &self,
        packet: ExchangePacket,
        expected_domain: u16,
    ) -> Result<ExchangeHandle, ExchangeError> {
        let desc = self
            .slots
            .get(packet.slot as usize)
            .ok_or(ExchangeError::InvalidSlot)?;

        let cur = desc.ctrl.load(Ordering::Acquire);
        let (cur_gen, cur_domain, cur_pkey, cur_state) = unpack_ctrl(cur);

        if cur_state != STATE_IN_TRANSIT {
            if cur_state == STATE_OWNED && cur_gen == packet.generation && cur_gen != 0 {
                return Err(ExchangeError::AlreadyClaimed);
            }
            return Err(ExchangeError::NotInTransit);
        }
        if packet.generation == 0 || cur_gen != packet.generation {
            return Err(ExchangeError::StaleGeneration {
                expected: cur_gen,
                actual: packet.generation,
            });
        }
        if cur_domain != expected_domain {
            return Err(ExchangeError::WrongDomain {
                expected: cur_domain,
                actual: expected_domain,
            });
        }
        if packet.dst_domain != expected_domain {
            return Err(ExchangeError::WrongDomain {
                expected: expected_domain,
                actual: packet.dst_domain,
            });
        }
        if cur_pkey != packet.pkey {
            return Err(ExchangeError::PkeyMismatch {
                expected: cur_pkey,
                actual: packet.pkey,
            });
        }

        // `desc.ctrl.load(Ordering::Acquire)` already synchronizes-with the sender's
        // Release publication of `desc.len`, so a Relaxed load is strictly ordered.
        let slot_len = desc.len.load(Ordering::Relaxed);
        if slot_len != packet.len {
            return Err(ExchangeError::LengthMismatch {
                expected: slot_len,
                actual: packet.len,
            });
        }
        let phys_or_offset = self.slot_offset(packet.slot);

        let expected_ctrl = pack_ctrl(cur_gen, expected_domain, cur_pkey, STATE_IN_TRANSIT);
        let desired_ctrl = pack_ctrl(cur_gen, expected_domain, cur_pkey, STATE_OWNED);

        match desc.ctrl.compare_exchange(
            expected_ctrl,
            desired_ctrl,
            Ordering::AcqRel,
            Ordering::Acquire,
        ) {
            Ok(_) => Ok(ExchangeHandle {
                pool_id: self.pool_id,
                slot: packet.slot,
                owner_domain: expected_domain,
                pkey: cur_pkey,
                generation: cur_gen,
                phys_or_offset,
                len: slot_len,
            }),
            Err(obs) => {
                let (obs_gen, _, _, obs_state) = unpack_ctrl(obs);
                if obs_state == STATE_OWNED && obs_gen == packet.generation {
                    Err(ExchangeError::AlreadyClaimed)
                } else if obs_gen != packet.generation {
                    Err(ExchangeError::StaleGeneration {
                        expected: obs_gen,
                        actual: packet.generation,
                    })
                } else {
                    Err(ExchangeError::NotInTransit)
                }
            }
        }
    }

    /// Consumes `handle` by move, bumps the slot's generation counter, and pushes the slot
    /// back onto the lock-free freelist.
    ///
    /// # Panics
    /// Panics if `handle` does not belong to this [`ExchangePool`]. Use [`Self::try_release`]
    /// for a fallible variant that returns the unconsumed handle on error.
    #[inline]
    pub fn release(&self, handle: ExchangeHandle) {
        self.try_release(handle)
            .unwrap_or_else(|(_h, err)| panic!("ExchangeHandle release failed: {err}"));
    }

    /// Fallible version of [`Self::release`] that validates pool ownership before recycling.
    ///
    /// On any error (such as [`ExchangeError::WrongPool`]), no descriptor or freelist state is
    /// modified and the unconsumed `handle` is returned inside `Err((handle, err))`.
    #[inline]
    pub fn try_release(
        &self,
        handle: ExchangeHandle,
    ) -> Result<(), (ExchangeHandle, ExchangeError)> {
        let slot = self.release_slot_to_free(handle)?;
        if (slot as usize) < 64 {
            // Wait-free O(1) release into the 64-bit atomic bitset (single atomic OR).
            self.fast_free_bits
                .fetch_or(1u64 << slot, Ordering::Release);
        } else {
            self.push_freelist(slot);
        }
        Ok(())
    }

    /// Releases all `Some(handle)` entries in `handles`, returning fast slots (`< 64`) in a
    /// single wait-free `fetch_or` and splicing any overflow slots (`>= 64`) onto the lock-free
    /// freelist in a single CAS.
    ///
    /// Any handle failing validation is restored to its `handles[i]` entry untouched (zero leaks),
    /// while all valid handles in the slice are recycled cleanly.
    pub fn try_release_batch(
        &self,
        handles: &mut [Option<ExchangeHandle>],
    ) -> Result<usize, (usize, ExchangeError)> {
        let mut fast_mask = 0u64;
        let mut head_slot = FREE_NONE;
        let mut tail_slot = FREE_NONE;
        let mut overflow_released = 0u16;
        let mut released = 0usize;
        let mut first_err: Option<ExchangeError> = None;

        for entry in handles.iter_mut() {
            let Some(handle) = entry.take() else {
                continue;
            };
            match self.release_slot_to_free(handle) {
                Ok(slot) => {
                    if (slot as usize) < 64 {
                        fast_mask |= 1u64 << slot;
                    } else {
                        if head_slot == FREE_NONE {
                            head_slot = slot;
                            tail_slot = slot;
                        } else {
                            self.slots[tail_slot as usize]
                                .next_free
                                .store(slot, Ordering::Relaxed);
                            tail_slot = slot;
                        }
                        overflow_released += 1;
                    }
                    released += 1;
                }
                Err((returned, err)) => {
                    *entry = Some(returned);
                    if first_err.is_none() {
                        first_err = Some(err);
                    }
                }
            }
        }

        if fast_mask != 0 {
            self.fast_free_bits.fetch_or(fast_mask, Ordering::Release);
        }
        if overflow_released > 0 {
            self.push_freelist_chain(head_slot, tail_slot, overflow_released);
        }

        match first_err {
            None => Ok(released),
            Some(err) => Err((released, err)),
        }
    }

    #[inline]
    fn release_slot_to_free(
        &self,
        handle: ExchangeHandle,
    ) -> Result<u16, (ExchangeHandle, ExchangeError)> {
        if handle.pool_id != self.pool_id {
            let err = ExchangeError::WrongPool {
                expected: self.pool_id,
                actual: handle.pool_id,
            };
            return Err((handle, err));
        }
        let Some(desc) = self.slots.get(handle.slot as usize) else {
            return Err((handle, ExchangeError::InvalidSlot));
        };
        if handle.phys_or_offset != self.slot_offset(handle.slot) {
            let err = ExchangeError::WrongPool {
                expected: self.pool_id,
                actual: handle.pool_id,
            };
            return Err((handle, err));
        }

        let expected = pack_ctrl(
            handle.generation,
            handle.owner_domain,
            handle.pkey,
            STATE_OWNED,
        );
        let next_gen = next_nonzero_gen(handle.generation);
        let freed = pack_ctrl(next_gen, 0, 0, STATE_FREE);

        // Single atomic CAS directly from STATE_OWNED -> STATE_FREE. `ExchangeDescriptor::len`
        // reports 0 for STATE_FREE and `init_claimed_slot` overwrites `desc.len` before next
        // STATE_OWNED publication, eliminating the intermediate STATE_TRANSITIONING store.
        if let Err(obs) =
            desc.ctrl
                .compare_exchange(expected, freed, Ordering::AcqRel, Ordering::Acquire)
        {
            let err = classify_owned_mismatch(obs, &handle);
            return Err((handle, err));
        }

        Ok(handle.slot)
    }

    #[inline]
    fn pop_freelist(&self) -> Option<u16> {
        let mut head_packed = self.freelist_head.load(Ordering::Acquire);
        loop {
            let head_slot = unpack_freelist_slot(head_packed);
            if head_slot == FREE_NONE {
                return None;
            }
            let free_len = unpack_freelist_len(head_packed);
            let tag = unpack_freelist_tag(head_packed);
            let next = self.slots[head_slot as usize]
                .next_free
                .load(Ordering::Relaxed);
            let new_packed =
                pack_freelist(tag.wrapping_add(1), free_len.saturating_sub(1), next);
            match self.freelist_head.compare_exchange_weak(
                head_packed,
                new_packed,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return Some(head_slot),
                Err(actual) => {
                    head_packed = actual;
                    core::hint::spin_loop();
                }
            }
        }
    }

    #[inline]
    fn push_freelist(&self, slot: u16) {
        self.push_freelist_chain(slot, slot, 1);
    }

    #[inline]
    fn push_freelist_chain(&self, head_chain: u16, tail_chain: u16, count: u16) {
        let tail_desc = &self.slots[tail_chain as usize];
        let mut head_packed = self.freelist_head.load(Ordering::Relaxed);
        loop {
            let head_slot = unpack_freelist_slot(head_packed);
            let free_len = unpack_freelist_len(head_packed);
            let tag = unpack_freelist_tag(head_packed);
            tail_desc.next_free.store(head_slot, Ordering::Relaxed);
            let new_packed = pack_freelist(
                tag.wrapping_add(1),
                free_len.saturating_add(count),
                head_chain,
            );
            match self.freelist_head.compare_exchange_weak(
                head_packed,
                new_packed,
                Ordering::Release,
                Ordering::Relaxed,
            ) {
                Ok(_) => return,
                Err(actual) => {
                    head_packed = actual;
                    core::hint::spin_loop();
                }
            }
        }
    }

    #[inline]
    fn claim_virgin_slot(&self) -> Option<u16> {
        let mut cur = self.bump_allocated.load(Ordering::Relaxed);
        loop {
            if (cur as usize) >= N {
                return None;
            }
            match self.bump_allocated.compare_exchange_weak(
                cur,
                cur + 1,
                Ordering::AcqRel,
                Ordering::Relaxed,
            ) {
                Ok(_) => return Some(cur as u16),
                Err(actual) => {
                    cur = actual;
                    core::hint::spin_loop();
                }
            }
        }
    }

    #[inline]
    fn claim_virgin_slots(&self, max_count: usize) -> Option<(u16, usize)> {
        let mut cur = self.bump_allocated.load(Ordering::Relaxed);
        loop {
            let cur_usize = cur as usize;
            if cur_usize >= N {
                return None;
            }
            let take = max_count.min(N - cur_usize);
            match self.bump_allocated.compare_exchange_weak(
                cur,
                cur + take as u32,
                Ordering::AcqRel,
                Ordering::Relaxed,
            ) {
                Ok(_) => return Some((cur as u16, take)),
                Err(actual) => {
                    cur = actual;
                    core::hint::spin_loop();
                }
            }
        }
    }

    #[inline]
    fn init_claimed_slot(
        &self,
        slot: u16,
        domain: u16,
        pkey: u8,
        len: u32,
    ) -> ExchangeHandle {
        let desc = &self.slots[slot as usize];
        // Caller exclusively owns `slot`, and the Acquire on `fast_free_bits.fetch_and` (or
        // `pop_freelist`) already synchronized-with the prior owner's Release of STATE_FREE.
        let cur_ctrl = desc.ctrl.load(Ordering::Relaxed);
        let (prev_gen, _, _, prev_state) = unpack_ctrl(cur_ctrl);
        debug_assert_eq!(prev_state, STATE_FREE);

        let new_gen = next_nonzero_gen(prev_gen);
        let phys_or_offset = self.slot_offset(slot);

        // `prev_gen == 0` iff this slot is virgin (`next_nonzero_gen` never wraps to 0).
        if prev_gen == 0 {
            desc.phys_or_offset.store(phys_or_offset, Ordering::Relaxed);
        }
        desc.len.store(len, Ordering::Relaxed);

        // Exclusive ownership of a STATE_FREE slot requires only a single Release store
        // (no concurrent thread can transition a popped STATE_FREE descriptor).
        let desired = pack_ctrl(new_gen, domain, pkey, STATE_OWNED);
        desc.ctrl.store(desired, Ordering::Release);

        ExchangeHandle {
            pool_id: self.pool_id,
            slot,
            owner_domain: domain,
            pkey,
            generation: new_gen,
            phys_or_offset,
            len,
        }
    }
}

impl<const N: usize> Default for ExchangePool<N> {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

#[inline]
fn classify_owned_mismatch(observed_ctrl: u64, handle: &ExchangeHandle) -> ExchangeError {
    let (obs_gen, obs_domain, obs_pkey, obs_state) = unpack_ctrl(observed_ctrl);
    if obs_state != STATE_OWNED {
        ExchangeError::NotOwned
    } else if obs_gen != handle.generation {
        ExchangeError::StaleGeneration {
            expected: obs_gen,
            actual: handle.generation,
        }
    } else if obs_domain != handle.owner_domain {
        ExchangeError::WrongDomain {
            expected: obs_domain,
            actual: handle.owner_domain,
        }
    } else if obs_pkey != handle.pkey {
        ExchangeError::PkeyMismatch {
            expected: obs_pkey,
            actual: handle.pkey,
        }
    } else {
        ExchangeError::NotOwned
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{IoRing, OpCode, RingFull};
    use core::mem::{align_of, size_of};
    use std::sync::atomic::AtomicUsize;
    use std::sync::Arc;
    use std::thread;
    use std::vec::Vec;

    #[test]
    fn abi_layout_descriptor_64b_and_packet_16b() {
        assert_eq!(size_of::<ExchangeDescriptor>(), 64);
        assert_eq!(align_of::<ExchangeDescriptor>(), 64);
        assert_eq!(size_of::<ExchangePacket>(), 16);
        assert_eq!(align_of::<ExchangePool<64>>(), 64);
    }

    #[test]
    fn linear_alloc_transfer_claim_release_and_wire_roundtrip() {
        let pool: ExchangePool<8> = ExchangePool::with_slab(0x1000_0000, 4096);
        assert_eq!(pool.capacity(), 8);
        assert_eq!(pool.live_count(), 0);
        assert_eq!(pool.free_count(), 8);
        assert_ne!(pool.pool_id(), 0);

        // Oversized allocation rejected when slab stride is bounded.
        assert!(pool.alloc(1, 2, 4097).is_none());

        let h = pool.alloc(1, 3, 1500).expect("alloc slot 0");
        assert_eq!(h.pool_id(), pool.pool_id());
        assert_eq!(h.slot(), 0);
        assert_eq!(h.owner_domain(), 1);
        assert_eq!(h.pkey(), 3);
        assert_eq!(h.phys_or_offset(), 0x1000_0000);
        assert_eq!(h.len(), 1500);
        assert_eq!(h.generation(), 1);
        assert_eq!(pool.live_count(), 1);

        let d0 = pool.slot_descriptor(0).unwrap();
        assert_eq!(d0.state(), SlotState::Owned);
        assert_eq!(d0.owner_domain(), 1);
        assert_eq!(d0.pkey(), 3);

        // Transfer consumes `h` by move (impossible to use `h` afterwards at compile time).
        let pkt = pool.transfer(h, 2, 7);
        assert_eq!(pkt.slot, 0);
        assert_eq!(pkt.dst_domain, 2);
        assert_eq!(pkt.pkey, 7);
        assert_eq!(pkt.len, 1500);
        assert_eq!(pkt.generation, 2);
        assert_eq!(d0.state(), SlotState::InTransit);

        // Wire conversions: words, bytes, Sqe, and Cqe all round-trip losslessly.
        let (lo, hi) = pkt.to_words();
        assert_eq!(ExchangePacket::from_words(lo, hi), pkt);
        assert_eq!(ExchangePacket::from_bytes(pkt.to_bytes()), pkt);

        let mut ring: IoRing<8, 8> = IoRing::new();
        let sqe = pkt.attach_to_sqe(Sqe::net_send(9, 0x1000_0000, pkt.len, 0, 0xCAFE));
        ring.submit(sqe).unwrap();
        let popped_sqe = ring.try_pop_sqe().unwrap();
        assert_eq!(popped_sqe.opcode, OpCode::NetSend);
        assert_eq!(ExchangePacket::from_sqe(&popped_sqe), Some(pkt));
        assert_eq!(ExchangePacket::from_sqe(&Sqe::nop(1)), None);

        ring.complete(pkt.to_cqe()).unwrap();
        let popped_cqe = ring.try_complete().unwrap();
        assert_eq!(ExchangePacket::from_cqe(popped_cqe), pkt);

        // Wrong domain cannot hijack in-transit packet.
        assert_eq!(
            pool.claim(pkt, 99),
            Err(ExchangeError::WrongDomain {
                expected: 2,
                actual: 99,
            })
        );

        // Tampered packet.dst_domain reports distinct expected != actual diagnostic.
        let mut bad_dst = pkt;
        bad_dst.dst_domain = 77;
        let err = pool.claim(bad_dst, 2).unwrap_err();
        assert_eq!(
            err,
            ExchangeError::WrongDomain {
                expected: 2,
                actual: 77,
            }
        );
        if let ExchangeError::WrongDomain { expected, actual } = err {
            assert_ne!(expected, actual);
        }

        // Tampered generation, pkey, length, and out-of-range slot all rejected.
        let mut forged = pkt;
        forged.generation = pkt.generation + 1;
        assert_eq!(
            pool.claim(forged, 2),
            Err(ExchangeError::StaleGeneration {
                expected: 2,
                actual: 3,
            })
        );

        let mut bad_pkey = pkt;
        bad_pkey.pkey = 15;
        assert_eq!(
            pool.claim(bad_pkey, 2),
            Err(ExchangeError::PkeyMismatch {
                expected: 7,
                actual: 15,
            })
        );

        let mut bad_len = pkt;
        bad_len.len = 2048;
        assert_eq!(
            pool.claim(bad_len, 2),
            Err(ExchangeError::LengthMismatch {
                expected: 1500,
                actual: 2048,
            })
        );

        let mut bad_slot = pkt;
        bad_slot.slot = 8;
        assert_eq!(pool.claim(bad_slot, 2), Err(ExchangeError::InvalidSlot));

        // Legitimate recipient claims packet -> exclusive ExchangeHandle.
        let claimed = pool.claim(pkt, 2).expect("authorized claim");
        assert_eq!(claimed.pool_id(), pool.pool_id());
        assert_eq!(claimed.slot(), 0);
        assert_eq!(claimed.owner_domain(), 2);
        assert_eq!(claimed.pkey(), 7);
        assert_eq!(claimed.generation(), 2);
        assert_eq!(claimed.len(), 1500);
        assert_eq!(d0.state(), SlotState::Owned);

        // Second claim of the same packet is rejected as AlreadyClaimed!
        assert_eq!(pool.claim(pkt, 2), Err(ExchangeError::AlreadyClaimed));

        // Release returns slot 0 to freelist and bumps generation to 3.
        pool.release(claimed);
        assert_eq!(pool.live_count(), 0);
        assert_eq!(pool.free_count(), 8);
        assert_eq!(d0.state(), SlotState::Free);
        assert_eq!(d0.generation(), 3);

        // Replaying old packet after release is rejected as NotInTransit.
        assert_eq!(pool.claim(pkt, 2), Err(ExchangeError::NotInTransit));

        // Next alloc reuses slot 0 from freelist with generation 4!
        let reused = pool.alloc(5, 1, 64).expect("reuse slot 0");
        assert_eq!(reused.slot(), 0);
        assert_eq!(reused.generation(), 4);
        pool.release(reused);
    }

    #[test]
    fn fallible_transfer_error_returns_handle_without_leaking_slot() {
        let pool: ExchangePool<4> = ExchangePool::with_slab(0x2000_0000, 4096);

        // Case 1: try_transfer_with_len fails on oversized len, returns handle intact,
        // and caller retries with a valid length without losing ownership.
        let h = pool.alloc(1, 2, 1024).expect("alloc slot");
        let (returned_h, err) = pool
            .try_transfer_with_len(h, 2, 5, 4097)
            .expect_err("oversized transfer must fail");
        assert_eq!(
            err,
            ExchangeError::LengthMismatch {
                expected: 4096,
                actual: 4097,
            }
        );
        // Descriptor length and state must remain completely unmutated.
        let d0 = pool.slot_descriptor(returned_h.slot()).unwrap();
        assert_eq!(d0.state(), SlotState::Owned);
        assert_eq!(d0.len(), 1024);
        assert_eq!(pool.live_count(), 1);

        let pkt = pool
            .try_transfer_with_len(returned_h, 2, 5, 2048)
            .expect("retry with valid len succeeds");
        assert_eq!(pkt.len, 2048);
        let claimed = pool.claim(pkt, 2).expect("claim retried packet");
        assert_eq!(claimed.len(), 2048);
        pool.release(claimed);
        assert_eq!(pool.live_count(), 0);
        assert_eq!(pool.free_count(), 4);

        // Case 2: try_transfer_with_len fails and caller chooses try_release to reclaim slot.
        let h2 = pool.alloc(3, 1, 512).expect("alloc slot");
        let (returned_h2, err2) = pool
            .try_transfer_with_len(h2, 4, 2, 8192)
            .expect_err("oversized transfer must fail");
        assert_eq!(
            err2,
            ExchangeError::LengthMismatch {
                expected: 4096,
                actual: 8192,
            }
        );
        pool.try_release(returned_h2)
            .expect("releasing returned handle reclaims slot");
        assert_eq!(pool.live_count(), 0);
        assert_eq!(pool.free_count(), 4);
    }

    #[test]
    fn cross_pool_handle_rejected_without_corrupting_either_pool() {
        // Two pools with identical slot indices, domains, pkeys, lengths, and generations
        // at distinct slab regions (distinct derived pool_ids and base offsets).
        let pool_a: ExchangePool<4> = ExchangePool::with_slab(0x3000_0000, 4096);
        let pool_b: ExchangePool<4> = ExchangePool::with_slab(0x4000_0000, 4096);
        assert_ne!(pool_a.pool_id(), pool_b.pool_id());

        let ha = pool_a.alloc(1, 2, 512).expect("alloc in pool_a");
        let hb = pool_b.alloc(1, 2, 512).expect("alloc in pool_b");
        assert_eq!(ha.slot(), hb.slot());
        assert_eq!(ha.generation(), hb.generation());

        // Attempting to transfer ha on pool_b fails with WrongPool, returns ha intact,
        // and leaves pool_b's slot 0 completely untouched.
        let (ha, err_tx) = pool_b
            .try_transfer_with_len(ha, 9, 3, 128)
            .expect_err("cross-pool transfer must fail");
        assert_eq!(
            err_tx,
            ExchangeError::WrongPool {
                expected: pool_b.pool_id(),
                actual: pool_a.pool_id(),
            }
        );
        let db0 = pool_b.slot_descriptor(0).unwrap();
        assert_eq!(db0.state(), SlotState::Owned);
        assert_eq!(db0.owner_domain(), 1);
        assert_eq!(db0.len(), 512);

        // Attempting to release ha on pool_b fails with WrongPool, returns ha intact,
        // and does not free pool_b's slot 0.
        let (ha, err_rel) = pool_b
            .try_release(ha)
            .expect_err("cross-pool release must fail");
        assert_eq!(
            err_rel,
            ExchangeError::WrongPool {
                expected: pool_b.pool_id(),
                actual: pool_a.pool_id(),
            }
        );
        assert_eq!(db0.state(), SlotState::Owned);
        assert_eq!(pool_b.live_count(), 1);
        assert_eq!(pool_a.live_count(), 1);

        // Both handles remain cleanly releasable on their true owning pools.
        pool_a.try_release(ha).expect("release ha on pool_a");
        pool_b.try_release(hb).expect("release hb on pool_b");
        assert_eq!(pool_a.live_count(), 0);
        assert_eq!(pool_a.free_count(), 4);
        assert_eq!(pool_b.live_count(), 0);
        assert_eq!(pool_b.free_count(), 4);

        // Runtime `new_unique()` pools also isolate identical slot/offset layouts.
        let uniq_a: ExchangePool<4> = ExchangePool::new_unique();
        let uniq_b: ExchangePool<4> = ExchangePool::new_unique();
        assert_ne!(uniq_a.pool_id(), uniq_b.pool_id());
        let hu = uniq_a.alloc(1, 0, 64).expect("alloc uniq_a");
        let (hu, err_u) = uniq_b
            .try_release(hu)
            .expect_err("cross-pool unique release must fail");
        assert_eq!(
            err_u,
            ExchangeError::WrongPool {
                expected: uniq_b.pool_id(),
                actual: uniq_a.pool_id(),
            }
        );
        uniq_a.release(hu);
        assert_eq!(uniq_a.live_count(), 0);
    }

    #[test]
    fn capacity_exhaustion_and_full_recycling() {
        const CAP: usize = 16;
        let pool: ExchangePool<CAP> = ExchangePool::new();

        let mut handles = Vec::with_capacity(CAP);
        for i in 0..CAP {
            let h = pool.alloc(1, 0, 128).expect("within capacity");
            assert_eq!(h.slot(), i as u16);
            handles.push(h);
        }
        assert_eq!(pool.live_count(), CAP);
        assert_eq!(pool.free_count(), 0);
        assert!(pool.alloc(1, 0, 128).is_none());

        // Release all and re-allocate twice to prove zero slot leaks.
        for h in handles.drain(..) {
            pool.release(h);
        }
        assert_eq!(pool.live_count(), 0);
        assert_eq!(pool.free_count(), CAP);

        for _ in 0..CAP {
            handles.push(pool.alloc(2, 4, 256).expect("recycled slot"));
        }
        assert!(pool.alloc(2, 4, 256).is_none());
        for h in handles {
            pool.release(h);
        }
        assert_eq!(pool.live_count(), 0);
    }

    #[test]
    fn concurrent_double_claim_attack_allows_exactly_one_winner() {
        const ROUNDS: usize = 512;
        const ATTACKERS: usize = 4;

        let pool = Arc::new(ExchangePool::<32>::new());

        for round in 0..ROUNDS {
            let h = pool.alloc(1, 1, 512).expect("alloc");
            let pkt = pool.transfer(h, 2, 2);

            let winners = Arc::new(AtomicUsize::new(0));
            let mut threads = Vec::with_capacity(ATTACKERS);
            for _ in 0..ATTACKERS {
                let p = Arc::clone(&pool);
                let w = Arc::clone(&winners);
                threads.push(thread::spawn(move || {
                    if let Ok(claimed) = p.claim(pkt, 2) {
                        w.fetch_add(1, Ordering::AcqRel);
                        assert_eq!(claimed.owner_domain(), 2);
                        assert_eq!(claimed.pkey(), 2);
                        assert_eq!(claimed.len(), 512);
                        p.release(claimed);
                    }
                }));
            }
            for t in threads {
                t.join().expect("attacker thread");
            }
            assert_eq!(
                winners.load(Ordering::Acquire),
                1,
                "round {round}: exactly one claimant must win CAS"
            );
        }
        assert_eq!(pool.live_count(), 0);
        assert_eq!(pool.free_count(), 32);
    }

    #[test]
    fn multithreaded_20k_transfer_conservation_and_zero_double_claim_stress() {
        // 4 producer->consumer pipelines sharing one lock-free ExchangePool<64>,
        // performing 20,000 total zero-copy transfers over IoRing SQ/CQ + adversarial
        // double-claim probes, proving strict slot conservation and zero double-claims.
        const PIPELINES: usize = 4;
        const TRANSFERS_PER_PIPELINE: usize = 5_000;
        const TOTAL_TRANSFERS: usize = PIPELINES * TRANSFERS_PER_PIPELINE;

        let pool = Arc::new(ExchangePool::<64>::with_slab(0x8000_0000, 4096));
        let total_claimed = Arc::new(AtomicUsize::new(0));
        let double_claim_rejections = Arc::new(AtomicUsize::new(0));
        let wrong_domain_rejections = Arc::new(AtomicUsize::new(0));

        let mut handles = Vec::with_capacity(PIPELINES * 2);

        for pipe in 0..PIPELINES {
            let ring = Arc::new(IoRing::<64, 64>::new());
            let src_domain = (pipe as u16) * 2 + 1;
            let dst_domain = (pipe as u16) * 2 + 2;
            let pkey = (pipe as u8) + 1;

            let prod_pool = Arc::clone(&pool);
            let prod_ring = Arc::clone(&ring);
            handles.push(thread::spawn(move || {
                let mut client = prod_ring.claim_client().expect("claim client");
                for i in 0..TRANSFERS_PER_PIPELINE {
                    let payload_len = ((i % 4096) + 1) as u32;
                    let h = loop {
                        if let Some(h) = prod_pool.alloc(src_domain, pkey, payload_len) {
                            break h;
                        }
                        core::hint::spin_loop();
                    };
                    let pkt = prod_pool.transfer(h, dst_domain, pkey);
                    let sqe = pkt.attach_to_sqe(Sqe::net_send(
                        pipe as u32,
                        prod_pool.slot_offset(pkt.slot),
                        pkt.len,
                        0,
                        i as u64,
                    ));
                    loop {
                        match client.submit(sqe) {
                            Ok(()) => break,
                            Err(RingFull) => core::hint::spin_loop(),
                        }
                    }
                }
            }));

            let cons_pool = Arc::clone(&pool);
            let cons_ring = Arc::clone(&ring);
            let cons_claimed = Arc::clone(&total_claimed);
            let cons_dup_rej = Arc::clone(&double_claim_rejections);
            let cons_dom_rej = Arc::clone(&wrong_domain_rejections);
            handles.push(thread::spawn(move || {
                let mut worker = cons_ring.claim_worker().expect("claim worker");
                let mut done = 0usize;
                while done < TRANSFERS_PER_PIPELINE {
                    let Some(sqe) = worker.try_pop_sqe() else {
                        core::hint::spin_loop();
                        continue;
                    };
                    let pkt = ExchangePacket::from_sqe(&sqe).expect("valid embedded packet");
                    let expected_len = ((done % 4096) + 1) as u32;
                    assert_eq!(pkt.len, expected_len);

                    // Periodic wrong-domain probe must fail before legitimate claim.
                    if done % 250 == 0 {
                        let wrong = cons_pool.claim(pkt, dst_domain.wrapping_add(100));
                        assert!(matches!(wrong, Err(ExchangeError::WrongDomain { .. })));
                        cons_dom_rej.fetch_add(1, Ordering::Relaxed);
                    }

                    let handle = cons_pool
                        .claim(pkt, dst_domain)
                        .expect("legitimate claim must succeed");
                    assert_eq!(handle.owner_domain(), dst_domain);
                    assert_eq!(handle.pkey(), pkey);
                    assert_eq!(handle.len(), expected_len);
                    assert_eq!(handle.phys_or_offset(), cons_pool.slot_offset(handle.slot()));

                    // Adversarial immediate double-claim MUST fail!
                    let dup = cons_pool.claim(pkt, dst_domain);
                    assert_eq!(dup, Err(ExchangeError::AlreadyClaimed));
                    cons_dup_rej.fetch_add(1, Ordering::Relaxed);

                    cons_pool.release(handle);
                    cons_claimed.fetch_add(1, Ordering::Relaxed);
                    done += 1;
                }
            }));
        }

        for h in handles {
            h.join().expect("pipeline thread join");
        }

        // Conservation & zero-double-claim invariants!
        assert_eq!(total_claimed.load(Ordering::Acquire), TOTAL_TRANSFERS);
        assert_eq!(
            double_claim_rejections.load(Ordering::Acquire),
            TOTAL_TRANSFERS
        );
        assert_eq!(
            wrong_domain_rejections.load(Ordering::Acquire),
            PIPELINES * (TRANSFERS_PER_PIPELINE / 250)
        );
        assert_eq!(pool.live_count(), 0);
        assert_eq!(pool.free_count(), 64);

        // Verify every single slot in the pool is strictly Free and re-allocatable.
        let mut all = Vec::with_capacity(64);
        for _ in 0..64 {
            all.push(pool.alloc(1, 0, 64).expect("all 64 slots conserved"));
        }
        assert!(pool.alloc(1, 0, 64).is_none());
        for h in all {
            pool.release(h);
        }
        assert_eq!(pool.live_count(), 0);
    }
}
