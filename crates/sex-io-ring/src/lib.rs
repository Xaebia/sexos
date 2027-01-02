// SPDX-License-Identifier: GPL-3.0-only
//! Zero-syscall lock-free `AtomicRing` async I/O & networking ring protocol (`sex-io-ring`).
//!
//! Designed for SexOS's single-address-space PKU shared memory between applications and
//! I/O servers (`sexdrive`, `sexnet`, `sexfiles`), matching `crates/sex-pdx`'s zero-allocation
//! `#![no_std]` atomic ring conventions.
//!
//! # Architecture
//!
//! - [`SqRing`]: Submission Queue Ring (client -> server). Producer writes [`Sqe`] entries
//!   and advances `tail` with `Ordering::Release`; consumer pops [`Sqe`] entries and advances
//!   `head` with `Ordering::Release`.
//! - [`CqRing`]: Completion Queue Ring (server -> client). Server writes [`Cqe`] entries
//!   and advances `tail` with `Ordering::Release`; client polls [`Cqe`] entries with zero
//!   syscalls (`try_complete`, `drain_completions`) and advances `head` with `Ordering::Release`.
//! - [`IoRing`]: Complete paired SQ/CQ ring with a 64-byte aligned [`IoRingHeader`] and
//!   exact `#[repr(C, align(64))]` cache-line isolation between producer and consumer indices
//!   to eliminate false sharing across multi-core x86-64 CPUs (e.g. Intel i9-11980HK).

#![no_std]

#[cfg(test)]
extern crate std;

pub mod exchange;
pub mod wait_doorbell;

pub use exchange::{
    ExchangeDescriptor, ExchangeError, ExchangeHandle, ExchangePacket, ExchangePool, SlotState,
    DEFAULT_EXCHANGE_SLOTS, DEFAULT_SLOT_STRIDE, EXCHANGE_PACKET_SQE_MAGIC,
};
pub use wait_doorbell::{
    detect_wait_backend, detect_wait_backend_from_cpuid, probe_wait_backend_raw, DoorbellLine,
    WaitBackend, WaitDoorbell, WaitOutcome, WaitPolicy, WaitTier,
};

use core::cell::UnsafeCell;
use core::fmt;
use core::marker::PhantomData;
use core::ops::{Deref, DerefMut};
use core::sync::atomic::{AtomicBool, AtomicU32, Ordering};

/// Hardware cache-line size (64 bytes on x86-64 and ARM64).
pub const CACHE_LINE_SIZE: usize = 64;

/// Magic header tag (`"SIOR"` — SexOS I/O Ring) for PKU shared-memory attachment validation.
pub const IO_RING_MAGIC: u32 = 0x5349_4F52;

/// Wire protocol version.
pub const IO_RING_VERSION: u32 = 1;

/// Default Submission Queue depth (power of two).
pub const DEFAULT_SQ_ENTRIES: usize = 256;

/// Default Completion Queue depth (power of two).
pub const DEFAULT_CQ_ENTRIES: usize = 256;

/// Submission Queue Entry flags (`Sqe::flags`).
pub mod sqe_flags {
    /// Buffer address refers to a pre-registered fixed DMA/PKU buffer slot (`Sqe::buf_index`).
    pub const FIXED_BUF: u8 = 1 << 0;
    /// Drain all prior SQEs before executing this SQE.
    pub const DRAIN: u8 = 1 << 1;
    /// Link this SQE to the next SQE in submission order.
    pub const LINK: u8 = 1 << 2;
    /// Hint that this operation may be executed asynchronously off-core.
    pub const ASYNC: u8 = 1 << 3;
    /// Zero-copy capability-lent buffer transfer.
    pub const ZERO_COPY: u8 = 1 << 4;
}

/// Completion Queue Entry flags (`Cqe::flags`).
pub mod cqe_flags {
    /// More CQEs will follow for the same `user_data` (multishot poll / recv).
    pub const MORE: u32 = 1 << 0;
    /// Upper 16 bits of `flags` carry the selected buffer ID.
    pub const BUFFER: u32 = 1 << 1;
    /// Zero-copy completion notification (buffer is now safe to reuse).
    pub const NOTIFICATION: u32 = 1 << 2;
}

/// Shared ring status flags (`SqRing::flags`).
pub mod ring_flags {
    /// Consumer is parked/sleeping and needs a doorbell wakeup when new SQEs arrive.
    pub const SQ_NEED_WAKEUP: u32 = 1 << 0;
    /// One or more CQEs could not be pushed due to a full CQ.
    pub const SQ_CQ_OVERFLOW: u32 = 1 << 1;
}

/// Operation code carried by each [`Sqe`].
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum OpCode {
    /// No-operation (useful for ring round-trip latency probes and barriers).
    Nop = 0,
    /// Block / file read from `offset` into `addr` (`len` bytes).
    Read = 1,
    /// Block / file write from `addr` to `offset` (`len` bytes).
    Write = 2,
    /// Flush / sync storage device or file handle to durable media.
    Fsync = 3,
    /// Asynchronous network send from `addr` (`len` bytes).
    NetSend = 4,
    /// Asynchronous network receive into `addr` (`len` bytes).
    NetRecv = 5,
    /// Readiness poll on capability/socket `fd_or_cap` with event mask in `op_flags`.
    Poll = 6,
}

impl OpCode {
    /// Converts a raw wire byte into an [`OpCode`], returning `None` for unknown values.
    #[inline]
    pub const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            0 => Some(Self::Nop),
            1 => Some(Self::Read),
            2 => Some(Self::Write),
            3 => Some(Self::Fsync),
            4 => Some(Self::NetSend),
            5 => Some(Self::NetRecv),
            6 => Some(Self::Poll),
            _ => None,
        }
    }

    /// Returns the raw wire byte representation.
    #[inline]
    pub const fn as_u8(self) -> u8 {
        self as u8
    }
}

/// Backpressure error returned when a submission or completion ring has no free slots.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RingFull;

impl fmt::Display for RingFull {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("io ring is full")
    }
}

/// Submission Queue Entry (exact 64 bytes, 64-byte cache-line aligned).
///
/// Mirrors the compact, zero-indirection descriptor model of `io_uring_sqe` while carrying
/// SexOS capability handles (`fd_or_cap`) and PKU protection-key domain tags (`personality`).
#[repr(C, align(64))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Sqe {
    /// Operation to perform.
    pub opcode: OpCode,
    /// Submission flags ([`sqe_flags`]).
    pub flags: u8,
    /// I/O priority class/level.
    pub ioprio: u16,
    /// Capability slot, block device handle, or socket descriptor.
    pub fd_or_cap: u32,
    /// Byte offset (or LBA / peer address depending on opcode).
    pub offset: u64,
    /// Virtual or DMA buffer address in shared memory.
    pub addr: u64,
    /// Transfer length in bytes.
    pub len: u32,
    /// Opcode-specific flags (e.g. poll mask, MSG_DONTWAIT, FSYNC_DATASYNC).
    pub op_flags: u32,
    /// Opaque caller correlation tag echoed verbatim in the matching [`Cqe`].
    pub user_data: u64,
    /// Pre-registered buffer index when [`sqe_flags::FIXED_BUF`] is set.
    pub buf_index: u16,
    /// PKU domain / protection-key tag for single-address-space isolation.
    pub personality: u16,
    /// Reserved for future extensions; must be zeroed.
    pub reserved: [u32; 5],
}

impl Sqe {
    /// Constructs a [`OpCode::Nop`] submission entry with the given correlation tag.
    #[inline]
    pub const fn nop(user_data: u64) -> Self {
        Self {
            opcode: OpCode::Nop,
            flags: 0,
            ioprio: 0,
            fd_or_cap: 0,
            offset: 0,
            addr: 0,
            len: 0,
            op_flags: 0,
            user_data,
            buf_index: 0,
            personality: 0,
            reserved: [0; 5],
        }
    }

    /// Constructs a [`OpCode::Read`] submission entry.
    #[inline]
    pub const fn read(fd_or_cap: u32, offset: u64, addr: u64, len: u32, user_data: u64) -> Self {
        Self {
            opcode: OpCode::Read,
            fd_or_cap,
            offset,
            addr,
            len,
            user_data,
            ..Self::nop(user_data)
        }
    }

    /// Constructs a [`OpCode::Write`] submission entry.
    #[inline]
    pub const fn write(fd_or_cap: u32, offset: u64, addr: u64, len: u32, user_data: u64) -> Self {
        Self {
            opcode: OpCode::Write,
            fd_or_cap,
            offset,
            addr,
            len,
            user_data,
            ..Self::nop(user_data)
        }
    }

    /// Constructs an [`OpCode::Fsync`] submission entry.
    #[inline]
    pub const fn fsync(fd_or_cap: u32, op_flags: u32, user_data: u64) -> Self {
        Self {
            opcode: OpCode::Fsync,
            fd_or_cap,
            op_flags,
            user_data,
            ..Self::nop(user_data)
        }
    }

    /// Constructs an [`OpCode::NetSend`] submission entry.
    #[inline]
    pub const fn net_send(
        fd_or_cap: u32,
        addr: u64,
        len: u32,
        op_flags: u32,
        user_data: u64,
    ) -> Self {
        Self {
            opcode: OpCode::NetSend,
            fd_or_cap,
            addr,
            len,
            op_flags,
            user_data,
            ..Self::nop(user_data)
        }
    }

    /// Constructs an [`OpCode::NetRecv`] submission entry.
    #[inline]
    pub const fn net_recv(
        fd_or_cap: u32,
        addr: u64,
        len: u32,
        op_flags: u32,
        user_data: u64,
    ) -> Self {
        Self {
            opcode: OpCode::NetRecv,
            fd_or_cap,
            addr,
            len,
            op_flags,
            user_data,
            ..Self::nop(user_data)
        }
    }

    /// Constructs an [`OpCode::Poll`] submission entry.
    #[inline]
    pub const fn poll(fd_or_cap: u32, event_mask: u32, user_data: u64) -> Self {
        Self {
            opcode: OpCode::Poll,
            fd_or_cap,
            op_flags: event_mask,
            user_data,
            ..Self::nop(user_data)
        }
    }

    /// Adds [`sqe_flags`] bits to this entry.
    #[inline]
    pub const fn with_flags(mut self, flags: u8) -> Self {
        self.flags |= flags;
        self
    }

    /// Attaches a registered buffer slot and sets [`sqe_flags::FIXED_BUF`].
    #[inline]
    pub const fn with_fixed_buf(mut self, buf_index: u16) -> Self {
        self.flags |= sqe_flags::FIXED_BUF;
        self.buf_index = buf_index;
        self
    }

    /// Attaches a PKU protection-key domain tag.
    #[inline]
    pub const fn with_personality(mut self, personality: u16) -> Self {
        self.personality = personality;
        self
    }

    /// Serializes this 64-byte [`Sqe`] to little-endian wire bytes with zero `unsafe`.
    #[inline]
    pub const fn to_raw_bytes(self) -> [u8; 64] {
        let ioprio = self.ioprio.to_le_bytes();
        let fd = self.fd_or_cap.to_le_bytes();
        let off = self.offset.to_le_bytes();
        let addr = self.addr.to_le_bytes();
        let len = self.len.to_le_bytes();
        let opf = self.op_flags.to_le_bytes();
        let ud = self.user_data.to_le_bytes();
        let bi = self.buf_index.to_le_bytes();
        let pers = self.personality.to_le_bytes();
        let r0 = self.reserved[0].to_le_bytes();
        let r1 = self.reserved[1].to_le_bytes();
        let r2 = self.reserved[2].to_le_bytes();
        let r3 = self.reserved[3].to_le_bytes();
        let r4 = self.reserved[4].to_le_bytes();
        [
            self.opcode.as_u8(),
            self.flags,
            ioprio[0],
            ioprio[1],
            fd[0],
            fd[1],
            fd[2],
            fd[3],
            off[0],
            off[1],
            off[2],
            off[3],
            off[4],
            off[5],
            off[6],
            off[7],
            addr[0],
            addr[1],
            addr[2],
            addr[3],
            addr[4],
            addr[5],
            addr[6],
            addr[7],
            len[0],
            len[1],
            len[2],
            len[3],
            opf[0],
            opf[1],
            opf[2],
            opf[3],
            ud[0],
            ud[1],
            ud[2],
            ud[3],
            ud[4],
            ud[5],
            ud[6],
            ud[7],
            bi[0],
            bi[1],
            pers[0],
            pers[1],
            r0[0],
            r0[1],
            r0[2],
            r0[3],
            r1[0],
            r1[1],
            r1[2],
            r1[3],
            r2[0],
            r2[1],
            r2[2],
            r2[3],
            r3[0],
            r3[1],
            r3[2],
            r3[3],
            r4[0],
            r4[1],
            r4[2],
            r4[3],
        ]
    }

    /// Validates and deserializes a 64-byte untrusted wire buffer into an [`Sqe`].
    ///
    /// Returns `None` if `bytes[0]` is not a valid [`OpCode`] discriminant, preventing
    /// invalid enum values from entering Rust code from untrusted shared memory.
    #[inline]
    pub const fn from_raw_bytes(bytes: &[u8; 64]) -> Option<Self> {
        let Some(opcode) = OpCode::from_u8(bytes[0]) else {
            return None;
        };
        Some(Self {
            opcode,
            flags: bytes[1],
            ioprio: u16::from_le_bytes([bytes[2], bytes[3]]),
            fd_or_cap: u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]),
            offset: u64::from_le_bytes([
                bytes[8], bytes[9], bytes[10], bytes[11], bytes[12], bytes[13], bytes[14],
                bytes[15],
            ]),
            addr: u64::from_le_bytes([
                bytes[16], bytes[17], bytes[18], bytes[19], bytes[20], bytes[21], bytes[22],
                bytes[23],
            ]),
            len: u32::from_le_bytes([bytes[24], bytes[25], bytes[26], bytes[27]]),
            op_flags: u32::from_le_bytes([bytes[28], bytes[29], bytes[30], bytes[31]]),
            user_data: u64::from_le_bytes([
                bytes[32], bytes[33], bytes[34], bytes[35], bytes[36], bytes[37], bytes[38],
                bytes[39],
            ]),
            buf_index: u16::from_le_bytes([bytes[40], bytes[41]]),
            personality: u16::from_le_bytes([bytes[42], bytes[43]]),
            reserved: [
                u32::from_le_bytes([bytes[44], bytes[45], bytes[46], bytes[47]]),
                u32::from_le_bytes([bytes[48], bytes[49], bytes[50], bytes[51]]),
                u32::from_le_bytes([bytes[52], bytes[53], bytes[54], bytes[55]]),
                u32::from_le_bytes([bytes[56], bytes[57], bytes[58], bytes[59]]),
                u32::from_le_bytes([bytes[60], bytes[61], bytes[62], bytes[63]]),
            ],
        })
    }
}

/// Completion Queue Entry (exact 16 bytes, 16-byte aligned; 4 entries per 64-byte cache line).
#[repr(C, align(16))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Cqe {
    /// Correlation tag copied from the originating [`Sqe::user_data`].
    pub user_data: u64,
    /// Non-negative result (e.g. bytes transferred) or negative error code.
    pub res: i32,
    /// Completion flags ([`cqe_flags`]).
    pub flags: u32,
}

impl Cqe {
    /// Constructs a completion entry.
    #[inline]
    pub const fn new(user_data: u64, res: i32, flags: u32) -> Self {
        Self {
            user_data,
            res,
            flags,
        }
    }

    /// Constructs a successful completion entry with `res >= 0`.
    #[inline]
    pub const fn ok(user_data: u64, bytes: u32) -> Self {
        Self {
            user_data,
            res: bytes as i32,
            flags: 0,
        }
    }

    /// Constructs an error completion entry with a negative error code.
    #[inline]
    pub const fn err(user_data: u64, errno: i32) -> Self {
        let neg = if errno > 0 { -errno } else { errno };
        Self {
            user_data,
            res: neg,
            flags: 0,
        }
    }

    /// Returns `true` if `res >= 0`.
    #[inline]
    pub const fn is_ok(self) -> bool {
        self.res >= 0
    }

    /// Returns `true` if `res < 0`.
    #[inline]
    pub const fn is_err(self) -> bool {
        self.res < 0
    }

    /// Returns the number of transferred bytes if `res >= 0`.
    #[inline]
    pub const fn bytes_transferred(self) -> Option<u32> {
        if self.res >= 0 {
            Some(self.res as u32)
        } else {
            None
        }
    }
}

/// Cache-line padded wrapper (`#[repr(C, align(64))]`) to isolate producer and consumer
/// atomic indices onto distinct 64-byte cache lines and eliminate cross-core false sharing.
#[repr(C, align(64))]
pub struct CachePadded<T> {
    value: T,
}

impl<T> CachePadded<T> {
    /// Creates a new cache-line padded value.
    #[inline]
    pub const fn new(value: T) -> Self {
        Self { value }
    }

    /// Consumes the wrapper and returns the inner value.
    #[inline]
    pub fn into_inner(self) -> T {
        self.value
    }
}

impl<T> Deref for CachePadded<T> {
    type Target = T;

    #[inline]
    fn deref(&self) -> &T {
        &self.value
    }
}

impl<T> DerefMut for CachePadded<T> {
    #[inline]
    fn deref_mut(&mut self) -> &mut T {
        &mut self.value
    }
}

impl<T: fmt::Debug> fmt::Debug for CachePadded<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("CachePadded").field(&self.value).finish()
    }
}

/// Lock-free Submission Queue Ring with power-of-two capacity `N`.
///
/// `tail` (producer) and `head` (consumer) reside on separate 64-byte cache lines.
/// Wrapping monotonic `u32` indices allow all `N` slots to be utilized simultaneously
/// without wasting a sentinel slot.
#[repr(C, align(64))]
pub struct SqRing<const N: usize = DEFAULT_SQ_ENTRIES> {
    /// Producer-owned submission tail (cache line 0, offset 0).
    tail: CachePadded<AtomicU32>,
    /// Consumer-owned submission head (cache line 1, offset 64).
    head: CachePadded<AtomicU32>,
    /// Shared status flags (cache line 2, offset 128).
    flags: CachePadded<AtomicU32>,
    /// Ring descriptor array (starts at offset 192, 64-byte aligned).
    entries: UnsafeCell<[Sqe; N]>,
}

// SAFETY: `SqRing` contains `Sqe` (a `Copy + Send` POD struct) and atomic indices.
// Safe concurrent access is gated through exclusive `&mut` methods or SPSC-checked
// `IoClient`/`IoWorker` handles that guarantee at most one producer and one consumer.
unsafe impl<const N: usize> Send for SqRing<N> {}
unsafe impl<const N: usize> Sync for SqRing<N> {}

impl<const N: usize> SqRing<N> {
    const MASK: u32 = {
        assert!(N > 0, "SqRing capacity must be non-zero");
        assert!(N.is_power_of_two(), "SqRing capacity must be a power of two");
        assert!(
            N <= (u32::MAX as usize / 2),
            "SqRing capacity must fit in half u32 space for wrapping arithmetic"
        );
        (N - 1) as u32
    };

    /// Creates a new empty submission ring suitable for `static` or PKU shared memory.
    pub const fn new() -> Self {
        let _ = Self::MASK;
        Self {
            tail: CachePadded::new(AtomicU32::new(0)),
            head: CachePadded::new(AtomicU32::new(0)),
            flags: CachePadded::new(AtomicU32::new(0)),
            entries: UnsafeCell::new([Sqe::nop(0); N]),
        }
    }

    /// Ring capacity in entries.
    #[inline]
    pub const fn capacity(&self) -> usize {
        N
    }

    /// Current snapshot of consumer head index.
    #[inline]
    pub fn head(&self) -> u32 {
        self.head.load(Ordering::Acquire)
    }

    /// Current snapshot of producer tail index.
    #[inline]
    pub fn tail(&self) -> u32 {
        self.tail.load(Ordering::Acquire)
    }

    /// Approximate number of pending submissions currently in the ring.
    ///
    /// Loads `head` before `tail` so benign concurrent progress cannot underflow `tail - head`
    /// to `u32::MAX`. Returns `0` if peer indices appear inverted (`diff > u32::MAX / 2`) and
    /// clamps benign snapshot overlap to `N`.
    #[inline]
    pub fn len(&self) -> usize {
        let head = self.head.load(Ordering::Acquire);
        let tail = self.tail.load(Ordering::Acquire);
        let diff = tail.wrapping_sub(head);
        if diff > (u32::MAX / 2) {
            0
        } else {
            (diff as usize).min(N)
        }
    }

    /// Returns `true` if the current `(head, tail)` snapshot satisfies `tail - head <= N`.
    #[inline]
    pub fn is_consistent(&self) -> bool {
        let head = self.head.load(Ordering::Acquire);
        let tail = self.tail.load(Ordering::Acquire);
        (tail.wrapping_sub(head) as usize) <= N
    }

    /// Approximate number of free submission slots.
    #[inline]
    pub fn free(&self) -> usize {
        N.saturating_sub(self.len())
    }

    /// Returns `true` if no submissions are pending.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Returns `true` if the submission ring is full.
    #[inline]
    pub fn is_full(&self) -> bool {
        self.len() >= N
    }

    /// Reads the shared [`ring_flags`] word.
    #[inline]
    pub fn flags(&self) -> u32 {
        self.flags.load(Ordering::Acquire)
    }

    /// Returns `true` if the consumer has requested a wakeup doorbell.
    #[inline]
    pub fn needs_wakeup(&self) -> bool {
        (self.flags.load(Ordering::Acquire) & ring_flags::SQ_NEED_WAKEUP) != 0
    }

    /// Sets or clears [`ring_flags::SQ_NEED_WAKEUP`].
    #[inline]
    pub fn set_need_wakeup(&self, need: bool) {
        if need {
            self.flags
                .fetch_or(ring_flags::SQ_NEED_WAKEUP, Ordering::Release);
        } else {
            self.flags
                .fetch_and(!ring_flags::SQ_NEED_WAKEUP, Ordering::Release);
        }
    }

    /// Single-threaded / `&mut` submission of one [`Sqe`].
    #[inline]
    pub fn submit(&mut self, sqe: Sqe) -> Result<(), RingFull> {
        // SAFETY: `&mut self` guarantees exclusive access.
        unsafe { self.push_spsc(sqe) }
    }

    /// Single-threaded / `&mut` batched submission of up to `sqes.len()` entries.
    #[inline]
    pub fn submit_batch(&mut self, sqes: &[Sqe]) -> Result<usize, RingFull> {
        // SAFETY: `&mut self` guarantees exclusive access.
        unsafe { self.submit_batch_spsc(sqes) }
    }

    /// Single-threaded / `&mut` all-or-nothing batched submission.
    #[inline]
    pub fn submit_batch_exact(&mut self, sqes: &[Sqe]) -> Result<(), RingFull> {
        // SAFETY: `&mut self` guarantees exclusive access.
        unsafe { self.submit_batch_exact_spsc(sqes) }
    }

    /// Single-threaded / `&mut` pop of one [`Sqe`].
    #[inline]
    pub fn try_pop(&mut self) -> Option<Sqe> {
        // SAFETY: `&mut self` guarantees exclusive access.
        unsafe { self.pop_spsc() }
    }

    /// Single-threaded / `&mut` batch drain of pending [`Sqe`] entries.
    #[inline]
    pub fn drain(&mut self, out: &mut [Sqe]) -> usize {
        // SAFETY: `&mut self` guarantees exclusive access.
        unsafe { self.drain_spsc(out) }
    }

    /// # Safety
    /// Caller must guarantee exclusive write access to slot `pos & MASK`.
    #[inline(always)]
    unsafe fn write_one(&self, pos: u32, sqe: Sqe) {
        let idx = (pos & Self::MASK) as usize;
        // SAFETY: `entries` is `UnsafeCell<[Sqe; N]>`, `idx < N`, and caller holds
        // exclusive write ownership of `idx` until `tail` is released.
        unsafe {
            self.entries.get().cast::<Sqe>().add(idx).write(sqe);
        }
    }

    /// # Safety
    /// Caller must guarantee immutable read access to slot `pos & MASK`.
    #[inline(always)]
    unsafe fn read_one(&self, pos: u32) -> Sqe {
        let idx = (pos & Self::MASK) as usize;
        // SAFETY: `entries` is `UnsafeCell<[Sqe; N]>`, `idx < N`, and caller holds
        // synchronized read ownership of `idx` until `head` is released.
        unsafe { self.entries.get().cast::<Sqe>().add(idx).read() }
    }

    /// Wrap-safe 2-segment bulk copy into the ring buffer.
    ///
    /// # Safety
    /// Caller must guarantee exclusive write access to the `src.len()` slots starting at
    /// `start_pos` (mod `N`), and `src.len() <= N`.
    #[inline]
    unsafe fn write_wrap(&self, start_pos: u32, src: &[Sqe]) {
        let count = src.len();
        debug_assert!(count <= N);
        let start = (start_pos & Self::MASK) as usize;
        let first = count.min(N - start);
        let second = count - first;
        let base = self.entries.get().cast::<Sqe>();
        // SAFETY: `base` has valid provenance across all `N` elements of `UnsafeCell<[Sqe; N]>`.
        // `start < N`, `start + first <= N`, and `second <= start < N`, so both copy ranges are
        // strictly in-bounds, disjoint, and do not alias `src`.
        unsafe {
            core::ptr::copy_nonoverlapping(src.as_ptr(), base.add(start), first);
            if second != 0 {
                core::ptr::copy_nonoverlapping(src.as_ptr().add(first), base, second);
            }
        }
    }

    /// Wrap-safe 2-segment bulk copy out of the ring buffer.
    ///
    /// # Safety
    /// Caller must guarantee immutable read access to the `dst.len()` slots starting at
    /// `start_pos` (mod `N`), and `dst.len() <= N`.
    #[inline]
    unsafe fn read_wrap(&self, start_pos: u32, dst: &mut [Sqe]) {
        let count = dst.len();
        debug_assert!(count <= N);
        let start = (start_pos & Self::MASK) as usize;
        let first = count.min(N - start);
        let second = count - first;
        let base = self.entries.get().cast::<Sqe>() as *const Sqe;
        // SAFETY: `base` has valid read provenance across all `N` elements of `UnsafeCell<[Sqe; N]>`.
        // `start < N`, `start + first <= N`, and `second <= start < N`, so both copy ranges are
        // strictly in-bounds and do not alias `dst`.
        unsafe {
            core::ptr::copy_nonoverlapping(base.add(start), dst.as_mut_ptr(), first);
            if second != 0 {
                core::ptr::copy_nonoverlapping(base, dst.as_mut_ptr().add(first), second);
            }
        }
    }

    /// # Safety
    /// Caller must guarantee single-producer exclusivity on this `SqRing`.
    #[inline]
    unsafe fn push_spsc(&self, sqe: Sqe) -> Result<(), RingFull> {
        let tail = self.tail.load(Ordering::Relaxed);
        let head = self.head.load(Ordering::Acquire);
        if tail.wrapping_sub(head) as usize >= N {
            return Err(RingFull);
        }
        // SAFETY: `tail - head < N` guarantees consumer has released `tail & MASK`
        // (synchronized via Acquire load on `head`), and single-producer guarantees
        // exclusive write access until we Release-store `tail + 1`.
        unsafe {
            self.write_one(tail, sqe);
        }
        self.tail.store(tail.wrapping_add(1), Ordering::Release);
        Ok(())
    }

    /// # Safety
    /// Caller must guarantee single-producer exclusivity on this `SqRing`.
    #[inline]
    unsafe fn submit_batch_spsc(&self, sqes: &[Sqe]) -> Result<usize, RingFull> {
        if sqes.is_empty() {
            return Ok(0);
        }
        let tail = self.tail.load(Ordering::Relaxed);
        let head = self.head.load(Ordering::Acquire);
        let used = tail.wrapping_sub(head) as usize;
        if used >= N {
            return Err(RingFull);
        }
        let count = sqes.len().min(N - used);
        // SAFETY: `count <= N - used <= N`; all `count` slots are free and exclusively owned.
        unsafe {
            self.write_wrap(tail, &sqes[..count]);
        }
        // Publish the entire batch with a single Release store.
        self.tail
            .store(tail.wrapping_add(count as u32), Ordering::Release);
        Ok(count)
    }

    /// # Safety
    /// Caller must guarantee single-producer exclusivity on this `SqRing`.
    #[inline]
    unsafe fn submit_batch_exact_spsc(&self, sqes: &[Sqe]) -> Result<(), RingFull> {
        if sqes.is_empty() {
            return Ok(());
        }
        if sqes.len() > N {
            return Err(RingFull);
        }
        let tail = self.tail.load(Ordering::Relaxed);
        let head = self.head.load(Ordering::Acquire);
        let used = tail.wrapping_sub(head) as usize;
        if used > N || (N - used) < sqes.len() {
            return Err(RingFull);
        }
        // SAFETY: `sqes.len() <= N - used <= N`; all slots are free and exclusively owned.
        unsafe {
            self.write_wrap(tail, sqes);
        }
        self.tail
            .store(tail.wrapping_add(sqes.len() as u32), Ordering::Release);
        Ok(())
    }

    /// # Safety
    /// Caller must guarantee single-consumer exclusivity on this `SqRing`.
    #[inline]
    unsafe fn pop_spsc(&self) -> Option<Sqe> {
        let head = self.head.load(Ordering::Relaxed);
        let tail = self.tail.load(Ordering::Acquire);
        let avail = tail.wrapping_sub(head) as usize;
        // Reject both empty (`0`) and corrupted/malicious out-of-range peer indices (`> N`).
        if avail == 0 || avail > N {
            return None;
        }
        // SAFETY: `1 <= avail <= N` with Acquire on `tail` guarantees producer's write to
        // `head & MASK` is visible and immutable until we Release `head + 1`.
        let sqe = unsafe { self.read_one(head) };
        self.head.store(head.wrapping_add(1), Ordering::Release);
        Some(sqe)
    }

    /// # Safety
    /// Caller must guarantee single-consumer exclusivity on this `SqRing`.
    #[inline]
    unsafe fn drain_spsc(&self, out: &mut [Sqe]) -> usize {
        if out.is_empty() {
            return 0;
        }
        let head = self.head.load(Ordering::Relaxed);
        let tail = self.tail.load(Ordering::Acquire);
        let avail = tail.wrapping_sub(head) as usize;
        // Reject both empty (`0`) and corrupted/malicious out-of-range peer indices (`> N`).
        if avail == 0 || avail > N {
            return 0;
        }
        let count = avail.min(out.len());
        // SAFETY: `count <= avail <= N`; all `count` slots are published and immutable until
        // `head` advances.
        unsafe {
            self.read_wrap(head, &mut out[..count]);
        }
        // Release all consumed slots with a single Release store.
        self.head
            .store(head.wrapping_add(count as u32), Ordering::Release);
        count
    }
}

impl<const N: usize> Default for SqRing<N> {
    fn default() -> Self {
        Self::new()
    }
}

/// Lock-free Completion Queue Ring with power-of-two capacity `N`.
///
/// `tail` (worker/server producer) and `head` (client consumer) reside on separate
/// 64-byte cache lines for zero-syscall completion polling without false sharing.
#[repr(C, align(64))]
pub struct CqRing<const N: usize = DEFAULT_CQ_ENTRIES> {
    /// Producer-owned completion tail (cache line 0, offset 0).
    tail: CachePadded<AtomicU32>,
    /// Consumer-owned completion head (cache line 1, offset 64).
    head: CachePadded<AtomicU32>,
    /// Overflow counter incremented when completion push encounters a full CQ (cache line 2, offset 128).
    overflow: CachePadded<AtomicU32>,
    /// Completion entry array (starts at offset 192, 64-byte aligned).
    entries: UnsafeCell<[Cqe; N]>,
}

// SAFETY: `CqRing` contains `Cqe` (`Copy + Send`) and atomic indices; safe concurrent
// access is gated through exclusive `&mut` methods or SPSC-checked `IoClient`/`IoWorker`.
unsafe impl<const N: usize> Send for CqRing<N> {}
unsafe impl<const N: usize> Sync for CqRing<N> {}

impl<const N: usize> CqRing<N> {
    const MASK: u32 = {
        assert!(N > 0, "CqRing capacity must be non-zero");
        assert!(N.is_power_of_two(), "CqRing capacity must be a power of two");
        assert!(
            N <= (u32::MAX as usize / 2),
            "CqRing capacity must fit in half u32 space for wrapping arithmetic"
        );
        (N - 1) as u32
    };

    /// Creates a new empty completion ring suitable for `static` or PKU shared memory.
    pub const fn new() -> Self {
        let _ = Self::MASK;
        Self {
            tail: CachePadded::new(AtomicU32::new(0)),
            head: CachePadded::new(AtomicU32::new(0)),
            overflow: CachePadded::new(AtomicU32::new(0)),
            entries: UnsafeCell::new(
                [Cqe {
                    user_data: 0,
                    res: 0,
                    flags: 0,
                }; N],
            ),
        }
    }

    /// Ring capacity in entries.
    #[inline]
    pub const fn capacity(&self) -> usize {
        N
    }

    /// Current snapshot of consumer head index.
    #[inline]
    pub fn head(&self) -> u32 {
        self.head.load(Ordering::Acquire)
    }

    /// Current snapshot of producer tail index.
    #[inline]
    pub fn tail(&self) -> u32 {
        self.tail.load(Ordering::Acquire)
    }

    /// Approximate number of ready completions waiting to be reaped.
    ///
    /// Loads `head` before `tail` so benign concurrent progress cannot underflow `tail - head`
    /// to `u32::MAX`. Returns `0` if peer indices appear inverted (`diff > u32::MAX / 2`) and
    /// clamps benign snapshot overlap to `N`.
    #[inline]
    pub fn len(&self) -> usize {
        let head = self.head.load(Ordering::Acquire);
        let tail = self.tail.load(Ordering::Acquire);
        let diff = tail.wrapping_sub(head);
        if diff > (u32::MAX / 2) {
            0
        } else {
            (diff as usize).min(N)
        }
    }

    /// Returns `true` if the current `(head, tail)` snapshot satisfies `tail - head <= N`.
    #[inline]
    pub fn is_consistent(&self) -> bool {
        let head = self.head.load(Ordering::Acquire);
        let tail = self.tail.load(Ordering::Acquire);
        (tail.wrapping_sub(head) as usize) <= N
    }

    /// Approximate number of free completion slots.
    #[inline]
    pub fn free(&self) -> usize {
        N.saturating_sub(self.len())
    }

    /// Returns `true` if no completions are ready.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Returns `true` if the completion ring is full.
    #[inline]
    pub fn is_full(&self) -> bool {
        self.len() >= N
    }

    /// Number of overflow events recorded when the CQ was full.
    #[inline]
    pub fn overflow_count(&self) -> u32 {
        self.overflow.load(Ordering::Relaxed)
    }

    /// Single-threaded / `&mut` completion push.
    #[inline]
    pub fn complete(&mut self, cqe: Cqe) -> Result<(), RingFull> {
        // SAFETY: `&mut self` guarantees exclusive access.
        unsafe { self.push_spsc(cqe) }
    }

    /// Single-threaded / `&mut` batched completion push.
    #[inline]
    pub fn complete_batch(&mut self, cqes: &[Cqe]) -> Result<usize, RingFull> {
        // SAFETY: `&mut self` guarantees exclusive access.
        unsafe { self.complete_batch_spsc(cqes) }
    }

    /// Single-threaded / `&mut` zero-syscall poll for one completion.
    #[inline]
    pub fn try_complete(&mut self) -> Option<Cqe> {
        // SAFETY: `&mut self` guarantees exclusive access.
        unsafe { self.pop_spsc() }
    }

    /// Single-threaded / `&mut` zero-syscall batch drain of ready completions.
    #[inline]
    pub fn drain_completions(&mut self, out: &mut [Cqe]) -> usize {
        // SAFETY: `&mut self` guarantees exclusive access.
        unsafe { self.drain_spsc(out) }
    }

    /// # Safety
    /// Caller must guarantee exclusive write access to slot `pos & MASK`.
    #[inline(always)]
    unsafe fn write_one(&self, pos: u32, cqe: Cqe) {
        let idx = (pos & Self::MASK) as usize;
        // SAFETY: `entries` is `UnsafeCell<[Cqe; N]>`, `idx < N`, and caller holds
        // exclusive write ownership of `idx` until `tail` is released.
        unsafe {
            self.entries.get().cast::<Cqe>().add(idx).write(cqe);
        }
    }

    /// # Safety
    /// Caller must guarantee immutable read access to slot `pos & MASK`.
    #[inline(always)]
    unsafe fn read_one(&self, pos: u32) -> Cqe {
        let idx = (pos & Self::MASK) as usize;
        // SAFETY: `entries` is `UnsafeCell<[Cqe; N]>`, `idx < N`, and caller holds
        // synchronized read ownership of `idx` until `head` is released.
        unsafe { self.entries.get().cast::<Cqe>().add(idx).read() }
    }

    /// Wrap-safe 2-segment bulk copy into the completion ring.
    ///
    /// # Safety
    /// Caller must guarantee exclusive write access to the `src.len()` slots starting at
    /// `start_pos` (mod `N`), and `src.len() <= N`.
    #[inline]
    unsafe fn write_wrap(&self, start_pos: u32, src: &[Cqe]) {
        let count = src.len();
        debug_assert!(count <= N);
        let start = (start_pos & Self::MASK) as usize;
        let first = count.min(N - start);
        let second = count - first;
        let base = self.entries.get().cast::<Cqe>();
        // SAFETY: `base` has valid provenance across all `N` elements of `UnsafeCell<[Cqe; N]>`.
        // `start < N`, `start + first <= N`, and `second <= start < N`, so both copy ranges are
        // strictly in-bounds, disjoint, and do not alias `src`.
        unsafe {
            core::ptr::copy_nonoverlapping(src.as_ptr(), base.add(start), first);
            if second != 0 {
                core::ptr::copy_nonoverlapping(src.as_ptr().add(first), base, second);
            }
        }
    }

    /// Wrap-safe 2-segment bulk copy out of the completion ring.
    ///
    /// # Safety
    /// Caller must guarantee immutable read access to the `dst.len()` slots starting at
    /// `start_pos` (mod `N`), and `dst.len() <= N`.
    #[inline]
    unsafe fn read_wrap(&self, start_pos: u32, dst: &mut [Cqe]) {
        let count = dst.len();
        debug_assert!(count <= N);
        let start = (start_pos & Self::MASK) as usize;
        let first = count.min(N - start);
        let second = count - first;
        let base = self.entries.get().cast::<Cqe>() as *const Cqe;
        // SAFETY: `base` has valid read provenance across all `N` elements of `UnsafeCell<[Cqe; N]>`.
        // `start < N`, `start + first <= N`, and `second <= start < N`, so both copy ranges are
        // strictly in-bounds and do not alias `dst`.
        unsafe {
            core::ptr::copy_nonoverlapping(base.add(start), dst.as_mut_ptr(), first);
            if second != 0 {
                core::ptr::copy_nonoverlapping(base, dst.as_mut_ptr().add(first), second);
            }
        }
    }

    /// # Safety
    /// Caller must guarantee single-producer exclusivity on this `CqRing`.
    #[inline]
    unsafe fn push_spsc(&self, cqe: Cqe) -> Result<(), RingFull> {
        let tail = self.tail.load(Ordering::Relaxed);
        let head = self.head.load(Ordering::Acquire);
        if tail.wrapping_sub(head) as usize >= N {
            self.overflow.fetch_add(1, Ordering::Relaxed);
            return Err(RingFull);
        }
        // SAFETY: Slot `tail & MASK` is free and exclusively owned by this producer.
        unsafe {
            self.write_one(tail, cqe);
        }
        self.tail.store(tail.wrapping_add(1), Ordering::Release);
        Ok(())
    }

    /// # Safety
    /// Caller must guarantee single-producer exclusivity on this `CqRing`.
    #[inline]
    unsafe fn complete_batch_spsc(&self, cqes: &[Cqe]) -> Result<usize, RingFull> {
        if cqes.is_empty() {
            return Ok(0);
        }
        let tail = self.tail.load(Ordering::Relaxed);
        let head = self.head.load(Ordering::Acquire);
        let used = tail.wrapping_sub(head) as usize;
        if used >= N {
            self.overflow.fetch_add(1, Ordering::Relaxed);
            return Err(RingFull);
        }
        let count = cqes.len().min(N - used);
        // SAFETY: `count <= N - used <= N`; all `count` slots are free and exclusively owned.
        unsafe {
            self.write_wrap(tail, &cqes[..count]);
        }
        self.tail
            .store(tail.wrapping_add(count as u32), Ordering::Release);
        Ok(count)
    }

    /// # Safety
    /// Caller must guarantee single-consumer exclusivity on this `CqRing`.
    #[inline]
    unsafe fn pop_spsc(&self) -> Option<Cqe> {
        let head = self.head.load(Ordering::Relaxed);
        let tail = self.tail.load(Ordering::Acquire);
        let avail = tail.wrapping_sub(head) as usize;
        // Reject both empty (`0`) and corrupted/malicious out-of-range peer indices (`> N`).
        if avail == 0 || avail > N {
            return None;
        }
        // SAFETY: `1 <= avail <= N` with Acquire on `tail` guarantees visibility and immutability.
        let cqe = unsafe { self.read_one(head) };
        self.head.store(head.wrapping_add(1), Ordering::Release);
        Some(cqe)
    }

    /// # Safety
    /// Caller must guarantee single-consumer exclusivity on this `CqRing`.
    #[inline]
    unsafe fn drain_spsc(&self, out: &mut [Cqe]) -> usize {
        if out.is_empty() {
            return 0;
        }
        let head = self.head.load(Ordering::Relaxed);
        let tail = self.tail.load(Ordering::Acquire);
        let avail = tail.wrapping_sub(head) as usize;
        // Reject both empty (`0`) and corrupted/malicious out-of-range peer indices (`> N`).
        if avail == 0 || avail > N {
            return 0;
        }
        let count = avail.min(out.len());
        // SAFETY: `count <= avail <= N`; all `count` slots are published and immutable until
        // `head` advances.
        unsafe {
            self.read_wrap(head, &mut out[..count]);
        }
        self.head
            .store(head.wrapping_add(count as u32), Ordering::Release);
        count
    }
}

impl<const N: usize> Default for CqRing<N> {
    fn default() -> Self {
        Self::new()
    }
}

/// 64-byte aligned shared-memory header describing an [`IoRing`] instance.
#[repr(C, align(64))]
pub struct IoRingHeader {
    /// Magic identifier ([`IO_RING_MAGIC`]).
    pub magic: u32,
    /// Protocol version ([`IO_RING_VERSION`]).
    pub version: u32,
    /// Configured Submission Queue capacity.
    pub sq_entries: u32,
    /// Configured Completion Queue capacity.
    pub cq_entries: u32,
    /// PKU protection-key domain identifier owning the client side.
    pub pku_domain: u16,
    /// Reserved alignment padding.
    pub reserved: u16,
    client_claimed: AtomicBool,
    worker_claimed: AtomicBool,
}

/// Complete paired Submission + Completion Queue ring for zero-syscall async I/O & networking.
///
/// Can be placed directly in `static` memory or a PKU shared-memory capability region.
#[repr(C, align(64))]
pub struct IoRing<
    const SQ_N: usize = DEFAULT_SQ_ENTRIES,
    const CQ_N: usize = DEFAULT_CQ_ENTRIES,
> {
    header: IoRingHeader,
    sq: SqRing<SQ_N>,
    cq: CqRing<CQ_N>,
}

impl<const SQ_N: usize, const CQ_N: usize> IoRing<SQ_N, CQ_N> {
    /// Creates a new paired `IoRing` with default PKU domain 0.
    pub const fn new() -> Self {
        Self::with_pku_domain(0)
    }

    /// Creates a new paired `IoRing` tagged with a specific PKU domain identifier.
    pub const fn with_pku_domain(pku_domain: u16) -> Self {
        Self {
            header: IoRingHeader {
                magic: IO_RING_MAGIC,
                version: IO_RING_VERSION,
                sq_entries: SQ_N as u32,
                cq_entries: CQ_N as u32,
                pku_domain,
                reserved: 0,
                client_claimed: AtomicBool::new(false),
                worker_claimed: AtomicBool::new(false),
            },
            sq: SqRing::new(),
            cq: CqRing::new(),
        }
    }

    /// Returns a reference to the shared-memory header.
    #[inline]
    pub const fn header(&self) -> &IoRingHeader {
        &self.header
    }

    /// Validates magic, protocol version, and ring dimensions after attaching to shared memory.
    #[inline]
    pub fn validate_header(&self) -> bool {
        self.header.magic == IO_RING_MAGIC
            && self.header.version == IO_RING_VERSION
            && self.header.sq_entries == SQ_N as u32
            && self.header.cq_entries == CQ_N as u32
    }

    /// Validates that both SQ and CQ `(head, tail)` indices lie within ring capacity bounds.
    #[inline]
    pub fn validate_indices(&self) -> bool {
        self.sq.is_consistent() && self.cq.is_consistent()
    }

    /// Validates both shared-memory header metadata and SQ/CQ ring index bounds.
    #[inline]
    pub fn validate_shared(&self) -> bool {
        self.validate_header() && self.validate_indices()
    }

    /// Returns a shared reference to the underlying [`SqRing`].
    #[inline]
    pub const fn sq(&self) -> &SqRing<SQ_N> {
        &self.sq
    }

    /// Returns a shared reference to the underlying [`CqRing`].
    #[inline]
    pub const fn cq(&self) -> &CqRing<CQ_N> {
        &self.cq
    }

    /// Splits an exclusively borrowed [`IoRing`] into its SPSC [`IoClient`] and [`IoWorker`] ends.
    ///
    /// Both handles are `Send` (and `!Sync`), so they can be moved to separate cores/threads
    /// for lock-free zero-syscall communication with zero runtime locking overhead.
    #[inline]
    pub fn split(&mut self) -> (IoClient<'_, SQ_N, CQ_N>, IoWorker<'_, SQ_N, CQ_N>) {
        (IoClient::new(self, None), IoWorker::new(self, None))
    }

    /// Atomically claims the unique [`IoClient`] end from a shared (`&IoRing` / `static`) ring.
    ///
    /// Returns `None` if another client handle is currently active. Dropping the returned
    /// [`IoClient`] releases the claim so it can be re-claimed later.
    #[inline]
    pub fn claim_client(&self) -> Option<IoClient<'_, SQ_N, CQ_N>> {
        if self
            .header
            .client_claimed
            .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
            .is_ok()
        {
            Some(IoClient::new(self, Some(&self.header.client_claimed)))
        } else {
            None
        }
    }

    /// Atomically claims the unique [`IoWorker`] end from a shared (`&IoRing` / `static`) ring.
    ///
    /// Returns `None` if another worker handle is currently active. Dropping the returned
    /// [`IoWorker`] releases the claim.
    #[inline]
    pub fn claim_worker(&self) -> Option<IoWorker<'_, SQ_N, CQ_N>> {
        if self
            .header
            .worker_claimed
            .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
            .is_ok()
        {
            Some(IoWorker::new(self, Some(&self.header.worker_claimed)))
        } else {
            None
        }
    }

    /// Submits a single [`Sqe`] (single-threaded / `&mut` convenience wrapper).
    #[inline]
    pub fn submit(&mut self, sqe: Sqe) -> Result<(), RingFull> {
        self.sq.submit(sqe)
    }

    /// Submits a batch of [`Sqe`] entries with a single atomic release store.
    #[inline]
    pub fn submit_batch(&mut self, sqes: &[Sqe]) -> Result<usize, RingFull> {
        self.sq.submit_batch(sqes)
    }

    /// Submits all `sqes` atomically or returns [`RingFull`] without modifying the ring.
    #[inline]
    pub fn submit_batch_exact(&mut self, sqes: &[Sqe]) -> Result<(), RingFull> {
        self.sq.submit_batch_exact(sqes)
    }

    /// Pops one pending [`Sqe`] for execution.
    #[inline]
    pub fn try_pop_sqe(&mut self) -> Option<Sqe> {
        self.sq.try_pop()
    }

    /// Drains up to `out.len()` pending [`Sqe`] entries with a single atomic release store.
    #[inline]
    pub fn drain_submissions(&mut self, out: &mut [Sqe]) -> usize {
        self.sq.drain(out)
    }

    /// Pushes one [`Cqe`] into the completion ring.
    #[inline]
    pub fn complete(&mut self, cqe: Cqe) -> Result<(), RingFull> {
        self.cq.complete(cqe)
    }

    /// Pushes a batch of [`Cqe`] entries with a single atomic release store.
    #[inline]
    pub fn complete_batch(&mut self, cqes: &[Cqe]) -> Result<usize, RingFull> {
        self.cq.complete_batch(cqes)
    }

    /// Zero-syscall poll for a single ready [`Cqe`].
    #[inline]
    pub fn try_complete(&mut self) -> Option<Cqe> {
        self.cq.try_complete()
    }

    /// Zero-syscall batch drain of ready [`Cqe`] entries.
    #[inline]
    pub fn drain_completions(&mut self, out: &mut [Cqe]) -> usize {
        self.cq.drain_completions(out)
    }
}

impl<const SQ_N: usize, const CQ_N: usize> Default for IoRing<SQ_N, CQ_N> {
    fn default() -> Self {
        Self::new()
    }
}

/// Client-side SPSC endpoint of an [`IoRing`]: submits SQEs and polls CQEs with zero syscalls.
///
/// Caches local shadow copies of `sq.tail`, `sq.head`, `cq.head`, and `cq.tail` so cross-core
/// peer cache lines are only read via `Ordering::Acquire` when cached free space or ready
/// completions run dry.
///
/// `Send` (can be moved to a dedicated core/thread), `!Sync` (enforces single-producer on SQ
/// and single-consumer on CQ at compile time).
pub struct IoClient<'a, const SQ_N: usize = DEFAULT_SQ_ENTRIES, const CQ_N: usize = DEFAULT_CQ_ENTRIES> {
    ring: &'a IoRing<SQ_N, CQ_N>,
    claimed: Option<&'a AtomicBool>,
    sq_tail: u32,
    sq_head_cache: u32,
    cq_head: u32,
    cq_tail_cache: u32,
    _not_sync: PhantomData<*const ()>,
}

// SAFETY: `IoClient` owns the unique SQ-producer and CQ-consumer capability for its lifetime.
unsafe impl<const SQ_N: usize, const CQ_N: usize> Send for IoClient<'_, SQ_N, CQ_N> {}

impl<'a, const SQ_N: usize, const CQ_N: usize> IoClient<'a, SQ_N, CQ_N> {
    #[inline]
    fn new(ring: &'a IoRing<SQ_N, CQ_N>, claimed: Option<&'a AtomicBool>) -> Self {
        let sq_tail = ring.sq.tail.load(Ordering::Acquire);
        let sq_head_raw = ring.sq.head.load(Ordering::Acquire);
        let sq_head_cache = if (sq_tail.wrapping_sub(sq_head_raw) as usize) <= SQ_N {
            sq_head_raw
        } else {
            sq_tail.wrapping_sub(SQ_N as u32)
        };
        let cq_head = ring.cq.head.load(Ordering::Acquire);
        let cq_tail_raw = ring.cq.tail.load(Ordering::Acquire);
        let cq_tail_cache = if (cq_tail_raw.wrapping_sub(cq_head) as usize) <= CQ_N {
            cq_tail_raw
        } else {
            cq_head
        };
        Self {
            ring,
            claimed,
            sq_tail,
            sq_head_cache,
            cq_head,
            cq_tail_cache,
            _not_sync: PhantomData,
        }
    }

    /// Returns cached free SQ slots, refreshing `sq.head` via `Acquire` only if `< needed`.
    #[inline(always)]
    fn sq_free_for(&mut self, needed: usize) -> usize {
        let used = self.sq_tail.wrapping_sub(self.sq_head_cache) as usize;
        let free = SQ_N.saturating_sub(used);
        if free >= needed {
            return free;
        }
        let head = self.ring.sq.head.load(Ordering::Acquire);
        let used_now = self.sq_tail.wrapping_sub(head) as usize;
        if used_now > SQ_N {
            // Untrusted/corrupted peer head: treat ring as full and avoid caching bogus head.
            self.sq_head_cache = self.sq_tail.wrapping_sub(SQ_N as u32);
            return 0;
        }
        self.sq_head_cache = head;
        SQ_N - used_now
    }

    /// Returns cached ready CQ entries, refreshing `cq.tail` via `Acquire` only if `< needed`.
    #[inline(always)]
    fn cq_avail_for(&mut self, needed: usize) -> usize {
        let avail = self.cq_tail_cache.wrapping_sub(self.cq_head) as usize;
        if avail >= needed && avail <= CQ_N {
            return avail;
        }
        let tail = self.ring.cq.tail.load(Ordering::Acquire);
        let avail_now = tail.wrapping_sub(self.cq_head) as usize;
        if avail_now > CQ_N {
            // Untrusted/corrupted peer tail: refuse to consume OOB/wrapped slots.
            self.cq_tail_cache = self.cq_head;
            return 0;
        }
        self.cq_tail_cache = tail;
        avail_now
    }

    /// Submits one [`Sqe`] without any syscall.
    #[inline]
    pub fn submit(&mut self, sqe: Sqe) -> Result<(), RingFull> {
        if self.sq_free_for(1) == 0 {
            return Err(RingFull);
        }
        let tail = self.sq_tail;
        // SAFETY: `IoClient` holds exclusive SQ-producer ownership and `sq_free_for(1) >= 1`
        // guarantees `tail & MASK` was released by the consumer via `Acquire`.
        unsafe {
            self.ring.sq.write_one(tail, sqe);
        }
        let next = tail.wrapping_add(1);
        self.sq_tail = next;
        self.ring.sq.tail.store(next, Ordering::Release);
        Ok(())
    }

    /// Submits up to `sqes.len()` entries with a single atomic release store and wrap-safe
    /// bulk slice copy.
    ///
    /// Returns `Ok(count)` with the number of entries enqueued, or `Err(RingFull)` if
    /// `sqes` is non-empty and the submission queue has zero free slots.
    #[inline]
    pub fn submit_batch(&mut self, sqes: &[Sqe]) -> Result<usize, RingFull> {
        if sqes.is_empty() {
            return Ok(0);
        }
        let want = sqes.len().min(SQ_N);
        let free = self.sq_free_for(want);
        if free == 0 {
            return Err(RingFull);
        }
        let count = sqes.len().min(free);
        let tail = self.sq_tail;
        // SAFETY: `IoClient` holds exclusive SQ-producer ownership and `count <= free <= SQ_N`.
        unsafe {
            self.ring.sq.write_wrap(tail, &sqes[..count]);
        }
        let next = tail.wrapping_add(count as u32);
        self.sq_tail = next;
        self.ring.sq.tail.store(next, Ordering::Release);
        Ok(count)
    }

    /// All-or-nothing batch submission: succeeds only if all `sqes` fit.
    #[inline]
    pub fn submit_batch_exact(&mut self, sqes: &[Sqe]) -> Result<(), RingFull> {
        if sqes.is_empty() {
            return Ok(());
        }
        if sqes.len() > SQ_N {
            return Err(RingFull);
        }
        let free = self.sq_free_for(sqes.len());
        if free < sqes.len() {
            return Err(RingFull);
        }
        let tail = self.sq_tail;
        // SAFETY: `IoClient` holds exclusive SQ-producer ownership and `sqes.len() <= free <= SQ_N`.
        unsafe {
            self.ring.sq.write_wrap(tail, sqes);
        }
        let next = tail.wrapping_add(sqes.len() as u32);
        self.sq_tail = next;
        self.ring.sq.tail.store(next, Ordering::Release);
        Ok(())
    }

    /// Zero-allocation scatter-gather batch submission across multiple [`Sqe`] slices,
    /// publishing all copied entries with a single `Ordering::Release` store.
    #[inline]
    pub fn submit_batch_scatter(&mut self, chunks: &[&[Sqe]]) -> Result<usize, RingFull> {
        let mut total_want = 0usize;
        for chunk in chunks {
            total_want = total_want.saturating_add(chunk.len());
        }
        if total_want == 0 {
            return Ok(0);
        }
        let free = self.sq_free_for(total_want.min(SQ_N));
        if free == 0 {
            return Err(RingFull);
        }
        let mut written = 0usize;
        let mut pos = self.sq_tail;
        for chunk in chunks {
            let rem = free - written;
            if rem == 0 {
                break;
            }
            let take = chunk.len().min(rem);
            if take == 0 {
                continue;
            }
            // SAFETY: `written + take <= free <= SQ_N`; all slots in `[sq_tail..sq_tail+free)`
            // are exclusively owned by this producer.
            unsafe {
                self.ring.sq.write_wrap(pos, &chunk[..take]);
            }
            pos = pos.wrapping_add(take as u32);
            written += take;
        }
        self.sq_tail = pos;
        self.ring.sq.tail.store(pos, Ordering::Release);
        Ok(written)
    }

    /// Zero-copy in-place batch submission: invokes `build(i)` for each of up to `max_count`
    /// free slots and publishes the entire batch with a single `Ordering::Release` store.
    #[inline]
    pub fn submit_with<F: FnMut(usize) -> Sqe>(&mut self, max_count: usize, mut build: F) -> usize {
        if max_count == 0 {
            return 0;
        }
        let want = max_count.min(SQ_N);
        let free = self.sq_free_for(want);
        let count = want.min(free);
        if count == 0 {
            return 0;
        }
        let tail = self.sq_tail;
        let start = (tail & SqRing::<SQ_N>::MASK) as usize;
        let first = count.min(SQ_N - start);
        let base = self.ring.sq.entries.get().cast::<Sqe>();
        // SAFETY: `count <= free <= SQ_N`; `start + first <= SQ_N` and
        // `(count - first) <= start < SQ_N`, so both segments are strictly in-bounds and
        // exclusively owned by this producer until `sq.tail` is released.
        unsafe {
            for i in 0..first {
                base.add(start + i).write(build(i));
            }
            for i in first..count {
                base.add(i - first).write(build(i));
            }
        }
        let next = tail.wrapping_add(count as u32);
        self.sq_tail = next;
        self.ring.sq.tail.store(next, Ordering::Release);
        count
    }

    /// Zero-syscall poll for the next ready [`Cqe`].
    #[inline]
    pub fn try_complete(&mut self) -> Option<Cqe> {
        if self.cq_avail_for(1) == 0 {
            return None;
        }
        let head = self.cq_head;
        // SAFETY: `IoClient` holds exclusive CQ-consumer ownership and `cq_avail_for(1) >= 1`
        // guarantees `head & MASK` was published via `Acquire`.
        let cqe = unsafe { self.ring.cq.read_one(head) };
        let next = head.wrapping_add(1);
        self.cq_head = next;
        self.ring.cq.head.store(next, Ordering::Release);
        Some(cqe)
    }

    /// Zero-syscall batch drain of ready [`Cqe`] entries into `out` with wrap-safe bulk copy.
    #[inline]
    pub fn drain_completions(&mut self, out: &mut [Cqe]) -> usize {
        if out.is_empty() {
            return 0;
        }
        let want = out.len().min(CQ_N);
        let avail = self.cq_avail_for(want);
        if avail == 0 {
            return 0;
        }
        let count = avail.min(out.len());
        let head = self.cq_head;
        // SAFETY: `IoClient` holds exclusive CQ-consumer ownership and `count <= avail <= CQ_N`.
        unsafe {
            self.ring.cq.read_wrap(head, &mut out[..count]);
        }
        let next = head.wrapping_add(count as u32);
        self.cq_head = next;
        self.ring.cq.head.store(next, Ordering::Release);
        count
    }

    /// Zero-allocation in-place completion dispatch: invokes `on_cqe` for up to `max_count`
    /// ready completions and releases all consumed slots with a single `Ordering::Release` store.
    #[inline]
    pub fn drain_completions_with<F: FnMut(Cqe)>(
        &mut self,
        max_count: usize,
        mut on_cqe: F,
    ) -> usize {
        if max_count == 0 {
            return 0;
        }
        let want = max_count.min(CQ_N);
        let avail = self.cq_avail_for(want);
        let count = want.min(avail);
        if count == 0 {
            return 0;
        }
        let head = self.cq_head;
        let start = (head & CqRing::<CQ_N>::MASK) as usize;
        let first = count.min(CQ_N - start);
        let base = self.ring.cq.entries.get().cast::<Cqe>() as *const Cqe;
        // SAFETY: `count <= avail <= CQ_N`; both segments are published and immutable until
        // `cq.head` is released below.
        unsafe {
            for i in 0..first {
                on_cqe(base.add(start + i).read());
            }
            for i in first..count {
                on_cqe(base.add(i - first).read());
            }
        }
        let next = head.wrapping_add(count as u32);
        self.cq_head = next;
        self.ring.cq.head.store(next, Ordering::Release);
        count
    }

    /// Returns `true` if the worker side requested a wakeup notification.
    #[inline]
    pub fn needs_wakeup(&self) -> bool {
        self.ring.sq.needs_wakeup()
    }

    /// Number of free slots currently available in the SQ.
    #[inline]
    pub fn sq_free(&self) -> usize {
        let head = self.ring.sq.head.load(Ordering::Acquire);
        let used = self.sq_tail.wrapping_sub(head) as usize;
        SQ_N.saturating_sub(used)
    }

    /// Number of completions ready to reap in the CQ.
    #[inline]
    pub fn cq_ready(&self) -> usize {
        let tail = self.ring.cq.tail.load(Ordering::Acquire);
        let avail = tail.wrapping_sub(self.cq_head) as usize;
        if avail <= CQ_N {
            avail
        } else {
            0
        }
    }
}

impl<const SQ_N: usize, const CQ_N: usize> Drop for IoClient<'_, SQ_N, CQ_N> {
    fn drop(&mut self) {
        if let Some(flag) = self.claimed {
            flag.store(false, Ordering::Release);
        }
    }
}

/// Worker/Server-side SPSC endpoint of an [`IoRing`]: pops SQEs and publishes CQEs.
///
/// Caches local shadow copies of `sq.head`, `sq.tail`, `cq.tail`, and `cq.head` so cross-core
/// peer cache lines are only read via `Ordering::Acquire` when cached submissions or free CQ
/// slots run dry.
///
/// `Send` (can run on a dedicated I/O or net server core), `!Sync`.
pub struct IoWorker<'a, const SQ_N: usize = DEFAULT_SQ_ENTRIES, const CQ_N: usize = DEFAULT_CQ_ENTRIES> {
    ring: &'a IoRing<SQ_N, CQ_N>,
    claimed: Option<&'a AtomicBool>,
    sq_head: u32,
    sq_tail_cache: u32,
    cq_tail: u32,
    cq_head_cache: u32,
    _not_sync: PhantomData<*const ()>,
}

// SAFETY: `IoWorker` owns the unique SQ-consumer and CQ-producer capability for its lifetime.
unsafe impl<const SQ_N: usize, const CQ_N: usize> Send for IoWorker<'_, SQ_N, CQ_N> {}

impl<'a, const SQ_N: usize, const CQ_N: usize> IoWorker<'a, SQ_N, CQ_N> {
    #[inline]
    fn new(ring: &'a IoRing<SQ_N, CQ_N>, claimed: Option<&'a AtomicBool>) -> Self {
        let sq_head = ring.sq.head.load(Ordering::Acquire);
        let sq_tail_raw = ring.sq.tail.load(Ordering::Acquire);
        let sq_tail_cache = if (sq_tail_raw.wrapping_sub(sq_head) as usize) <= SQ_N {
            sq_tail_raw
        } else {
            sq_head
        };
        let cq_tail = ring.cq.tail.load(Ordering::Acquire);
        let cq_head_raw = ring.cq.head.load(Ordering::Acquire);
        let cq_head_cache = if (cq_tail.wrapping_sub(cq_head_raw) as usize) <= CQ_N {
            cq_head_raw
        } else {
            cq_tail.wrapping_sub(CQ_N as u32)
        };
        Self {
            ring,
            claimed,
            sq_head,
            sq_tail_cache,
            cq_tail,
            cq_head_cache,
            _not_sync: PhantomData,
        }
    }

    /// Returns cached pending SQ entries, refreshing `sq.tail` via `Acquire` only if `< needed`.
    #[inline(always)]
    fn sq_avail_for(&mut self, needed: usize) -> usize {
        let avail = self.sq_tail_cache.wrapping_sub(self.sq_head) as usize;
        if avail >= needed && avail <= SQ_N {
            return avail;
        }
        let tail = self.ring.sq.tail.load(Ordering::Acquire);
        let avail_now = tail.wrapping_sub(self.sq_head) as usize;
        if avail_now > SQ_N {
            // Untrusted/corrupted peer tail: refuse to consume OOB/wrapped slots.
            self.sq_tail_cache = self.sq_head;
            return 0;
        }
        self.sq_tail_cache = tail;
        avail_now
    }

    /// Returns cached free CQ slots, refreshing `cq.head` via `Acquire` only if `< needed`.
    #[inline(always)]
    fn cq_free_for(&mut self, needed: usize) -> usize {
        let used = self.cq_tail.wrapping_sub(self.cq_head_cache) as usize;
        let free = CQ_N.saturating_sub(used);
        if free >= needed {
            return free;
        }
        let head = self.ring.cq.head.load(Ordering::Acquire);
        let used_now = self.cq_tail.wrapping_sub(head) as usize;
        if used_now > CQ_N {
            // Untrusted/corrupted peer head: treat ring as full and avoid caching bogus head.
            self.cq_head_cache = self.cq_tail.wrapping_sub(CQ_N as u32);
            return 0;
        }
        self.cq_head_cache = head;
        CQ_N - used_now
    }

    /// Pops one pending [`Sqe`] from the submission ring.
    #[inline]
    pub fn try_pop_sqe(&mut self) -> Option<Sqe> {
        if self.sq_avail_for(1) == 0 {
            return None;
        }
        let head = self.sq_head;
        // SAFETY: `IoWorker` holds exclusive SQ-consumer ownership and `sq_avail_for(1) >= 1`
        // guarantees `head & MASK` was published via `Acquire`.
        let sqe = unsafe { self.ring.sq.read_one(head) };
        let next = head.wrapping_add(1);
        self.sq_head = next;
        self.ring.sq.head.store(next, Ordering::Release);
        Some(sqe)
    }

    /// Drains up to `out.len()` pending [`Sqe`] entries with wrap-safe bulk copy and a single
    /// atomic release store.
    #[inline]
    pub fn drain_submissions(&mut self, out: &mut [Sqe]) -> usize {
        if out.is_empty() {
            return 0;
        }
        let want = out.len().min(SQ_N);
        let avail = self.sq_avail_for(want);
        if avail == 0 {
            return 0;
        }
        let count = avail.min(out.len());
        let head = self.sq_head;
        // SAFETY: `IoWorker` holds exclusive SQ-consumer ownership and `count <= avail <= SQ_N`.
        unsafe {
            self.ring.sq.read_wrap(head, &mut out[..count]);
        }
        let next = head.wrapping_add(count as u32);
        self.sq_head = next;
        self.ring.sq.head.store(next, Ordering::Release);
        count
    }

    /// Zero-allocation in-place submission dispatch: invokes `on_sqe` for up to `max_count`
    /// pending [`Sqe`] entries and releases all consumed slots with a single `Ordering::Release`.
    #[inline]
    pub fn drain_submissions_with<F: FnMut(Sqe)>(
        &mut self,
        max_count: usize,
        mut on_sqe: F,
    ) -> usize {
        if max_count == 0 {
            return 0;
        }
        let want = max_count.min(SQ_N);
        let avail = self.sq_avail_for(want);
        let count = want.min(avail);
        if count == 0 {
            return 0;
        }
        let head = self.sq_head;
        let start = (head & SqRing::<SQ_N>::MASK) as usize;
        let first = count.min(SQ_N - start);
        let base = self.ring.sq.entries.get().cast::<Sqe>() as *const Sqe;
        // SAFETY: `count <= avail <= SQ_N`; both segments are published and immutable until
        // `sq.head` is released below.
        unsafe {
            for i in 0..first {
                on_sqe(base.add(start + i).read());
            }
            for i in first..count {
                on_sqe(base.add(i - first).read());
            }
        }
        let next = head.wrapping_add(count as u32);
        self.sq_head = next;
        self.ring.sq.head.store(next, Ordering::Release);
        count
    }

    /// Publishes one [`Cqe`] to the completion ring.
    #[inline]
    pub fn complete(&mut self, cqe: Cqe) -> Result<(), RingFull> {
        if self.cq_free_for(1) == 0 {
            self.ring.cq.overflow.fetch_add(1, Ordering::Relaxed);
            return Err(RingFull);
        }
        let tail = self.cq_tail;
        // SAFETY: `IoWorker` holds exclusive CQ-producer ownership and `cq_free_for(1) >= 1`
        // guarantees `tail & MASK` was released by the consumer via `Acquire`.
        unsafe {
            self.ring.cq.write_one(tail, cqe);
        }
        let next = tail.wrapping_add(1);
        self.cq_tail = next;
        self.ring.cq.tail.store(next, Ordering::Release);
        Ok(())
    }

    /// Publishes up to `cqes.len()` completions with wrap-safe bulk copy and a single atomic
    /// release store.
    #[inline]
    pub fn complete_batch(&mut self, cqes: &[Cqe]) -> Result<usize, RingFull> {
        if cqes.is_empty() {
            return Ok(0);
        }
        let want = cqes.len().min(CQ_N);
        let free = self.cq_free_for(want);
        if free == 0 {
            self.ring.cq.overflow.fetch_add(1, Ordering::Relaxed);
            return Err(RingFull);
        }
        let count = cqes.len().min(free);
        let tail = self.cq_tail;
        // SAFETY: `IoWorker` holds exclusive CQ-producer ownership and `count <= free <= CQ_N`.
        unsafe {
            self.ring.cq.write_wrap(tail, &cqes[..count]);
        }
        let next = tail.wrapping_add(count as u32);
        self.cq_tail = next;
        self.ring.cq.tail.store(next, Ordering::Release);
        Ok(count)
    }

    /// Zero-allocation scatter-gather completion batch across multiple [`Cqe`] slices,
    /// publishing all copied entries with a single `Ordering::Release` store.
    #[inline]
    pub fn complete_batch_scatter(&mut self, chunks: &[&[Cqe]]) -> Result<usize, RingFull> {
        let mut total_want = 0usize;
        for chunk in chunks {
            total_want = total_want.saturating_add(chunk.len());
        }
        if total_want == 0 {
            return Ok(0);
        }
        let free = self.cq_free_for(total_want.min(CQ_N));
        if free == 0 {
            self.ring.cq.overflow.fetch_add(1, Ordering::Relaxed);
            return Err(RingFull);
        }
        let mut written = 0usize;
        let mut pos = self.cq_tail;
        for chunk in chunks {
            let rem = free - written;
            if rem == 0 {
                break;
            }
            let take = chunk.len().min(rem);
            if take == 0 {
                continue;
            }
            // SAFETY: `written + take <= free <= CQ_N`; all slots in `[cq_tail..cq_tail+free)`
            // are exclusively owned by this producer.
            unsafe {
                self.ring.cq.write_wrap(pos, &chunk[..take]);
            }
            pos = pos.wrapping_add(take as u32);
            written += take;
        }
        self.cq_tail = pos;
        self.ring.cq.tail.store(pos, Ordering::Release);
        Ok(written)
    }

    /// Zero-copy in-place batch completion: invokes `build(i)` for each of up to `max_count`
    /// free CQ slots and publishes the entire batch with a single `Ordering::Release` store.
    #[inline]
    pub fn complete_with<F: FnMut(usize) -> Cqe>(&mut self, max_count: usize, mut build: F) -> usize {
        if max_count == 0 {
            return 0;
        }
        let want = max_count.min(CQ_N);
        let free = self.cq_free_for(want);
        let count = want.min(free);
        if count == 0 {
            return 0;
        }
        let tail = self.cq_tail;
        let start = (tail & CqRing::<CQ_N>::MASK) as usize;
        let first = count.min(CQ_N - start);
        let base = self.ring.cq.entries.get().cast::<Cqe>();
        // SAFETY: `count <= free <= CQ_N`; both segments are strictly in-bounds and
        // exclusively owned by this producer until `cq.tail` is released.
        unsafe {
            for i in 0..first {
                base.add(start + i).write(build(i));
            }
            for i in first..count {
                base.add(i - first).write(build(i));
            }
        }
        let next = tail.wrapping_add(count as u32);
        self.cq_tail = next;
        self.ring.cq.tail.store(next, Ordering::Release);
        count
    }

    /// Sets or clears [`ring_flags::SQ_NEED_WAKEUP`] when parking/unparking the worker.
    #[inline]
    pub fn set_need_wakeup(&self, need: bool) {
        self.ring.sq.set_need_wakeup(need);
    }

    /// Number of pending SQEs ready to process.
    #[inline]
    pub fn sq_ready(&self) -> usize {
        let tail = self.ring.sq.tail.load(Ordering::Acquire);
        let avail = tail.wrapping_sub(self.sq_head) as usize;
        if avail <= SQ_N {
            avail
        } else {
            0
        }
    }

    /// Number of free slots in the completion ring.
    #[inline]
    pub fn cq_free(&self) -> usize {
        let head = self.ring.cq.head.load(Ordering::Acquire);
        let used = self.cq_tail.wrapping_sub(head) as usize;
        CQ_N.saturating_sub(used)
    }
}

impl<const SQ_N: usize, const CQ_N: usize> Drop for IoWorker<'_, SQ_N, CQ_N> {
    fn drop(&mut self) {
        if let Some(flag) = self.claimed {
            flag.store(false, Ordering::Release);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::mem::{align_of, offset_of, size_of};
    use std::sync::Arc;
    use std::thread;
    use std::time::Instant;
    use std::vec::Vec;

    #[test]
    fn abi_layout_and_cache_line_isolation() {
        assert_eq!(size_of::<Sqe>(), 64);
        assert_eq!(align_of::<Sqe>(), 64);
        assert_eq!(size_of::<Cqe>(), 16);
        assert_eq!(align_of::<Cqe>(), 16);
        assert_eq!(size_of::<CachePadded<AtomicU32>>(), CACHE_LINE_SIZE);
        assert_eq!(align_of::<CachePadded<AtomicU32>>(), CACHE_LINE_SIZE);

        // Verify producer tail and consumer head occupy strictly separate 64-byte cache lines.
        assert_eq!(offset_of!(SqRing<16>, tail), 0);
        assert_eq!(offset_of!(SqRing<16>, head), 64);
        assert_eq!(offset_of!(SqRing<16>, flags), 128);
        assert_eq!(offset_of!(SqRing<16>, entries), 192);

        assert_eq!(offset_of!(CqRing<16>, tail), 0);
        assert_eq!(offset_of!(CqRing<16>, head), 64);
        assert_eq!(offset_of!(CqRing<16>, overflow), 128);
        assert_eq!(offset_of!(CqRing<16>, entries), 192);

        let ring: IoRing<64, 64> = IoRing::with_pku_domain(7);
        assert!(ring.validate_header());
        assert_eq!(ring.header().pku_domain, 7);
        assert_eq!(align_of::<IoRing<64, 64>>(), CACHE_LINE_SIZE);
    }

    #[test]
    fn opcodes_roundtrip_and_sqe_builders() {
        let all = [
            (0, OpCode::Nop),
            (1, OpCode::Read),
            (2, OpCode::Write),
            (3, OpCode::Fsync),
            (4, OpCode::NetSend),
            (5, OpCode::NetRecv),
            (6, OpCode::Poll),
        ];
        for (raw, op) in all {
            assert_eq!(op.as_u8(), raw);
            assert_eq!(OpCode::from_u8(raw), Some(op));
        }
        assert_eq!(OpCode::from_u8(7), None);
        assert_eq!(OpCode::from_u8(255), None);

        let s = Sqe::read(3, 4096, 0x1000_0000, 65536, 0xDEAD_BEEF)
            .with_fixed_buf(4)
            .with_personality(2)
            .with_flags(sqe_flags::ZERO_COPY);
        assert_eq!(s.opcode, OpCode::Read);
        assert_eq!(s.fd_or_cap, 3);
        assert_eq!(s.offset, 4096);
        assert_eq!(s.addr, 0x1000_0000);
        assert_eq!(s.len, 65536);
        assert_eq!(s.user_data, 0xDEAD_BEEF);
        assert_eq!(s.buf_index, 4);
        assert_eq!(s.personality, 2);
        assert_eq!(s.flags, sqe_flags::FIXED_BUF | sqe_flags::ZERO_COPY);

        let ok = Cqe::ok(42, 4096);
        assert!(ok.is_ok() && !ok.is_err());
        assert_eq!(ok.bytes_transferred(), Some(4096));

        let err = Cqe::err(42, 11);
        assert!(err.is_err() && !err.is_ok());
        assert_eq!(err.res, -11);
        assert_eq!(err.bytes_transferred(), None);
    }

    #[test]
    fn full_empty_backpressure_and_wraparound() {
        let mut ring: IoRing<4, 4> = IoRing::new();
        assert!(ring.sq().is_empty());
        assert!(ring.cq().is_empty());
        assert_eq!(ring.try_pop_sqe(), None);
        assert_eq!(ring.try_complete(), None);

        // Fill all 4 slots (no wasted slot).
        for i in 0..4u64 {
            assert_eq!(ring.submit(Sqe::nop(i)), Ok(()));
        }
        assert!(ring.sq().is_full());
        assert_eq!(ring.sq().free(), 0);
        assert_eq!(ring.submit(Sqe::nop(99)), Err(RingFull));

        // Pop 2, push 2 across wrap boundary.
        assert_eq!(ring.try_pop_sqe().unwrap().user_data, 0);
        assert_eq!(ring.try_pop_sqe().unwrap().user_data, 1);
        assert_eq!(ring.submit(Sqe::nop(4)), Ok(()));
        assert_eq!(ring.submit(Sqe::nop(5)), Ok(()));
        assert_eq!(ring.submit(Sqe::nop(6)), Err(RingFull));

        // Drain remaining in strict FIFO order.
        for expected in 2..6u64 {
            assert_eq!(ring.try_pop_sqe().unwrap().user_data, expected);
        }
        assert_eq!(ring.try_pop_sqe(), None);

        // Wrap around hundreds of times to verify monotonic u32 masking.
        for lap in 0..1000u64 {
            assert_eq!(ring.submit(Sqe::nop(lap)), Ok(()));
            let sqe = ring.try_pop_sqe().unwrap();
            assert_eq!(sqe.user_data, lap);
            assert_eq!(ring.complete(Cqe::ok(sqe.user_data, 64)), Ok(()));
            let cqe = ring.try_complete().unwrap();
            assert_eq!(cqe.user_data, lap);
            assert_eq!(cqe.res, 64);
        }

        // CQ overflow counter increments on RingFull.
        for i in 0..4u64 {
            assert_eq!(ring.complete(Cqe::ok(i, 1)), Ok(()));
        }
        assert_eq!(ring.complete(Cqe::ok(99, 1)), Err(RingFull));
        assert_eq!(ring.cq().overflow_count(), 1);
    }

    #[test]
    fn u32_index_wraparound_at_max_boundary() {
        let mut ring: IoRing<8, 8> = IoRing::new();
        // Position indices right before u32::MAX to verify wrapping arithmetic.
        let near_max = u32::MAX - 2;
        ring.sq.head.store(near_max, Ordering::Relaxed);
        ring.sq.tail.store(near_max, Ordering::Relaxed);
        ring.cq.head.store(near_max, Ordering::Relaxed);
        ring.cq.tail.store(near_max, Ordering::Relaxed);

        let batch: [Sqe; 6] = core::array::from_fn(|i| Sqe::nop(100 + i as u64));
        assert_eq!(ring.submit_batch(&batch), Ok(6));
        assert_eq!(ring.sq().len(), 6);
        assert_eq!(ring.sq().tail(), near_max.wrapping_add(6));

        let mut popped = [Sqe::nop(0); 8];
        assert_eq!(ring.drain_submissions(&mut popped), 6);
        for i in 0..6 {
            assert_eq!(popped[i].user_data, 100 + i as u64);
        }
        assert!(ring.sq().is_empty());
    }

    #[test]
    fn batch_submission_partial_exact_and_completion_drain() {
        let mut ring: IoRing<8, 8> = IoRing::new();
        let (mut client, mut worker) = ring.split();

        let batch6: [Sqe; 6] = core::array::from_fn(|i| {
            Sqe::net_send(1, 0x2000 + (i as u64) * 512, 512, 0, i as u64)
        });
        assert_eq!(client.submit_batch_exact(&batch6), Ok(()));
        assert_eq!(client.sq_free(), 2);

        // Exact batch of 3 fails without modifying the ring.
        let batch3: [Sqe; 3] = core::array::from_fn(|i| Sqe::nop(10 + i as u64));
        assert_eq!(client.submit_batch_exact(&batch3), Err(RingFull));
        assert_eq!(client.sq_free(), 2);

        // Non-exact batch of 3 pushes 2 (partial) and returns Ok(2).
        assert_eq!(client.submit_batch(&batch3), Ok(2));
        assert_eq!(client.sq_free(), 0);
        assert_eq!(client.submit_batch(&batch3), Err(RingFull));

        // Worker drains all 8 submissions in one call and completes all 8 in one batch.
        let mut sqes = [Sqe::nop(0); 8];
        assert_eq!(worker.drain_submissions(&mut sqes), 8);
        assert_eq!(worker.sq_ready(), 0);

        let mut cqes = [Cqe::default(); 8];
        for (i, sqe) in sqes.iter().enumerate() {
            cqes[i] = Cqe::ok(sqe.user_data, sqe.len);
        }
        assert_eq!(worker.complete_batch(&cqes), Ok(8));

        // Client drains all 8 completions with zero syscalls.
        let mut out = [Cqe::default(); 8];
        assert_eq!(client.drain_completions(&mut out), 8);
        for i in 0..6 {
            assert_eq!(out[i].user_data, i as u64);
            assert_eq!(out[i].res, 512);
        }
        assert_eq!(out[6].user_data, 10);
        assert_eq!(out[7].user_data, 11);
    }

    #[test]
    fn shared_claim_enforces_single_client_and_single_worker() {
        let ring: IoRing<16, 16> = IoRing::new();
        {
            let c1 = ring.claim_client();
            assert!(c1.is_some());
            assert!(ring.claim_client().is_none());

            let w1 = ring.claim_worker();
            assert!(w1.is_some());
            assert!(ring.claim_worker().is_none());
        }
        // After drop, both endpoints can be claimed again.
        assert!(ring.claim_client().is_some());
        assert!(ring.claim_worker().is_some());
    }

    #[test]
    fn multithreaded_spsc_stress_and_throughput_benchmark() {
        const TOTAL_OPS: u64 = 1_000_000;
        const BATCH: usize = 32;

        let ring = Arc::new(IoRing::<256, 256>::new());
        let ring_worker = Arc::clone(&ring);

        let worker_handle = thread::spawn(move || {
            let mut worker = ring_worker.claim_worker().expect("claim worker");
            let mut sq_buf = [Sqe::nop(0); BATCH];
            let mut cq_buf = [Cqe::default(); BATCH];
            let mut processed = 0u64;

            while processed < TOTAL_OPS {
                let n = worker.drain_submissions(&mut sq_buf);
                if n == 0 {
                    core::hint::spin_loop();
                    continue;
                }
                for i in 0..n {
                    let sqe = sq_buf[i];
                    // Echo correlation tag and len back as result.
                    cq_buf[i] = Cqe::ok(sqe.user_data, sqe.len);
                }
                let mut sent = 0usize;
                while sent < n {
                    match worker.complete_batch(&cq_buf[sent..n]) {
                        Ok(k) => sent += k,
                        Err(RingFull) => core::hint::spin_loop(),
                    }
                }
                processed += n as u64;
            }
            processed
        });

        let mut client = ring.claim_client().expect("claim client");
        let start = Instant::now();

        let mut submitted = 0u64;
        let mut completed = 0u64;
        let mut expected_tag = 0u64;
        let mut sq_batch = [Sqe::nop(0); BATCH];
        let mut cq_batch = [Cqe::default(); BATCH];

        while completed < TOTAL_OPS {
            if submitted < TOTAL_OPS {
                let want = ((TOTAL_OPS - submitted) as usize).min(BATCH);
                for (i, slot) in sq_batch.iter_mut().take(want).enumerate() {
                    let tag = submitted + i as u64;
                    *slot = Sqe::read(1, tag * 4096, 0x4000_0000, 4096, tag);
                }
                if let Ok(pushed) = client.submit_batch(&sq_batch[..want]) {
                    submitted += pushed as u64;
                }
            }

            let reaped = client.drain_completions(&mut cq_batch);
            for cqe in &cq_batch[..reaped] {
                assert_eq!(cqe.user_data, expected_tag, "FIFO correlation mismatch");
                assert_eq!(cqe.res, 4096);
                expected_tag += 1;
            }
            completed += reaped as u64;
        }

        let elapsed = start.elapsed();
        let worker_processed = worker_handle.join().expect("worker join");
        assert_eq!(worker_processed, TOTAL_OPS);
        assert_eq!(completed, TOTAL_OPS);

        let secs = elapsed.as_secs_f64();
        let mops = (TOTAL_OPS as f64 / secs) / 1_000_000.0;
        let ns_per_op = (elapsed.as_nanos() as f64) / (TOTAL_OPS as f64);
        std::eprintln!(
            "[sex-io-ring.bench] ops={} batch={} elapsed={:.3}ms throughput={:.2} Mops/s latency={:.1} ns/op",
            TOTAL_OPS,
            BATCH,
            secs * 1000.0,
            mops,
            ns_per_op
        );

        // Sanity: also collect a small Vec to verify zero-error completion under mixed opcodes.
        let mut mixed_ring: IoRing<16, 16> = IoRing::new();
        let ops: Vec<Sqe> = std::vec![
            Sqe::nop(1),
            Sqe::read(2, 0, 0x1000, 512, 2),
            Sqe::write(2, 512, 0x2000, 512, 3),
            Sqe::fsync(2, 0, 4),
            Sqe::net_send(3, 0x3000, 1500, 0, 5),
            Sqe::net_recv(3, 0x4000, 1500, 0, 6),
            Sqe::poll(3, 0x01, 7),
        ];
        assert_eq!(mixed_ring.submit_batch_exact(&ops), Ok(()));
        for expected in &ops {
            let got = mixed_ring.try_pop_sqe().unwrap();
            assert_eq!(got, *expected);
        }
    }

    #[test]
    fn adversarial_corrupted_peer_indices_never_oob_or_advance_head() {
        let mut ring: IoRing<8, 8> = IoRing::new();
        assert!(ring.validate_shared());

        // Seed valid entries so slots contain known payloads.
        for i in 0..4u64 {
            assert_eq!(ring.submit(Sqe::nop(100 + i)), Ok(()));
            assert_eq!(ring.complete(Cqe::ok(200 + i, 64)), Ok(()));
        }
        assert!(ring.validate_indices());

        // --- Attack 1: Malicious producer sets sq.tail backwards (tail = head - 1 -> diff = u32::MAX) ---
        let saved_sq_head = ring.sq.head.load(Ordering::Relaxed);
        ring.sq
            .tail
            .store(saved_sq_head.wrapping_sub(1), Ordering::Relaxed);
        assert!(!ring.sq().is_consistent());
        assert!(!ring.validate_indices());
        assert_eq!(ring.sq().len(), 0);
        assert_eq!(ring.try_pop_sqe(), None);
        let mut out_sq = [Sqe::nop(0); 16];
        assert_eq!(ring.drain_submissions(&mut out_sq), 0);
        assert_eq!(ring.sq.head.load(Ordering::Relaxed), saved_sq_head);

        // Same attack via IoWorker cached shadow indices.
        {
            let mut worker = ring.claim_worker().expect("claim worker");
            assert_eq!(worker.sq_ready(), 0);
            assert_eq!(worker.try_pop_sqe(), None);
            assert_eq!(worker.drain_submissions(&mut out_sq), 0);
            let mut called = 0usize;
            assert_eq!(worker.drain_submissions_with(16, |_| called += 1), 0);
            assert_eq!(called, 0);
            assert_eq!(ring.sq.head.load(Ordering::Relaxed), saved_sq_head);
        }

        // --- Attack 2: Malicious producer jumps sq.tail forward beyond capacity N (N + 1 and N + 1000) ---
        for delta in [9u32, 1008u32, u32::MAX / 2] {
            ring.sq
                .tail
                .store(saved_sq_head.wrapping_add(delta), Ordering::Relaxed);
            assert!(!ring.sq().is_consistent());
            assert_eq!(ring.try_pop_sqe(), None);
            assert_eq!(ring.drain_submissions(&mut out_sq), 0);
            assert_eq!(ring.sq.head.load(Ordering::Relaxed), saved_sq_head);

            let mut worker = ring.claim_worker().expect("claim worker");
            assert_eq!(worker.sq_ready(), 0);
            assert_eq!(worker.try_pop_sqe(), None);
            assert_eq!(worker.drain_submissions(&mut out_sq), 0);
            assert_eq!(worker.drain_submissions_with(16, |_| panic!("must not dispatch")), 0);
        }

        // --- Attack 3: Malicious consumer corrupts sq.head (ahead of tail or > N behind) ---
        ring.sq.tail.store(4, Ordering::Relaxed);
        for bad_head in [5u32, 4u32.wrapping_sub(9), u32::MAX - 10] {
            ring.sq.head.store(bad_head, Ordering::Relaxed);
            assert!(!ring.sq().is_consistent());
            assert_eq!(ring.submit(Sqe::nop(999)), Err(RingFull));
            assert_eq!(ring.submit_batch(&[Sqe::nop(999); 2]), Err(RingFull));
            assert_eq!(ring.submit_batch_exact(&[Sqe::nop(999)]), Err(RingFull));
            assert_eq!(ring.sq.tail.load(Ordering::Relaxed), 4);

            let mut client = ring.claim_client().expect("claim client");
            assert_eq!(client.sq_free(), 0);
            assert_eq!(client.submit(Sqe::nop(999)), Err(RingFull));
            assert_eq!(client.submit_batch(&[Sqe::nop(999); 2]), Err(RingFull));
            assert_eq!(client.submit_batch_exact(&[Sqe::nop(999)]), Err(RingFull));
            assert_eq!(
                client.submit_batch_scatter(&[&[Sqe::nop(1)], &[Sqe::nop(2)]]),
                Err(RingFull)
            );
            assert_eq!(client.submit_with(4, |_| panic!("must not build")), 0);
            assert_eq!(ring.sq.tail.load(Ordering::Relaxed), 4);
        }

        // --- Attack 4: Mirror attacks on CqRing (malicious cq.tail and cq.head) ---
        let saved_cq_head = ring.cq.head.load(Ordering::Relaxed);
        let mut out_cq = [Cqe::default(); 16];
        for bad_tail in [
            saved_cq_head.wrapping_sub(1),
            saved_cq_head.wrapping_add(9),
            saved_cq_head.wrapping_add(5000),
        ] {
            ring.cq.tail.store(bad_tail, Ordering::Relaxed);
            assert!(!ring.cq().is_consistent());
            assert_eq!(ring.try_complete(), None);
            assert_eq!(ring.drain_completions(&mut out_cq), 0);
            assert_eq!(ring.cq.head.load(Ordering::Relaxed), saved_cq_head);

            let mut client = ring.claim_client().expect("claim client");
            assert_eq!(client.cq_ready(), 0);
            assert_eq!(client.try_complete(), None);
            assert_eq!(client.drain_completions(&mut out_cq), 0);
            assert_eq!(
                client.drain_completions_with(16, |_| panic!("must not dispatch")),
                0
            );
        }

        ring.cq.tail.store(4, Ordering::Relaxed);
        for bad_head in [5u32, 4u32.wrapping_sub(9)] {
            ring.cq.head.store(bad_head, Ordering::Relaxed);
            assert!(!ring.cq().is_consistent());
            assert_eq!(ring.complete(Cqe::ok(1, 1)), Err(RingFull));
            assert_eq!(ring.complete_batch(&[Cqe::ok(1, 1)]), Err(RingFull));
            assert_eq!(ring.cq.tail.load(Ordering::Relaxed), 4);

            let mut worker = ring.claim_worker().expect("claim worker");
            assert_eq!(worker.cq_free(), 0);
            assert_eq!(worker.complete(Cqe::ok(1, 1)), Err(RingFull));
            assert_eq!(worker.complete_batch(&[Cqe::ok(1, 1)]), Err(RingFull));
            assert_eq!(
                worker.complete_batch_scatter(&[&[Cqe::ok(1, 1)]]),
                Err(RingFull)
            );
            assert_eq!(worker.complete_with(4, |_| panic!("must not build")), 0);
        }

        // --- Recovery: once peer indices are restored, endpoints work cleanly again ---
        ring.sq.head.store(0, Ordering::Relaxed);
        ring.sq.tail.store(4, Ordering::Relaxed);
        ring.cq.head.store(0, Ordering::Relaxed);
        ring.cq.tail.store(4, Ordering::Relaxed);
        assert!(ring.validate_shared());
        let (mut client, mut worker) = ring.split();
        assert_eq!(worker.drain_submissions(&mut out_sq[..4]), 4);
        assert_eq!(client.drain_completions(&mut out_cq[..4]), 4);
        for i in 0..4 {
            assert_eq!(out_sq[i].user_data, 100 + i as u64);
            assert_eq!(out_cq[i].user_data, 200 + i as u64);
        }
    }

    #[test]
    fn shadow_indices_wraparound_at_u32_max_boundary() {
        let mut ring: IoRing<8, 8> = IoRing::new();
        let near_max = u32::MAX - 3;
        ring.sq.head.store(near_max, Ordering::Relaxed);
        ring.sq.tail.store(near_max, Ordering::Relaxed);
        ring.cq.head.store(near_max, Ordering::Relaxed);
        ring.cq.tail.store(near_max, Ordering::Relaxed);

        let (mut client, mut worker) = ring.split();
        let mut next_push = 0u64;
        let mut next_pop = 0u64;
        for round in 0..64u64 {
            let batch_len = ((round % 7) + 1) as usize;
            let pushed = client.submit_with(batch_len, |i| Sqe::nop(next_push + i as u64));
            assert_eq!(pushed, batch_len);
            next_push += pushed as u64;

            let mut popped_count = 0usize;
            let drained = worker.drain_submissions_with(batch_len, |sqe| {
                assert_eq!(sqe.user_data, next_pop + popped_count as u64);
                popped_count += 1;
            });
            assert_eq!(drained, batch_len);

            let comp = worker.complete_with(batch_len, |i| Cqe::ok(next_pop + i as u64, 32));
            assert_eq!(comp, batch_len);

            let mut reaped_count = 0usize;
            let reaped = client.drain_completions_with(batch_len, |cqe| {
                assert_eq!(cqe.user_data, next_pop + reaped_count as u64);
                assert_eq!(cqe.res, 32);
                reaped_count += 1;
            });
            assert_eq!(reaped, batch_len);
            next_pop += batch_len as u64;
        }
        drop((client, worker));
        assert_eq!(next_push, next_pop);
        assert!(ring.validate_shared());
    }

    #[test]
    fn concurrent_len_snapshot_never_underflows_or_exceeds_capacity() {
        let ring = Arc::new(IoRing::<32, 32>::new());
        let ring_w = Arc::clone(&ring);
        let ring_obs = Arc::clone(&ring);
        let done = Arc::new(AtomicBool::new(false));
        let done_obs = Arc::clone(&done);

        let observer = thread::spawn(move || {
            let mut checks = 0u64;
            while !done_obs.load(Ordering::Relaxed) {
                let sl = ring_obs.sq().len();
                let cl = ring_obs.cq().len();
                assert!(sl <= 32, "SqRing::len() exceeded capacity: {sl}");
                assert!(cl <= 32, "CqRing::len() exceeded capacity: {cl}");
                checks += 1;
            }
            checks
        });

        const OPS: u64 = 100_000;
        let worker = thread::spawn(move || {
            let mut w = ring_w.claim_worker().unwrap();
            let mut n = 0u64;
            while n < OPS {
                if let Some(sqe) = w.try_pop_sqe() {
                    while w.complete(Cqe::ok(sqe.user_data, 1)).is_err() {
                        core::hint::spin_loop();
                    }
                    n += 1;
                }
            }
        });

        let mut c = ring.claim_client().unwrap();
        let mut sent = 0u64;
        let mut got = 0u64;
        while got < OPS {
            if sent < OPS && c.submit(Sqe::nop(sent)).is_ok() {
                sent += 1;
            }
            if let Some(cqe) = c.try_complete() {
                assert_eq!(cqe.user_data, got);
                got += 1;
            }
        }
        worker.join().unwrap();
        done.store(true, Ordering::Release);
        let checks = observer.join().unwrap();
        assert!(checks > 0);
    }
}
