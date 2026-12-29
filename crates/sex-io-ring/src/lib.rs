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
    entries: [UnsafeCell<Sqe>; N],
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
            entries: [const { UnsafeCell::new(Sqe::nop(0)) }; N],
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
    #[inline]
    pub fn len(&self) -> usize {
        let tail = self.tail.load(Ordering::Acquire);
        let head = self.head.load(Ordering::Acquire);
        tail.wrapping_sub(head) as usize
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
    /// Caller must guarantee single-producer exclusivity on this `SqRing`.
    #[inline]
    unsafe fn push_spsc(&self, sqe: Sqe) -> Result<(), RingFull> {
        let tail = self.tail.load(Ordering::Relaxed);
        let head = self.head.load(Ordering::Acquire);
        if tail.wrapping_sub(head) as usize >= N {
            return Err(RingFull);
        }
        let idx = (tail & Self::MASK) as usize;
        // SAFETY: `tail - head < N` guarantees consumer has finished reading `idx`
        // (synchronized via Acquire load on `head`), and single-producer guarantees
        // exclusive write access until we Release-store `tail + 1`.
        unsafe {
            *self.entries[idx].get() = sqe;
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
        let free = N.saturating_sub(used);
        if free == 0 {
            return Err(RingFull);
        }
        let count = sqes.len().min(free);
        for (i, sqe) in sqes.iter().take(count).enumerate() {
            let idx = (tail.wrapping_add(i as u32) & Self::MASK) as usize;
            // SAFETY: All `count` slots are free and exclusively owned by this producer.
            unsafe {
                *self.entries[idx].get() = *sqe;
            }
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
        let tail = self.tail.load(Ordering::Relaxed);
        let head = self.head.load(Ordering::Acquire);
        let used = tail.wrapping_sub(head) as usize;
        let free = N.saturating_sub(used);
        if free < sqes.len() {
            return Err(RingFull);
        }
        for (i, sqe) in sqes.iter().enumerate() {
            let idx = (tail.wrapping_add(i as u32) & Self::MASK) as usize;
            // SAFETY: All `sqes.len()` slots are free and exclusively owned by this producer.
            unsafe {
                *self.entries[idx].get() = *sqe;
            }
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
        if head == tail {
            return None;
        }
        let idx = (head & Self::MASK) as usize;
        // SAFETY: `head != tail` with Acquire on `tail` guarantees producer's write to
        // `idx` is visible and producer will not overwrite `idx` until we Release `head + 1`.
        let sqe = unsafe { *self.entries[idx].get() };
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
        let count = avail.min(out.len());
        if count == 0 {
            return 0;
        }
        for (i, dst) in out.iter_mut().take(count).enumerate() {
            let idx = (head.wrapping_add(i as u32) & Self::MASK) as usize;
            // SAFETY: All `count` slots are published and immutable until `head` advances.
            *dst = unsafe { *self.entries[idx].get() };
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
    entries: [UnsafeCell<Cqe>; N],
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
            entries: [const {
                UnsafeCell::new(Cqe {
                    user_data: 0,
                    res: 0,
                    flags: 0,
                })
            }; N],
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
    #[inline]
    pub fn len(&self) -> usize {
        let tail = self.tail.load(Ordering::Acquire);
        let head = self.head.load(Ordering::Acquire);
        tail.wrapping_sub(head) as usize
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
    /// Caller must guarantee single-producer exclusivity on this `CqRing`.
    #[inline]
    unsafe fn push_spsc(&self, cqe: Cqe) -> Result<(), RingFull> {
        let tail = self.tail.load(Ordering::Relaxed);
        let head = self.head.load(Ordering::Acquire);
        if tail.wrapping_sub(head) as usize >= N {
            self.overflow.fetch_add(1, Ordering::Relaxed);
            return Err(RingFull);
        }
        let idx = (tail & Self::MASK) as usize;
        // SAFETY: Slot `idx` is free and exclusively owned by this producer.
        unsafe {
            *self.entries[idx].get() = cqe;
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
        let free = N.saturating_sub(used);
        if free == 0 {
            self.overflow.fetch_add(1, Ordering::Relaxed);
            return Err(RingFull);
        }
        let count = cqes.len().min(free);
        for (i, cqe) in cqes.iter().take(count).enumerate() {
            let idx = (tail.wrapping_add(i as u32) & Self::MASK) as usize;
            // SAFETY: All `count` slots are free and exclusively owned by this producer.
            unsafe {
                *self.entries[idx].get() = *cqe;
            }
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
        if head == tail {
            return None;
        }
        let idx = (head & Self::MASK) as usize;
        // SAFETY: `head != tail` with Acquire on `tail` guarantees visibility and immutability.
        let cqe = unsafe { *self.entries[idx].get() };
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
        let count = avail.min(out.len());
        if count == 0 {
            return 0;
        }
        for (i, dst) in out.iter_mut().take(count).enumerate() {
            let idx = (head.wrapping_add(i as u32) & Self::MASK) as usize;
            // SAFETY: All `count` slots are published and immutable until `head` advances.
            *dst = unsafe { *self.entries[idx].get() };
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
        (
            IoClient {
                ring: self,
                claimed: None,
                _not_sync: PhantomData,
            },
            IoWorker {
                ring: self,
                claimed: None,
                _not_sync: PhantomData,
            },
        )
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
            Some(IoClient {
                ring: self,
                claimed: Some(&self.header.client_claimed),
                _not_sync: PhantomData,
            })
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
            Some(IoWorker {
                ring: self,
                claimed: Some(&self.header.worker_claimed),
                _not_sync: PhantomData,
            })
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
/// `Send` (can be moved to a dedicated core/thread), `!Sync` (enforces single-producer on SQ
/// and single-consumer on CQ at compile time).
pub struct IoClient<'a, const SQ_N: usize = DEFAULT_SQ_ENTRIES, const CQ_N: usize = DEFAULT_CQ_ENTRIES> {
    ring: &'a IoRing<SQ_N, CQ_N>,
    claimed: Option<&'a AtomicBool>,
    _not_sync: PhantomData<*const ()>,
}

// SAFETY: `IoClient` owns the unique SQ-producer and CQ-consumer capability for its lifetime.
unsafe impl<const SQ_N: usize, const CQ_N: usize> Send for IoClient<'_, SQ_N, CQ_N> {}

impl<const SQ_N: usize, const CQ_N: usize> IoClient<'_, SQ_N, CQ_N> {
    /// Submits one [`Sqe`] without any syscall.
    #[inline]
    pub fn submit(&mut self, sqe: Sqe) -> Result<(), RingFull> {
        // SAFETY: `IoClient` holds exclusive SQ-producer ownership.
        unsafe { self.ring.sq.push_spsc(sqe) }
    }

    /// Submits up to `sqes.len()` entries with a single atomic release store.
    ///
    /// Returns `Ok(count)` with the number of entries enqueued, or `Err(RingFull)` if
    /// `sqes` is non-empty and the submission queue has zero free slots.
    #[inline]
    pub fn submit_batch(&mut self, sqes: &[Sqe]) -> Result<usize, RingFull> {
        // SAFETY: `IoClient` holds exclusive SQ-producer ownership.
        unsafe { self.ring.sq.submit_batch_spsc(sqes) }
    }

    /// All-or-nothing batch submission: succeeds only if all `sqes` fit.
    #[inline]
    pub fn submit_batch_exact(&mut self, sqes: &[Sqe]) -> Result<(), RingFull> {
        // SAFETY: `IoClient` holds exclusive SQ-producer ownership.
        unsafe { self.ring.sq.submit_batch_exact_spsc(sqes) }
    }

    /// Zero-syscall poll for the next ready [`Cqe`].
    #[inline]
    pub fn try_complete(&mut self) -> Option<Cqe> {
        // SAFETY: `IoClient` holds exclusive CQ-consumer ownership.
        unsafe { self.ring.cq.pop_spsc() }
    }

    /// Zero-syscall batch drain of ready [`Cqe`] entries into `out`.
    #[inline]
    pub fn drain_completions(&mut self, out: &mut [Cqe]) -> usize {
        // SAFETY: `IoClient` holds exclusive CQ-consumer ownership.
        unsafe { self.ring.cq.drain_spsc(out) }
    }

    /// Returns `true` if the worker side requested a wakeup notification.
    #[inline]
    pub fn needs_wakeup(&self) -> bool {
        self.ring.sq.needs_wakeup()
    }

    /// Number of free slots currently available in the SQ.
    #[inline]
    pub fn sq_free(&self) -> usize {
        self.ring.sq.free()
    }

    /// Number of completions ready to reap in the CQ.
    #[inline]
    pub fn cq_ready(&self) -> usize {
        self.ring.cq.len()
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
/// `Send` (can run on a dedicated I/O or net server core), `!Sync`.
pub struct IoWorker<'a, const SQ_N: usize = DEFAULT_SQ_ENTRIES, const CQ_N: usize = DEFAULT_CQ_ENTRIES> {
    ring: &'a IoRing<SQ_N, CQ_N>,
    claimed: Option<&'a AtomicBool>,
    _not_sync: PhantomData<*const ()>,
}

// SAFETY: `IoWorker` owns the unique SQ-consumer and CQ-producer capability for its lifetime.
unsafe impl<const SQ_N: usize, const CQ_N: usize> Send for IoWorker<'_, SQ_N, CQ_N> {}

impl<const SQ_N: usize, const CQ_N: usize> IoWorker<'_, SQ_N, CQ_N> {
    /// Pops one pending [`Sqe`] from the submission ring.
    #[inline]
    pub fn try_pop_sqe(&mut self) -> Option<Sqe> {
        // SAFETY: `IoWorker` holds exclusive SQ-consumer ownership.
        unsafe { self.ring.sq.pop_spsc() }
    }

    /// Drains up to `out.len()` pending [`Sqe`] entries with a single atomic release store.
    #[inline]
    pub fn drain_submissions(&mut self, out: &mut [Sqe]) -> usize {
        // SAFETY: `IoWorker` holds exclusive SQ-consumer ownership.
        unsafe { self.ring.sq.drain_spsc(out) }
    }

    /// Publishes one [`Cqe`] to the completion ring.
    #[inline]
    pub fn complete(&mut self, cqe: Cqe) -> Result<(), RingFull> {
        // SAFETY: `IoWorker` holds exclusive CQ-producer ownership.
        unsafe { self.ring.cq.push_spsc(cqe) }
    }

    /// Publishes up to `cqes.len()` completions with a single atomic release store.
    #[inline]
    pub fn complete_batch(&mut self, cqes: &[Cqe]) -> Result<usize, RingFull> {
        // SAFETY: `IoWorker` holds exclusive CQ-producer ownership.
        unsafe { self.ring.cq.complete_batch_spsc(cqes) }
    }

    /// Sets or clears [`ring_flags::SQ_NEED_WAKEUP`] when parking/unparking the worker.
    #[inline]
    pub fn set_need_wakeup(&self, need: bool) {
        self.ring.sq.set_need_wakeup(need);
    }

    /// Number of pending SQEs ready to process.
    #[inline]
    pub fn sq_ready(&self) -> usize {
        self.ring.sq.len()
    }

    /// Number of free slots in the completion ring.
    #[inline]
    pub fn cq_free(&self) -> usize {
        self.ring.cq.free()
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
}
