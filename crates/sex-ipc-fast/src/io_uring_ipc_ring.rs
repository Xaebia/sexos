// SPDX-License-Identifier: GPL-3.0-only
#![forbid(unsafe_code)]
//! `io_uring`-class Batched Async IPC Ring Buffer Engine.
//!
//! Provides a deterministic, zero-syscall-capable, bounded asynchronous IPC
//! submission/completion ring engine for SexOS (`sex-ipc-fast`):
//!
//! 1. **Power-of-Two Bounded `SqRing` & `CqRing`**:
//!    Up to `MAX_SQ_ENTRIES` (1024) submission entries and `MAX_CQ_ENTRIES`
//!    (2048) completion entries indexed via monotonic `u32` head/tail cursors
//!    with wrapping arithmetic (`tail.wrapping_sub(head)`).
//! 2. **Registered Fixed-Buffer Table (`RegisteredBufTable`)**:
//!    Bounded to `MAX_REGISTERED_BUFS` (64) buffers with checked bounds
//!    validation, read/write permission checks, and monotonic capability-epoch
//!    enforcement so zero-copy IPC never reads or writes out of bounds or
//!    across revoked capabilities.
//! 3. **Batched Submission, `IO_LINK` Chains & `DRAIN` Barriers**:
//!    Supports atomic `submit_batch(&mut self, entries: &[SqEntry])`,
//!    `IO_LINK` fail-fast cancellation (`CqStatus::Cancelled` for subsequent
//!    linked SQEs after an error), and `DRAIN` ordering barriers that hold
//!    dispatch until all prior in-flight operations complete.
//! 4. **Zero-Syscall Busy-Poll (`SqPollState`)**:
//!    Tracks `ActivePolling -> IdleSleep` transitions after `idle_timeout_us`
//!    with `SqRingFlags::NEEDS_WAKEUP` signaling and automatic wakeup on the
//!    next submission.
//! 5. **Backpressure & Lossless CQ Overflow Accounting**:
//!    Tracks `cq_overflow_count` and spills overflow completions into a bounded
//!    FIFO backlog without silent drops; applies backpressure to SQ draining if
//!    both CQ and overflow backlog saturate.
//!
//! Pure `#![no_std]` (no `alloc` required), `#![forbid(unsafe_code)]`, zero
//! external dependencies, and pure integer arithmetic (`+soft-float` safe).

use core::fmt;
use core::ops::{BitAnd, BitOr};

/// Maximum number of entries in a Submission Queue (power of two).
pub const MAX_SQ_ENTRIES: usize = 1024;

/// Maximum number of entries in a Completion Queue (power of two).
pub const MAX_CQ_ENTRIES: usize = 2048;

/// Maximum number of registered fixed buffers per ring engine.
pub const MAX_REGISTERED_BUFS: usize = 64;

/// Maximum number of in-flight asynchronous operations tracked concurrently.
pub const MAX_IN_FLIGHT: usize = 64;

/// Maximum number of completions buffered in the CQ overflow spillover queue
/// before SQ draining applies backpressure.
pub const MAX_CQ_OVERFLOW_BACKLOG: usize = 256;

/// Default idle timeout (in microseconds) before SQPoll transitions from
/// `ActivePolling` to `IdleSleep`.
pub const DEFAULT_SQPOLL_IDLE_TIMEOUT_US: u64 = 1_000;

/// Errors returned by ring configuration, registration, or submission APIs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RingError {
    /// Requested queue capacity is zero, not a power of two, or exceeds max.
    InvalidCapacity { requested: usize, max: usize },
    /// Submission Queue does not have enough free slots for the entire batch.
    SqFull { available: usize, requested: usize },
    /// Completion Queue is full.
    CqFull,
    /// Registered buffer index is outside `0..MAX_REGISTERED_BUFS`.
    InvalidBufIndex { index: u16, max: usize },
    /// Registered buffer descriptor has zero base address or zero length.
    InvalidBufDescriptor { base_addr: u64, len: u32 },
    /// Buffer slot is not currently registered.
    BufNotRegistered { index: u16 },
    /// Capability epoch mismatch (revoked buffer or stale SQE capability).
    BufEpochMismatch {
        index: u16,
        expected_epoch: u64,
        actual_epoch: u64,
    },
    /// Access `(offset, len)` exceeds registered buffer bounds or overflows `u32`.
    BufOutOfBounds {
        index: u16,
        offset: u32,
        len: u32,
        buf_len: u32,
    },
    /// Buffer does not permit the requested read or write direction.
    BufPermissionDenied { index: u16 },
    /// Monotonic clock moved backwards.
    NonMonotonicClock { prev_us: u64, now_us: u64 },
    /// In-flight operation identifier was not found.
    InFlightNotFound { user_data: u64 },
}

impl fmt::Display for RingError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::InvalidCapacity { requested, max } => {
                write!(f, "invalid ring capacity {requested} (must be power of two in 1..={max})")
            }
            Self::SqFull { available, requested } => {
                write!(f, "submission queue full (available={available}, requested={requested})")
            }
            Self::CqFull => write!(f, "completion queue full"),
            Self::InvalidBufIndex { index, max } => {
                write!(f, "invalid fixed buffer index {index} (max {max})")
            }
            Self::InvalidBufDescriptor { base_addr, len } => {
                write!(f, "invalid buffer descriptor (base_addr={base_addr:#x}, len={len})")
            }
            Self::BufNotRegistered { index } => {
                write!(f, "fixed buffer slot {index} is not registered")
            }
            Self::BufEpochMismatch {
                index,
                expected_epoch,
                actual_epoch,
            } => write!(
                f,
                "fixed buffer {index} capability epoch mismatch (expected={expected_epoch}, actual={actual_epoch})"
            ),
            Self::BufOutOfBounds {
                index,
                offset,
                len,
                buf_len,
            } => write!(
                f,
                "fixed buffer {index} out of bounds (offset={offset}, len={len}, buf_len={buf_len})"
            ),
            Self::BufPermissionDenied { index } => {
                write!(f, "fixed buffer {index} permission denied")
            }
            Self::NonMonotonicClock { prev_us, now_us } => {
                write!(f, "non-monotonic clock (prev_us={prev_us}, now_us={now_us})")
            }
            Self::InFlightNotFound { user_data } => {
                write!(f, "in-flight operation not found (user_data={user_data})")
            }
        }
    }
}

/// IPC operation code carried by an [`SqEntry`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SqOp {
    /// Synchronous-style request/reply IPC call.
    Call,
    /// One-way asynchronous notification.
    Notify,
    /// Zero-copy read from IPC endpoint into a registered fixed buffer.
    ReadFixed,
    /// Zero-copy write from a registered fixed buffer to an IPC endpoint.
    WriteFixed,
    /// Zero-copy pipe/endpoint splice transfer.
    Splice,
}

/// Bitflags modifying [`SqEntry`] execution semantics.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SqFlags(u32);

impl SqFlags {
    /// No flags set.
    pub const NONE: Self = Self(0);
    /// Chain this SQE with the following SQE; if this SQE fails, subsequent
    /// linked SQEs fail fast with [`CqStatus::Cancelled`].
    pub const IO_LINK: Self = Self(1 << 0);
    /// Operation references a registered fixed buffer in [`RegisteredBufTable`].
    pub const FIXED_BUF: Self = Self(1 << 1);
    /// Ordering barrier: do not start this SQE until all prior SQEs have
    /// completed, and hold subsequent SQEs until this SQE completes.
    pub const DRAIN: Self = Self(1 << 2);

    /// Construct from raw bitmask.
    #[inline]
    pub const fn from_bits(bits: u32) -> Self {
        Self(bits)
    }

    /// Return raw bitmask.
    #[inline]
    pub const fn bits(self) -> u32 {
        self.0
    }

    /// Check whether all bits in `other` are set.
    #[inline]
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    /// Combine two flag sets.
    #[inline]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// Returns `true` if no flags are set.
    #[inline]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }
}

impl BitOr for SqFlags {
    type Output = Self;

    #[inline]
    fn bitor(self, rhs: Self) -> Self::Output {
        Self(self.0 | rhs.0)
    }
}

impl BitAnd for SqFlags {
    type Output = Self;

    #[inline]
    fn bitand(self, rhs: Self) -> Self::Output {
        Self(self.0 & rhs.0)
    }
}

/// Submission Queue Entry (SQE).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SqEntry {
    /// Opaque caller-defined correlation token echoed in [`CqEntry`].
    pub user_data: u64,
    /// Target IPC endpoint identifier (0 is invalid).
    pub endpoint_id: u32,
    /// IPC operation to execute.
    pub op: SqOp,
    /// Index into [`RegisteredBufTable`] when using fixed buffers.
    pub buf_index: u16,
    /// Byte offset into the registered buffer or payload.
    pub offset: u32,
    /// Transfer length in bytes.
    pub len: u32,
    /// Execution flags (`IO_LINK`, `FIXED_BUF`, `DRAIN`).
    pub flags: SqFlags,
    /// Expected capability epoch for fixed-buffer access (`0` = accept current
    /// active epoch as long as the buffer itself is still valid).
    pub cap_epoch: u64,
}

impl SqEntry {
    /// Empty placeholder entry used for static array initialization.
    pub const EMPTY: Self = Self {
        user_data: 0,
        endpoint_id: 0,
        op: SqOp::Notify,
        buf_index: 0,
        offset: 0,
        len: 0,
        flags: SqFlags::NONE,
        cap_epoch: 0,
    };

    /// Construct a new [`SqEntry`] with `cap_epoch` set to `0`.
    #[inline]
    pub const fn new(
        user_data: u64,
        endpoint_id: u32,
        op: SqOp,
        buf_index: u16,
        offset: u32,
        len: u32,
        flags: SqFlags,
    ) -> Self {
        Self {
            user_data,
            endpoint_id,
            op,
            buf_index,
            offset,
            len,
            flags,
            cap_epoch: 0,
        }
    }

    /// Pin an explicit capability epoch on this SQE.
    #[inline]
    pub const fn with_cap_epoch(mut self, cap_epoch: u64) -> Self {
        self.cap_epoch = cap_epoch;
        self
    }

    /// Returns `true` if this entry requires fixed-buffer validation.
    #[inline]
    pub const fn uses_fixed_buf(&self) -> bool {
        matches!(self.op, SqOp::ReadFixed | SqOp::WriteFixed)
            || self.flags.contains(SqFlags::FIXED_BUF)
    }
}

/// Completion status code in a [`CqEntry`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CqStatus {
    /// Operation completed successfully.
    Ok,
    /// Operation was fail-fast cancelled because an earlier linked SQE failed.
    Cancelled,
    /// Target endpoint ID was invalid (e.g. `0`).
    InvalidEndpoint,
    /// Referenced fixed buffer index was out of range or unregistered.
    BufNotRegistered,
    /// Referenced `(offset, len)` exceeded registered buffer bounds.
    BufOutOfBounds,
    /// Capability epoch mismatch on registered fixed buffer.
    BufEpochMismatch,
    /// Buffer permissions did not allow the requested read/write.
    BufPermissionDenied,
    /// Endpoint-level I/O failure.
    IoError,
}

/// Bitflags attached to a [`CqEntry`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct CqFlags(u32);

impl CqFlags {
    /// No flags set.
    pub const NONE: Self = Self(0);
    /// Entry belonged to an `IO_LINK` chain.
    pub const LINKED_CHAIN: Self = Self(1 << 0);
    /// Entry was executed with a `DRAIN` ordering barrier.
    pub const DRAIN_BARRIER: Self = Self(1 << 1);
    /// Entry used a validated registered fixed buffer.
    pub const FIXED_BUF_USED: Self = Self(1 << 2);
    /// Entry spilled through the CQ overflow backlog before delivery.
    pub const FROM_OVERFLOW_BACKLOG: Self = Self(1 << 3);

    /// Construct from raw bitmask.
    #[inline]
    pub const fn from_bits(bits: u32) -> Self {
        Self(bits)
    }

    /// Return raw bitmask.
    #[inline]
    pub const fn bits(self) -> u32 {
        self.0
    }

    /// Check whether all bits in `other` are set.
    #[inline]
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    /// Combine two flag sets.
    #[inline]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }
}

impl BitOr for CqFlags {
    type Output = Self;

    #[inline]
    fn bitor(self, rhs: Self) -> Self::Output {
        Self(self.0 | rhs.0)
    }
}

/// Completion Queue Entry (CQE).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CqEntry {
    /// Correlation token copied from the originating [`SqEntry`].
    pub user_data: u64,
    /// Result status of the operation.
    pub status: CqStatus,
    /// Number of bytes transferred (`0` on failure or cancellation).
    pub bytes_transferred: u32,
    /// Completion metadata flags.
    pub flags: CqFlags,
}

impl CqEntry {
    /// Empty placeholder entry used for static array initialization.
    pub const EMPTY: Self = Self {
        user_data: 0,
        status: CqStatus::Ok,
        bytes_transferred: 0,
        flags: CqFlags::NONE,
    };
}

/// Ring-level status flags published on [`SqRing`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SqRingFlags(u32);

impl SqRingFlags {
    /// No ring flags set.
    pub const NONE: Self = Self(0);
    /// SQPoll thread is in [`SqPollState::IdleSleep`] and requires wakeup on
    /// the next submission.
    pub const NEEDS_WAKEUP: Self = Self(1 << 0);
    /// One or more completions spilled into the CQ overflow backlog.
    pub const CQ_OVERFLOW: Self = Self(1 << 1);

    /// Return raw bitmask.
    #[inline]
    pub const fn bits(self) -> u32 {
        self.0
    }

    /// Check whether all bits in `other` are set.
    #[inline]
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    /// Set bits from `other`.
    #[inline]
    pub fn insert(&mut self, other: Self) {
        self.0 |= other.0;
    }

    /// Clear bits from `other`.
    #[inline]
    pub fn remove(&mut self, other: Self) {
        self.0 &= !other.0;
    }
}

/// Zero-syscall busy-poll state for the ring engine.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SqPollState {
    /// Actively polling the SQ without requiring wakeup syscalls.
    ActivePolling,
    /// Idle timeout elapsed; asleep with [`SqRingFlags::NEEDS_WAKEUP`] set.
    IdleSleep,
}

/// Power-of-two bounded Submission Queue ring buffer (`1..=MAX_SQ_ENTRIES`).
#[derive(Debug, Clone)]
pub struct SqRing {
    entries: [SqEntry; MAX_SQ_ENTRIES],
    capacity: u32,
    mask: u32,
    head: u32,
    tail: u32,
    flags: SqRingFlags,
}

impl SqRing {
    /// Create a new [`SqRing`] with the given power-of-two `capacity`.
    pub fn new(capacity: usize) -> Result<Self, RingError> {
        Self::with_initial_cursor(capacity, 0)
    }

    /// Create a new [`SqRing`] starting with both `head` and `tail` initialized
    /// to `initial_cursor` (useful for deterministic wrap-around verification).
    pub fn with_initial_cursor(capacity: usize, initial_cursor: u32) -> Result<Self, RingError> {
        if capacity == 0 || capacity > MAX_SQ_ENTRIES || !capacity.is_power_of_two() {
            return Err(RingError::InvalidCapacity {
                requested: capacity,
                max: MAX_SQ_ENTRIES,
            });
        }
        let cap_u32 = capacity as u32;
        Ok(Self {
            entries: [SqEntry::EMPTY; MAX_SQ_ENTRIES],
            capacity: cap_u32,
            mask: cap_u32 - 1,
            head: initial_cursor,
            tail: initial_cursor,
            flags: SqRingFlags::NONE,
        })
    }

    /// Configured ring capacity.
    #[inline]
    pub const fn capacity(&self) -> usize {
        self.capacity as usize
    }

    /// Current monotonic consumer cursor.
    #[inline]
    pub const fn head(&self) -> u32 {
        self.head
    }

    /// Current monotonic producer cursor.
    #[inline]
    pub const fn tail(&self) -> u32 {
        self.tail
    }

    /// Current ring status flags (`NEEDS_WAKEUP`, `CQ_OVERFLOW`).
    #[inline]
    pub const fn flags(&self) -> SqRingFlags {
        self.flags
    }

    /// Number of pending entries in the ring (`tail.wrapping_sub(head)`).
    #[inline]
    pub const fn len(&self) -> usize {
        self.tail.wrapping_sub(self.head) as usize
    }

    /// Number of available free slots.
    #[inline]
    pub const fn free_slots(&self) -> usize {
        (self.capacity as usize).saturating_sub(self.len())
    }

    /// Returns `true` when no entries are queued.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.head == self.tail
    }

    /// Returns `true` when the ring is at capacity.
    #[inline]
    pub const fn is_full(&self) -> bool {
        self.tail.wrapping_sub(self.head) >= self.capacity
    }

    /// Push a single [`SqEntry`] onto the tail of the ring.
    pub fn push(&mut self, entry: SqEntry) -> Result<(), RingError> {
        if self.is_full() {
            return Err(RingError::SqFull {
                available: 0,
                requested: 1,
            });
        }
        let slot = (self.tail & self.mask) as usize;
        self.entries[slot] = entry;
        self.tail = self.tail.wrapping_add(1);
        Ok(())
    }

    /// Peek at the next [`SqEntry`] at `head` without consuming it.
    #[inline]
    pub fn peek(&self) -> Option<&SqEntry> {
        if self.is_empty() {
            None
        } else {
            let slot = (self.head & self.mask) as usize;
            Some(&self.entries[slot])
        }
    }

    /// Pop the next [`SqEntry`] from `head`.
    pub fn pop(&mut self) -> Option<SqEntry> {
        if self.is_empty() {
            return None;
        }
        let slot = (self.head & self.mask) as usize;
        let entry = self.entries[slot];
        self.head = self.head.wrapping_add(1);
        Some(entry)
    }

    #[inline]
    fn set_flag(&mut self, flag: SqRingFlags) {
        self.flags.insert(flag);
    }

    #[inline]
    fn clear_flag(&mut self, flag: SqRingFlags) {
        self.flags.remove(flag);
    }
}

/// Power-of-two bounded Completion Queue ring buffer (`1..=MAX_CQ_ENTRIES`).
#[derive(Debug, Clone)]
pub struct CqRing {
    entries: [CqEntry; MAX_CQ_ENTRIES],
    capacity: u32,
    mask: u32,
    head: u32,
    tail: u32,
}

impl CqRing {
    /// Create a new [`CqRing`] with the given power-of-two `capacity`.
    pub fn new(capacity: usize) -> Result<Self, RingError> {
        Self::with_initial_cursor(capacity, 0)
    }

    /// Create a new [`CqRing`] starting with both `head` and `tail` initialized
    /// to `initial_cursor`.
    pub fn with_initial_cursor(capacity: usize, initial_cursor: u32) -> Result<Self, RingError> {
        if capacity == 0 || capacity > MAX_CQ_ENTRIES || !capacity.is_power_of_two() {
            return Err(RingError::InvalidCapacity {
                requested: capacity,
                max: MAX_CQ_ENTRIES,
            });
        }
        let cap_u32 = capacity as u32;
        Ok(Self {
            entries: [CqEntry::EMPTY; MAX_CQ_ENTRIES],
            capacity: cap_u32,
            mask: cap_u32 - 1,
            head: initial_cursor,
            tail: initial_cursor,
        })
    }

    /// Configured ring capacity.
    #[inline]
    pub const fn capacity(&self) -> usize {
        self.capacity as usize
    }

    /// Current monotonic consumer cursor.
    #[inline]
    pub const fn head(&self) -> u32 {
        self.head
    }

    /// Current monotonic producer cursor.
    #[inline]
    pub const fn tail(&self) -> u32 {
        self.tail
    }

    /// Number of ready completion entries (`tail.wrapping_sub(head)`).
    #[inline]
    pub const fn len(&self) -> usize {
        self.tail.wrapping_sub(self.head) as usize
    }

    /// Number of available free slots.
    #[inline]
    pub const fn free_slots(&self) -> usize {
        (self.capacity as usize).saturating_sub(self.len())
    }

    /// Returns `true` when no completions are queued.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.head == self.tail
    }

    /// Returns `true` when the ring is at capacity.
    #[inline]
    pub const fn is_full(&self) -> bool {
        self.tail.wrapping_sub(self.head) >= self.capacity
    }

    /// Push a [`CqEntry`] onto the tail of the ring.
    pub fn push(&mut self, entry: CqEntry) -> Result<(), RingError> {
        if self.is_full() {
            return Err(RingError::CqFull);
        }
        let slot = (self.tail & self.mask) as usize;
        self.entries[slot] = entry;
        self.tail = self.tail.wrapping_add(1);
        Ok(())
    }

    /// Pop the next [`CqEntry`] from `head`.
    pub fn pop(&mut self) -> Option<CqEntry> {
        if self.is_empty() {
            return None;
        }
        let slot = (self.head & self.mask) as usize;
        let entry = self.entries[slot];
        self.head = self.head.wrapping_add(1);
        Some(entry)
    }
}

/// Descriptor for a single registered zero-copy fixed buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RegisteredBuf {
    /// Base address / memory handle of the pinned buffer (must be non-zero).
    pub base_addr: u64,
    /// Total byte length of the pinned buffer (must be non-zero).
    pub len: u32,
    /// Capability epoch at which this buffer was registered.
    pub cap_epoch: u64,
    /// Whether IPC operations may read from this buffer (`WriteFixed`, `Call`, etc.).
    pub readable: bool,
    /// Whether IPC operations may write into this buffer (`ReadFixed`).
    pub writable: bool,
}

/// Bounded table of up to `MAX_REGISTERED_BUFS` (64) zero-copy fixed buffers
/// with bounds, permission, and capability-epoch validation.
#[derive(Debug, Clone)]
pub struct RegisteredBufTable {
    slots: [Option<RegisteredBuf>; MAX_REGISTERED_BUFS],
    active_epoch: u64,
    registered_count: usize,
}

impl Default for RegisteredBufTable {
    fn default() -> Self {
        Self::new()
    }
}

impl RegisteredBufTable {
    /// Create an empty table starting at capability epoch `1`.
    pub const fn new() -> Self {
        Self {
            slots: [None; MAX_REGISTERED_BUFS],
            active_epoch: 1,
            registered_count: 0,
        }
    }

    /// Current active capability epoch.
    #[inline]
    pub const fn active_epoch(&self) -> u64 {
        self.active_epoch
    }

    /// Number of currently occupied slots.
    #[inline]
    pub const fn registered_count(&self) -> usize {
        self.registered_count
    }

    /// Advance the active capability epoch, invalidating all buffers registered
    /// under prior epochs until re-registered.
    pub fn advance_epoch(&mut self) -> u64 {
        self.active_epoch = self.active_epoch.saturating_add(1);
        self.active_epoch
    }

    /// Register or replace a fixed buffer at `index` under the current active
    /// capability epoch.
    pub fn register(
        &mut self,
        index: u16,
        base_addr: u64,
        len: u32,
        readable: bool,
        writable: bool,
    ) -> Result<RegisteredBuf, RingError> {
        let idx = index as usize;
        if idx >= MAX_REGISTERED_BUFS {
            return Err(RingError::InvalidBufIndex {
                index,
                max: MAX_REGISTERED_BUFS,
            });
        }
        if base_addr == 0 || len == 0 {
            return Err(RingError::InvalidBufDescriptor { base_addr, len });
        }
        let buf = RegisteredBuf {
            base_addr,
            len,
            cap_epoch: self.active_epoch,
            readable,
            writable,
        };
        if self.slots[idx].is_none() {
            self.registered_count += 1;
        }
        self.slots[idx] = Some(buf);
        Ok(buf)
    }

    /// Unregister the buffer at `index`.
    pub fn unregister(&mut self, index: u16) -> Result<(), RingError> {
        let idx = index as usize;
        if idx >= MAX_REGISTERED_BUFS {
            return Err(RingError::InvalidBufIndex {
                index,
                max: MAX_REGISTERED_BUFS,
            });
        }
        if self.slots[idx].take().is_some() {
            self.registered_count = self.registered_count.saturating_sub(1);
            Ok(())
        } else {
            Err(RingError::BufNotRegistered { index })
        }
    }

    /// Look up a registered buffer descriptor without mutating it.
    pub fn get(&self, index: u16) -> Option<RegisteredBuf> {
        let idx = index as usize;
        if idx >= MAX_REGISTERED_BUFS {
            None
        } else {
            self.slots[idx]
        }
    }

    /// Validate a zero-copy buffer access for bounds, permissions, and
    /// capability-epoch freshness.
    pub fn validate(
        &self,
        index: u16,
        offset: u32,
        len: u32,
        need_read: bool,
        need_write: bool,
        expected_cap_epoch: u64,
    ) -> Result<RegisteredBuf, RingError> {
        let idx = index as usize;
        if idx >= MAX_REGISTERED_BUFS {
            return Err(RingError::InvalidBufIndex {
                index,
                max: MAX_REGISTERED_BUFS,
            });
        }
        let buf = self.slots[idx].ok_or(RingError::BufNotRegistered { index })?;

        // Buffer must match the table's current active capability epoch.
        if buf.cap_epoch != self.active_epoch {
            return Err(RingError::BufEpochMismatch {
                index,
                expected_epoch: self.active_epoch,
                actual_epoch: buf.cap_epoch,
            });
        }

        // If the SQE pinned a specific capability epoch, it must also match.
        if expected_cap_epoch != 0 && expected_cap_epoch != buf.cap_epoch {
            return Err(RingError::BufEpochMismatch {
                index,
                expected_epoch: expected_cap_epoch,
                actual_epoch: buf.cap_epoch,
            });
        }

        if (need_read && !buf.readable) || (need_write && !buf.writable) {
            return Err(RingError::BufPermissionDenied { index });
        }

        // Overflow-safe bounds check: offset + len <= buf.len.
        let end = offset.checked_add(len).ok_or(RingError::BufOutOfBounds {
            index,
            offset,
            len,
            buf_len: buf.len,
        })?;
        if end > buf.len {
            return Err(RingError::BufOutOfBounds {
                index,
                offset,
                len,
                buf_len: buf.len,
            });
        }

        Ok(buf)
    }
}

/// Bounded FIFO backlog for CQ overflow entries so completions are never
/// silently dropped when the CQ ring is full.
#[derive(Debug, Clone)]
struct OverflowBacklog {
    entries: [CqEntry; MAX_CQ_OVERFLOW_BACKLOG],
    head: usize,
    tail: usize,
    len: usize,
}

impl OverflowBacklog {
    const fn new() -> Self {
        Self {
            entries: [CqEntry::EMPTY; MAX_CQ_OVERFLOW_BACKLOG],
            head: 0,
            tail: 0,
            len: 0,
        }
    }

    #[inline]
    const fn len(&self) -> usize {
        self.len
    }

    #[inline]
    const fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    const fn is_full(&self) -> bool {
        self.len >= MAX_CQ_OVERFLOW_BACKLOG
    }

    fn push(&mut self, entry: CqEntry) -> bool {
        if self.is_full() {
            return false;
        }
        self.entries[self.tail] = entry;
        self.tail = (self.tail + 1) % MAX_CQ_OVERFLOW_BACKLOG;
        self.len += 1;
        true
    }

    fn pop(&mut self) -> Option<CqEntry> {
        if self.is_empty() {
            return None;
        }
        let entry = self.entries[self.head];
        self.head = (self.head + 1) % MAX_CQ_OVERFLOW_BACKLOG;
        self.len -= 1;
        Some(entry)
    }
}

/// Tracked in-flight asynchronous operation for `DRAIN` barrier enforcement.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct InFlightOp {
    user_data: u64,
    is_drain: bool,
    cq_flags: CqFlags,
}

/// Telemetry counters exposed by [`IoUringIpcEngine`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct RingTelemetry {
    /// Total SQEs accepted via `submit_batch`.
    pub sq_submitted: u64,
    /// Total CQEs produced (including cancelled/error completions).
    pub cq_completed: u64,
    /// Number of completions that hit a full CQ ring and entered overflow.
    pub cq_overflow_count: u64,
    /// Number of times SQ draining paused due to CQ + overflow saturation.
    pub sq_backpressure_stalls: u64,
    /// Number of `IO_LINK` subsequent SQEs fail-fast cancelled.
    pub linked_cancellations: u64,
    /// Number of `DRAIN` barriers executed.
    pub drain_barriers_executed: u64,
    /// Number of times `NEEDS_WAKEUP` triggered an auto-wakeup from `IdleSleep`.
    pub sqpoll_wakeups: u64,
    /// Number of batches submitted while `ActivePolling` (zero-syscall path).
    pub zero_syscall_batches: u64,
}

/// `io_uring`-class batched async IPC ring buffer engine.
#[derive(Debug, Clone)]
pub struct IoUringIpcEngine {
    sq: SqRing,
    cq: CqRing,
    buf_table: RegisteredBufTable,
    overflow_backlog: OverflowBacklog,
    sqpoll_state: SqPollState,
    idle_timeout_us: u64,
    last_activity_us: u64,
    last_clock_us: u64,
    in_link_chain: bool,
    link_chain_aborted: bool,
    in_flight: [Option<InFlightOp>; MAX_IN_FLIGHT],
    in_flight_count: usize,
    drain_in_flight: bool,
    telemetry: RingTelemetry,
}

impl IoUringIpcEngine {
    /// Create a new [`IoUringIpcEngine`] with power-of-two SQ and CQ capacities
    /// and an SQPoll idle timeout in microseconds.
    pub fn new(
        sq_capacity: usize,
        cq_capacity: usize,
        idle_timeout_us: u64,
    ) -> Result<Self, RingError> {
        Self::with_initial_cursors(sq_capacity, cq_capacity, idle_timeout_us, 0, 0)
    }

    /// Create a new [`IoUringIpcEngine`] with explicit initial `u32` cursors
    /// for SQ and CQ rings.
    pub fn with_initial_cursors(
        sq_capacity: usize,
        cq_capacity: usize,
        idle_timeout_us: u64,
        sq_cursor: u32,
        cq_cursor: u32,
    ) -> Result<Self, RingError> {
        let sq = SqRing::with_initial_cursor(sq_capacity, sq_cursor)?;
        let cq = CqRing::with_initial_cursor(cq_capacity, cq_cursor)?;
        Ok(Self {
            sq,
            cq,
            buf_table: RegisteredBufTable::new(),
            overflow_backlog: OverflowBacklog::new(),
            sqpoll_state: SqPollState::ActivePolling,
            idle_timeout_us,
            last_activity_us: 0,
            last_clock_us: 0,
            in_link_chain: false,
            link_chain_aborted: false,
            in_flight: [None; MAX_IN_FLIGHT],
            in_flight_count: 0,
            drain_in_flight: false,
            telemetry: RingTelemetry::default(),
        })
    }

    /// Read-only access to the Submission Queue ring.
    #[inline]
    pub const fn sq(&self) -> &SqRing {
        &self.sq
    }

    /// Read-only access to the Completion Queue ring.
    #[inline]
    pub const fn cq(&self) -> &CqRing {
        &self.cq
    }

    /// Read-only access to the registered fixed-buffer table.
    #[inline]
    pub const fn buf_table(&self) -> &RegisteredBufTable {
        &self.buf_table
    }

    /// Mutable access to the registered fixed-buffer table.
    #[inline]
    pub fn buf_table_mut(&mut self) -> &mut RegisteredBufTable {
        &mut self.buf_table
    }

    /// Current SQPoll state (`ActivePolling` or `IdleSleep`).
    #[inline]
    pub const fn sqpoll_state(&self) -> SqPollState {
        self.sqpoll_state
    }

    /// Returns `true` if `SqRingFlags::NEEDS_WAKEUP` is currently set.
    #[inline]
    pub const fn needs_wakeup(&self) -> bool {
        self.sq.flags().contains(SqRingFlags::NEEDS_WAKEUP)
    }

    /// Total number of completions that overflowed the CQ ring.
    #[inline]
    pub const fn cq_overflow_count(&self) -> u64 {
        self.telemetry.cq_overflow_count
    }

    /// Number of completions currently waiting in the overflow backlog.
    #[inline]
    pub const fn overflow_backlog_len(&self) -> usize {
        self.overflow_backlog.len()
    }

    /// Number of currently in-flight asynchronous operations.
    #[inline]
    pub const fn in_flight_count(&self) -> usize {
        self.in_flight_count
    }

    /// Snapshot of engine telemetry counters.
    #[inline]
    pub const fn telemetry(&self) -> RingTelemetry {
        self.telemetry
    }

    /// Atomically submit a batch of [`SqEntry`] items into the Submission Queue.
    ///
    /// - If the SQ lacks capacity for the entire batch, returns
    ///   `Err(RingError::SqFull { .. })` without inserting any partial entries.
    /// - If SQPoll is in [`SqPollState::IdleSleep`] with
    ///   [`SqRingFlags::NEEDS_WAKEUP`] set, automatically wakes SQPoll back to
    ///   [`SqPollState::ActivePolling`] and clears `NEEDS_WAKEUP`.
    /// - Otherwise records a zero-syscall fast-path batch submission.
    pub fn submit_batch(&mut self, entries: &[SqEntry]) -> Result<usize, RingError> {
        if entries.is_empty() {
            return Ok(0);
        }
        let available = self.sq.free_slots();
        if entries.len() > available {
            return Err(RingError::SqFull {
                available,
                requested: entries.len(),
            });
        }

        for &entry in entries {
            self.sq.push(entry)?;
        }

        self.telemetry.sq_submitted = self
            .telemetry
            .sq_submitted
            .saturating_add(entries.len() as u64);
        self.last_activity_us = self.last_clock_us;

        if self.sq.flags().contains(SqRingFlags::NEEDS_WAKEUP)
            || self.sqpoll_state == SqPollState::IdleSleep
        {
            self.sq.clear_flag(SqRingFlags::NEEDS_WAKEUP);
            self.sqpoll_state = SqPollState::ActivePolling;
            self.telemetry.sqpoll_wakeups = self.telemetry.sqpoll_wakeups.saturating_add(1);
        } else {
            self.telemetry.zero_syscall_batches =
                self.telemetry.zero_syscall_batches.saturating_add(1);
        }

        Ok(entries.len())
    }

    /// Advance the SQPoll monotonic clock to `now_us` (microseconds).
    ///
    /// If `ActivePolling` and the SQ has been idle (empty, no in-flight ops)
    /// for at least `idle_timeout_us`, transitions to [`SqPollState::IdleSleep`]
    /// and sets [`SqRingFlags::NEEDS_WAKEUP`].
    pub fn tick_sqpoll(&mut self, now_us: u64) -> Result<SqPollState, RingError> {
        if now_us < self.last_clock_us {
            return Err(RingError::NonMonotonicClock {
                prev_us: self.last_clock_us,
                now_us,
            });
        }
        self.last_clock_us = now_us;

        if self.sqpoll_state == SqPollState::ActivePolling {
            if !self.sq.is_empty() || self.in_flight_count > 0 {
                self.last_activity_us = now_us;
            } else if now_us.saturating_sub(self.last_activity_us) >= self.idle_timeout_us {
                self.sqpoll_state = SqPollState::IdleSleep;
                self.sq.set_flag(SqRingFlags::NEEDS_WAKEUP);
            }
        }

        Ok(self.sqpoll_state)
    }

    /// Process queued SQEs synchronously using the built-in IPC validator and
    /// loopback transfer handler. Returns the number of SQEs processed.
    pub fn process_sq(&mut self) -> usize {
        self.process_sq_with(|entry| Ok(entry.len))
    }

    /// Process queued SQEs synchronously using a caller-supplied endpoint
    /// execution closure `handler`.
    ///
    /// Enforces:
    /// - `DRAIN` ordering barrier (pauses if any prior async op is in-flight).
    /// - `IO_LINK` fail-fast cancellation on error.
    /// - Registered fixed-buffer bounds, permission, and capability-epoch checks.
    /// - Lossless CQ overflow spillover and backpressure when both CQ and
    ///   overflow backlog are full.
    pub fn process_sq_with<F>(&mut self, mut handler: F) -> usize
    where
        F: FnMut(&SqEntry) -> Result<u32, CqStatus>,
    {
        let mut processed = 0usize;

        while let Some(&peeked) = self.sq.peek() {
            // Backpressure: do not consume SQE if neither CQ nor overflow backlog can accept a CQE.
            if !self.can_emit_cqe() {
                self.telemetry.sq_backpressure_stalls =
                    self.telemetry.sq_backpressure_stalls.saturating_add(1);
                break;
            }

            // DRAIN barrier: wait for all prior in-flight ops to finish, and
            // hold any subsequent op while a DRAIN op itself is in-flight.
            let is_drain = peeked.flags.contains(SqFlags::DRAIN);
            if self.drain_in_flight || (is_drain && self.in_flight_count > 0) {
                break;
            }

            let entry = match self.sq.pop() {
                Some(e) => e,
                None => break,
            };

            let is_linked_out = entry.flags.contains(SqFlags::IO_LINK);
            let part_of_chain = self.in_link_chain || is_linked_out;
            let mut cq_flags = CqFlags::NONE;
            if part_of_chain {
                cq_flags = cq_flags.union(CqFlags::LINKED_CHAIN);
            }
            if is_drain {
                cq_flags = cq_flags.union(CqFlags::DRAIN_BARRIER);
                self.telemetry.drain_barriers_executed =
                    self.telemetry.drain_barriers_executed.saturating_add(1);
            }

            let cqe = if self.link_chain_aborted {
                self.telemetry.linked_cancellations =
                    self.telemetry.linked_cancellations.saturating_add(1);
                CqEntry {
                    user_data: entry.user_data,
                    status: CqStatus::Cancelled,
                    bytes_transferred: 0,
                    flags: cq_flags,
                }
            } else {
                match self.validate_entry(&entry) {
                    Ok(used_fixed) => {
                        if used_fixed {
                            cq_flags = cq_flags.union(CqFlags::FIXED_BUF_USED);
                        }
                        match handler(&entry) {
                            Ok(bytes) => CqEntry {
                                user_data: entry.user_data,
                                status: CqStatus::Ok,
                                bytes_transferred: bytes,
                                flags: cq_flags,
                            },
                            Err(status) => CqEntry {
                                user_data: entry.user_data,
                                status,
                                bytes_transferred: 0,
                                flags: cq_flags,
                            },
                        }
                    }
                    Err(status) => CqEntry {
                        user_data: entry.user_data,
                        status,
                        bytes_transferred: 0,
                        flags: cq_flags,
                    },
                }
            };

            // Update IO_LINK chain state for the next SQE.
            if is_linked_out {
                self.in_link_chain = true;
                if cqe.status != CqStatus::Ok {
                    self.link_chain_aborted = true;
                }
            } else {
                self.in_link_chain = false;
                self.link_chain_aborted = false;
            }

            self.emit_cqe(cqe);
            processed += 1;
        }

        if processed > 0 {
            self.last_activity_us = self.last_clock_us;
        }
        processed
    }

    /// Dispatch queued SQEs into the asynchronous in-flight table without
    /// immediately completing valid operations, enforcing `DRAIN` ordering
    /// barriers.
    ///
    /// Invalid SQEs (or fail-fast cancelled `IO_LINK` SQEs) still complete
    /// immediately with their error/cancelled status. Returns the number of
    /// SQEs dispatched into the in-flight table.
    pub fn dispatch_sq_async(&mut self) -> usize {
        let mut dispatched = 0usize;

        while let Some(&peeked) = self.sq.peek() {
            if self.in_flight_count >= MAX_IN_FLIGHT {
                break;
            }
            let is_drain = peeked.flags.contains(SqFlags::DRAIN);
            // A DRAIN SQE cannot begin until all prior in-flight ops finish.
            // While a DRAIN SQE is in-flight, no subsequent SQE may start.
            if self.drain_in_flight || (is_drain && self.in_flight_count > 0) {
                break;
            }

            // Ensure we can emit a CQE if validation fails immediately.
            if !self.can_emit_cqe() {
                self.telemetry.sq_backpressure_stalls =
                    self.telemetry.sq_backpressure_stalls.saturating_add(1);
                break;
            }

            let entry = match self.sq.pop() {
                Some(e) => e,
                None => break,
            };

            let is_linked_out = entry.flags.contains(SqFlags::IO_LINK);
            let part_of_chain = self.in_link_chain || is_linked_out;
            let mut cq_flags = CqFlags::NONE;
            if part_of_chain {
                cq_flags = cq_flags.union(CqFlags::LINKED_CHAIN);
            }
            if is_drain {
                cq_flags = cq_flags.union(CqFlags::DRAIN_BARRIER);
            }

            if self.link_chain_aborted {
                self.telemetry.linked_cancellations =
                    self.telemetry.linked_cancellations.saturating_add(1);
                self.emit_cqe(CqEntry {
                    user_data: entry.user_data,
                    status: CqStatus::Cancelled,
                    bytes_transferred: 0,
                    flags: cq_flags,
                });
                if !is_linked_out {
                    self.in_link_chain = false;
                    self.link_chain_aborted = false;
                }
                continue;
            }

            match self.validate_entry(&entry) {
                Ok(used_fixed) => {
                    if used_fixed {
                        cq_flags = cq_flags.union(CqFlags::FIXED_BUF_USED);
                    }
                    if is_drain {
                        self.drain_in_flight = true;
                        self.telemetry.drain_barriers_executed =
                            self.telemetry.drain_barriers_executed.saturating_add(1);
                    }
                    self.insert_in_flight(InFlightOp {
                        user_data: entry.user_data,
                        is_drain,
                        cq_flags,
                    });
                    if is_linked_out {
                        self.in_link_chain = true;
                    } else {
                        self.in_link_chain = false;
                        self.link_chain_aborted = false;
                    }
                    dispatched += 1;
                }
                Err(status) => {
                    self.emit_cqe(CqEntry {
                        user_data: entry.user_data,
                        status,
                        bytes_transferred: 0,
                        flags: cq_flags,
                    });
                    if is_linked_out {
                        self.in_link_chain = true;
                        self.link_chain_aborted = true;
                    } else {
                        self.in_link_chain = false;
                        self.link_chain_aborted = false;
                    }
                }
            }
        }

        if dispatched > 0 {
            self.last_activity_us = self.last_clock_us;
        }
        dispatched
    }

    /// Complete an in-flight asynchronous operation identified by `user_data`.
    pub fn complete_in_flight(
        &mut self,
        user_data: u64,
        status: CqStatus,
        bytes_transferred: u32,
    ) -> Result<(), RingError> {
        let mut found_idx = None;
        for (i, slot) in self.in_flight.iter().enumerate() {
            if let Some(op) = slot {
                if op.user_data == user_data {
                    found_idx = Some(i);
                    break;
                }
            }
        }
        let idx = found_idx.ok_or(RingError::InFlightNotFound { user_data })?;
        if !self.can_emit_cqe() {
            return Err(RingError::CqFull);
        }
        let op = match self.in_flight[idx].take() {
            Some(op) => op,
            None => return Err(RingError::InFlightNotFound { user_data }),
        };
        self.in_flight_count = self.in_flight_count.saturating_sub(1);
        if op.is_drain {
            self.drain_in_flight = false;
        }
        let bytes = if status == CqStatus::Ok {
            bytes_transferred
        } else {
            0
        };
        self.emit_cqe(CqEntry {
            user_data: op.user_data,
            status,
            bytes_transferred: bytes,
            flags: op.cq_flags,
        });
        self.last_activity_us = self.last_clock_us;
        Ok(())
    }

    /// Poll up to `out.len()` completions from the Completion Queue (and flush
    /// any CQ overflow backlog entries in strict FIFO order).
    ///
    /// Returns the number of [`CqEntry`] items written into `out`.
    pub fn poll_completions(&mut self, out: &mut [CqEntry]) -> usize {
        let mut polled = 0usize;

        while polled < out.len() {
            if let Some(cqe) = self.cq.pop() {
                out[polled] = cqe;
                polled += 1;
                self.flush_overflow_into_cq();
            } else if let Some(ov) = self.overflow_backlog.pop() {
                out[polled] = ov;
                polled += 1;
            } else {
                break;
            }
        }

        if self.overflow_backlog.is_empty() {
            self.sq.clear_flag(SqRingFlags::CQ_OVERFLOW);
        }

        polled
    }

    #[inline]
    fn can_emit_cqe(&self) -> bool {
        !self.cq.is_full() || !self.overflow_backlog.is_full()
    }

    fn emit_cqe(&mut self, cqe: CqEntry) {
        self.telemetry.cq_completed = self.telemetry.cq_completed.saturating_add(1);
        if self.cq.push(cqe).is_err() {
            // CQ is full: account overflow and spill without dropping.
            self.telemetry.cq_overflow_count = self.telemetry.cq_overflow_count.saturating_add(1);
            self.sq.set_flag(SqRingFlags::CQ_OVERFLOW);
            let mut overflow_cqe = cqe;
            overflow_cqe.flags = overflow_cqe.flags.union(CqFlags::FROM_OVERFLOW_BACKLOG);
            let pushed = self.overflow_backlog.push(overflow_cqe);
            debug_assert!(pushed, "can_emit_cqe() must be checked before emit_cqe()");
        }
    }

    fn flush_overflow_into_cq(&mut self) {
        while !self.cq.is_full() {
            match self.overflow_backlog.pop() {
                Some(ov) => {
                    let _ = self.cq.push(ov);
                }
                None => break,
            }
        }
    }

    fn insert_in_flight(&mut self, op: InFlightOp) {
        for slot in self.in_flight.iter_mut() {
            if slot.is_none() {
                *slot = Some(op);
                self.in_flight_count += 1;
                return;
            }
        }
    }

    fn validate_entry(&self, entry: &SqEntry) -> Result<bool, CqStatus> {
        if entry.endpoint_id == 0 {
            return Err(CqStatus::InvalidEndpoint);
        }

        if entry.uses_fixed_buf() {
            let (need_read, need_write) = match entry.op {
                SqOp::ReadFixed => (false, true),
                SqOp::WriteFixed => (true, false),
                SqOp::Call | SqOp::Notify | SqOp::Splice => (true, false),
            };
            self.buf_table
                .validate(
                    entry.buf_index,
                    entry.offset,
                    entry.len,
                    need_read,
                    need_write,
                    entry.cap_epoch,
                )
                .map_err(|err| match err {
                    RingError::InvalidBufIndex { .. } | RingError::BufNotRegistered { .. } => {
                        CqStatus::BufNotRegistered
                    }
                    RingError::BufOutOfBounds { .. } => CqStatus::BufOutOfBounds,
                    RingError::BufEpochMismatch { .. } => CqStatus::BufEpochMismatch,
                    RingError::BufPermissionDenied { .. } => CqStatus::BufPermissionDenied,
                    _ => CqStatus::IoError,
                })?;
            Ok(true)
        } else {
            Ok(false)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_batch_submit_and_poll_completions_fifo() {
        let mut engine = IoUringIpcEngine::new(64, 128, DEFAULT_SQPOLL_IDLE_TIMEOUT_US)
            .expect("valid power-of-two ring capacities");
        engine
            .buf_table_mut()
            .register(0, 0x1000_0000, 4096, true, true)
            .expect("register rw fixed buffer");

        let batch = [
            SqEntry::new(101, 1, SqOp::Call, 0, 0, 64, SqFlags::NONE),
            SqEntry::new(102, 2, SqOp::Notify, 0, 0, 16, SqFlags::NONE),
            SqEntry::new(103, 3, SqOp::ReadFixed, 0, 0, 512, SqFlags::FIXED_BUF),
            SqEntry::new(104, 4, SqOp::WriteFixed, 0, 512, 256, SqFlags::FIXED_BUF),
            SqEntry::new(105, 5, SqOp::Splice, 0, 0, 1024, SqFlags::NONE),
        ];

        assert_eq!(engine.submit_batch(&batch), Ok(5));
        assert_eq!(engine.sq().len(), 5);
        assert_eq!(engine.process_sq(), 5);
        assert!(engine.sq().is_empty());
        assert_eq!(engine.cq().len(), 5);

        let mut out = [CqEntry::EMPTY; 8];
        let n = engine.poll_completions(&mut out);
        assert_eq!(n, 5);
        assert_eq!(out[0].user_data, 101);
        assert_eq!(out[0].status, CqStatus::Ok);
        assert_eq!(out[0].bytes_transferred, 64);

        assert_eq!(out[1].user_data, 102);
        assert_eq!(out[1].bytes_transferred, 16);

        assert_eq!(out[2].user_data, 103);
        assert_eq!(out[2].bytes_transferred, 512);
        assert!(out[2].flags.contains(CqFlags::FIXED_BUF_USED));

        assert_eq!(out[3].user_data, 104);
        assert_eq!(out[3].bytes_transferred, 256);
        assert!(out[3].flags.contains(CqFlags::FIXED_BUF_USED));

        assert_eq!(out[4].user_data, 105);
        assert_eq!(out[4].bytes_transferred, 1024);
    }

    #[test]
    fn test_ring_capacity_validation_power_of_two_and_bounds() {
        // Max allowed bounds succeed.
        let max_engine = IoUringIpcEngine::new(MAX_SQ_ENTRIES, MAX_CQ_ENTRIES, 500)
            .expect("max capacities 1024/2048 must succeed");
        assert_eq!(max_engine.sq().capacity(), 1024);
        assert_eq!(max_engine.cq().capacity(), 2048);

        // Zero, non-power-of-two, and over-max are rejected.
        assert_eq!(
            IoUringIpcEngine::new(0, 16, 500).unwrap_err(),
            RingError::InvalidCapacity {
                requested: 0,
                max: MAX_SQ_ENTRIES
            }
        );
        assert_eq!(
            IoUringIpcEngine::new(12, 16, 500).unwrap_err(),
            RingError::InvalidCapacity {
                requested: 12,
                max: MAX_SQ_ENTRIES
            }
        );
        assert_eq!(
            IoUringIpcEngine::new(2048, 16, 500).unwrap_err(),
            RingError::InvalidCapacity {
                requested: 2048,
                max: MAX_SQ_ENTRIES
            }
        );
        assert_eq!(
            IoUringIpcEngine::new(16, 4096, 500).unwrap_err(),
            RingError::InvalidCapacity {
                requested: 4096,
                max: MAX_CQ_ENTRIES
            }
        );
    }

    #[test]
    fn test_sq_and_cq_wrap_around_across_u32_max() {
        let start = u32::MAX - 2;
        let mut engine = IoUringIpcEngine::with_initial_cursors(8, 8, 1_000, start, start)
            .expect("valid cursors near u32::MAX");

        let batch1 = [
            SqEntry::new(1, 10, SqOp::Call, 0, 0, 32, SqFlags::NONE),
            SqEntry::new(2, 10, SqOp::Call, 0, 0, 64, SqFlags::NONE),
            SqEntry::new(3, 10, SqOp::Call, 0, 0, 96, SqFlags::NONE),
            SqEntry::new(4, 10, SqOp::Call, 0, 0, 128, SqFlags::NONE),
            SqEntry::new(5, 10, SqOp::Call, 0, 0, 160, SqFlags::NONE),
        ];

        assert_eq!(engine.submit_batch(&batch1), Ok(5));
        // tail wrapped from u32::MAX - 2 across u32::MAX to 2.
        assert_eq!(engine.sq().head(), u32::MAX - 2);
        assert_eq!(engine.sq().tail(), 2);
        assert_eq!(engine.sq().len(), 5);
        assert_eq!(engine.sq().free_slots(), 3);

        assert_eq!(engine.process_sq(), 5);
        assert_eq!(engine.sq().head(), 2);
        assert_eq!(engine.sq().tail(), 2);
        assert!(engine.sq().is_empty());

        assert_eq!(engine.cq().head(), u32::MAX - 2);
        assert_eq!(engine.cq().tail(), 2);
        assert_eq!(engine.cq().len(), 5);

        let mut out = [CqEntry::EMPTY; 8];
        let n = engine.poll_completions(&mut out);
        assert_eq!(n, 5);
        for i in 0..5 {
            assert_eq!(out[i].user_data, (i + 1) as u64);
            assert_eq!(out[i].status, CqStatus::Ok);
            assert_eq!(out[i].bytes_transferred, ((i + 1) * 32) as u32);
        }
        assert_eq!(engine.cq().head(), 2);
        assert!(engine.cq().is_empty());
    }

    #[test]
    fn test_io_link_chain_succeeds_when_all_ops_succeed() {
        let mut engine = IoUringIpcEngine::new(16, 32, 1_000).expect("valid ring");
        engine
            .buf_table_mut()
            .register(2, 0x2000_0000, 1024, true, false)
            .expect("register ro buffer");

        let batch = [
            SqEntry::new(10, 1, SqOp::Call, 0, 0, 32, SqFlags::IO_LINK),
            SqEntry::new(
                11,
                1,
                SqOp::WriteFixed,
                2,
                0,
                128,
                SqFlags::IO_LINK | SqFlags::FIXED_BUF,
            ),
            SqEntry::new(12, 1, SqOp::Notify, 0, 0, 8, SqFlags::NONE),
        ];

        assert_eq!(engine.submit_batch(&batch), Ok(3));
        assert_eq!(engine.process_sq(), 3);

        let mut out = [CqEntry::EMPTY; 4];
        assert_eq!(engine.poll_completions(&mut out), 3);
        for cqe in &out[..3] {
            assert_eq!(cqe.status, CqStatus::Ok);
            assert!(cqe.flags.contains(CqFlags::LINKED_CHAIN));
        }
        assert_eq!(engine.telemetry().linked_cancellations, 0);
    }

    #[test]
    fn test_io_link_chain_aborts_subsequent_ops_with_cancelled() {
        let mut engine = IoUringIpcEngine::new(16, 32, 1_000).expect("valid ring");

        // SQE 0 (invalid endpoint 0) -> IO_LINK -> SQE 1 -> IO_LINK -> SQE 2 (chain ends)
        // SQE 3 is independent and must still execute normally.
        let batch = [
            SqEntry::new(20, 0, SqOp::Call, 0, 0, 64, SqFlags::IO_LINK),
            SqEntry::new(21, 7, SqOp::Call, 0, 0, 64, SqFlags::IO_LINK),
            SqEntry::new(22, 7, SqOp::Notify, 0, 0, 64, SqFlags::NONE),
            SqEntry::new(23, 7, SqOp::Call, 0, 0, 128, SqFlags::NONE),
        ];

        assert_eq!(engine.submit_batch(&batch), Ok(4));
        assert_eq!(engine.process_sq(), 4);

        let mut out = [CqEntry::EMPTY; 4];
        assert_eq!(engine.poll_completions(&mut out), 4);

        assert_eq!(out[0].user_data, 20);
        assert_eq!(out[0].status, CqStatus::InvalidEndpoint);
        assert_eq!(out[0].bytes_transferred, 0);

        assert_eq!(out[1].user_data, 21);
        assert_eq!(out[1].status, CqStatus::Cancelled);
        assert_eq!(out[1].bytes_transferred, 0);
        assert!(out[1].flags.contains(CqFlags::LINKED_CHAIN));

        assert_eq!(out[2].user_data, 22);
        assert_eq!(out[2].status, CqStatus::Cancelled);
        assert_eq!(out[2].bytes_transferred, 0);
        assert!(out[2].flags.contains(CqFlags::LINKED_CHAIN));

        assert_eq!(out[3].user_data, 23);
        assert_eq!(out[3].status, CqStatus::Ok);
        assert_eq!(out[3].bytes_transferred, 128);
        assert!(!out[3].flags.contains(CqFlags::LINKED_CHAIN));
        assert_eq!(engine.telemetry().linked_cancellations, 2);
    }

    #[test]
    fn test_io_link_mid_chain_handler_error_preserves_prior_ok() {
        let mut engine = IoUringIpcEngine::new(16, 32, 1_000).expect("valid ring");

        let batch = [
            SqEntry::new(30, 1, SqOp::Call, 0, 0, 16, SqFlags::IO_LINK),
            SqEntry::new(31, 2, SqOp::Call, 0, 0, 32, SqFlags::IO_LINK),
            SqEntry::new(32, 3, SqOp::Splice, 0, 0, 64, SqFlags::IO_LINK),
            SqEntry::new(33, 4, SqOp::Notify, 0, 0, 8, SqFlags::NONE),
        ];

        assert_eq!(engine.submit_batch(&batch), Ok(4));
        let mut handler_calls = 0usize;
        let processed = engine.process_sq_with(|entry| {
            handler_calls += 1;
            if entry.user_data == 31 {
                Err(CqStatus::IoError)
            } else {
                Ok(entry.len)
            }
        });
        assert_eq!(processed, 4);
        // Handler must NOT be invoked for cancelled SQEs 32 and 33.
        assert_eq!(handler_calls, 2);

        let mut out = [CqEntry::EMPTY; 4];
        assert_eq!(engine.poll_completions(&mut out), 4);
        assert_eq!(out[0].status, CqStatus::Ok);
        assert_eq!(out[1].status, CqStatus::IoError);
        assert_eq!(out[2].status, CqStatus::Cancelled);
        assert_eq!(out[3].status, CqStatus::Cancelled);
    }

    #[test]
    fn test_drain_barrier_waits_for_all_prior_in_flight_ops() {
        let mut engine = IoUringIpcEngine::new(16, 32, 1_000).expect("valid ring");

        let batch = [
            SqEntry::new(40, 1, SqOp::Call, 0, 0, 64, SqFlags::NONE),
            SqEntry::new(41, 1, SqOp::Call, 0, 0, 64, SqFlags::NONE),
            SqEntry::new(42, 1, SqOp::Splice, 0, 0, 128, SqFlags::DRAIN),
            SqEntry::new(43, 1, SqOp::Notify, 0, 0, 16, SqFlags::NONE),
        ];

        assert_eq!(engine.submit_batch(&batch), Ok(4));

        // First async dispatch starts 40 and 41, then halts at DRAIN SQE 42.
        assert_eq!(engine.dispatch_sq_async(), 2);
        assert_eq!(engine.in_flight_count(), 2);
        assert_eq!(engine.sq().len(), 2);
        assert_eq!(engine.telemetry().drain_barriers_executed, 0);

        // Complete 40; 41 is still in-flight so DRAIN 42 must still wait.
        engine
            .complete_in_flight(40, CqStatus::Ok, 64)
            .expect("complete 40");
        assert_eq!(engine.dispatch_sq_async(), 0);
        assert_eq!(engine.in_flight_count(), 1);

        // Complete 41; now DRAIN 42 may dispatch, and 43 must wait until 42 completes.
        engine
            .complete_in_flight(41, CqStatus::Ok, 64)
            .expect("complete 41");
        assert_eq!(engine.dispatch_sq_async(), 1);
        assert_eq!(engine.in_flight_count(), 1);
        assert_eq!(engine.sq().len(), 1);
        assert_eq!(engine.telemetry().drain_barriers_executed, 1);

        // 43 still blocked while DRAIN 42 is in-flight.
        assert_eq!(engine.dispatch_sq_async(), 0);

        // Complete DRAIN 42; now 43 can dispatch and complete.
        engine
            .complete_in_flight(42, CqStatus::Ok, 128)
            .expect("complete 42");
        assert_eq!(engine.dispatch_sq_async(), 1);
        engine
            .complete_in_flight(43, CqStatus::Ok, 16)
            .expect("complete 43");

        let mut out = [CqEntry::EMPTY; 4];
        assert_eq!(engine.poll_completions(&mut out), 4);
        assert_eq!(out[2].user_data, 42);
        assert!(out[2].flags.contains(CqFlags::DRAIN_BARRIER));
        assert_eq!(out[3].user_data, 43);
        assert_eq!(out[3].status, CqStatus::Ok);
    }

    #[test]
    fn test_fixed_buffer_bounds_and_u32_overflow_rejection() {
        let mut engine = IoUringIpcEngine::new(16, 32, 1_000).expect("valid ring");
        engine
            .buf_table_mut()
            .register(5, 0x3000_0000, 4096, true, true)
            .expect("register 4KiB buffer");

        let batch = [
            // Exact end boundary: 4000 + 96 == 4096 -> Ok.
            SqEntry::new(50, 1, SqOp::ReadFixed, 5, 4000, 96, SqFlags::FIXED_BUF),
            // 1 byte past end: 4000 + 97 == 4097 -> BufOutOfBounds.
            SqEntry::new(51, 1, SqOp::ReadFixed, 5, 4000, 97, SqFlags::FIXED_BUF),
            // Arithmetic u32 overflow: u32::MAX + 16 -> BufOutOfBounds.
            SqEntry::new(52, 1, SqOp::WriteFixed, 5, u32::MAX, 16, SqFlags::FIXED_BUF),
        ];

        assert_eq!(engine.submit_batch(&batch), Ok(3));
        assert_eq!(engine.process_sq(), 3);

        let mut out = [CqEntry::EMPTY; 4];
        assert_eq!(engine.poll_completions(&mut out), 3);
        assert_eq!(out[0].status, CqStatus::Ok);
        assert_eq!(out[0].bytes_transferred, 96);
        assert_eq!(out[1].status, CqStatus::BufOutOfBounds);
        assert_eq!(out[1].bytes_transferred, 0);
        assert_eq!(out[2].status, CqStatus::BufOutOfBounds);
        assert_eq!(out[2].bytes_transferred, 0);
    }

    #[test]
    fn test_fixed_buffer_capability_epoch_validation_and_revocation() {
        let mut engine = IoUringIpcEngine::new(16, 32, 1_000).expect("valid ring");
        let buf = engine
            .buf_table_mut()
            .register(0, 0x4000_0000, 2048, true, true)
            .expect("register at epoch 1");
        assert_eq!(buf.cap_epoch, 1);

        // Epoch 1 access succeeds.
        let ok_entry =
            SqEntry::new(60, 1, SqOp::WriteFixed, 0, 0, 128, SqFlags::FIXED_BUF).with_cap_epoch(1);
        assert_eq!(engine.submit_batch(&[ok_entry]), Ok(1));
        assert_eq!(engine.process_sq(), 1);

        // Advance capability epoch to 2 -> old buffer registration is now revoked.
        assert_eq!(engine.buf_table_mut().advance_epoch(), 2);
        let revoked_entry = SqEntry::new(61, 1, SqOp::WriteFixed, 0, 0, 128, SqFlags::FIXED_BUF);
        assert_eq!(engine.submit_batch(&[revoked_entry]), Ok(1));
        assert_eq!(engine.process_sq(), 1);

        // Re-register slot 0 at epoch 2.
        let buf2 = engine
            .buf_table_mut()
            .register(0, 0x5000_0000, 2048, true, true)
            .expect("re-register at epoch 2");
        assert_eq!(buf2.cap_epoch, 2);

        // Stale SQE pinned to epoch 1 fails; SQE pinned to epoch 2 succeeds.
        let stale_sqe =
            SqEntry::new(62, 1, SqOp::WriteFixed, 0, 0, 64, SqFlags::FIXED_BUF).with_cap_epoch(1);
        let fresh_sqe =
            SqEntry::new(63, 1, SqOp::WriteFixed, 0, 0, 64, SqFlags::FIXED_BUF).with_cap_epoch(2);
        assert_eq!(engine.submit_batch(&[stale_sqe, fresh_sqe]), Ok(2));
        assert_eq!(engine.process_sq(), 2);

        let mut out = [CqEntry::EMPTY; 4];
        assert_eq!(engine.poll_completions(&mut out), 4);
        assert_eq!(out[0].status, CqStatus::Ok);
        assert_eq!(out[1].status, CqStatus::BufEpochMismatch);
        assert_eq!(out[2].status, CqStatus::BufEpochMismatch);
        assert_eq!(out[3].status, CqStatus::Ok);
    }

    #[test]
    fn test_fixed_buffer_permissions_and_unregistered_slot() {
        let mut engine = IoUringIpcEngine::new(16, 32, 1_000).expect("valid ring");
        // Slot 0: read-only, Slot 1: write-only.
        engine
            .buf_table_mut()
            .register(0, 0x6000_0000, 1024, true, false)
            .expect("register ro");
        engine
            .buf_table_mut()
            .register(1, 0x6001_0000, 1024, false, true)
            .expect("register wo");

        // Reject out-of-range index on registration too.
        assert_eq!(
            engine
                .buf_table_mut()
                .register(MAX_REGISTERED_BUFS as u16, 0x7000_0000, 64, true, true)
                .unwrap_err(),
            RingError::InvalidBufIndex {
                index: MAX_REGISTERED_BUFS as u16,
                max: MAX_REGISTERED_BUFS
            }
        );

        let batch = [
            // ReadFixed writes into buffer -> denied on read-only slot 0.
            SqEntry::new(70, 1, SqOp::ReadFixed, 0, 0, 64, SqFlags::FIXED_BUF),
            // WriteFixed reads from buffer -> denied on write-only slot 1.
            SqEntry::new(71, 1, SqOp::WriteFixed, 1, 0, 64, SqFlags::FIXED_BUF),
            // Unregistered slot 9 -> BufNotRegistered.
            SqEntry::new(72, 1, SqOp::ReadFixed, 9, 0, 64, SqFlags::FIXED_BUF),
            // Out-of-range slot 64 -> BufNotRegistered.
            SqEntry::new(73, 1, SqOp::WriteFixed, 64, 0, 64, SqFlags::FIXED_BUF),
        ];

        assert_eq!(engine.submit_batch(&batch), Ok(4));
        assert_eq!(engine.process_sq(), 4);

        let mut out = [CqEntry::EMPTY; 4];
        assert_eq!(engine.poll_completions(&mut out), 4);
        assert_eq!(out[0].status, CqStatus::BufPermissionDenied);
        assert_eq!(out[1].status, CqStatus::BufPermissionDenied);
        assert_eq!(out[2].status, CqStatus::BufNotRegistered);
        assert_eq!(out[3].status, CqStatus::BufNotRegistered);
    }

    #[test]
    fn test_sqpoll_idle_sleep_and_auto_wakeup_on_needs_wakeup() {
        let mut engine = IoUringIpcEngine::new(16, 32, 500).expect("valid ring");
        assert_eq!(engine.sqpoll_state(), SqPollState::ActivePolling);
        assert!(!engine.needs_wakeup());

        // Zero-syscall fast-path submission while active.
        let sqe1 = SqEntry::new(80, 1, SqOp::Notify, 0, 0, 8, SqFlags::NONE);
        assert_eq!(engine.submit_batch(&[sqe1]), Ok(1));
        assert_eq!(engine.telemetry().zero_syscall_batches, 1);
        assert_eq!(engine.telemetry().sqpoll_wakeups, 0);
        assert_eq!(engine.process_sq(), 1);

        // Tick at 499 us: still ActivePolling.
        assert_eq!(engine.tick_sqpoll(499), Ok(SqPollState::ActivePolling));
        assert!(!engine.needs_wakeup());

        // Tick at 500 us: idle timeout reached -> IdleSleep + NEEDS_WAKEUP.
        assert_eq!(engine.tick_sqpoll(500), Ok(SqPollState::IdleSleep));
        assert!(engine.needs_wakeup());
        assert!(engine.sq().flags().contains(SqRingFlags::NEEDS_WAKEUP));

        // Next submission auto-wakes SQPoll and clears NEEDS_WAKEUP.
        let sqe2 = SqEntry::new(81, 1, SqOp::Call, 0, 0, 32, SqFlags::NONE);
        assert_eq!(engine.submit_batch(&[sqe2]), Ok(1));
        assert_eq!(engine.sqpoll_state(), SqPollState::ActivePolling);
        assert!(!engine.needs_wakeup());
        assert_eq!(engine.telemetry().sqpoll_wakeups, 1);
        assert_eq!(engine.telemetry().zero_syscall_batches, 1);
    }

    #[test]
    fn test_sqpoll_non_monotonic_clock_rejected() {
        let mut engine = IoUringIpcEngine::new(16, 32, 500).expect("valid ring");
        assert_eq!(engine.tick_sqpoll(200), Ok(SqPollState::ActivePolling));
        assert_eq!(
            engine.tick_sqpoll(199),
            Err(RingError::NonMonotonicClock {
                prev_us: 200,
                now_us: 199
            })
        );
        // State remains intact.
        assert_eq!(engine.sqpoll_state(), SqPollState::ActivePolling);
    }

    #[test]
    fn test_cq_overflow_accounting_without_silent_drops() {
        // Small CQ of capacity 4, larger SQ of capacity 16.
        let mut engine = IoUringIpcEngine::new(16, 4, 1_000).expect("valid ring");

        let mut batch = [SqEntry::EMPTY; 10];
        for (i, slot) in batch.iter_mut().enumerate() {
            *slot = SqEntry::new((i + 1) as u64, 1, SqOp::Call, 0, 0, 16, SqFlags::NONE);
        }

        assert_eq!(engine.submit_batch(&batch), Ok(10));
        assert_eq!(engine.process_sq(), 10);

        // First 4 sit in CQ; remaining 6 spilled into overflow backlog.
        assert_eq!(engine.cq().len(), 4);
        assert_eq!(engine.overflow_backlog_len(), 6);
        assert_eq!(engine.cq_overflow_count(), 6);
        assert!(engine.sq().flags().contains(SqRingFlags::CQ_OVERFLOW));

        // Poll 3 entries first: verifies incremental flush preserves FIFO order.
        let mut part1 = [CqEntry::EMPTY; 3];
        assert_eq!(engine.poll_completions(&mut part1), 3);
        assert_eq!(part1[0].user_data, 1);
        assert_eq!(part1[1].user_data, 2);
        assert_eq!(part1[2].user_data, 3);
        assert!(!part1[0].flags.contains(CqFlags::FROM_OVERFLOW_BACKLOG));

        // Poll remaining 7 entries: all 10 delivered with zero silent drops.
        let mut part2 = [CqEntry::EMPTY; 10];
        assert_eq!(engine.poll_completions(&mut part2), 7);
        for i in 0..7 {
            assert_eq!(part2[i].user_data, (i + 4) as u64);
            assert_eq!(part2[i].status, CqStatus::Ok);
        }
        // Entry #5 (part2[1]) came from overflow backlog.
        assert!(part2[1].flags.contains(CqFlags::FROM_OVERFLOW_BACKLOG));
        assert_eq!(engine.overflow_backlog_len(), 0);
        assert!(!engine.sq().flags().contains(SqRingFlags::CQ_OVERFLOW));
    }

    #[test]
    fn test_sq_backpressure_atomic_reject_and_cq_backlog_saturation() {
        // Test 1: Atomic SQ backpressure when batch exceeds free slots.
        let mut small_sq = IoUringIpcEngine::new(4, 8, 1_000).expect("valid ring");
        let three = [
            SqEntry::new(1, 1, SqOp::Notify, 0, 0, 8, SqFlags::NONE),
            SqEntry::new(2, 1, SqOp::Notify, 0, 0, 8, SqFlags::NONE),
            SqEntry::new(3, 1, SqOp::Notify, 0, 0, 8, SqFlags::NONE),
        ];
        assert_eq!(small_sq.submit_batch(&three), Ok(3));
        assert_eq!(
            small_sq.submit_batch(&three),
            Err(RingError::SqFull {
                available: 1,
                requested: 3
            })
        );
        // No partial insertion occurred.
        assert_eq!(small_sq.sq().len(), 3);

        // Test 2: CQ + overflow backlog saturation applies backpressure to SQ draining.
        // CQ=4 + overflow_backlog=256 = 260 total capacity before stall.
        let mut sat = IoUringIpcEngine::new(512, 4, 1_000).expect("valid ring");
        let total = 4 + MAX_CQ_OVERFLOW_BACKLOG + 10; // 270 SQEs
        for i in 0..total {
            let sqe = SqEntry::new((i + 1) as u64, 1, SqOp::Call, 0, 0, 4, SqFlags::NONE);
            assert_eq!(sat.submit_batch(&[sqe]), Ok(1));
        }

        // First process_sq fills CQ (4) + backlog (256) = 260, then stalls cleanly.
        let first_processed = sat.process_sq();
        assert_eq!(first_processed, 4 + MAX_CQ_OVERFLOW_BACKLOG);
        assert_eq!(sat.sq().len(), 10);
        assert_eq!(sat.telemetry().sq_backpressure_stalls, 1);

        // Drain 20 completions, then resume processing the remaining 10 SQEs.
        let mut buf = [CqEntry::EMPTY; 20];
        assert_eq!(sat.poll_completions(&mut buf), 20);
        assert_eq!(sat.process_sq(), 10);
        assert!(sat.sq().is_empty());

        // Drain the rest and verify every single completion arrived in order.
        let mut seen = 20usize;
        let mut next_expected = 21u64;
        loop {
            let n = sat.poll_completions(&mut buf);
            if n == 0 {
                break;
            }
            for cqe in &buf[..n] {
                assert_eq!(cqe.user_data, next_expected);
                assert_eq!(cqe.status, CqStatus::Ok);
                next_expected += 1;
            }
            seen += n;
        }
        assert_eq!(seen, total);
    }
}
