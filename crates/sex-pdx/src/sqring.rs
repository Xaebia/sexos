// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! SASOS Lock-Free Batched PDX Submission/Completion Ring (`sqring`).
//!
//! Exploits SexOS's non-POSIX Single Address Space (SASOS) + PKU + Capability model:
//! two protection domains (including untrusted programs -> trusted servers, and across
//! cores) communicate over a single capability-granted 4 KiB shared `memory_region`
//! page with zero kernel locks, zero copies, and adaptive `SYS_NOTIFY` (106) doorbell
//! suppression.
//!
//! # Security & Capability Invariants
//! 1. **Capability-Gated Placement:** The ring lives solely inside a kernel-validated
//!    `memory_region` capability mapped under a shared PKU key / protection view.
//! 2. **No Cross-Domain Raw Pointers:** Payloads travel either inline (3 x `u64` words)
//!    or as checked `(offset, len)` descriptors into a companion shared slab, validated
//!    with overflow-safe bounds arithmetic (`validate_slab`).
//! 3. **TOCTOU-Proof Single-Copy Read:** The server copies each `SqEntry` once via
//!    `read_volatile` onto its private stack before inspecting any field, preventing
//!    double-fetch races from untrusted clients.
//! 4. **Lost-Wakeup-Free Doorbell Suppression:** Producer and consumer synchronize via
//!    a SeqCst Dekker store-load barrier between the published ring cursor and the
//!    peer's `*_sleeping` flag. When the peer is awake, batches transfer with **zero
//!    syscalls**; when parked, one coalesced `SYS_NOTIFY` wakes an entire batch.
//! 5. **Instant Revocation & Restart Epoch:** Setting `epoch = 0` immediately closes
//!    the ring (`RingError::Closed`); incrementing `epoch` cleanly fences restarts.

use core::cell::UnsafeCell;
use core::sync::atomic::{fence, AtomicU32, AtomicU64, Ordering};

/// Magic tag `"SQCQ"` stored in the ring metadata header.
pub const MAGIC: u32 = 0x5351_4351;
/// Wire format version.
pub const VERSION: u32 = 1;
/// Default ring depth: 64 entries fit the entire bidirectional ring inside one 4 KiB page.
pub const DEFAULT_CAPACITY: usize = 64;

/// `SqEntry::flags`: `arg0` = byte offset into shared slab, `arg1` = byte length.
pub const FLAG_ZERO_COPY_SLAB: u16 = 1 << 0;
/// `SqEntry::flags`: server should drain preceding entries before this one.
pub const FLAG_DRAIN: u16 = 1 << 1;
/// `SqEntry::flags`: fire-and-forget request; server does not emit a `CqEntry`.
pub const FLAG_NO_REPLY: u16 = 1 << 2;

/// Status codes carried in `CqEntry::status`.
pub const STATUS_OK: u32 = 0;
pub const STATUS_BAD_BOUNDS: u32 = 1;
pub const STATUS_DENIED: u32 = 2;
pub const STATUS_CLOSED: u32 = 3;

/// Errors returned by ring operations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RingError {
    /// Submission or completion queue is temporarily full (backpressure).
    Full,
    /// Ring was revoked or its owning server restarted (`epoch == 0` or mismatch).
    Closed,
    /// Slab descriptor `(offset, len)` exceeded the ring's validated `slab_len`.
    InvalidSlabBounds,
    /// Ring header magic/version/capacity did not match.
    MalformedHeader,
}

/// One 32-byte submission queue entry (client -> server).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SqEntry {
    pub seq: u32,
    pub opcode: u16,
    pub flags: u16,
    pub arg0: u64,
    pub arg1: u64,
    pub arg2: u64,
}

impl SqEntry {
    pub const ZERO: Self = Self {
        seq: 0,
        opcode: 0,
        flags: 0,
        arg0: 0,
        arg1: 0,
        arg2: 0,
    };

    /// Creates an inline register-payload submission entry.
    #[inline]
    pub const fn inline(seq: u32, opcode: u16, arg0: u64, arg1: u64, arg2: u64) -> Self {
        Self { seq, opcode, flags: 0, arg0, arg1, arg2 }
    }

    /// Creates a zero-copy SASOS slab-backed submission entry (`arg0 = offset`, `arg1 = len`).
    #[inline]
    pub const fn with_slab(seq: u32, opcode: u16, offset: u64, len: u64, extra: u64) -> Self {
        Self {
            seq,
            opcode,
            flags: FLAG_ZERO_COPY_SLAB,
            arg0: offset,
            arg1: len,
            arg2: extra,
        }
    }

    /// Creates a one-way fire-and-forget submission entry (no CQE emitted).
    #[inline]
    pub const fn one_way(seq: u32, opcode: u16, arg0: u64, arg1: u64, arg2: u64) -> Self {
        Self { seq, opcode, flags: FLAG_NO_REPLY, arg0, arg1, arg2 }
    }

    /// Validates slab bounds against `slab_bytes` without overflow.
    /// Returns `Ok(Some((offset, len)))` if `FLAG_ZERO_COPY_SLAB` is set and in bounds,
    /// `Ok(None)` if inline-only, or `Err(RingError::InvalidSlabBounds)` on out-of-bounds.
    #[inline]
    pub const fn validate_slab(&self, slab_bytes: u64) -> Result<Option<(usize, usize)>, RingError> {
        if self.flags & FLAG_ZERO_COPY_SLAB == 0 {
            return Ok(None);
        }
        match self.arg0.checked_add(self.arg1) {
            Some(end) if end <= slab_bytes && self.arg0 <= usize::MAX as u64 && self.arg1 <= usize::MAX as u64 => {
                Ok(Some((self.arg0 as usize, self.arg1 as usize)))
            }
            _ => Err(RingError::InvalidSlabBounds),
        }
    }
}

/// One 16-byte completion queue entry (server -> client).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CqEntry {
    pub seq: u32,
    pub status: u32,
    pub value: u64,
}

impl CqEntry {
    pub const ZERO: Self = Self { seq: 0, status: 0, value: 0 };

    #[inline]
    pub const fn ok(seq: u32, value: u64) -> Self {
        Self { seq, status: STATUS_OK, value }
    }

    #[inline]
    pub const fn err(seq: u32, status: u32) -> Self {
        Self { seq, status, value: 0 }
    }
}

/// Cache line owned by the client (SQ producer + CQ consumer).
#[repr(C, align(64))]
struct ClientLine {
    sq_tail: AtomicU32,
    cq_head: AtomicU32,
    client_sleeping: AtomicU32,
    _pad0: u32,
    sq_doorbells_rung: AtomicU64,
    sq_doorbells_suppressed: AtomicU64,
    _pad1: [u64; 4],
}

/// Cache line owned by the server (SQ consumer + CQ producer).
#[repr(C, align(64))]
struct ServerLine {
    sq_head: AtomicU32,
    cq_tail: AtomicU32,
    server_sleeping: AtomicU32,
    _pad0: u32,
    cq_doorbells_rung: AtomicU64,
    cq_doorbells_suppressed: AtomicU64,
    _pad1: [u64; 4],
}

/// Cache line holding immutable ring metadata and atomic revocation epoch.
#[repr(C, align(64))]
struct MetaLine {
    magic: AtomicU32,
    version: AtomicU32,
    capacity: AtomicU32,
    epoch: AtomicU32,
    slab_len: AtomicU64,
    _pad: [u64; 5],
}

/// Doorbell suppression telemetry snapshot.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DoorbellStats {
    pub sq_rung: u64,
    pub sq_suppressed: u64,
    pub cq_rung: u64,
    pub cq_suppressed: u64,
}

/// Bidirectional lock-free SPSC Submission/Completion ring in a single shared SASOS page.
///
/// With `N = 64` (`DEFAULT_CAPACITY`), the entire struct fits in 4,096 bytes (1 page):
/// `192 B header + 2,048 B SQ + 1,024 B CQ = 3,264 B <= 4,096 B`.
#[repr(C, align(4096))]
pub struct SqCqRing<const N: usize = DEFAULT_CAPACITY> {
    client: ClientLine,
    server: ServerLine,
    meta: MetaLine,
    sq: [UnsafeCell<SqEntry>; N],
    cq: [UnsafeCell<CqEntry>; N],
}

// Compile-time layout guarantees for the canonical 64-entry ring.
const _: () = assert!(core::mem::size_of::<SqEntry>() == 32);
const _: () = assert!(core::mem::size_of::<CqEntry>() == 16);
const _: () = assert!(core::mem::size_of::<ClientLine>() == 64);
const _: () = assert!(core::mem::size_of::<ServerLine>() == 64);
const _: () = assert!(core::mem::size_of::<MetaLine>() == 64);
const _: () = assert!(core::mem::size_of::<SqCqRing<DEFAULT_CAPACITY>>() == 4096);

// Safety: SPSC ownership of ring slots is strictly mediated by Release/Acquire indices
// (`sq_tail`/`sq_head` and `cq_tail`/`cq_head`) with single-copy volatile reads.
unsafe impl<const N: usize> Sync for SqCqRing<N> {}
unsafe impl<const N: usize> Send for SqCqRing<N> {}

impl<const N: usize> SqCqRing<N> {
    /// Creates a new initialized ring with `epoch = 1` and companion `slab_len` bytes.
    ///
    /// # Panics
    /// Compile-time panics if `N` is not a power of two >= 2.
    pub const fn new(slab_len: u64) -> Self {
        assert!(N >= 2 && N.is_power_of_two(), "SqCqRing capacity must be a power of two >= 2");
        Self {
            client: ClientLine {
                sq_tail: AtomicU32::new(0),
                cq_head: AtomicU32::new(0),
                client_sleeping: AtomicU32::new(0),
                _pad0: 0,
                sq_doorbells_rung: AtomicU64::new(0),
                sq_doorbells_suppressed: AtomicU64::new(0),
                _pad1: [0; 4],
            },
            server: ServerLine {
                sq_head: AtomicU32::new(0),
                cq_tail: AtomicU32::new(0),
                server_sleeping: AtomicU32::new(0),
                _pad0: 0,
                cq_doorbells_rung: AtomicU64::new(0),
                cq_doorbells_suppressed: AtomicU64::new(0),
                _pad1: [0; 4],
            },
            meta: MetaLine {
                magic: AtomicU32::new(MAGIC),
                version: AtomicU32::new(VERSION),
                capacity: AtomicU32::new(N as u32),
                epoch: AtomicU32::new(1),
                slab_len: AtomicU64::new(slab_len),
                _pad: [0; 5],
            },
            sq: [const { UnsafeCell::new(SqEntry::ZERO) }; N],
            cq: [const { UnsafeCell::new(CqEntry::ZERO) }; N],
        }
    }

    /// Initializes a ring in-place inside a zeroed, capability-mapped 4 KiB SASOS page.
    ///
    /// # Safety
    /// `ptr` must be valid for writes, 4096-byte aligned, and exclusively owned by the
    /// initializing server before being shared with the client.
    pub unsafe fn init_in_place(ptr: *mut Self, slab_len: u64, epoch: u32) {
        assert!(N >= 2 && N.is_power_of_two());
        let ring = &*ptr;
        ring.client.sq_tail.store(0, Ordering::Relaxed);
        ring.client.cq_head.store(0, Ordering::Relaxed);
        ring.client.client_sleeping.store(0, Ordering::Relaxed);
        ring.client.sq_doorbells_rung.store(0, Ordering::Relaxed);
        ring.client.sq_doorbells_suppressed.store(0, Ordering::Relaxed);
        ring.server.sq_head.store(0, Ordering::Relaxed);
        ring.server.cq_tail.store(0, Ordering::Relaxed);
        ring.server.server_sleeping.store(0, Ordering::Relaxed);
        ring.server.cq_doorbells_rung.store(0, Ordering::Relaxed);
        ring.server.cq_doorbells_suppressed.store(0, Ordering::Relaxed);
        ring.meta.magic.store(MAGIC, Ordering::Relaxed);
        ring.meta.version.store(VERSION, Ordering::Relaxed);
        ring.meta.capacity.store(N as u32, Ordering::Relaxed);
        ring.meta.slab_len.store(slab_len, Ordering::Relaxed);
        ring.meta.epoch.store(epoch.max(1), Ordering::Release);
    }

    /// Validates the header and returns the current non-zero epoch.
    #[inline]
    pub fn validate(&self) -> Result<u32, RingError> {
        let epoch = self.meta.epoch.load(Ordering::Acquire);
        if self.meta.magic.load(Ordering::Relaxed) != MAGIC
            || self.meta.version.load(Ordering::Relaxed) != VERSION
            || self.meta.capacity.load(Ordering::Relaxed) != N as u32
        {
            return Err(RingError::MalformedHeader);
        }
        if epoch == 0 {
            return Err(RingError::Closed);
        }
        Ok(epoch)
    }

    /// Current epoch (`0` means closed/revoked).
    #[inline]
    pub fn epoch(&self) -> u32 {
        self.meta.epoch.load(Ordering::Acquire)
    }

    /// Validated companion zero-copy slab length in bytes.
    #[inline]
    pub fn slab_len(&self) -> u64 {
        self.meta.slab_len.load(Ordering::Acquire)
    }

    /// Immediately revokes/closes the ring; any active or sleeping peer sees `RingError::Closed`.
    #[inline]
    pub fn revoke(&self) {
        self.meta.epoch.store(0, Ordering::Release);
        fence(Ordering::SeqCst);
    }

    /// Resets cursors for a new server incarnation `new_epoch` (must be non-zero).
    pub fn reset_incarnation(&self, new_epoch: u32) {
        self.meta.epoch.store(0, Ordering::Release);
        fence(Ordering::SeqCst);
        self.client.sq_tail.store(0, Ordering::Relaxed);
        self.client.cq_head.store(0, Ordering::Relaxed);
        self.client.client_sleeping.store(0, Ordering::Relaxed);
        self.server.sq_head.store(0, Ordering::Relaxed);
        self.server.cq_tail.store(0, Ordering::Relaxed);
        self.server.server_sleeping.store(0, Ordering::Relaxed);
        self.meta.epoch.store(new_epoch.max(1), Ordering::Release);
    }

    /// Returns doorbell ring/suppression statistics.
    #[inline]
    pub fn stats(&self) -> DoorbellStats {
        DoorbellStats {
            sq_rung: self.client.sq_doorbells_rung.load(Ordering::Relaxed),
            sq_suppressed: self.client.sq_doorbells_suppressed.load(Ordering::Relaxed),
            cq_rung: self.server.cq_doorbells_rung.load(Ordering::Relaxed),
            cq_suppressed: self.server.cq_doorbells_suppressed.load(Ordering::Relaxed),
        }
    }

    /// Creates a client endpoint handle bound to `expected_epoch`.
    #[inline]
    pub fn client(&self) -> Result<ClientHandle<'_, N>, RingError> {
        let epoch = self.validate()?;
        Ok(ClientHandle {
            ring: self,
            epoch,
            local_sq_tail: self.client.sq_tail.load(Ordering::Relaxed),
            cached_sq_head: self.server.sq_head.load(Ordering::Acquire),
            local_cq_head: self.client.cq_head.load(Ordering::Relaxed),
            cached_cq_tail: self.server.cq_tail.load(Ordering::Acquire),
        })
    }

    /// Creates a server endpoint handle bound to `expected_epoch`.
    #[inline]
    pub fn server(&self) -> Result<ServerHandle<'_, N>, RingError> {
        let epoch = self.validate()?;
        Ok(ServerHandle {
            ring: self,
            epoch,
            slab_len: self.meta.slab_len.load(Ordering::Acquire),
            local_sq_head: self.server.sq_head.load(Ordering::Relaxed),
            local_cq_tail: self.server.cq_tail.load(Ordering::Relaxed),
            cached_cq_head: self.client.cq_head.load(Ordering::Acquire),
        })
    }
}

/// Client-side handle (single SQ producer, single CQ consumer).
/// Caches remote cursors locally to avoid cross-core cache-line bounces on every push/pop.
pub struct ClientHandle<'a, const N: usize = DEFAULT_CAPACITY> {
    ring: &'a SqCqRing<N>,
    epoch: u32,
    local_sq_tail: u32,
    cached_sq_head: u32,
    local_cq_head: u32,
    cached_cq_tail: u32,
}

impl<'a, const N: usize> ClientHandle<'a, N> {
    const MASK: usize = N - 1;

    #[inline]
    fn check_epoch(&self) -> Result<(), RingError> {
        if self.ring.meta.epoch.load(Ordering::Acquire) == self.epoch {
            Ok(())
        } else {
            Err(RingError::Closed)
        }
    }

    /// Stages one `SqEntry` into the submission queue without yet notifying the server.
    /// Zero syscalls, zero atomics on the fast path!
    #[inline]
    pub fn stage(&mut self, entry: SqEntry) -> Result<(), RingError> {
        if self.local_sq_tail.wrapping_sub(self.cached_sq_head) as usize >= N {
            self.check_epoch()?;
            self.cached_sq_head = self.ring.server.sq_head.load(Ordering::Acquire);
            if self.local_sq_tail.wrapping_sub(self.cached_sq_head) as usize >= N {
                return Err(RingError::Full);
            }
        }
        let idx = (self.local_sq_tail as usize) & Self::MASK;
        // Safety: idx is exclusively owned by the client until sq_tail is published.
        unsafe { self.ring.sq[idx].get().write(entry) };
        self.local_sq_tail = self.local_sq_tail.wrapping_add(1);
        Ok(())
    }

    /// Stages an entire slice of submissions, returning how many were staged before full.
    #[inline]
    pub fn stage_batch(&mut self, entries: &[SqEntry]) -> Result<usize, RingError> {
        let mut staged = 0;
        for &e in entries {
            match self.stage(e) {
                Ok(()) => staged += 1,
                Err(RingError::Full) => break,
                Err(err) => return Err(err),
            }
        }
        Ok(staged)
    }

    /// Publishes all staged SQ entries with a single `Release` store, and rings
    /// `wake_server` ONLY if the server has indicated `server_sleeping != 0`.
    /// Returns `true` if a doorbell wake was issued, `false` if suppressed (0 syscalls!).
    #[inline]
    pub fn submit<F: FnMut()>(&mut self, mut wake_server: F) -> Result<bool, RingError> {
        self.check_epoch()?;
        self.ring.client.sq_tail.store(self.local_sq_tail, Ordering::Release);
        fence(Ordering::SeqCst);
        if self.ring.server.server_sleeping.load(Ordering::Relaxed) != 0 {
            self.ring.client.sq_doorbells_rung.fetch_add(1, Ordering::Relaxed);
            wake_server();
            Ok(true)
        } else {
            self.ring.client.sq_doorbells_suppressed.fetch_add(1, Ordering::Relaxed);
            Ok(false)
        }
    }

    /// Attempts to pop one completion entry without blocking (zero syscalls).
    #[inline]
    pub fn try_pop_cq(&mut self) -> Result<Option<CqEntry>, RingError> {
        if self.local_cq_head == self.cached_cq_tail {
            self.cached_cq_tail = self.ring.server.cq_tail.load(Ordering::Acquire);
            if self.local_cq_head == self.cached_cq_tail {
                self.check_epoch()?;
                return Ok(None);
            }
        }
        let idx = (self.local_cq_head as usize) & Self::MASK;
        // Safety: server published cq_tail with Release; single volatile read prevents torn reads.
        let cqe = unsafe { self.ring.cq[idx].get().read_volatile() };
        self.local_cq_head = self.local_cq_head.wrapping_add(1);
        Ok(Some(cqe))
    }

    /// Drains up to `out.len()` completions and advances `cq_head` with ONE `Release` store.
    #[inline]
    pub fn drain_cq(&mut self, out: &mut [CqEntry]) -> Result<usize, RingError> {
        let mut count = 0;
        let tail = self.ring.server.cq_tail.load(Ordering::Acquire);
        self.cached_cq_tail = tail;
        let avail = tail.wrapping_sub(self.local_cq_head) as usize;
        let take = avail.min(out.len()).min(N);
        while count < take {
            let idx = (self.local_cq_head as usize) & Self::MASK;
            out[count] = unsafe { self.ring.cq[idx].get().read_volatile() };
            self.local_cq_head = self.local_cq_head.wrapping_add(1);
            count += 1;
        }
        if count > 0 {
            self.ring.client.cq_head.store(self.local_cq_head, Ordering::Release);
        } else {
            self.check_epoch()?;
        }
        Ok(count)
    }

    /// Publishes `cq_head` after one or more `try_pop_cq` calls.
    #[inline]
    pub fn commit_cq_head(&self) {
        self.ring.client.cq_head.store(self.local_cq_head, Ordering::Release);
    }

    /// Adaptive wait until at least one completion is visible:
    /// 1. Spins up to `spin_iters` times in ring 3 (0 syscalls, IF=1).
    /// 2. Sets `client_sleeping = 1`, SeqCst fence, re-checks `cq_tail`.
    /// 3. Only if still empty, invokes `wait_notify()` (`SYS_NOTIFY OP_NOTIFY_WAIT`).
    pub fn wait_completions<W: FnMut()>(
        &mut self,
        spin_iters: u32,
        mut wait_notify: W,
    ) -> Result<usize, RingError> {
        loop {
            for _ in 0..spin_iters {
                let tail = self.ring.server.cq_tail.load(Ordering::Acquire);
                let avail = tail.wrapping_sub(self.local_cq_head) as usize;
                if avail > 0 {
                    self.cached_cq_tail = tail;
                    return Ok(avail.min(N));
                }
                if self.ring.meta.epoch.load(Ordering::Acquire) != self.epoch {
                    return Err(RingError::Closed);
                }
                core::hint::spin_loop();
            }
            self.ring.client.client_sleeping.store(1, Ordering::Relaxed);
            fence(Ordering::SeqCst);
            let tail = self.ring.server.cq_tail.load(Ordering::Acquire);
            let avail = tail.wrapping_sub(self.local_cq_head) as usize;
            if avail > 0 {
                self.ring.client.client_sleeping.store(0, Ordering::Relaxed);
                self.cached_cq_tail = tail;
                return Ok(avail.min(N));
            }
            if self.ring.meta.epoch.load(Ordering::Acquire) != self.epoch {
                self.ring.client.client_sleeping.store(0, Ordering::Relaxed);
                return Err(RingError::Closed);
            }
            wait_notify();
            self.ring.client.client_sleeping.store(0, Ordering::Relaxed);
        }
    }
}

/// Server-side handle (single SQ consumer, single CQ producer).
pub struct ServerHandle<'a, const N: usize = DEFAULT_CAPACITY> {
    ring: &'a SqCqRing<N>,
    epoch: u32,
    slab_len: u64,
    local_sq_head: u32,
    local_cq_tail: u32,
    cached_cq_head: u32,
}

impl<'a, const N: usize> ServerHandle<'a, N> {
    const MASK: usize = N - 1;

    #[inline]
    fn check_epoch(&self) -> Result<(), RingError> {
        if self.ring.meta.epoch.load(Ordering::Acquire) == self.epoch {
            Ok(())
        } else {
            Err(RingError::Closed)
        }
    }

    /// Drains up to `max_batch` pending submissions in a single lock-free pass:
    /// - Single `Acquire` load of `sq_tail` for the entire batch.
    /// - Single-copy `read_volatile` of each `SqEntry` (TOCTOU-proof!).
    /// - Automatic slab bounds check before invoking `handler`.
    /// - Single `Release` store of `sq_head` and `cq_tail` for the entire batch.
    /// - Rings `wake_client` ONLY if `client_sleeping != 0` and at least one CQE was produced.
    ///
    /// Returns `(processed_sqes, produced_cqes, woke_client)`.
    pub fn poll_batch<H, W>(
        &mut self,
        max_batch: usize,
        mut handler: H,
        mut wake_client: W,
    ) -> Result<(usize, usize, bool), RingError>
    where
        H: FnMut(SqEntry, Option<(usize, usize)>) -> CqEntry,
        W: FnMut(),
    {
        self.check_epoch()?;
        let sq_tail = self.ring.client.sq_tail.load(Ordering::Acquire);
        let sq_avail = sq_tail.wrapping_sub(self.local_sq_head) as usize;
        if sq_avail == 0 {
            return Ok((0, 0, false));
        }
        // Bound work to ring capacity (defends against a hostile client corrupting sq_tail).
        let to_process = sq_avail.min(max_batch).min(N);

        let mut processed = 0usize;
        let mut produced = 0usize;

        while processed < to_process {
            // Check CQ space before consuming a request that expects a reply.
            let idx = (self.local_sq_head as usize) & Self::MASK;
            // Single-copy volatile read onto server stack: eliminates TOCTOU double-fetch.
            let sqe = unsafe { self.ring.sq[idx].get().read_volatile() };
            let wants_reply = sqe.flags & FLAG_NO_REPLY == 0;

            if wants_reply && self.local_cq_tail.wrapping_sub(self.cached_cq_head) as usize >= N {
                self.cached_cq_head = self.ring.client.cq_head.load(Ordering::Acquire);
                if self.local_cq_tail.wrapping_sub(self.cached_cq_head) as usize >= N {
                    break; // Backpressure: leave remaining SQEs for next poll.
                }
            }

            self.local_sq_head = self.local_sq_head.wrapping_add(1);
            processed += 1;

            let cqe = match sqe.validate_slab(self.slab_len) {
                Ok(slab_range) => handler(sqe, slab_range),
                Err(_) => CqEntry::err(sqe.seq, STATUS_BAD_BOUNDS),
            };

            if wants_reply {
                let cidx = (self.local_cq_tail as usize) & Self::MASK;
                unsafe { self.ring.cq[cidx].get().write(cqe) };
                self.local_cq_tail = self.local_cq_tail.wrapping_add(1);
                produced += 1;
            }
        }

        if processed > 0 {
            self.ring.server.sq_head.store(self.local_sq_head, Ordering::Release);
        }
        let mut woke = false;
        if produced > 0 {
            self.ring.server.cq_tail.store(self.local_cq_tail, Ordering::Release);
            fence(Ordering::SeqCst);
            if self.ring.client.client_sleeping.load(Ordering::Relaxed) != 0 {
                self.ring.server.cq_doorbells_rung.fetch_add(1, Ordering::Relaxed);
                wake_client();
                woke = true;
            } else {
                self.ring.server.cq_doorbells_suppressed.fetch_add(1, Ordering::Relaxed);
            }
        }

        Ok((processed, produced, woke))
    }

    /// Adaptive server idle wait: spins `spin_iters` times in ring 3, then sets
    /// `server_sleeping = 1` + SeqCst fence + re-check before invoking `wait_notify()`.
    pub fn wait_submissions<W: FnMut()>(
        &mut self,
        spin_iters: u32,
        mut wait_notify: W,
    ) -> Result<usize, RingError> {
        loop {
            for _ in 0..spin_iters {
                let tail = self.ring.client.sq_tail.load(Ordering::Acquire);
                let avail = tail.wrapping_sub(self.local_sq_head) as usize;
                if avail > 0 {
                    return Ok(avail.min(N));
                }
                if self.ring.meta.epoch.load(Ordering::Acquire) != self.epoch {
                    return Err(RingError::Closed);
                }
                core::hint::spin_loop();
            }
            self.ring.server.server_sleeping.store(1, Ordering::Relaxed);
            fence(Ordering::SeqCst);
            let tail = self.ring.client.sq_tail.load(Ordering::Acquire);
            let avail = tail.wrapping_sub(self.local_sq_head) as usize;
            if avail > 0 {
                self.ring.server.server_sleeping.store(0, Ordering::Relaxed);
                return Ok(avail.min(N));
            }
            if self.ring.meta.epoch.load(Ordering::Acquire) != self.epoch {
                self.ring.server.server_sleeping.store(0, Ordering::Relaxed);
                return Err(RingError::Closed);
            }
            wait_notify();
            self.ring.server.server_sleeping.store(0, Ordering::Relaxed);
        }
    }
}

/// Convenience `SYS_NOTIFY` (106) doorbell helpers for SexOS x86_64 userland.
#[cfg(target_arch = "x86_64")]
pub mod doorbell {
    use crate::endpoint::{notify, OP_NOTIFY_WAIT, OP_SIGNAL};

    /// Rings a peer's `SYS_NOTIFY` capability slot with bit `mask`.
    #[inline]
    pub fn signal(notify_slot: u32, mask: u64) {
        let _ = notify(OP_SIGNAL, notify_slot, mask);
    }

    /// Blocks on this domain's `SYS_NOTIFY` capability slot until signaled.
    #[inline]
    pub fn wait(notify_slot: u32) {
        let _ = notify(OP_NOTIFY_WAIT, notify_slot, 0);
    }
}
