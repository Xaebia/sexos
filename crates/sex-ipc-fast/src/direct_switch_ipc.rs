// SPDX-License-Identifier: GPL-3.0-only
#![forbid(unsafe_code)]
//! `seL4`/`L4`-Class Synchronous Direct-Switch IPC Fast-Path State Machine & Verifier.
//!
//! Models and verifies zero-runqueue synchronous `Call` and `ReplyRecv` direct-switch
//! IPC across protection domains (`PdId`), threads (`ThreadId`), endpoints (`EndpointId`),
//! and unforgeable capability handles (`CapId`, `CapRights`, `ReplyCap`):
//!
//! 1. **O(1) Capability & Generation Enforcement**:
//!    Every `call_reply_direct` verifies capability ownership, `CapRights` (`CALL`,
//!    `GRANT_CAP`), revocation status, and O(1) endpoint generation matching before
//!    transferring control.
//! 2. **Zero-Runqueue Direct-Switch Fast Path**:
//!    When the target server thread is `BlockedRecv` on the endpoint, eligible for
//!    direct handoff (same core, or endpoint-enabled cross-core handoff), and the
//!    wait queue is empty, `call_reply_direct` transfers 6 register payload words
//!    (`[u64; 6]`) + badge directly to the server, mints a one-shot `ReplyCap`
//!    bound to `(caller, server, endpoint, generation)`, and switches
//!    `current_thread` directly to the server without touching the global runqueue.
//! 3. **Atomic `reply_recv_direct` & One-Shot `ReplyCap` Protection**:
//!    Consumes the one-shot `ReplyCap` (rejecting double-reply, forged tokens,
//!    wrong-server use, or revoked generations), transfers `[u64; 6]` reply words
//!    back to the caller, and atomically places the server back into `BlockedRecv`
//!    (or immediately dequeues the next FIFO slow-path caller if one is waiting).
//! 4. **Bounded FIFO Slow-Path Fallback & Clean Revocation**:
//!    Busy servers enqueue callers in a bounded FIFO wait queue. Capability or
//!    endpoint-generation revocation invalidates pending `ReplyCap`s and cleanly
//!    unblocks affected callers.
//! 5. **Pure-Integer Cycle/ns Telemetry & State-Machine Verifier**:
//!    Records fast-path vs slow-path counters, runqueue touches, address-space
//!    switches, and pure-integer cycle/nanosecond latency (`+soft-float` safe),
//!    plus a full structural invariant verifier (`verify_invariants`).
//!
//! Pure `#![no_std]` + `alloc`, `#![forbid(unsafe_code)]`, zero external crate
//! dependencies, and pure integer arithmetic (`+soft-float` safe).

#[cfg(test)]
extern crate alloc;

use alloc::collections::VecDeque;
use alloc::vec::Vec;
use core::fmt;

/// Number of 64-bit register payload words transferred on the IPC fast path (`MR0..MR5`).
pub const IPC_PAYLOAD_WORDS: usize = 6;

/// Fixed 6-word register payload transferred directly between caller and server.
pub type IpcPayload = [u64; IPC_PAYLOAD_WORDS];

/// Default maximum bounded FIFO wait-queue depth per endpoint.
pub const DEFAULT_MAX_QUEUE_DEPTH: usize = 64;

/// Protection domain identifier (CSpace + VSpace / ASID).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PdId(pub u32);

/// Thread Control Block (TCB) identifier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ThreadId(pub u32);

/// Synchronous IPC endpoint identifier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct EndpointId(pub u32);

/// Capability slot identifier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CapId(pub u32);

/// CPU core identifier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CoreId(pub u16);

/// Capability rights bitmask (`CALL`, `REPLY`, `GRANT_CAP`, `SEND`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct CapRights(u8);

impl CapRights {
    /// Empty right set.
    pub const NONE: Self = Self(0);
    /// Permission to perform synchronous `Call` (send + block for reply).
    pub const CALL: Self = Self(1 << 0);
    /// Permission to consume a one-shot `ReplyCap` and reply to a blocked caller.
    pub const REPLY: Self = Self(1 << 1);
    /// Permission to delegate/transfer a capability alongside an IPC payload.
    pub const GRANT_CAP: Self = Self(1 << 2);
    /// Permission to send a message on an endpoint.
    pub const SEND: Self = Self(1 << 3);

    /// Construct from raw bits, truncating unknown bits.
    #[inline]
    pub const fn from_bits_truncate(bits: u8) -> Self {
        Self(bits & 0x0F)
    }

    /// Raw bit representation.
    #[inline]
    pub const fn bits(self) -> u8 {
        self.0
    }

    /// Returns true if no rights are set.
    #[inline]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    /// Returns true if `self` contains all rights in `other`.
    #[inline]
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    /// Bitwise union of two right sets.
    #[inline]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// Bitwise intersection of two right sets.
    #[inline]
    pub const fn intersect(self, other: Self) -> Self {
        Self(self.0 & other.0)
    }

    /// Remove `other` rights from `self`.
    #[inline]
    pub const fn without(self, other: Self) -> Self {
        Self(self.0 & !other.0)
    }
}

/// Execution state of a thread in the direct-switch IPC state machine.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ThreadState {
    /// Actively executing on a core.
    Running,
    /// Blocked waiting to receive an incoming synchronous IPC call on an endpoint.
    BlockedRecv,
    /// Blocked waiting for a synchronous reply from a server (either in-flight or queued).
    BlockedReply,
    /// Runnable and eligible for scheduling from the runqueue.
    Ready,
}

/// Protection domain metadata.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProtectionDomain {
    pub id: PdId,
    pub asid: u16,
    pub generation: u64,
    pub revoked: bool,
}

/// Capability entry granting rights to an endpoint with an unforgeable badge.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Capability {
    pub id: CapId,
    pub owner_pd: PdId,
    pub endpoint: EndpointId,
    pub rights: CapRights,
    pub badge: u64,
    pub generation: u64,
    pub revoked: bool,
}

/// One-shot reply capability handle minted by `call_reply_direct` or queue dequeue.
///
/// The handle itself is `Copy`, modeling an untrusted userspace/kernel token; the
/// engine validates it against the authoritative `ReplySlot` on the caller TCB so
/// double-reply, forgery, wrong-server use, or revoked generations are always refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReplyCap {
    pub token: u64,
    pub caller: ThreadId,
    pub server: ThreadId,
    pub endpoint: EndpointId,
    pub endpoint_generation: u64,
    pub cap_id: CapId,
    pub cap_generation: u64,
    pub caller_generation: u64,
    pub rights: CapRights,
}

/// Authoritative kernel-side one-shot reply slot bound to a caller TCB.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ReplySlot {
    token: u64,
    server: ThreadId,
    endpoint: EndpointId,
    endpoint_generation: u64,
    cap_id: CapId,
    cap_generation: u64,
    caller_generation: u64,
    consumed: bool,
    revoked: bool,
}

/// Thread Control Block (TCB).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ThreadControlBlock {
    pub id: ThreadId,
    pub pd: PdId,
    pub core: CoreId,
    pub state: ThreadState,
    pub ipc_generation: u64,
    pub blocked_endpoint: Option<EndpointId>,
    pub msg_regs: IpcPayload,
    pub last_badge: u64,
    pub active_reply_cap: Option<ReplyCap>,
    pub last_granted_cap: Option<CapId>,
    reply_slot: Option<ReplySlot>,
}

/// Queued slow-path caller entry in an endpoint's bounded FIFO wait queue.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct QueuedCall {
    caller: ThreadId,
    cap_id: CapId,
    cap_generation: u64,
    endpoint_generation: u64,
    badge: u64,
    payload: IpcPayload,
    grant_cap: Option<CapId>,
}

/// Synchronous IPC endpoint.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Endpoint {
    pub id: EndpointId,
    pub generation: u64,
    pub server_waiter: Option<ThreadId>,
    pub max_queue_depth: usize,
    pub allow_cross_core_handoff: bool,
    wait_queue: VecDeque<QueuedCall>,
}

impl Endpoint {
    /// Number of callers currently queued on the slow-path FIFO wait queue.
    #[inline]
    pub fn queued_len(&self) -> usize {
        self.wait_queue.len()
    }
}

/// Pure-integer cycle and nanosecond cost model (`+soft-float` safe).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TimingModel {
    /// CPU TSC frequency in MHz (e.g. `3_000` for 3.0 GHz). Must be > 0.
    pub tsc_freq_mhz: u64,
    /// Cycle cost of a fast-path `call_reply_direct` direct switch.
    pub fast_path_call_cycles: u64,
    /// Cycle cost of a fast-path `reply_recv_direct` direct switch.
    pub fast_path_reply_recv_cycles: u64,
    /// Cycle cost of a slow-path `call_reply_direct` enqueue + reschedule.
    pub slow_path_call_cycles: u64,
    /// Cycle cost of a slow-path `reply_recv_direct` dequeue + wake.
    pub slow_path_reply_recv_cycles: u64,
    /// Additional cycle cost when switching between distinct protection domains (ASID switch).
    pub address_space_switch_cycles: u64,
}

impl Default for TimingModel {
    fn default() -> Self {
        Self {
            tsc_freq_mhz: 3_000,
            fast_path_call_cycles: 360,
            fast_path_reply_recv_cycles: 320,
            slow_path_call_cycles: 1_850,
            slow_path_reply_recv_cycles: 1_550,
            address_space_switch_cycles: 90,
        }
    }
}

impl TimingModel {
    /// Convert cycles to nanoseconds using pure integer arithmetic (`cycles * 1_000 / tsc_freq_mhz`).
    #[inline]
    pub const fn cycles_to_ns(&self, cycles: u64) -> u64 {
        let freq = if self.tsc_freq_mhz == 0 {
            1
        } else {
            self.tsc_freq_mhz
        };
        cycles.saturating_mul(1_000) / freq
    }
}

/// Fast-path vs slow-path counters and cycle/ns telemetry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct IpcTelemetry {
    pub fast_path_calls: u64,
    pub slow_path_calls: u64,
    pub fast_path_reply_recvs: u64,
    pub slow_path_reply_recvs: u64,
    pub runqueue_touches: u64,
    pub context_switches: u64,
    pub address_space_switches: u64,
    pub reply_caps_minted: u64,
    pub reply_caps_consumed: u64,
    pub reply_cap_rejections: u64,
    pub cap_denials: u64,
    pub revocations: u64,
    pub total_fast_path_cycles: u64,
    pub total_slow_path_cycles: u64,
    pub total_fast_path_ns: u64,
    pub total_slow_path_ns: u64,
    pub min_fast_path_cycles: u64,
    pub max_fast_path_cycles: u64,
}

impl IpcTelemetry {
    /// Total fast-path IPC transitions (`fast_path_calls + fast_path_reply_recvs`).
    #[inline]
    pub const fn total_fast_path_ops(&self) -> u64 {
        self.fast_path_calls.saturating_add(self.fast_path_reply_recvs)
    }

    /// Total slow-path IPC transitions (`slow_path_calls + slow_path_reply_recvs`).
    #[inline]
    pub const fn total_slow_path_ops(&self) -> u64 {
        self.slow_path_calls.saturating_add(self.slow_path_reply_recvs)
    }

    /// Pure-integer mean cycle cost per fast-path operation.
    #[inline]
    pub const fn avg_fast_path_cycles(&self) -> u64 {
        let ops = self.total_fast_path_ops();
        if ops == 0 {
            0
        } else {
            self.total_fast_path_cycles / ops
        }
    }

    /// Pure-integer mean nanosecond latency per fast-path operation.
    #[inline]
    pub const fn avg_fast_path_ns(&self) -> u64 {
        let ops = self.total_fast_path_ops();
        if ops == 0 {
            0
        } else {
            self.total_fast_path_ns / ops
        }
    }

    /// Fast-path hit ratio in parts per thousand (`0..=1000`), pure integer.
    #[inline]
    pub const fn fast_path_ratio_permille(&self) -> u64 {
        let fast = self.total_fast_path_ops();
        let total = fast.saturating_add(self.total_slow_path_ops());
        if total == 0 {
            0
        } else {
            fast.saturating_mul(1_000) / total
        }
    }

    fn record_fast(&mut self, cycles: u64, ns: u64) {
        self.total_fast_path_cycles = self.total_fast_path_cycles.saturating_add(cycles);
        self.total_fast_path_ns = self.total_fast_path_ns.saturating_add(ns);
        if self.min_fast_path_cycles == 0 || cycles < self.min_fast_path_cycles {
            self.min_fast_path_cycles = cycles;
        }
        if cycles > self.max_fast_path_cycles {
            self.max_fast_path_cycles = cycles;
        }
    }

    fn record_slow(&mut self, cycles: u64, ns: u64) {
        self.total_slow_path_cycles = self.total_slow_path_cycles.saturating_add(cycles);
        self.total_slow_path_ns = self.total_slow_path_ns.saturating_add(ns);
    }
}

/// Outcome of `DirectSwitchEngine::server_enter_recv`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ServerRecvOutcome {
    /// No callers queued; server is now `BlockedRecv` waiting for a direct-switch call.
    BlockedWaiting {
        endpoint: EndpointId,
        next_running: Option<ThreadId>,
    },
    /// A slow-path queued caller was immediately dequeued in FIFO order.
    ReceivedQueued {
        caller: ThreadId,
        badge: u64,
        payload: IpcPayload,
        reply_cap: ReplyCap,
        granted_cap: Option<CapId>,
        cycles: u64,
        ns: u64,
    },
}

/// Outcome of `DirectSwitchEngine::call_reply_direct`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CallOutcome {
    /// Fast path: direct context switch to the `BlockedRecv` server without touching runqueue.
    DirectSwitch {
        caller: ThreadId,
        server: ThreadId,
        badge: u64,
        payload: IpcPayload,
        reply_cap: ReplyCap,
        granted_cap: Option<CapId>,
        cycles: u64,
        ns: u64,
    },
    /// Slow path: server was busy or ineligible; caller enqueued in bounded FIFO wait queue.
    QueuedSlowPath {
        caller: ThreadId,
        endpoint: EndpointId,
        queue_position: usize,
        next_running: Option<ThreadId>,
        cycles: u64,
        ns: u64,
    },
}

/// Outcome of `DirectSwitchEngine::reply_recv_direct`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReplyRecvOutcome {
    /// Fast path: one-shot `ReplyCap` consumed, caller switched to `Running`, server atomically `BlockedRecv`.
    DirectSwitchToCaller {
        caller: ThreadId,
        server: ThreadId,
        payload: IpcPayload,
        server_state: ThreadState,
        cycles: u64,
        ns: u64,
    },
    /// Slow-path continuation: original caller woken to `Ready` on runqueue and next FIFO caller dequeued.
    RepliedAndDequeuedNext {
        replied_caller: ThreadId,
        next_caller: ThreadId,
        next_badge: u64,
        next_payload: IpcPayload,
        next_reply_cap: ReplyCap,
        granted_cap: Option<CapId>,
        cycles: u64,
        ns: u64,
    },
}

/// Summary of a capability or endpoint-generation revocation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RevocationReport {
    pub invalidated_reply_caps: usize,
    pub unblocked_queued_callers: usize,
}

/// Errors returned by the direct-switch IPC state machine.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IpcError {
    UnknownPd(PdId),
    UnknownThread(ThreadId),
    UnknownEndpoint(EndpointId),
    UnknownCap(CapId),
    PdRevoked(PdId),
    NoCurrentThread,
    ThreadNotRunning(ThreadId),
    InvalidThreadState {
        thread: ThreadId,
        expected: ThreadState,
        actual: ThreadState,
    },
    CapRevoked(CapId),
    CapOwnershipMismatch {
        cap: CapId,
        owner_pd: PdId,
        caller_pd: PdId,
    },
    InsufficientRights {
        required: CapRights,
        actual: CapRights,
    },
    StaleCapGeneration {
        cap: CapId,
        cap_gen: u64,
        endpoint_gen: u64,
    },
    InvalidGrantCap(CapId),
    EndpointWaiterOccupied {
        endpoint: EndpointId,
        existing_waiter: ThreadId,
    },
    WaitQueueFull {
        endpoint: EndpointId,
        capacity: usize,
    },
    InvalidEndpointCapacity,
    InvalidReplyCap,
    ReplyCapAlreadyConsumed,
    ReplyCapRevoked,
}

impl fmt::Display for IpcError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownPd(id) => write!(f, "unknown protection domain {}", id.0),
            Self::UnknownThread(id) => write!(f, "unknown thread {}", id.0),
            Self::UnknownEndpoint(id) => write!(f, "unknown endpoint {}", id.0),
            Self::UnknownCap(id) => write!(f, "unknown capability {}", id.0),
            Self::PdRevoked(id) => write!(f, "protection domain {} revoked", id.0),
            Self::NoCurrentThread => write!(f, "no current running thread"),
            Self::ThreadNotRunning(id) => write!(f, "thread {} is not running", id.0),
            Self::InvalidThreadState {
                thread,
                expected,
                actual,
            } => write!(
                f,
                "thread {} in state {:?}, expected {:?}",
                thread.0, actual, expected
            ),
            Self::CapRevoked(id) => write!(f, "capability {} revoked", id.0),
            Self::CapOwnershipMismatch {
                cap,
                owner_pd,
                caller_pd,
            } => write!(
                f,
                "capability {} owned by PD {}, not caller PD {}",
                cap.0, owner_pd.0, caller_pd.0
            ),
            Self::InsufficientRights { required, actual } => write!(
                f,
                "insufficient capability rights: need 0x{:02x}, have 0x{:02x}",
                required.bits(),
                actual.bits()
            ),
            Self::StaleCapGeneration {
                cap,
                cap_gen,
                endpoint_gen,
            } => write!(
                f,
                "stale capability {} generation {} != endpoint generation {}",
                cap.0, cap_gen, endpoint_gen
            ),
            Self::InvalidGrantCap(id) => write!(f, "invalid grant capability {}", id.0),
            Self::EndpointWaiterOccupied {
                endpoint,
                existing_waiter,
            } => write!(
                f,
                "endpoint {} already has server waiter thread {}",
                endpoint.0, existing_waiter.0
            ),
            Self::WaitQueueFull { endpoint, capacity } => write!(
                f,
                "endpoint {} wait queue full (capacity {})",
                endpoint.0, capacity
            ),
            Self::InvalidEndpointCapacity => write!(f, "endpoint wait queue capacity must be > 0"),
            Self::InvalidReplyCap => write!(f, "invalid or forged reply capability"),
            Self::ReplyCapAlreadyConsumed => write!(f, "one-shot reply capability already consumed"),
            Self::ReplyCapRevoked => write!(f, "reply capability revoked"),
        }
    }
}

/// Structural invariant violation reported by `DirectSwitchEngine::verify_invariants`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InvariantViolation {
    CurrentThreadNotRunning(ThreadId),
    EndpointWaiterStateMismatch(EndpointId, ThreadId),
    QueuedCallerStateMismatch(EndpointId, ThreadId),
    WaitQueueExceedsCapacity(EndpointId),
    RunqueueThreadNotReady(ThreadId),
    DuplicateRunqueueEntry(ThreadId),
    ActiveReplySlotOnRunningCaller(ThreadId),
}

/// `seL4`/`L4`-class synchronous direct-switch IPC fast-path engine.
#[derive(Debug, Clone)]
pub struct DirectSwitchEngine {
    pds: Vec<ProtectionDomain>,
    threads: Vec<ThreadControlBlock>,
    endpoints: Vec<Endpoint>,
    caps: Vec<Capability>,
    runqueue: VecDeque<ThreadId>,
    current_thread: Option<ThreadId>,
    next_reply_token: u64,
    timing: TimingModel,
    telemetry: IpcTelemetry,
}

impl Default for DirectSwitchEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl DirectSwitchEngine {
    /// Create a new engine with the default timing model.
    pub fn new() -> Self {
        Self::with_timing(TimingModel::default())
    }

    /// Create a new engine with a custom pure-integer timing model.
    pub fn with_timing(timing: TimingModel) -> Self {
        Self {
            pds: Vec::new(),
            threads: Vec::new(),
            endpoints: Vec::new(),
            caps: Vec::new(),
            runqueue: VecDeque::new(),
            current_thread: None,
            next_reply_token: 1,
            timing,
            telemetry: IpcTelemetry::default(),
        }
    }

    /// Currently executing thread, if any.
    #[inline]
    pub const fn current_thread(&self) -> Option<ThreadId> {
        self.current_thread
    }

    /// Snapshot of fast-path vs slow-path telemetry counters and latency stats.
    #[inline]
    pub const fn telemetry(&self) -> IpcTelemetry {
        self.telemetry
    }

    /// Current timing model.
    #[inline]
    pub const fn timing(&self) -> TimingModel {
        self.timing
    }

    /// Number of threads currently sitting in the global runqueue.
    #[inline]
    pub fn runqueue_len(&self) -> usize {
        self.runqueue.len()
    }

    /// Inspect a protection domain by ID.
    pub fn pd(&self, id: PdId) -> Option<&ProtectionDomain> {
        self.pds.get(id.0 as usize)
    }

    /// Inspect a thread control block by ID.
    pub fn thread(&self, id: ThreadId) -> Option<&ThreadControlBlock> {
        self.threads.get(id.0 as usize)
    }

    /// Inspect an endpoint by ID.
    pub fn endpoint(&self, id: EndpointId) -> Option<&Endpoint> {
        self.endpoints.get(id.0 as usize)
    }

    /// Inspect a capability by ID.
    pub fn capability(&self, id: CapId) -> Option<&Capability> {
        self.caps.get(id.0 as usize)
    }

    /// Create a new protection domain with the given ASID.
    pub fn create_pd(&mut self, asid: u16) -> PdId {
        let id = PdId(self.pds.len() as u32);
        self.pds.push(ProtectionDomain {
            id,
            asid,
            generation: 1,
            revoked: false,
        });
        id
    }

    /// Create a new thread in `pd` pinned to `core` with initial state `Ready` or `Running`.
    pub fn create_thread(
        &mut self,
        pd: PdId,
        core: CoreId,
        initial_state: ThreadState,
    ) -> Result<ThreadId, IpcError> {
        let pd_ref = self.pds.get(pd.0 as usize).ok_or(IpcError::UnknownPd(pd))?;
        if pd_ref.revoked {
            return Err(IpcError::PdRevoked(pd));
        }
        let id = ThreadId(self.threads.len() as u32);
        let tcb = ThreadControlBlock {
            id,
            pd,
            core,
            state: initial_state,
            ipc_generation: 1,
            blocked_endpoint: None,
            msg_regs: [0; IPC_PAYLOAD_WORDS],
            last_badge: 0,
            active_reply_cap: None,
            last_granted_cap: None,
            reply_slot: None,
        };
        self.threads.push(tcb);
        match initial_state {
            ThreadState::Running => {
                if let Some(prev) = self.current_thread {
                    if let Some(prev_tcb) = self.threads.get_mut(prev.0 as usize) {
                        if prev_tcb.state == ThreadState::Running {
                            prev_tcb.state = ThreadState::Ready;
                            self.enqueue_ready(prev);
                        }
                    }
                }
                self.current_thread = Some(id);
            }
            ThreadState::Ready => {
                self.enqueue_ready(id);
            }
            ThreadState::BlockedRecv | ThreadState::BlockedReply => {}
        }
        Ok(id)
    }

    /// Explicitly switch the active `current_thread` (for test harness / scheduler setup).
    pub fn set_current_thread(&mut self, tid: ThreadId) -> Result<(), IpcError> {
        if (tid.0 as usize) >= self.threads.len() {
            return Err(IpcError::UnknownThread(tid));
        }
        if self.current_thread == Some(tid) && self.threads[tid.0 as usize].state == ThreadState::Running
        {
            return Ok(());
        }
        let state = self.threads[tid.0 as usize].state;
        if state != ThreadState::Ready && state != ThreadState::Running {
            return Err(IpcError::InvalidThreadState {
                thread: tid,
                expected: ThreadState::Ready,
                actual: state,
            });
        }
        if let Some(prev) = self.current_thread {
            if prev != tid && self.threads[prev.0 as usize].state == ThreadState::Running {
                self.threads[prev.0 as usize].state = ThreadState::Ready;
                self.enqueue_ready(prev);
            }
        }
        self.remove_from_runqueue(tid);
        self.threads[tid.0 as usize].state = ThreadState::Running;
        self.current_thread = Some(tid);
        Ok(())
    }

    /// Create a synchronous IPC endpoint with bounded FIFO wait queue capacity.
    pub fn create_endpoint(
        &mut self,
        max_queue_depth: usize,
        allow_cross_core_handoff: bool,
    ) -> Result<EndpointId, IpcError> {
        if max_queue_depth == 0 {
            return Err(IpcError::InvalidEndpointCapacity);
        }
        let id = EndpointId(self.endpoints.len() as u32);
        self.endpoints.push(Endpoint {
            id,
            generation: 1,
            server_waiter: None,
            max_queue_depth,
            allow_cross_core_handoff,
            wait_queue: VecDeque::with_capacity(max_queue_depth.min(64)),
        });
        Ok(id)
    }

    /// Mint a capability to `endpoint` inside `owner_pd` with `rights` and `badge`.
    pub fn mint_cap(
        &mut self,
        owner_pd: PdId,
        endpoint: EndpointId,
        rights: CapRights,
        badge: u64,
    ) -> Result<CapId, IpcError> {
        let pd_ref = self
            .pds
            .get(owner_pd.0 as usize)
            .ok_or(IpcError::UnknownPd(owner_pd))?;
        if pd_ref.revoked {
            return Err(IpcError::PdRevoked(owner_pd));
        }
        let ep_gen = self
            .endpoints
            .get(endpoint.0 as usize)
            .ok_or(IpcError::UnknownEndpoint(endpoint))?
            .generation;
        let id = CapId(self.caps.len() as u32);
        self.caps.push(Capability {
            id,
            owner_pd,
            endpoint,
            rights,
            badge,
            generation: ep_gen,
            revoked: false,
        });
        Ok(id)
    }

    /// Place a running server thread into `BlockedRecv` on `endpoint`, or immediately
    /// dequeue the oldest valid slow-path caller if the wait queue is non-empty.
    pub fn server_enter_recv(
        &mut self,
        server: ThreadId,
        endpoint: EndpointId,
    ) -> Result<ServerRecvOutcome, IpcError> {
        let server_idx = server.0 as usize;
        if server_idx >= self.threads.len() {
            return Err(IpcError::UnknownThread(server));
        }
        let ep_idx = endpoint.0 as usize;
        if ep_idx >= self.endpoints.len() {
            return Err(IpcError::UnknownEndpoint(endpoint));
        }
        if self.threads[server_idx].state != ThreadState::Running {
            return Err(IpcError::ThreadNotRunning(server));
        }
        if let Some(existing) = self.endpoints[ep_idx].server_waiter {
            if existing != server {
                return Err(IpcError::EndpointWaiterOccupied {
                    endpoint,
                    existing_waiter: existing,
                });
            }
        }

        // First check if a valid caller is already waiting in the bounded FIFO queue.
        if let Some((queued, reply_cap, granted_cap)) =
            self.pop_next_valid_queued_caller(endpoint, server)?
        {
            let cycles = self.timing.slow_path_reply_recv_cycles;
            let ns = self.timing.cycles_to_ns(cycles);
            self.telemetry.record_slow(cycles, ns);
            return Ok(ServerRecvOutcome::ReceivedQueued {
                caller: queued.caller,
                badge: queued.badge,
                payload: queued.payload,
                reply_cap,
                granted_cap,
                cycles,
                ns,
            });
        }

        // Otherwise block the server on the endpoint.
        self.threads[server_idx].state = ThreadState::BlockedRecv;
        self.threads[server_idx].blocked_endpoint = Some(endpoint);
        self.endpoints[ep_idx].server_waiter = Some(server);

        let next_running = if self.current_thread == Some(server) {
            self.schedule_next_from_runqueue()
        } else {
            self.current_thread
        };

        Ok(ServerRecvOutcome::BlockedWaiting {
            endpoint,
            next_running,
        })
    }

    /// Synchronous `Call` with `seL4`-style direct-switch fast path.
    ///
    /// Performs O(1) capability ownership, right (`CALL`, and `GRANT_CAP` if delegating),
    /// and endpoint-generation checks. If the target server is `BlockedRecv` on the
    /// endpoint, eligible for direct handoff, and no callers are ahead in the wait queue,
    /// transfers `payload` (`[u64; 6]`) + badge directly to the server, mints a one-shot
    /// `ReplyCap`, and switches `current_thread` directly to the server with zero
    /// global runqueue touches. Otherwise falls back to the bounded FIFO slow path.
    pub fn call_reply_direct(
        &mut self,
        cap_id: CapId,
        payload: IpcPayload,
        grant_cap: Option<CapId>,
    ) -> Result<CallOutcome, IpcError> {
        let caller = self.current_thread.ok_or(IpcError::NoCurrentThread)?;
        let caller_idx = caller.0 as usize;
        if self.threads[caller_idx].state != ThreadState::Running {
            return Err(IpcError::ThreadNotRunning(caller));
        }

        let caller_pd = self.threads[caller_idx].pd;
        let caller_core = self.threads[caller_idx].core;
        if self.pds[caller_pd.0 as usize].revoked {
            self.telemetry.cap_denials = self.telemetry.cap_denials.saturating_add(1);
            return Err(IpcError::PdRevoked(caller_pd));
        }

        // O(1) capability validation.
        let cap = match self.caps.get(cap_id.0 as usize) {
            Some(c) => c.clone(),
            None => {
                self.telemetry.cap_denials = self.telemetry.cap_denials.saturating_add(1);
                return Err(IpcError::UnknownCap(cap_id));
            }
        };
        if cap.revoked {
            self.telemetry.cap_denials = self.telemetry.cap_denials.saturating_add(1);
            return Err(IpcError::CapRevoked(cap_id));
        }
        if cap.owner_pd != caller_pd {
            self.telemetry.cap_denials = self.telemetry.cap_denials.saturating_add(1);
            return Err(IpcError::CapOwnershipMismatch {
                cap: cap_id,
                owner_pd: cap.owner_pd,
                caller_pd,
            });
        }
        if !cap.rights.contains(CapRights::CALL) {
            self.telemetry.cap_denials = self.telemetry.cap_denials.saturating_add(1);
            return Err(IpcError::InsufficientRights {
                required: CapRights::CALL,
                actual: cap.rights,
            });
        }
        if let Some(g_id) = grant_cap {
            if !cap.rights.contains(CapRights::GRANT_CAP) {
                self.telemetry.cap_denials = self.telemetry.cap_denials.saturating_add(1);
                return Err(IpcError::InsufficientRights {
                    required: CapRights::CALL.union(CapRights::GRANT_CAP),
                    actual: cap.rights,
                });
            }
            let valid_grant = match self.caps.get(g_id.0 as usize) {
                Some(gc) => !gc.revoked && gc.owner_pd == caller_pd,
                None => false,
            };
            if !valid_grant {
                self.telemetry.cap_denials = self.telemetry.cap_denials.saturating_add(1);
                return Err(IpcError::InvalidGrantCap(g_id));
            }
        }

        let ep_idx = cap.endpoint.0 as usize;
        let ep_gen = self.endpoints[ep_idx].generation;
        if cap.generation != ep_gen {
            self.telemetry.cap_denials = self.telemetry.cap_denials.saturating_add(1);
            return Err(IpcError::StaleCapGeneration {
                cap: cap_id,
                cap_gen: cap.generation,
                endpoint_gen: ep_gen,
            });
        }

        // Check fast-path direct-switch eligibility.
        let direct_target = self.endpoints[ep_idx].server_waiter.filter(|&srv| {
            let srv_tcb = &self.threads[srv.0 as usize];
            let srv_pd_alive = !self.pds[srv_tcb.pd.0 as usize].revoked;
            let core_ok =
                srv_tcb.core == caller_core || self.endpoints[ep_idx].allow_cross_core_handoff;
            srv_pd_alive
                && core_ok
                && srv_tcb.state == ThreadState::BlockedRecv
                && srv_tcb.blocked_endpoint == Some(cap.endpoint)
                && self.endpoints[ep_idx].wait_queue.is_empty()
        });

        if let Some(server) = direct_target {
            // FAST PATH: zero global runqueue touches.
            self.endpoints[ep_idx].server_waiter = None;

            let server_idx = server.0 as usize;
            let server_pd = self.threads[server_idx].pd;

            // Optional capability delegation into server's protection domain.
            let granted_cap = match grant_cap {
                Some(g_id) => Some(self.delegate_cap_to_pd(g_id, server_pd)?),
                None => None,
            };

            // Transition caller -> BlockedReply and mint one-shot ReplyCap.
            let caller_gen = self.threads[caller_idx].ipc_generation;
            let reply_cap = self.mint_reply_cap(
                caller,
                server,
                cap.endpoint,
                ep_gen,
                cap_id,
                cap.generation,
                caller_gen,
            );
            self.threads[caller_idx].state = ThreadState::BlockedReply;
            self.threads[caller_idx].blocked_endpoint = Some(cap.endpoint);

            // Transfer 6-word register payload + badge directly into server TCB.
            self.threads[server_idx].msg_regs = payload;
            self.threads[server_idx].last_badge = cap.badge;
            self.threads[server_idx].active_reply_cap = Some(reply_cap);
            self.threads[server_idx].last_granted_cap = granted_cap;
            self.threads[server_idx].blocked_endpoint = None;
            self.threads[server_idx].state = ThreadState::Running;

            // Direct context switch to server without touching runqueue.
            self.current_thread = Some(server);

            let pd_switched = caller_pd != server_pd;
            let mut cycles = self.timing.fast_path_call_cycles;
            if pd_switched {
                cycles = cycles.saturating_add(self.timing.address_space_switch_cycles);
                self.telemetry.address_space_switches =
                    self.telemetry.address_space_switches.saturating_add(1);
            }
            let ns = self.timing.cycles_to_ns(cycles);
            self.telemetry.fast_path_calls = self.telemetry.fast_path_calls.saturating_add(1);
            self.telemetry.context_switches = self.telemetry.context_switches.saturating_add(1);
            self.telemetry.record_fast(cycles, ns);

            return Ok(CallOutcome::DirectSwitch {
                caller,
                server,
                badge: cap.badge,
                payload,
                reply_cap,
                granted_cap,
                cycles,
                ns,
            });
        }

        // SLOW PATH: enqueue caller in bounded FIFO wait queue.
        let capacity = self.endpoints[ep_idx].max_queue_depth;
        if self.endpoints[ep_idx].wait_queue.len() >= capacity {
            return Err(IpcError::WaitQueueFull {
                endpoint: cap.endpoint,
                capacity,
            });
        }

        let queue_position = self.endpoints[ep_idx].wait_queue.len();
        self.endpoints[ep_idx].wait_queue.push_back(QueuedCall {
            caller,
            cap_id,
            cap_generation: cap.generation,
            endpoint_generation: ep_gen,
            badge: cap.badge,
            payload,
            grant_cap,
        });
        self.threads[caller_idx].state = ThreadState::BlockedReply;
        self.threads[caller_idx].blocked_endpoint = Some(cap.endpoint);
        self.threads[caller_idx].reply_slot = None;

        let next_running = self.schedule_next_from_runqueue();

        let cycles = self.timing.slow_path_call_cycles;
        let ns = self.timing.cycles_to_ns(cycles);
        self.telemetry.slow_path_calls = self.telemetry.slow_path_calls.saturating_add(1);
        self.telemetry.record_slow(cycles, ns);

        Ok(CallOutcome::QueuedSlowPath {
            caller,
            endpoint: cap.endpoint,
            queue_position,
            next_running,
            cycles,
            ns,
        })
    }

    /// Atomic `ReplyRecv`: consumes the one-shot `ReplyCap`, transfers `[u64; 6]`
    /// reply words to the caller, and atomically places the server into `BlockedRecv`
    /// on `recv_endpoint` (or immediately dequeues the next FIFO slow-path caller).
    pub fn reply_recv_direct(
        &mut self,
        reply_cap: ReplyCap,
        reply_payload: IpcPayload,
        recv_endpoint: EndpointId,
    ) -> Result<ReplyRecvOutcome, IpcError> {
        let server = self.current_thread.ok_or(IpcError::NoCurrentThread)?;
        let server_idx = server.0 as usize;
        if self.threads[server_idx].state != ThreadState::Running {
            return Err(IpcError::ThreadNotRunning(server));
        }
        let recv_ep_idx = recv_endpoint.0 as usize;
        if recv_ep_idx >= self.endpoints.len() {
            return Err(IpcError::UnknownEndpoint(recv_endpoint));
        }
        if let Some(existing) = self.endpoints[recv_ep_idx].server_waiter {
            if existing != server {
                return Err(IpcError::EndpointWaiterOccupied {
                    endpoint: recv_endpoint,
                    existing_waiter: existing,
                });
            }
        }

        // O(1) one-shot ReplyCap verification.
        self.validate_reply_cap(server, reply_cap)?;

        // Consume one-shot ReplyCap atomically.
        let caller = reply_cap.caller;
        let caller_idx = caller.0 as usize;
        if let Some(slot) = self.threads[caller_idx].reply_slot.as_mut() {
            slot.consumed = true;
        }
        self.threads[server_idx].active_reply_cap = None;
        self.telemetry.reply_caps_consumed = self.telemetry.reply_caps_consumed.saturating_add(1);

        // Deliver 6-word reply payload to caller.
        self.threads[caller_idx].msg_regs = reply_payload;
        self.threads[caller_idx].blocked_endpoint = None;
        self.threads[caller_idx].ipc_generation =
            self.threads[caller_idx].ipc_generation.saturating_add(1);

        // If another valid caller is queued on recv_endpoint, wake original caller to Ready
        // on runqueue and immediately dequeue the next FIFO caller for this server.
        if let Some((queued, next_reply_cap, granted_cap)) =
            self.pop_next_valid_queued_caller(recv_endpoint, server)?
        {
            self.threads[caller_idx].state = ThreadState::Ready;
            self.enqueue_ready(caller);

            let cycles = self.timing.slow_path_reply_recv_cycles;
            let ns = self.timing.cycles_to_ns(cycles);
            self.telemetry.slow_path_reply_recvs =
                self.telemetry.slow_path_reply_recvs.saturating_add(1);
            self.telemetry.record_slow(cycles, ns);

            return Ok(ReplyRecvOutcome::RepliedAndDequeuedNext {
                replied_caller: caller,
                next_caller: queued.caller,
                next_badge: queued.badge,
                next_payload: queued.payload,
                next_reply_cap,
                granted_cap,
                cycles,
                ns,
            });
        }

        // FAST PATH: zero global runqueue touches.
        // Atomically park server in BlockedRecv on recv_endpoint and switch directly to caller.
        let server_pd = self.threads[server_idx].pd;
        let caller_pd = self.threads[caller_idx].pd;

        self.threads[server_idx].state = ThreadState::BlockedRecv;
        self.threads[server_idx].blocked_endpoint = Some(recv_endpoint);
        self.endpoints[recv_ep_idx].server_waiter = Some(server);

        self.threads[caller_idx].state = ThreadState::Running;
        self.current_thread = Some(caller);

        let pd_switched = server_pd != caller_pd;
        let mut cycles = self.timing.fast_path_reply_recv_cycles;
        if pd_switched {
            cycles = cycles.saturating_add(self.timing.address_space_switch_cycles);
            self.telemetry.address_space_switches =
                self.telemetry.address_space_switches.saturating_add(1);
        }
        let ns = self.timing.cycles_to_ns(cycles);
        self.telemetry.fast_path_reply_recvs =
            self.telemetry.fast_path_reply_recvs.saturating_add(1);
        self.telemetry.context_switches = self.telemetry.context_switches.saturating_add(1);
        self.telemetry.record_fast(cycles, ns);

        Ok(ReplyRecvOutcome::DirectSwitchToCaller {
            caller,
            server,
            payload: reply_payload,
            server_state: ThreadState::BlockedRecv,
            cycles,
            ns,
        })
    }

    /// Revoke a specific capability, invalidating any in-flight `ReplyCap`s minted
    /// from it and cleanly unblocking any callers queued via it.
    pub fn revoke_cap(&mut self, cap_id: CapId) -> Result<RevocationReport, IpcError> {
        let cap_idx = cap_id.0 as usize;
        if cap_idx >= self.caps.len() {
            return Err(IpcError::UnknownCap(cap_id));
        }
        let endpoint = self.caps[cap_idx].endpoint;
        self.caps[cap_idx].revoked = true;
        self.caps[cap_idx].generation = self.caps[cap_idx].generation.saturating_add(1);

        let mut invalidated_reply_caps = 0usize;
        let mut to_wake: Vec<ThreadId> = Vec::new();

        for tcb in &mut self.threads {
            if let Some(slot) = tcb.reply_slot.as_mut() {
                if !slot.consumed && !slot.revoked && slot.cap_id == cap_id {
                    slot.revoked = true;
                    invalidated_reply_caps += 1;
                    if tcb.state == ThreadState::BlockedReply {
                        tcb.state = ThreadState::Ready;
                        tcb.blocked_endpoint = None;
                        to_wake.push(tcb.id);
                    }
                }
            }
        }

        let mut unblocked_queued_callers = 0usize;
        let ep_idx = endpoint.0 as usize;
        let mut retained = VecDeque::with_capacity(self.endpoints[ep_idx].wait_queue.len());
        while let Some(item) = self.endpoints[ep_idx].wait_queue.pop_front() {
            if item.cap_id == cap_id {
                unblocked_queued_callers += 1;
                let c_idx = item.caller.0 as usize;
                if self.threads[c_idx].state == ThreadState::BlockedReply {
                    self.threads[c_idx].state = ThreadState::Ready;
                    self.threads[c_idx].blocked_endpoint = None;
                    to_wake.push(item.caller);
                }
            } else {
                retained.push_back(item);
            }
        }
        self.endpoints[ep_idx].wait_queue = retained;

        for tid in to_wake {
            self.enqueue_ready(tid);
        }

        self.telemetry.revocations = self.telemetry.revocations.saturating_add(1);
        Ok(RevocationReport {
            invalidated_reply_caps,
            unblocked_queued_callers,
        })
    }

    /// Bump an endpoint's generation counter, invalidating all capabilities and
    /// pending `ReplyCap`s bound to previous generations in O(1), and cleanly
    /// unblocking queued callers bound to stale generations.
    pub fn revoke_endpoint_generation(
        &mut self,
        endpoint: EndpointId,
    ) -> Result<RevocationReport, IpcError> {
        let ep_idx = endpoint.0 as usize;
        if ep_idx >= self.endpoints.len() {
            return Err(IpcError::UnknownEndpoint(endpoint));
        }
        self.endpoints[ep_idx].generation = self.endpoints[ep_idx].generation.saturating_add(1);
        let new_gen = self.endpoints[ep_idx].generation;

        let mut invalidated_reply_caps = 0usize;
        let mut to_wake: Vec<ThreadId> = Vec::new();

        for tcb in &mut self.threads {
            if let Some(slot) = tcb.reply_slot.as_mut() {
                if !slot.consumed
                    && !slot.revoked
                    && slot.endpoint == endpoint
                    && slot.endpoint_generation < new_gen
                {
                    slot.revoked = true;
                    invalidated_reply_caps += 1;
                    if tcb.state == ThreadState::BlockedReply {
                        tcb.state = ThreadState::Ready;
                        tcb.blocked_endpoint = None;
                        to_wake.push(tcb.id);
                    }
                }
            }
        }

        let mut unblocked_queued_callers = 0usize;
        let mut retained = VecDeque::with_capacity(self.endpoints[ep_idx].wait_queue.len());
        while let Some(item) = self.endpoints[ep_idx].wait_queue.pop_front() {
            if item.endpoint_generation < new_gen {
                unblocked_queued_callers += 1;
                let c_idx = item.caller.0 as usize;
                if self.threads[c_idx].state == ThreadState::BlockedReply {
                    self.threads[c_idx].state = ThreadState::Ready;
                    self.threads[c_idx].blocked_endpoint = None;
                    to_wake.push(item.caller);
                }
            } else {
                retained.push_back(item);
            }
        }
        self.endpoints[ep_idx].wait_queue = retained;

        for tid in to_wake {
            self.enqueue_ready(tid);
        }

        self.telemetry.revocations = self.telemetry.revocations.saturating_add(1);
        Ok(RevocationReport {
            invalidated_reply_caps,
            unblocked_queued_callers,
        })
    }

    /// Verify all structural state-machine invariants across threads, endpoints,
    /// reply slots, and the global runqueue.
    pub fn verify_invariants(&self) -> Result<(), InvariantViolation> {
        if let Some(cur) = self.current_thread {
            let tcb = &self.threads[cur.0 as usize];
            if tcb.state != ThreadState::Running {
                return Err(InvariantViolation::CurrentThreadNotRunning(cur));
            }
        }

        for ep in &self.endpoints {
            if ep.wait_queue.len() > ep.max_queue_depth {
                return Err(InvariantViolation::WaitQueueExceedsCapacity(ep.id));
            }
            if let Some(srv) = ep.server_waiter {
                let tcb = &self.threads[srv.0 as usize];
                if tcb.state != ThreadState::BlockedRecv || tcb.blocked_endpoint != Some(ep.id) {
                    return Err(InvariantViolation::EndpointWaiterStateMismatch(ep.id, srv));
                }
            }
            for item in &ep.wait_queue {
                let tcb = &self.threads[item.caller.0 as usize];
                if tcb.state != ThreadState::BlockedReply || tcb.blocked_endpoint != Some(ep.id) {
                    return Err(InvariantViolation::QueuedCallerStateMismatch(
                        ep.id,
                        item.caller,
                    ));
                }
            }
        }

        for (i, &tid) in self.runqueue.iter().enumerate() {
            let tcb = &self.threads[tid.0 as usize];
            if tcb.state != ThreadState::Ready {
                return Err(InvariantViolation::RunqueueThreadNotReady(tid));
            }
            for &other in self.runqueue.iter().skip(i + 1) {
                if other == tid {
                    return Err(InvariantViolation::DuplicateRunqueueEntry(tid));
                }
            }
        }

        for tcb in &self.threads {
            if tcb.state == ThreadState::Running {
                if let Some(slot) = tcb.reply_slot {
                    if !slot.consumed && !slot.revoked {
                        return Err(InvariantViolation::ActiveReplySlotOnRunningCaller(tcb.id));
                    }
                }
            }
        }

        Ok(())
    }

    // --- Internal helpers ---

    #[allow(clippy::too_many_arguments)]
    fn mint_reply_cap(
        &mut self,
        caller: ThreadId,
        server: ThreadId,
        endpoint: EndpointId,
        endpoint_generation: u64,
        cap_id: CapId,
        cap_generation: u64,
        caller_generation: u64,
    ) -> ReplyCap {
        let token = self.next_reply_token;
        self.next_reply_token = self.next_reply_token.saturating_add(1);
        let reply_cap = ReplyCap {
            token,
            caller,
            server,
            endpoint,
            endpoint_generation,
            cap_id,
            cap_generation,
            caller_generation,
            rights: CapRights::REPLY,
        };
        self.threads[caller.0 as usize].reply_slot = Some(ReplySlot {
            token,
            server,
            endpoint,
            endpoint_generation,
            cap_id,
            cap_generation,
            caller_generation,
            consumed: false,
            revoked: false,
        });
        self.telemetry.reply_caps_minted = self.telemetry.reply_caps_minted.saturating_add(1);
        reply_cap
    }

    fn validate_reply_cap(&mut self, server: ThreadId, reply_cap: ReplyCap) -> Result<(), IpcError> {
        if !reply_cap.rights.contains(CapRights::REPLY) {
            self.telemetry.reply_cap_rejections =
                self.telemetry.reply_cap_rejections.saturating_add(1);
            return Err(IpcError::InsufficientRights {
                required: CapRights::REPLY,
                actual: reply_cap.rights,
            });
        }
        if reply_cap.server != server {
            self.telemetry.reply_cap_rejections =
                self.telemetry.reply_cap_rejections.saturating_add(1);
            return Err(IpcError::InvalidReplyCap);
        }
        let caller_tcb = match self.threads.get(reply_cap.caller.0 as usize) {
            Some(t) => t,
            None => {
                self.telemetry.reply_cap_rejections =
                    self.telemetry.reply_cap_rejections.saturating_add(1);
                return Err(IpcError::InvalidReplyCap);
            }
        };
        let slot = match caller_tcb.reply_slot {
            Some(s) => s,
            None => {
                self.telemetry.reply_cap_rejections =
                    self.telemetry.reply_cap_rejections.saturating_add(1);
                return Err(IpcError::InvalidReplyCap);
            }
        };
        if slot.token != reply_cap.token
            || slot.server != server
            || slot.endpoint != reply_cap.endpoint
            || slot.cap_id != reply_cap.cap_id
        {
            self.telemetry.reply_cap_rejections =
                self.telemetry.reply_cap_rejections.saturating_add(1);
            return Err(IpcError::InvalidReplyCap);
        }
        if slot.consumed {
            self.telemetry.reply_cap_rejections =
                self.telemetry.reply_cap_rejections.saturating_add(1);
            return Err(IpcError::ReplyCapAlreadyConsumed);
        }
        let ep_gen = match self.endpoints.get(reply_cap.endpoint.0 as usize) {
            Some(ep) => ep.generation,
            None => {
                self.telemetry.reply_cap_rejections =
                    self.telemetry.reply_cap_rejections.saturating_add(1);
                return Err(IpcError::InvalidReplyCap);
            }
        };
        let cap_invalid = match self.caps.get(reply_cap.cap_id.0 as usize) {
            Some(c) => c.revoked || c.generation != reply_cap.cap_generation,
            None => true,
        };
        let caller_pd_revoked = self.pds[caller_tcb.pd.0 as usize].revoked;
        let server_pd_revoked = self.pds[self.threads[server.0 as usize].pd.0 as usize].revoked;

        if slot.revoked
            || ep_gen != reply_cap.endpoint_generation
            || cap_invalid
            || caller_pd_revoked
            || server_pd_revoked
        {
            self.telemetry.reply_cap_rejections =
                self.telemetry.reply_cap_rejections.saturating_add(1);
            return Err(IpcError::ReplyCapRevoked);
        }
        if caller_tcb.state != ThreadState::BlockedReply
            || slot.caller_generation != caller_tcb.ipc_generation
            || reply_cap.caller_generation != caller_tcb.ipc_generation
        {
            self.telemetry.reply_cap_rejections =
                self.telemetry.reply_cap_rejections.saturating_add(1);
            return Err(IpcError::InvalidReplyCap);
        }
        Ok(())
    }

    fn pop_next_valid_queued_caller(
        &mut self,
        endpoint: EndpointId,
        server: ThreadId,
    ) -> Result<Option<(QueuedCall, ReplyCap, Option<CapId>)>, IpcError> {
        let ep_idx = endpoint.0 as usize;
        let server_idx = server.0 as usize;
        let server_pd = self.threads[server_idx].pd;

        while let Some(queued) = self.endpoints[ep_idx].wait_queue.pop_front() {
            let ep_gen = self.endpoints[ep_idx].generation;
            let cap_ok = self
                .caps
                .get(queued.cap_id.0 as usize)
                .map(|c| !c.revoked && c.generation == queued.cap_generation)
                .unwrap_or(false);
            let caller_idx = queued.caller.0 as usize;
            let caller_ok = self.threads[caller_idx].state == ThreadState::BlockedReply
                && !self.pds[self.threads[caller_idx].pd.0 as usize].revoked;
            if !cap_ok || queued.endpoint_generation != ep_gen || !caller_ok {
                continue;
            }

            let granted_cap = match queued.grant_cap {
                Some(g_id) => Some(self.delegate_cap_to_pd(g_id, server_pd)?),
                None => None,
            };

            let caller_gen = self.threads[caller_idx].ipc_generation;
            let reply_cap = self.mint_reply_cap(
                queued.caller,
                server,
                endpoint,
                ep_gen,
                queued.cap_id,
                queued.cap_generation,
                caller_gen,
            );
            self.threads[server_idx].msg_regs = queued.payload;
            self.threads[server_idx].last_badge = queued.badge;
            self.threads[server_idx].active_reply_cap = Some(reply_cap);
            self.threads[server_idx].last_granted_cap = granted_cap;
            self.threads[server_idx].blocked_endpoint = None;
            self.threads[server_idx].state = ThreadState::Running;
            self.current_thread = Some(server);

            return Ok(Some((queued, reply_cap, granted_cap)));
        }
        Ok(None)
    }

    fn delegate_cap_to_pd(&mut self, source_cap: CapId, target_pd: PdId) -> Result<CapId, IpcError> {
        let src = self
            .caps
            .get(source_cap.0 as usize)
            .ok_or(IpcError::InvalidGrantCap(source_cap))?
            .clone();
        if src.revoked {
            return Err(IpcError::InvalidGrantCap(source_cap));
        }
        let id = CapId(self.caps.len() as u32);
        self.caps.push(Capability {
            id,
            owner_pd: target_pd,
            endpoint: src.endpoint,
            rights: src.rights,
            badge: src.badge,
            generation: src.generation,
            revoked: false,
        });
        Ok(id)
    }

    fn enqueue_ready(&mut self, tid: ThreadId) {
        if !self.runqueue.contains(&tid) {
            self.runqueue.push_back(tid);
            self.telemetry.runqueue_touches = self.telemetry.runqueue_touches.saturating_add(1);
        }
    }

    fn remove_from_runqueue(&mut self, tid: ThreadId) {
        if let Some(pos) = self.runqueue.iter().position(|&t| t == tid) {
            self.runqueue.remove(pos);
            self.telemetry.runqueue_touches = self.telemetry.runqueue_touches.saturating_add(1);
        }
    }

    fn schedule_next_from_runqueue(&mut self) -> Option<ThreadId> {
        while let Some(next) = self.runqueue.pop_front() {
            self.telemetry.runqueue_touches = self.telemetry.runqueue_touches.saturating_add(1);
            let idx = next.0 as usize;
            if self.threads[idx].state == ThreadState::Ready {
                self.threads[idx].state = ThreadState::Running;
                self.current_thread = Some(next);
                self.telemetry.context_switches = self.telemetry.context_switches.saturating_add(1);
                return Some(next);
            }
        }
        self.current_thread = None;
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn setup_basic_client_server() -> (DirectSwitchEngine, PdId, PdId, ThreadId, ThreadId, EndpointId, CapId) {
        let mut eng = DirectSwitchEngine::new();
        let client_pd = eng.create_pd(1);
        let server_pd = eng.create_pd(2);
        let ep = eng
            .create_endpoint(DEFAULT_MAX_QUEUE_DEPTH, false)
            .expect("create endpoint");
        let server = eng
            .create_thread(server_pd, CoreId(0), ThreadState::Running)
            .expect("create server");
        let client = eng
            .create_thread(client_pd, CoreId(0), ThreadState::Ready)
            .expect("create client");
        let cap = eng
            .mint_cap(client_pd, ep, CapRights::CALL, 0xCAFE_0001)
            .expect("mint cap");

        // Park server in BlockedRecv, which wakes client from runqueue.
        let recv = eng.server_enter_recv(server, ep).expect("server enter recv");
        assert!(matches!(
            recv,
            ServerRecvOutcome::BlockedWaiting {
                next_running: Some(t),
                ..
            } if t == client
        ));
        (eng, client_pd, server_pd, client, server, ep, cap)
    }

    #[test]
    fn test_direct_switch_round_trip_six_words_zero_runqueue_touches() {
        let (mut eng, _cpd, _spd, client, server, ep, cap) = setup_basic_client_server();
        let touches_before = eng.telemetry().runqueue_touches;

        let req: IpcPayload = [0x11, 0x22, 0x33, 0x44, 0x55, 0x66];
        let call = eng.call_reply_direct(cap, req, None).expect("fast call");
        let reply_cap = match call {
            CallOutcome::DirectSwitch {
                caller,
                server: s,
                badge,
                payload,
                reply_cap,
                granted_cap,
                cycles,
                ns,
            } => {
                assert_eq!(caller, client);
                assert_eq!(s, server);
                assert_eq!(badge, 0xCAFE_0001);
                assert_eq!(payload, req);
                assert_eq!(granted_cap, None);
                assert!(cycles > 0 && ns > 0);
                reply_cap
            }
            other => panic!("expected DirectSwitch, got {:?}", other),
        };

        assert_eq!(eng.current_thread(), Some(server));
        assert_eq!(eng.thread(client).unwrap().state, ThreadState::BlockedReply);
        assert_eq!(eng.thread(server).unwrap().state, ThreadState::Running);
        assert_eq!(eng.thread(server).unwrap().msg_regs, req);
        assert_eq!(eng.thread(server).unwrap().last_badge, 0xCAFE_0001);

        let resp: IpcPayload = [0xAA, 0xBB, 0xCC, 0xDD, 0xEE, 0xFF];
        let rep = eng
            .reply_recv_direct(reply_cap, resp, ep)
            .expect("fast reply_recv");
        match rep {
            ReplyRecvOutcome::DirectSwitchToCaller {
                caller,
                server: s,
                payload,
                server_state,
                cycles,
                ns,
            } => {
                assert_eq!(caller, client);
                assert_eq!(s, server);
                assert_eq!(payload, resp);
                assert_eq!(server_state, ThreadState::BlockedRecv);
                assert!(cycles > 0 && ns > 0);
            }
            other => panic!("expected DirectSwitchToCaller, got {:?}", other),
        }

        assert_eq!(eng.current_thread(), Some(client));
        assert_eq!(eng.thread(client).unwrap().state, ThreadState::Running);
        assert_eq!(eng.thread(client).unwrap().msg_regs, resp);
        assert_eq!(eng.thread(server).unwrap().state, ThreadState::BlockedRecv);
        assert_eq!(eng.endpoint(ep).unwrap().server_waiter, Some(server));
        // Zero global runqueue touches across the entire fast-path round trip!
        assert_eq!(eng.telemetry().runqueue_touches, touches_before);
        assert_eq!(eng.telemetry().fast_path_calls, 1);
        assert_eq!(eng.telemetry().fast_path_reply_recvs, 1);
        assert_eq!(eng.telemetry().slow_path_calls, 0);
        assert_eq!(eng.verify_invariants(), Ok(()));
    }

    #[test]
    fn test_one_shot_reply_cap_replay_refused() {
        let (mut eng, _cpd, _spd, client, server, ep, cap) = setup_basic_client_server();
        let call = eng
            .call_reply_direct(cap, [1, 2, 3, 4, 5, 6], None)
            .expect("call");
        let reply_cap = match call {
            CallOutcome::DirectSwitch { reply_cap, .. } => reply_cap,
            _ => panic!("expected fast path"),
        };

        // First reply succeeds and consumes the one-shot ReplyCap.
        eng.reply_recv_direct(reply_cap, [9, 8, 7, 6, 5, 4], ep)
            .expect("first reply succeeds");

        // Simulate client calling again, then server attempting to replay the OLD reply_cap.
        let call2 = eng
            .call_reply_direct(cap, [10, 20, 30, 40, 50, 60], None)
            .expect("second call");
        let _fresh_reply_cap = match call2 {
            CallOutcome::DirectSwitch { reply_cap, .. } => reply_cap,
            _ => panic!("expected fast path"),
        };
        assert_eq!(eng.current_thread(), Some(server));

        // Old reply_cap has a stale token -> refused.
        let replay_old = eng.reply_recv_direct(reply_cap, [0; 6], ep);
        assert_eq!(replay_old, Err(IpcError::InvalidReplyCap));

        // Now consume fresh_reply_cap, then manually force server back to Running and replay it.
        eng.reply_recv_direct(_fresh_reply_cap, [7; 6], ep)
            .expect("fresh reply succeeds");
        assert_eq!(eng.current_thread(), Some(client));

        // Put client to Ready and make server Running to test exact double-reply on consumed slot.
        let ep2 = eng.create_endpoint(8, false).unwrap();
        let srv_pd = eng.thread(server).unwrap().pd;
        let _ = srv_pd;
        // Make server runnable via a fresh call? Better: directly test double-reply without a second call.
        // We can do that cleanly by having a second server-capable thread? No, reply_cap is bound to `server`.
        // Let's do a dedicated double-reply scenario with `server` still running after a slow-path dequeue!
        let c2 = eng
            .create_thread(eng.thread(client).unwrap().pd, CoreId(0), ThreadState::Ready)
            .unwrap();
        let cap2 = eng
            .mint_cap(eng.thread(client).unwrap().pd, ep2, CapRights::CALL, 0x22)
            .unwrap();
        // Server is BlockedRecv on ep; let's verify replay rejection counter incremented.
        assert_eq!(eng.telemetry().reply_cap_rejections, 1);
        let _ = (c2, cap2);

        // Dedicated exact ReplyCapAlreadyConsumed check:
        let mut eng2 = DirectSwitchEngine::new();
        let pd_c = eng2.create_pd(10);
        let pd_s = eng2.create_pd(11);
        let e = eng2.create_endpoint(4, false).unwrap();
        let s = eng2.create_thread(pd_s, CoreId(0), ThreadState::Running).unwrap();
        let c_a = eng2.create_thread(pd_c, CoreId(0), ThreadState::Ready).unwrap();
        let c_b = eng2.create_thread(pd_c, CoreId(0), ThreadState::Ready).unwrap();
        let cap_a = eng2.mint_cap(pd_c, e, CapRights::CALL, 1).unwrap();
        let cap_b = eng2.mint_cap(pd_c, e, CapRights::CALL, 2).unwrap();

        // Both c_a and c_b enqueue while server is Running.
        eng2.set_current_thread(c_a).unwrap();
        eng2.call_reply_direct(cap_a, [1; 6], None).unwrap();
        // Scheduler picked c_b or s; ensure c_b calls while s is busy.
        eng2.set_current_thread(c_b).unwrap();
        eng2.call_reply_direct(cap_b, [2; 6], None).unwrap();
        eng2.set_current_thread(s).unwrap();

        let first = eng2.server_enter_recv(s, e).unwrap();
        let rc_a = match first {
            ServerRecvOutcome::ReceivedQueued { reply_cap, .. } => reply_cap,
            _ => panic!("expected queued c_a"),
        };
        // Reply to c_a -> server immediately dequeues c_b and stays Running!
        let rep = eng2.reply_recv_direct(rc_a, [9; 6], e).unwrap();
        assert!(matches!(rep, ReplyRecvOutcome::RepliedAndDequeuedNext { .. }));
        // Server is still Running; replaying rc_a MUST return ReplyCapAlreadyConsumed!
        let double = eng2.reply_recv_direct(rc_a, [9; 6], e);
        assert_eq!(double, Err(IpcError::ReplyCapAlreadyConsumed));
        assert_eq!(eng2.telemetry().reply_cap_rejections, 1);
        assert_eq!(eng2.verify_invariants(), Ok(()));
    }

    #[test]
    fn test_forged_and_wrong_server_reply_cap_refused() {
        let (mut eng, _cpd, spd, _client, server, ep, cap) = setup_basic_client_server();
        let other_server = eng
            .create_thread(spd, CoreId(0), ThreadState::Ready)
            .expect("other server");

        let call = eng.call_reply_direct(cap, [1; 6], None).expect("call");
        let mut reply_cap = match call {
            CallOutcome::DirectSwitch { reply_cap, .. } => reply_cap,
            _ => panic!("expected direct switch"),
        };

        // 1. Forged token
        let mut forged_token = reply_cap;
        forged_token.token += 999;
        assert_eq!(
            eng.reply_recv_direct(forged_token, [0; 6], ep),
            Err(IpcError::InvalidReplyCap)
        );

        // 2. Missing REPLY right
        let mut no_right = reply_cap;
        no_right.rights = CapRights::NONE;
        assert_eq!(
            eng.reply_recv_direct(no_right, [0; 6], ep),
            Err(IpcError::InsufficientRights {
                required: CapRights::REPLY,
                actual: CapRights::NONE,
            })
        );

        // 3. Wrong server attempting to use valid reply_cap
        eng.set_current_thread(other_server).unwrap();
        assert_eq!(
            eng.reply_recv_direct(reply_cap, [0; 6], ep),
            Err(IpcError::InvalidReplyCap)
        );

        // 4. Forged server field to match other_server
        reply_cap.server = other_server;
        assert_eq!(
            eng.reply_recv_direct(reply_cap, [0; 6], ep),
            Err(IpcError::InvalidReplyCap)
        );

        assert_eq!(eng.telemetry().reply_cap_rejections, 4);
        assert_eq!(eng.verify_invariants(), Ok(()));
        let _ = server;
    }

    #[test]
    fn test_capability_right_and_ownership_denial() {
        let (mut eng, client_pd, server_pd, _client, _server, ep, _cap) = setup_basic_client_server();

        // SEND-only capability cannot invoke synchronous Call.
        let send_only = eng
            .mint_cap(client_pd, ep, CapRights::SEND, 0x10)
            .expect("mint send_only");
        assert_eq!(
            eng.call_reply_direct(send_only, [0; 6], None),
            Err(IpcError::InsufficientRights {
                required: CapRights::CALL,
                actual: CapRights::SEND,
            })
        );

        // Capability owned by another PD cannot be invoked by client.
        let foreign_cap = eng
            .mint_cap(server_pd, ep, CapRights::CALL, 0x20)
            .expect("mint foreign");
        assert_eq!(
            eng.call_reply_direct(foreign_cap, [0; 6], None),
            Err(IpcError::CapOwnershipMismatch {
                cap: foreign_cap,
                owner_pd: server_pd,
                caller_pd: client_pd,
            })
        );

        assert_eq!(eng.telemetry().cap_denials, 2);
        assert_eq!(eng.verify_invariants(), Ok(()));
    }

    #[test]
    fn test_capability_generation_denial() {
        let (mut eng, client_pd, _spd, _client, _server, ep, cap) = setup_basic_client_server();

        // Bump endpoint generation -> old cap is immediately stale in O(1).
        let report = eng
            .revoke_endpoint_generation(ep)
            .expect("revoke endpoint gen");
        assert_eq!(report.invalidated_reply_caps, 0);

        assert_eq!(
            eng.call_reply_direct(cap, [1; 6], None),
            Err(IpcError::StaleCapGeneration {
                cap,
                cap_gen: 1,
                endpoint_gen: 2,
            })
        );
        assert_eq!(eng.telemetry().cap_denials, 1);

        // Newly minted cap matches generation 2 and succeeds on fast path.
        let fresh_cap = eng
            .mint_cap(client_pd, ep, CapRights::CALL, 0xBEEF)
            .expect("mint fresh cap");
        let outcome = eng
            .call_reply_direct(fresh_cap, [42; 6], None)
            .expect("fresh cap succeeds");
        assert!(matches!(outcome, CallOutcome::DirectSwitch { badge: 0xBEEF, .. }));
        assert_eq!(eng.verify_invariants(), Ok(()));
    }

    #[test]
    fn test_grant_cap_right_enforced_and_delegates() {
        let (mut eng, client_pd, server_pd, _client, server, ep, cap_no_grant) =
            setup_basic_client_server();
        let ep2 = eng.create_endpoint(8, false).unwrap();
        let delegated_src = eng
            .mint_cap(client_pd, ep2, CapRights::CALL.union(CapRights::SEND), 0x777)
            .unwrap();

        // Without GRANT_CAP right, delegation is denied.
        assert_eq!(
            eng.call_reply_direct(cap_no_grant, [1; 6], Some(delegated_src)),
            Err(IpcError::InsufficientRights {
                required: CapRights::CALL.union(CapRights::GRANT_CAP),
                actual: CapRights::CALL,
            })
        );

        // With GRANT_CAP right, delegation succeeds and mints a cap in server_pd.
        let cap_with_grant = eng
            .mint_cap(
                client_pd,
                ep,
                CapRights::CALL.union(CapRights::GRANT_CAP),
                0x999,
            )
            .unwrap();
        let outcome = eng
            .call_reply_direct(cap_with_grant, [7; 6], Some(delegated_src))
            .expect("grant call succeeds");
        let granted_id = match outcome {
            CallOutcome::DirectSwitch {
                granted_cap: Some(gid),
                ..
            } => gid,
            other => panic!("expected DirectSwitch with granted_cap, got {:?}", other),
        };
        let granted = eng.capability(granted_id).unwrap();
        assert_eq!(granted.owner_pd, server_pd);
        assert_eq!(granted.endpoint, ep2);
        assert_eq!(granted.badge, 0x777);
        assert_eq!(eng.thread(server).unwrap().last_granted_cap, Some(granted_id));
        assert_eq!(eng.verify_invariants(), Ok(()));
    }

    #[test]
    fn test_slow_path_fallback_when_server_busy() {
        let mut eng = DirectSwitchEngine::new();
        let pd_c = eng.create_pd(1);
        let pd_s = eng.create_pd(2);
        let ep = eng.create_endpoint(8, false).unwrap();
        let server = eng.create_thread(pd_s, CoreId(0), ThreadState::Ready).unwrap();
        let client = eng.create_thread(pd_c, CoreId(0), ThreadState::Running).unwrap();
        let cap = eng.mint_cap(pd_c, ep, CapRights::CALL, 0x55).unwrap();

        // Server is Ready (not BlockedRecv), so call falls back to slow path and wakes server.
        let outcome = eng.call_reply_direct(cap, [11, 22, 33, 44, 55, 66], None).unwrap();
        match outcome {
            CallOutcome::QueuedSlowPath {
                caller,
                endpoint,
                queue_position,
                next_running,
                cycles,
                ns,
            } => {
                assert_eq!(caller, client);
                assert_eq!(endpoint, ep);
                assert_eq!(queue_position, 0);
                assert_eq!(next_running, Some(server));
                assert!(cycles > 0 && ns > 0);
            }
            other => panic!("expected QueuedSlowPath, got {:?}", other),
        }

        assert_eq!(eng.current_thread(), Some(server));
        assert_eq!(eng.endpoint(ep).unwrap().queued_len(), 1);
        assert_eq!(eng.telemetry().slow_path_calls, 1);
        assert_eq!(eng.telemetry().fast_path_calls, 0);

        // Server enters recv -> immediately pops queued client.
        let recv = eng.server_enter_recv(server, ep).unwrap();
        let reply_cap = match recv {
            ServerRecvOutcome::ReceivedQueued {
                caller,
                badge,
                payload,
                reply_cap,
                ..
            } => {
                assert_eq!(caller, client);
                assert_eq!(badge, 0x55);
                assert_eq!(payload, [11, 22, 33, 44, 55, 66]);
                reply_cap
            }
            other => panic!("expected ReceivedQueued, got {:?}", other),
        };

        // Server replies -> queue is now empty, so reply_recv takes the fast path!
        let rep = eng.reply_recv_direct(reply_cap, [99; 6], ep).unwrap();
        assert!(matches!(
            rep,
            ReplyRecvOutcome::DirectSwitchToCaller { caller, .. } if caller == client
        ));
        assert_eq!(eng.thread(client).unwrap().msg_regs, [99; 6]);
        assert_eq!(eng.verify_invariants(), Ok(()));
    }

    #[test]
    fn test_multi_caller_fifo_fairness() {
        let mut eng = DirectSwitchEngine::new();
        let pd_c = eng.create_pd(1);
        let pd_s = eng.create_pd(2);
        let ep = eng.create_endpoint(8, false).unwrap();

        let server = eng.create_thread(pd_s, CoreId(0), ThreadState::Running).unwrap();
        let mut callers = Vec::new();
        let mut caps = Vec::new();
        for i in 0..4u64 {
            let tid = eng.create_thread(pd_c, CoreId(0), ThreadState::Ready).unwrap();
            let cid = eng.mint_cap(pd_c, ep, CapRights::CALL, 100 + i).unwrap();
            callers.push(tid);
            caps.push(cid);
        }

        // All 4 callers invoke while server is not in BlockedRecv -> queued in FIFO order.
        for i in 0..4usize {
            eng.set_current_thread(callers[i]).unwrap();
            let out = eng
                .call_reply_direct(caps[i], [i as u64; 6], None)
                .unwrap();
            assert!(matches!(
                out,
                CallOutcome::QueuedSlowPath { queue_position, .. } if queue_position == i
            ));
        }
        assert_eq!(eng.endpoint(ep).unwrap().queued_len(), 4);

        // Server drains all 4 in strict FIFO order.
        eng.set_current_thread(server).unwrap();
        let mut current_rc = match eng.server_enter_recv(server, ep).unwrap() {
            ServerRecvOutcome::ReceivedQueued {
                caller,
                badge,
                payload,
                reply_cap,
                ..
            } => {
                assert_eq!(caller, callers[0]);
                assert_eq!(badge, 100);
                assert_eq!(payload, [0; 6]);
                reply_cap
            }
            other => panic!("expected first FIFO caller, got {:?}", other),
        };

        for i in 1..4usize {
            match eng
                .reply_recv_direct(current_rc, [1000 + (i - 1) as u64; 6], ep)
                .unwrap()
            {
                ReplyRecvOutcome::RepliedAndDequeuedNext {
                    replied_caller,
                    next_caller,
                    next_badge,
                    next_payload,
                    next_reply_cap,
                    ..
                } => {
                    assert_eq!(replied_caller, callers[i - 1]);
                    assert_eq!(next_caller, callers[i]);
                    assert_eq!(next_badge, 100 + i as u64);
                    assert_eq!(next_payload, [i as u64; 6]);
                    current_rc = next_reply_cap;
                }
                other => panic!("expected FIFO dequeue {}, got {:?}", i, other),
            }
        }

        // Final reply sees empty queue -> direct switch to caller 3 and server parks BlockedRecv.
        match eng.reply_recv_direct(current_rc, [1003; 6], ep).unwrap() {
            ReplyRecvOutcome::DirectSwitchToCaller {
                caller,
                server_state,
                ..
            } => {
                assert_eq!(caller, callers[3]);
                assert_eq!(server_state, ThreadState::BlockedRecv);
            }
            other => panic!("expected DirectSwitchToCaller, got {:?}", other),
        }

        for i in 0..4usize {
            assert_eq!(eng.thread(callers[i]).unwrap().msg_regs, [1000 + i as u64; 6]);
        }
        assert_eq!(eng.verify_invariants(), Ok(()));
    }

    #[test]
    fn test_bounded_wait_queue_overflow_rejected() {
        let mut eng = DirectSwitchEngine::new();
        let pd = eng.create_pd(1);
        let ep = eng.create_endpoint(2, false).unwrap();
        let c1 = eng.create_thread(pd, CoreId(0), ThreadState::Running).unwrap();
        let c2 = eng.create_thread(pd, CoreId(0), ThreadState::Ready).unwrap();
        let c3 = eng.create_thread(pd, CoreId(0), ThreadState::Ready).unwrap();
        let cap = eng.mint_cap(pd, ep, CapRights::CALL, 1).unwrap();

        assert!(matches!(
            eng.call_reply_direct(cap, [1; 6], None).unwrap(),
            CallOutcome::QueuedSlowPath { queue_position: 0, .. }
        ));
        eng.set_current_thread(c2).unwrap();
        assert!(matches!(
            eng.call_reply_direct(cap, [2; 6], None).unwrap(),
            CallOutcome::QueuedSlowPath { queue_position: 1, .. }
        ));
        eng.set_current_thread(c3).unwrap();
        assert_eq!(
            eng.call_reply_direct(cap, [3; 6], None),
            Err(IpcError::WaitQueueFull {
                endpoint: ep,
                capacity: 2,
            })
        );
        // c3 remains Running and queue stays intact at capacity 2.
        assert_eq!(eng.thread(c3).unwrap().state, ThreadState::Running);
        assert_eq!(eng.endpoint(ep).unwrap().queued_len(), 2);
        let _ = c1;
        assert_eq!(eng.verify_invariants(), Ok(()));
    }

    #[test]
    fn test_cap_revocation_invalidates_pending_reply_cap_and_unblocks_caller() {
        let (mut eng, _cpd, _spd, client, server, ep, cap) = setup_basic_client_server();
        let reply_cap = match eng.call_reply_direct(cap, [5; 6], None).unwrap() {
            CallOutcome::DirectSwitch { reply_cap, .. } => reply_cap,
            _ => panic!("expected direct switch"),
        };
        assert_eq!(eng.current_thread(), Some(server));
        assert_eq!(eng.thread(client).unwrap().state, ThreadState::BlockedReply);

        // Revoke the calling capability while the call is in flight.
        let report = eng.revoke_cap(cap).expect("revoke cap");
        assert_eq!(report.invalidated_reply_caps, 1);
        assert_eq!(eng.thread(client).unwrap().state, ThreadState::Ready);

        // Server's attempt to reply with the invalidated ReplyCap MUST be rejected.
        assert_eq!(
            eng.reply_recv_direct(reply_cap, [9; 6], ep),
            Err(IpcError::ReplyCapRevoked)
        );
        assert_eq!(eng.telemetry().reply_cap_rejections, 1);
        assert_eq!(eng.telemetry().revocations, 1);
        assert_eq!(eng.verify_invariants(), Ok(()));
    }

    #[test]
    fn test_endpoint_generation_revocation_drains_queued_callers() {
        let mut eng = DirectSwitchEngine::new();
        let pd_c = eng.create_pd(1);
        let pd_s = eng.create_pd(2);
        let ep = eng.create_endpoint(8, false).unwrap();
        let server = eng.create_thread(pd_s, CoreId(0), ThreadState::Running).unwrap();
        let c1 = eng.create_thread(pd_c, CoreId(0), ThreadState::Ready).unwrap();
        let c2 = eng.create_thread(pd_c, CoreId(0), ThreadState::Ready).unwrap();
        let cap = eng.mint_cap(pd_c, ep, CapRights::CALL, 0x42).unwrap();

        eng.server_enter_recv(server, ep).unwrap();
        eng.set_current_thread(c1).unwrap();
        let rc1 = match eng.call_reply_direct(cap, [1; 6], None).unwrap() {
            CallOutcome::DirectSwitch { reply_cap, .. } => reply_cap,
            _ => panic!("expected direct switch"),
        };
        // Server is now busy; c2 enqueues on slow path.
        eng.set_current_thread(c2).unwrap();
        eng.call_reply_direct(cap, [2; 6], None).unwrap();
        assert_eq!(eng.endpoint(ep).unwrap().queued_len(), 1);

        // Bump endpoint generation -> invalidates rc1 AND drains c2 back to Ready.
        let report = eng.revoke_endpoint_generation(ep).unwrap();
        assert_eq!(report.invalidated_reply_caps, 1);
        assert_eq!(report.unblocked_queued_callers, 1);
        assert_eq!(eng.endpoint(ep).unwrap().queued_len(), 0);
        assert_eq!(eng.thread(c1).unwrap().state, ThreadState::Ready);
        assert_eq!(eng.thread(c2).unwrap().state, ThreadState::Ready);

        eng.set_current_thread(server).unwrap();
        assert_eq!(
            eng.reply_recv_direct(rc1, [0; 6], ep),
            Err(IpcError::ReplyCapRevoked)
        );
        assert_eq!(eng.verify_invariants(), Ok(()));
    }

    #[test]
    fn test_cross_core_handoff_policy() {
        // Strict same-core policy (allow_cross_core_handoff = false) -> slow path.
        let mut eng = DirectSwitchEngine::new();
        let pd_c = eng.create_pd(1);
        let pd_s = eng.create_pd(2);
        let ep_strict = eng.create_endpoint(4, false).unwrap();
        let srv0 = eng.create_thread(pd_s, CoreId(1), ThreadState::Running).unwrap();
        let cli0 = eng.create_thread(pd_c, CoreId(0), ThreadState::Ready).unwrap();
        let cap_strict = eng.mint_cap(pd_c, ep_strict, CapRights::CALL, 1).unwrap();
        eng.server_enter_recv(srv0, ep_strict).unwrap();
        eng.set_current_thread(cli0).unwrap();

        let out_strict = eng.call_reply_direct(cap_strict, [1; 6], None).unwrap();
        assert!(matches!(out_strict, CallOutcome::QueuedSlowPath { .. }));
        assert_eq!(eng.verify_invariants(), Ok(()));

        // Cross-core handoff enabled -> direct switch succeeds across cores.
        let mut eng2 = DirectSwitchEngine::new();
        let pd_c2 = eng2.create_pd(1);
        let pd_s2 = eng2.create_pd(2);
        let ep_cross = eng2.create_endpoint(4, true).unwrap();
        let srv1 = eng2.create_thread(pd_s2, CoreId(1), ThreadState::Running).unwrap();
        let cli1 = eng2.create_thread(pd_c2, CoreId(0), ThreadState::Ready).unwrap();
        let cap_cross = eng2.mint_cap(pd_c2, ep_cross, CapRights::CALL, 2).unwrap();
        eng2.server_enter_recv(srv1, ep_cross).unwrap();
        eng2.set_current_thread(cli1).unwrap();

        let out_cross = eng2.call_reply_direct(cap_cross, [2; 6], None).unwrap();
        assert!(matches!(out_cross, CallOutcome::DirectSwitch { server, .. } if server == srv1));
        assert_eq!(eng2.verify_invariants(), Ok(()));
    }

    #[test]
    fn test_cycle_ns_and_fast_path_ratio_telemetry() {
        let timing = TimingModel {
            tsc_freq_mhz: 2_000, // 2.0 GHz -> 1 cycle = 0.5 ns (exact integer for even cycles)
            fast_path_call_cycles: 400,
            fast_path_reply_recv_cycles: 300,
            slow_path_call_cycles: 2_000,
            slow_path_reply_recv_cycles: 1_600,
            address_space_switch_cycles: 100,
        };
        let mut eng = DirectSwitchEngine::with_timing(timing);
        let pd_c = eng.create_pd(1);
        let pd_s = eng.create_pd(2);
        let ep = eng.create_endpoint(8, false).unwrap();
        let srv = eng.create_thread(pd_s, CoreId(0), ThreadState::Running).unwrap();
        let cli = eng.create_thread(pd_c, CoreId(0), ThreadState::Ready).unwrap();
        let cap = eng.mint_cap(pd_c, ep, CapRights::CALL, 1).unwrap();

        eng.server_enter_recv(srv, ep).unwrap();
        assert_eq!(eng.current_thread(), Some(cli));

        // 2 fast-path round trips (4 fast-path ops total, all cross-PD).
        for i in 0..2u64 {
            let rc = match eng.call_reply_direct(cap, [i; 6], None).unwrap() {
                CallOutcome::DirectSwitch { reply_cap, cycles, ns, .. } => {
                    // 400 + 100 (ASID switch) = 500 cycles -> 250 ns at 2 GHz
                    assert_eq!(cycles, 500);
                    assert_eq!(ns, 250);
                    reply_cap
                }
                _ => panic!("expected fast path"),
            };
            match eng.reply_recv_direct(rc, [i + 10; 6], ep).unwrap() {
                ReplyRecvOutcome::DirectSwitchToCaller { cycles, ns, .. } => {
                    // 300 + 100 (ASID switch) = 400 cycles -> 200 ns at 2 GHz
                    assert_eq!(cycles, 400);
                    assert_eq!(ns, 200);
                }
                _ => panic!("expected fast path"),
            }
        }

        let t = eng.telemetry();
        assert_eq!(t.fast_path_calls, 2);
        assert_eq!(t.fast_path_reply_recvs, 2);
        assert_eq!(t.total_fast_path_ops(), 4);
        assert_eq!(t.total_fast_path_cycles, 1_800);
        assert_eq!(t.total_fast_path_ns, 900);
        assert_eq!(t.min_fast_path_cycles, 400);
        assert_eq!(t.max_fast_path_cycles, 500);
        assert_eq!(t.avg_fast_path_cycles(), 450);
        assert_eq!(t.avg_fast_path_ns(), 225);
        assert_eq!(t.address_space_switches, 4);
        assert_eq!(t.fast_path_ratio_permille(), 1_000);
        assert_eq!(t.reply_caps_minted, 2);
        assert_eq!(t.reply_caps_consumed, 2);
        assert_eq!(eng.verify_invariants(), Ok(()));
    }

    #[test]
    fn test_state_machine_invariant_verifier_across_lifecycle() {
        let mut eng = DirectSwitchEngine::new();
        assert_eq!(eng.create_endpoint(0, false), Err(IpcError::InvalidEndpointCapacity));

        let pd_a = eng.create_pd(1);
        let pd_b = eng.create_pd(2);
        let ep1 = eng.create_endpoint(4, false).unwrap();
        let ep2 = eng.create_endpoint(4, true).unwrap();

        let srv1 = eng.create_thread(pd_b, CoreId(0), ThreadState::Running).unwrap();
        let srv2 = eng.create_thread(pd_b, CoreId(1), ThreadState::Ready).unwrap();
        let cli = eng.create_thread(pd_a, CoreId(0), ThreadState::Ready).unwrap();

        let cap1 = eng.mint_cap(pd_a, ep1, CapRights::CALL, 0xA1).unwrap();
        let cap2 = eng.mint_cap(pd_a, ep2, CapRights::CALL, 0xA2).unwrap();

        eng.server_enter_recv(srv1, ep1).unwrap();
        eng.verify_invariants().unwrap();

        eng.set_current_thread(srv2).unwrap();
        eng.server_enter_recv(srv2, ep2).unwrap();
        eng.verify_invariants().unwrap();

        eng.set_current_thread(cli).unwrap();
        // Fast-path call to ep1 (same core), then reply back to cli.
        let rc1 = match eng.call_reply_direct(cap1, [1; 6], None).unwrap() {
            CallOutcome::DirectSwitch { reply_cap, .. } => reply_cap,
            _ => panic!("expected direct switch ep1"),
        };
        eng.verify_invariants().unwrap();
        eng.reply_recv_direct(rc1, [2; 6], ep1).unwrap();
        eng.verify_invariants().unwrap();

        // Fast-path call to ep2 (cross-core handoff enabled), then revoke cap2 mid-call.
        let rc2 = match eng.call_reply_direct(cap2, [3; 6], None).unwrap() {
            CallOutcome::DirectSwitch { reply_cap, .. } => reply_cap,
            _ => panic!("expected direct switch ep2"),
        };
        eng.verify_invariants().unwrap();
        eng.revoke_cap(cap2).unwrap();
        eng.verify_invariants().unwrap();
        assert_eq!(
            eng.reply_recv_direct(rc2, [4; 6], ep2),
            Err(IpcError::ReplyCapRevoked)
        );
        eng.verify_invariants().unwrap();
    }
}
