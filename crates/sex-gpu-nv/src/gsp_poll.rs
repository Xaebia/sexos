// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Adaptive GSP-RM reply wait, transport health gating, and stall diagnosis.
//!
//! Pure `#![no_std]` (`core` only) state machine so `sexgpu-nv` can replace its
//! fixed `delay_us(10)` polling loop with adaptive spin/sleep waits, fail-fast
//! submission checks, bounded fatal draining, and exact queue stall root-cause
//! diagnostics on timeout.
//!
//! Ported from MIT-licensed `nvdriver/nvdriver` improvements:
//! - `#2861` (`SD-202`, commit `fc04e7b0`): 1 ms uncontended / 50 µs contended
//!   spin ceiling with 20 µs sleep step (eliminates 200 µs–1 ms sleep-step
//!   rounding on slow controls).
//! - `#2722` (commit `7becd161`): fail-fast refusal of new RPCs when transport
//!   health is no longer [`TransportHealth::Healthy`].
//! - `#2736` (commit `0118747a`): bounded drain when [`TransportHealth::GspFatal`]
//!   is set (GPU still present, firmware may keep emitting until deadline) and
//!   no-sleep queue drain when [`TransportHealth::GpuGone`] is set.

#![forbid(unsafe_code)]

/// Default uncontended busy-spin ceiling: 1 ms (`nvdriver` `#2861` / `SD-202`).
pub const UNCONTENDED_SPIN_NS: u64 = 1_000_000;
/// Default contended busy-spin ceiling: 50 µs when another waiter contends the lock.
pub const CONTENDED_SPIN_NS: u64 = 50_000;
/// Default sleep step after passing the spin ceiling: 20 µs.
pub const SLEEP_STEP_US: u32 = 20;
/// Default RPC wait timeout: 10 s.
pub const DEFAULT_TIMEOUT_NS: u64 = 10_000_000_000;

/// Validation errors returned by [`GspPollPolicy::new`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PolicyError {
    /// A zero timeout would immediately fail every wait.
    ZeroTimeout,
    /// Contended spin ceiling cannot exceed the uncontended spin ceiling.
    ContendedExceedsUncontended,
    /// Sleep step must be non-zero so post-spin polling always makes progress.
    ZeroSleepStep,
}

/// Immutable, validated polling policy for GSP-RM reply waits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GspPollPolicy {
    timeout_ns: u64,
    uncontended_spin_ns: u64,
    contended_spin_ns: u64,
    sleep_step_us: u32,
}

impl GspPollPolicy {
    /// Build a validated polling policy.
    ///
    /// Rejects zero timeout, zero sleep step, and `contended_spin_ns > uncontended_spin_ns`.
    pub const fn new(
        timeout_ns: u64,
        uncontended_spin_ns: u64,
        contended_spin_ns: u64,
        sleep_step_us: u32,
    ) -> Result<Self, PolicyError> {
        if timeout_ns == 0 {
            return Err(PolicyError::ZeroTimeout);
        }
        if contended_spin_ns > uncontended_spin_ns {
            return Err(PolicyError::ContendedExceedsUncontended);
        }
        if sleep_step_us == 0 {
            return Err(PolicyError::ZeroSleepStep);
        }
        Ok(Self {
            timeout_ns,
            uncontended_spin_ns,
            contended_spin_ns,
            sleep_step_us,
        })
    }

    /// Policy using the `SD-202` default spin ceilings and sleep step with a custom timeout.
    pub const fn with_timeout_ns(timeout_ns: u64) -> Result<Self, PolicyError> {
        Self::new(
            timeout_ns,
            UNCONTENDED_SPIN_NS,
            CONTENDED_SPIN_NS,
            SLEEP_STEP_US,
        )
    }

    /// Maximum wait duration before timing out (nanoseconds).
    pub const fn timeout_ns(&self) -> u64 {
        self.timeout_ns
    }

    /// Busy-spin ceiling when uncontended (nanoseconds).
    pub const fn uncontended_spin_ns(&self) -> u64 {
        self.uncontended_spin_ns
    }

    /// Busy-spin ceiling when contended (nanoseconds).
    pub const fn contended_spin_ns(&self) -> u64 {
        self.contended_spin_ns
    }

    /// Sleep step used after exceeding the spin ceiling (microseconds).
    pub const fn sleep_step_us(&self) -> u32 {
        self.sleep_step_us
    }

    /// Active spin ceiling for the given contention state (nanoseconds).
    pub const fn spin_limit_ns(&self, contended: bool) -> u64 {
        if contended {
            self.contended_spin_ns
        } else {
            self.uncontended_spin_ns
        }
    }

    /// Compute the next polling decision for an in-flight RPC wait.
    ///
    /// - [`TransportHealth::GpuGone`]: immediately returns [`PollAction::FailGone`]
    ///   without sleeping (the caller drains any already-queued entries first).
    /// - [`TransportHealth::GspFatal`]: returns [`PollAction::DrainFatal`] with
    ///   `remaining_ns.div_ceil(1000)` while within deadline, or [`PollAction::FailFatal`]
    ///   once the deadline reaches zero.
    /// - [`TransportHealth::Healthy`]: spins while `elapsed_ns < spin_limit`,
    ///   then sleeps `sleep_step_us.min(remaining_us)` capped by the remaining
    ///   deadline, or returns [`PollAction::Timeout`] with [`QueueSnapshot::diagnose`]
    ///   when the deadline is reached.
    pub const fn decide(
        &self,
        health: TransportHealth,
        elapsed_ns: u64,
        contended: bool,
        queue: QueueSnapshot,
    ) -> PollAction {
        let remaining_ns = self.timeout_ns.saturating_sub(elapsed_ns);
        match health {
            TransportHealth::GpuGone => PollAction::FailGone,
            TransportHealth::GspFatal => {
                if remaining_ns == 0 {
                    PollAction::FailFatal
                } else {
                    PollAction::DrainFatal {
                        remaining_us: remaining_ns.div_ceil(1_000),
                    }
                }
            }
            TransportHealth::Healthy => {
                if remaining_ns == 0 {
                    return PollAction::Timeout(queue.diagnose());
                }
                if elapsed_ns < self.spin_limit_ns(contended) {
                    return PollAction::Spin;
                }
                let remaining_us = remaining_ns.div_ceil(1_000);
                let step = self.sleep_step_us as u64;
                let capped = if step < remaining_us { step } else { remaining_us };
                PollAction::SleepUs(capped as u32)
            }
        }
    }
}

impl Default for GspPollPolicy {
    fn default() -> Self {
        Self {
            timeout_ns: DEFAULT_TIMEOUT_NS,
            uncontended_spin_ns: UNCONTENDED_SPIN_NS,
            contended_spin_ns: CONTENDED_SPIN_NS,
            sleep_step_us: SLEEP_STEP_US,
        }
    }
}

/// Transport liveness state observed by the GSP-RM RPC layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TransportHealth {
    /// Normal operation: GPU is present and firmware is responsive.
    Healthy,
    /// GPU is still present, firmware marked fatal and may keep emitting until deadline.
    GspFatal,
    /// GPU is gone/unplugged; nothing new can arrive on the queues.
    GpuGone,
}

impl TransportHealth {
    /// Whether new RPCs may be submitted (`#2722` fail-fast).
    pub const fn can_submit(self) -> bool {
        matches!(self, Self::Healthy)
    }
}

/// Terminal failure returned by [`check_submit`] and [`wait_for_reply`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PollError {
    /// GPU is gone or unplugged; refused immediately or stopped after draining queued entries.
    GpuGone,
    /// Firmware is marked fatal; refused on submit or stopped when drain deadline elapsed.
    GspFatal,
    /// Healthy transport reached timeout with a queue stall diagnosis.
    Timeout(StallDiagnosis),
}

/// Refuse new RPC submission immediately when `health != TransportHealth::Healthy` (`#2722`).
///
/// Prevents waiting 10–15 s on a dead or unplugged GPU.
pub const fn check_submit(health: TransportHealth) -> Result<(), PollError> {
    match health {
        TransportHealth::Healthy => Ok(()),
        TransportHealth::GspFatal => Err(PollError::GspFatal),
        TransportHealth::GpuGone => Err(PollError::GpuGone),
    }
}

/// Decision returned by [`GspPollPolicy::decide`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PollAction {
    /// Continue busy-polling without sleeping.
    Spin,
    /// Sleep for the specified microseconds (capped by remaining deadline).
    SleepUs(u32),
    /// Drain pending replies from a fatal-but-present GSP up to `remaining_us`.
    DrainFatal { remaining_us: u64 },
    /// GPU is gone and existing queue entries are drained; fail immediately.
    FailGone,
    /// Fatal drain deadline reached; fail immediately without reading past deadline.
    FailFatal,
    /// Healthy wait reached timeout with a classified stall diagnosis.
    Timeout(StallDiagnosis),
}

/// Monotonic elapsed time that saturates to `0` if a clock steps backward.
pub const fn elapsed_ns(start_ns: u64, now_ns: u64) -> u64 {
    now_ns.saturating_sub(start_ns)
}

/// Snapshot of the command and message queue ring indices used for stall diagnosis.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QueueSnapshot {
    pub cmdq_r: u32,
    pub cmdq_w: u32,
    pub msgq_r: u32,
    pub msgq_w: u32,
    pub entries: u32,
}

impl QueueSnapshot {
    /// Construct a snapshot from raw ring indices and ring capacity.
    pub const fn new(cmdq_r: u32, cmdq_w: u32, msgq_r: u32, msgq_w: u32, entries: u32) -> Self {
        Self {
            cmdq_r,
            cmdq_w,
            msgq_r,
            msgq_w,
            entries,
        }
    }

    /// Returns `true` when `entries > 0` and all four ring indices are `< entries`.
    pub const fn is_valid(&self) -> bool {
        self.entries > 0
            && self.cmdq_r < self.entries
            && self.cmdq_w < self.entries
            && self.msgq_r < self.entries
            && self.msgq_w < self.entries
    }

    /// Number of unconsumed entries in the command queue (wraparound-safe), or `None` if corrupt.
    pub const fn cmdq_pending(&self) -> Option<u32> {
        if !self.is_valid() {
            return None;
        }
        Some(ring_pending(self.cmdq_r, self.cmdq_w, self.entries))
    }

    /// Number of unread entries in the message queue (wraparound-safe), or `None` if corrupt.
    pub const fn msgq_pending(&self) -> Option<u32> {
        if !self.is_valid() {
            return None;
        }
        Some(ring_pending(self.msgq_r, self.msgq_w, self.entries))
    }

    /// Classify the queue state at timeout.
    pub const fn diagnose(&self) -> StallDiagnosis {
        if !self.is_valid() {
            return StallDiagnosis::CorruptIndices;
        }
        let cmdq_has_work = self.cmdq_w != self.cmdq_r;
        let msgq_has_reply = self.msgq_w != self.msgq_r;
        match (cmdq_has_work, msgq_has_reply) {
            (true, false) => StallDiagnosis::GspNotConsuming,
            (false, false) => StallDiagnosis::NoReplyYet,
            (true, true) => StallDiagnosis::BothStalled,
            (false, true) => StallDiagnosis::ReplyPending,
        }
    }
}

const fn ring_pending(r: u32, w: u32, entries: u32) -> u32 {
    let e = entries as u64;
    let diff = (w as u64 + e - r as u64) % e;
    diff as u32
}

/// Root-cause classification of a timed-out GSP-RM wait.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StallDiagnosis {
    /// Commands remain unconsumed in `cmdq` and no reply sits in `msgq`.
    GspNotConsuming,
    /// GSP consumed all commands, but has not written a reply to `msgq` yet.
    NoReplyYet,
    /// Both queues have pending entries (`cmdq` unconsumed and `msgq` unread).
    BothStalled,
    /// `cmdq` is empty and an unread reply is already waiting in `msgq`.
    ReplyPending,
    /// `entries == 0` or at least one ring pointer is `>= entries`.
    CorruptIndices,
}

/// Environment hooks for [`wait_for_reply`], making the loop deterministic in tests.
pub trait PollEnv {
    /// Current monotonic timestamp in nanoseconds.
    fn now_ns(&mut self) -> u64;

    /// Sleep/yield for `us` microseconds.
    fn sleep_us(&mut self, us: u32);

    /// Current transport health (defaults to [`TransportHealth::Healthy`]).
    fn health(&mut self) -> TransportHealth {
        TransportHealth::Healthy
    }

    /// CPU pause/relax hint during the spin phase.
    fn spin_hint(&mut self) {
        core::hint::spin_loop();
    }
}

/// Run the adaptive GSP-RM reply wait state machine deterministically.
///
/// Zero heap allocations and zero `unsafe`.
///
/// Call [`check_submit`] *before* pushing a new RPC onto `cmdq`. This helper
/// drives the wait for an already-in-flight reply:
/// - In [`TransportHealth::GpuGone`], drains any already-queued items as long
///   as `msgq_r` advances, then returns [`PollError::GpuGone`] without sleeping.
/// - In [`TransportHealth::GspFatal`], stops immediately once the deadline
///   reaches zero (never calls `try_recv` past the deadline) and otherwise
///   drains until the reply arrives or the deadline expires.
/// - In [`TransportHealth::Healthy`], stops at the deadline with
///   [`StallDiagnosis`] from `snapshot()`, spins below the active spin ceiling,
///   and sleeps `min(sleep_step_us, remaining_us)` past it.
pub fn wait_for_reply<T, F, S>(
    policy: GspPollPolicy,
    contended: bool,
    env: &mut impl PollEnv,
    mut try_recv: F,
    mut snapshot: S,
) -> Result<T, PollError>
where
    F: FnMut() -> Option<T>,
    S: FnMut() -> QueueSnapshot,
{
    let start_ns = env.now_ns();
    let mut gone_drains: u32 = 0;
    loop {
        let health = env.health();
        if health == TransportHealth::GpuGone {
            let before = snapshot();
            if let Some(reply) = try_recv() {
                return Ok(reply);
            }
            let after = snapshot();
            gone_drains = gone_drains.saturating_add(1);
            if before.is_valid()
                && after.is_valid()
                && after.msgq_r != after.msgq_w
                && after.msgq_r != before.msgq_r
                && gone_drains < before.entries
            {
                continue;
            }
            return Err(PollError::GpuGone);
        }

        let elapsed = elapsed_ns(start_ns, env.now_ns());
        if elapsed >= policy.timeout_ns() {
            return if health == TransportHealth::GspFatal {
                Err(PollError::GspFatal)
            } else {
                Err(PollError::Timeout(snapshot().diagnose()))
            };
        }

        let before = snapshot();
        if let Some(reply) = try_recv() {
            return Ok(reply);
        }
        let after = snapshot();
        if before.is_valid() && after.is_valid() && after.msgq_r != before.msgq_r {
            // A non-matching event was drained; re-check deadline and keep draining immediately.
            continue;
        }

        let health = env.health();
        let elapsed = elapsed_ns(start_ns, env.now_ns());
        match policy.decide(health, elapsed, contended, after) {
            PollAction::Spin => env.spin_hint(),
            PollAction::SleepUs(us) => env.sleep_us(us),
            PollAction::DrainFatal { remaining_us } => {
                let step = policy.sleep_step_us() as u64;
                let capped = if step < remaining_us { step } else { remaining_us };
                env.sleep_us(capped as u32);
            }
            PollAction::FailGone => return Err(PollError::GpuGone),
            PollAction::FailFatal => return Err(PollError::GspFatal),
            PollAction::Timeout(diag) => return Err(PollError::Timeout(diag)),
        }
    }
}
