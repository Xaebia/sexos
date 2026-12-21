// SPDX-License-Identifier: GPL-3.0-only
//! When the wired card's interrupt is armed, SexNet sleeps until a frame arrives
//! instead of waking every 2 ticks. This is the bookkeeping, kept pure so the host
//! tests can drive it: whether a sleep may be long, and when to give the interrupt
//! up because it never comes (a card or platform whose MSI is not delivered, e.g.
//! behind a remapping we have not set up). Giving up returns the service to the
//! 2-tick poll it always had, so a silent interrupt costs latency, never frames.

/// Ticks (1 ms) a quiet service sleeps with the interrupt armed. Transport timers
/// (TCP retransmission, DNS, ARP) only need this granularity.
pub const QUIET_TICKS: u64 = 10;
/// Frames found after a sleep that ended without an interrupt, with no interrupt
/// ever seen, before the interrupt is declared silent.
pub const SILENT_LIMIT: u32 = 8;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NetIrq {
    pub armed: bool,
    pub gave_up: bool,
    /// Interrupt bits taken while armed.
    pub wakes: u64,
    /// Received frames that followed a timed-out quiet sleep, while `wakes == 0`.
    pub missed: u32,
    /// The last quiet sleep ended by its deadline, not by the interrupt.
    timed_out: bool,
}

/// Feature-gated W3 wait-source accounting for the quiet interrupt-armed sleep.
///
/// The service's `sys_wait_self_ticks(QUIET_TICKS)` wakes on the timer, a
/// device IRQ bit, or an inbox/reply early return. This records which one
/// actually happened without changing the wait itself. The deadline boundary
/// is the same comparison `W1a` used: elapsed >= requested ticks is a timer
/// expiry; an IRQ bit taken before that boundary is an interrupt wake.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct QuietStats {
    pub sleeps: u64,
    /// A device IRQ bit was returned before the requested deadline.
    pub irq_before_deadline: u64,
    /// A device IRQ bit was present, but the deadline had already elapsed.
    pub irq_after_deadline: u64,
    /// No device bit, and the sleep reached its requested deadline.
    pub timer_deadline: u64,
    /// No device bit, and the wait returned early (inbox/reply/spurious).
    pub early_other: u64,
    pub ticks_sum: u64,
    pub ticks_min: u64,
    pub ticks_max: u64,
    pub bits_or: u64,
    pub last_bits: u64,
}

impl QuietStats {
    /// `elapsed` is measured by `get_ticks` around the quiet wait, in the same
    /// 1 ms ticks as `requested`; `bits` is what `device::irq_take` returned.
    pub fn observe(&mut self, bits: u64, elapsed: u64, requested: u64) {
        if self.sleeps == 0 || elapsed < self.ticks_min {
            self.ticks_min = elapsed;
        }
        if elapsed > self.ticks_max {
            self.ticks_max = elapsed;
        }
        self.sleeps = self.sleeps.saturating_add(1);
        self.ticks_sum = self.ticks_sum.saturating_add(elapsed);
        self.bits_or |= bits;
        self.last_bits = bits;
        if bits != 0 && elapsed < requested {
            self.irq_before_deadline = self.irq_before_deadline.saturating_add(1);
        } else if bits != 0 {
            self.irq_after_deadline = self.irq_after_deadline.saturating_add(1);
        } else if elapsed >= requested {
            self.timer_deadline = self.timer_deadline.saturating_add(1);
        } else {
            self.early_other = self.early_other.saturating_add(1);
        }
    }

    /// The four classes must partition the recorded sleeps. Any mismatch means
    /// the counters (or a logged partial record) cannot be used for a verdict.
    pub fn classified(&self) -> u64 {
        self.irq_before_deadline
            .saturating_add(self.irq_after_deadline)
            .saturating_add(self.timer_deadline)
            .saturating_add(self.early_other)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Verdict { Keep, Silent }

impl NetIrq {
    pub fn may_arm(&self) -> bool { !self.armed && !self.gave_up }
    pub fn armed(&mut self) { self.armed = true; self.timed_out = false; }
    /// The service's interrupt bits were taken; true when the card's causes must be
    /// acknowledged before the ring is drained.
    pub fn took(&mut self, bits: u64) -> bool {
        if !self.armed || bits == 0 { return false; }
        self.wakes = self.wakes.saturating_add(1);
        self.timed_out = false;
        true
    }
    /// A quiet sleep ended; `bits` is what the take after it returned.
    pub fn slept(&mut self, bits: u64) { if self.armed { self.timed_out = bits == 0; } }
    /// A frame came off the receive ring.
    pub fn received(&mut self) -> Verdict {
        if !self.armed || !self.timed_out { return Verdict::Keep; }
        self.timed_out = false;
        if self.wakes != 0 { return Verdict::Keep; }
        self.missed += 1;
        if self.missed >= SILENT_LIMIT { self.armed = false; self.gave_up = true; Verdict::Silent } else { Verdict::Keep }
    }
    /// The card went away or stopped: forget the arming, allow a later card to arm.
    pub fn reset(&mut self) { *self = NetIrq { gave_up: self.gave_up, ..NetIrq::default() }; }
}
