// SPDX-License-Identifier: GPL-3.0-only
//! W1a: NVK v3 `WaitPoint` wake-source and latency accounting.
//!
//! `core`-only state. `nvk_v3_fixture.rs` observes the clock and the hardware
//! and calls these methods only with `feature = "nvk-v3-wait-stats"` on;
//! `tests/waitgraph_w1a.rs` compiles this exact file on the host.
//!
//! Accounting units (the x17 report names match these fields):
//!
//! * `calls` — entries to `Service::wait()` (one `v3::Call::WaitPoint`).
//! * `done` / `again` / `lost` — returns `v3::WAIT_DONE` / `WAIT_AGAIN` /
//!   `v3::LOST`.
//! * `steps` — one `wait_step()` call that reached the kernel wait.
//! * `wakes[class]` — the result of each such step:
//!     `Irq`      `device::irq_take() & irq.bits != 0` (the armed GPU MSI)
//!     `OtherIrq` another device bit was taken, not the GPU one
//!     `Timer`    no bit taken and the requested ticks elapsed
//!     `Inbox`    no bit taken and it returned before the deadline: the syscall
//!                also returns early for this domain's inbox/reply, so on an
//!                armed lane this is the inbox/spurious-early class. An unarmed
//!                lane does not take device bits (that would consume them for
//!                another consumer) and so cannot separate an early other-IRQ
//!                wake from an inbox wake; both land under `Inbox`.
//!     `Error`    `sys_wait_self_ticks` refused the wait (1..=20 ticks is
//!                expected to succeed)
//! * `wake_done[class]` — the last `wait_step()` before a `WAIT_DONE` had this
//!   class. A `WAIT_DONE` that came from the initial spin or from the first
//!   check with no step in between has no class (`done - sum(wake_done)`).
//! * `no_progress[class]` = `wakes[class] - wake_done[class]`: a wake that did
//!   not directly end that call in `WAIT_DONE` (another step, `WAIT_AGAIN`,
//!   `LOST`).
//! * latency samples are the TSC (`rdtsc`) delta of one whole `wait()` call to
//!   its `WAIT_DONE` return, in cycles (the caller clamps to `u32`). They are
//!   kept sorted. A quantile is nearest-rank: index `ceil(p*len/100)-1`.

#![allow(dead_code)]

/// Contexts per NVK v3 lane (`nvk_v3_fixture::MAX_CONTEXTS`).
pub const MAX_CONTEXTS: usize = 8;
/// TSC samples retained per lane. Later `done` calls still count, and
/// `lat_overflow` records how many samples were dropped.
pub const MAX_SAMPLES: usize = 2048;
/// Number of `Wake` classes.
pub const WAKE_CLASSES: usize = 5;

/// The wake source of one `wait_step()` call.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Wake {
    Irq,
    Timer,
    Inbox,
    OtherIrq,
    Error,
}

impl Wake {
    pub const ALL: [Wake; WAKE_CLASSES] = [Wake::Irq, Wake::Timer, Wake::Inbox, Wake::OtherIrq, Wake::Error];

    pub const fn index(self) -> usize {
        match self {
            Wake::Irq => 0,
            Wake::Timer => 1,
            Wake::Inbox => 2,
            Wake::OtherIrq => 3,
            Wake::Error => 4,
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Wake::Irq => "irq",
            Wake::Timer => "timer",
            Wake::Inbox => "inbox",
            Wake::OtherIrq => "other_irq",
            Wake::Error => "err",
        }
    }
}

/// Classify the end of one `wait_step()` from the observations the service
/// has after the sleep: the `device::irq_take()` result (`0` when the lane has
/// no armed vector and no take was made), the armed GPU vector bits (`0` when
/// unarmed), the ticks requested (`max_ms` with an armed vector,
/// `GuardClock::wait()`'s 10 ticks otherwise) and the ticks that actually
/// elapsed.
pub fn classify(taken: u64, irq_bits: u64, requested_ticks: u64, elapsed_ticks: u64) -> Wake {
    if taken & irq_bits != 0 {
        Wake::Irq
    } else if taken != 0 {
        Wake::OtherIrq
    } else if elapsed_ticks >= requested_ticks {
        Wake::Timer
    } else {
        Wake::Inbox
    }
}

/// Per-context (slot `k`) counters, so the two-context workload can be reported
/// separately without a second stats object.
#[derive(Clone, Copy)]
pub struct Ctx {
    pub calls: u64,
    pub done: u64,
    pub again: u64,
    pub lost: u64,
    pub spin_done: u64,
    pub wakes: [u64; WAKE_CLASSES],
    pub wake_done: [u64; WAKE_CLASSES],
}

impl Ctx {
    pub const fn new() -> Self {
        Self {
            calls: 0,
            done: 0,
            again: 0,
            lost: 0,
            spin_done: 0,
            wakes: [0; WAKE_CLASSES],
            wake_done: [0; WAKE_CLASSES],
        }
    }

    pub fn no_progress(&self) -> u64 {
        let wakes: u64 = self.wakes.iter().sum();
        let done: u64 = self.wake_done.iter().sum();
        wakes.saturating_sub(done)
    }
}

/// All W1a counters and the sorted latency samples of one lane.
#[derive(Clone)]
pub struct WaitStats {
    pub calls: u64,
    pub done: u64,
    pub again: u64,
    pub lost: u64,
    pub spin_done: u64,
    pub steps: u64,
    pub wakes: [u64; WAKE_CLASSES],
    pub wake_done: [u64; WAKE_CLASSES],
    pub ctx: [Ctx; MAX_CONTEXTS],
    pub lat: [u32; MAX_SAMPLES],
    pub lat_len: usize,
    pub lat_overflow: u64,
    last: Option<Wake>,
}

impl WaitStats {
    pub const fn new() -> Self {
        Self {
            calls: 0,
            done: 0,
            again: 0,
            lost: 0,
            spin_done: 0,
            steps: 0,
            wakes: [0; WAKE_CLASSES],
            wake_done: [0; WAKE_CLASSES],
            ctx: [Ctx::new(); MAX_CONTEXTS],
            lat: [0; MAX_SAMPLES],
            lat_len: 0,
            lat_overflow: 0,
            last: None,
        }
    }

    /// A new `Service::wait()` call starts; the previous call's last wake no
    /// longer applies.
    pub fn call(&mut self, k: usize) {
        self.calls = self.calls.wrapping_add(1);
        if let Some(c) = self.ctx.get_mut(k) {
            c.calls = c.calls.wrapping_add(1);
        }
        self.last = None;
    }

    /// The wake class of the most recent `wait_step()` of this call, if any.
    pub fn last(&self) -> Option<Wake> {
        self.last
    }

    /// One `wait_step()` that reached the kernel wait ended with `wake`.
    pub fn wake(&mut self, k: usize, wake: Wake) {
        let i = wake.index();
        self.steps = self.steps.wrapping_add(1);
        self.wakes[i] = self.wakes[i].wrapping_add(1);
        if let Some(c) = self.ctx.get_mut(k) {
            c.wakes[i] = c.wakes[i].wrapping_add(1);
        }
        self.last = Some(wake);
    }

    fn sample(&mut self, cycles: u32) {
        if self.lat_len == MAX_SAMPLES {
            self.lat_overflow = self.lat_overflow.wrapping_add(1);
            return;
        }
        // Sorted insert, so quantiles need no copy or sort at report time.
        let mut at = self.lat_len;
        while at > 0 && self.lat[at - 1] > cycles {
            self.lat[at] = self.lat[at - 1];
            at -= 1;
        }
        self.lat[at] = cycles;
        self.lat_len += 1;
    }

    /// A `WAIT_DONE` return. `wake` is the last wake class if a step preceded
    /// it; `None` is the initial spin or a completion seen on a bare check.
    pub fn done(&mut self, k: usize, cycles: u32, wake: Option<Wake>) {
        self.done = self.done.wrapping_add(1);
        if let Some(c) = self.ctx.get_mut(k) {
            c.done = c.done.wrapping_add(1);
            if let Some(w) = wake {
                c.wake_done[w.index()] = c.wake_done[w.index()].wrapping_add(1);
            }
        }
        if let Some(w) = wake {
            self.wake_done[w.index()] = self.wake_done[w.index()].wrapping_add(1);
        }
        self.sample(cycles);
    }

    /// A `WAIT_DONE` that completed in the initial ~150 µs spin (no wake).
    pub fn done_spin(&mut self, k: usize, cycles: u32) {
        self.spin_done = self.spin_done.wrapping_add(1);
        if let Some(c) = self.ctx.get_mut(k) {
            c.spin_done = c.spin_done.wrapping_add(1);
        }
        self.done(k, cycles, None);
    }

    pub fn again(&mut self, k: usize) {
        self.again = self.again.wrapping_add(1);
        if let Some(c) = self.ctx.get_mut(k) {
            c.again = c.again.wrapping_add(1);
        }
    }

    pub fn lost(&mut self, k: usize) {
        self.lost = self.lost.wrapping_add(1);
        if let Some(c) = self.ctx.get_mut(k) {
            c.lost = c.lost.wrapping_add(1);
        }
    }

    pub fn wake_noprogress(&self, wake: Wake) -> u64 {
        let i = wake.index();
        self.wakes[i].saturating_sub(self.wake_done[i])
    }

    pub fn no_progress(&self) -> u64 {
        let done: u64 = self.wake_done.iter().sum();
        self.steps.saturating_sub(done)
    }

    /// Nearest-rank quantile over the sorted samples (`p` in 0..=100): index
    /// `ceil(p*len/100)-1`. 0 with no samples.
    pub fn quantile(&self, p: usize) -> u32 {
        if self.lat_len == 0 {
            return 0;
        }
        let rank = (p.min(100) * self.lat_len + 99) / 100;
        self.lat[rank.saturating_sub(1).min(self.lat_len - 1)]
    }

    pub fn max(&self) -> u32 {
        if self.lat_len == 0 {
            0
        } else {
            self.lat[self.lat_len - 1]
        }
    }
}

impl Default for WaitStats {
    fn default() -> Self {
        Self::new()
    }
}
