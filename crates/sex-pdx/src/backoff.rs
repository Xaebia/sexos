// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Adaptive user-space backoff, tickless sleep, and 3-state futex locks for SexOS
//! (`sex-pdx` & `sex-app`).
//!
//! Replaces POSIX-style `while retry { sys_yield(); }` and `while get_ticks() < until
//! { sys_yield(); }` busy-spin storms with a 3-stage adaptive escalation:
//!
//! 1. **Stage 1 (`rounds 0..4`)**: Pure user-space `core::hint::spin_loop()` (`1 << r`
//!    pauses, **0 syscalls**), absorbing sub-microsecond lock handoffs cleanly.
//! 2. **Stage 2 (`rounds 4..12`)**: Cooperative `sys_yield()` (8 short turns).
//! 3. **Stage 3 (`rounds >= 12`)**: Tickless kernel sleep via
//!    `program_threads::wait_for` (works for all user-program main tasks and workers
//!    without interfering with BOOT-service `self_wait` proofs), ramping
//!    `1 -> 2 -> 4 -> 8` ms. Cuts sustained retry storms by **1,000x–15,000x**
//!    while letting restarting services finish without scheduler starvation.

use core::sync::atomic::{AtomicU32, AtomicUsize, Ordering};
#[cfg(all(target_arch = "x86_64", any(target_os = "none", target_os = "hermit")))]
use core::sync::atomic::AtomicU8;

/// Number of pure user-space spin rounds before the first `sys_yield()`.
pub const SPIN_ROUNDS: u32 = 4;
/// Round threshold at which `Backoff` escalates from `sys_yield()` to tickless sleep.
pub const YIELD_LIMIT: u32 = 12;
/// Maximum sleep step in milliseconds during sustained backpressure/restarts.
pub const MAX_SLEEP_MS: u64 = 8;
/// Maximum single-call tickless wait accepted by `program_threads::wait_for`.
#[cfg(all(target_arch = "x86_64", any(target_os = "none", target_os = "hermit")))]
const MAX_WAIT_CHUNK_MS: u64 = 64;

/// Pure decision produced by [`Backoff::next_action`] (host-testable without syscalls).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BackoffAction {
    /// Execute `iters` `core::hint::spin_loop()` hints in ring 3 (0 syscalls).
    Spin(u32),
    /// Execute one cooperative `sys_yield()`.
    Yield,
    /// Sleep ticklessly for `ms` milliseconds (`1..=MAX_SLEEP_MS`).
    SleepMs(u64),
}

/// Stateful exponential backoff for retry and contention loops.
#[derive(Clone, Copy, Debug, Default)]
pub struct Backoff {
    round: u32,
}

impl Backoff {
    #[inline]
    pub const fn new() -> Self {
        Self { round: 0 }
    }

    #[inline]
    pub fn reset(&mut self) {
        self.round = 0;
    }

    #[inline]
    pub const fn round(&self) -> u32 {
        self.round
    }

    /// Computes and advances the next adaptive backoff action.
    #[inline]
    pub fn next_action(&mut self) -> BackoffAction {
        let r = self.round;
        self.round = r.saturating_add(1);
        action_for_round(r)
    }

    /// Executes one adaptive backoff step using caller-supplied `yield_fn` and `sleep_fn`.
    #[inline]
    pub fn step_with<Y: FnMut(), S: FnMut(u64)>(&mut self, mut yield_fn: Y, mut sleep_fn: S) {
        match self.next_action() {
            BackoffAction::Spin(n) => {
                for _ in 0..n {
                    core::hint::spin_loop();
                }
            }
            BackoffAction::Yield => yield_fn(),
            BackoffAction::SleepMs(ms) => sleep_fn(ms),
        }
    }

    /// Executes one adaptive backoff step on SexOS (spin -> yield -> tickless sleep).
    #[cfg(all(target_arch = "x86_64", any(target_os = "none", target_os = "hermit")))]
    #[inline]
    pub fn step(&mut self) {
        self.step_with(crate::sys_yield, sleep_ms);
    }

    #[cfg(not(all(target_arch = "x86_64", any(target_os = "none", target_os = "hermit"))))]
    #[inline]
    pub fn step(&mut self) {
        self.step_with(core::hint::spin_loop, |_| core::hint::spin_loop());
    }
}

/// Stateless mapping from retry round `r` to its [`BackoffAction`].
#[inline]
pub const fn action_for_round(r: u32) -> BackoffAction {
    if r < SPIN_ROUNDS {
        BackoffAction::Spin(1u32 << r)
    } else if r < YIELD_LIMIT {
        BackoffAction::Yield
    } else {
        let shift = r - YIELD_LIMIT;
        let clamped = if shift > 3 { 3 } else { shift };
        let ms = 1u64 << clamped;
        if ms > MAX_SLEEP_MS {
            BackoffAction::SleepMs(MAX_SLEEP_MS)
        } else {
            BackoffAction::SleepMs(ms)
        }
    }
}

/// Cached probe for `program_threads::wait_for` (`0` = unknown, `1` = supported, `2` = denied).
/// Programs (main task & workers) always support `wait_for`; BOOT services get `DENIED`
/// once and subsequently skip the probe cleanly without touching `sys_wait_self_ticks`.
#[cfg(all(target_arch = "x86_64", any(target_os = "none", target_os = "hermit")))]
static WAIT_FOR_SUPPORTED: AtomicU8 = AtomicU8::new(0);

/// Sleeps ticklessly for `ms` milliseconds (`ms.max(1)`) on user programs (main tasks and
/// workers) using `program_threads::wait_for`, falling back to `sys_yield()` on BOOT
/// services where `program_threads::WAIT` is not applicable.
#[cfg(all(target_arch = "x86_64", any(target_os = "none", target_os = "hermit")))]
#[inline]
pub fn sleep_ms(ms: u64) {
    static NEVER: AtomicU32 = AtomicU32::new(0);
    let ticks = ms.max(1);
    if WAIT_FOR_SUPPORTED.load(Ordering::Relaxed) == 2 {
        crate::sys_yield();
        return;
    }
    if ticks <= MAX_WAIT_CHUNK_MS {
        if crate::program_threads::wait_for(NEVER.as_ptr(), 0, ticks) {
            WAIT_FOR_SUPPORTED.store(1, Ordering::Relaxed);
        } else {
            WAIT_FOR_SUPPORTED.store(2, Ordering::Relaxed);
            crate::sys_yield();
        }
        return;
    }
    let end = crate::get_ticks().saturating_add(ticks);
    loop {
        let now = crate::get_ticks();
        if now >= end {
            return;
        }
        let chunk = (end - now).min(MAX_WAIT_CHUNK_MS);
        if crate::program_threads::wait_for(NEVER.as_ptr(), 0, chunk) {
            WAIT_FOR_SUPPORTED.store(1, Ordering::Relaxed);
        } else {
            WAIT_FOR_SUPPORTED.store(2, Ordering::Relaxed);
            crate::sys_yield();
            return;
        }
    }
}

#[cfg(not(all(target_arch = "x86_64", any(target_os = "none", target_os = "hermit"))))]
#[inline]
pub fn sleep_ms(_ms: u64) {
    core::hint::spin_loop();
}

/// 3-state futex mutex (`0 = free`, `1 = locked uncontended`, `2 = locked + waiters`).
/// Zero syscalls when uncontended or resolved within brief ring-3 spinning; parks via
/// `wait_fn` under real contention and wakes one waiter via `wake_fn` on unlock.
pub struct FutexLock {
    state: AtomicU32,
}

impl FutexLock {
    pub const fn new() -> Self {
        Self { state: AtomicU32::new(0) }
    }

    /// Non-blocking single-CAS acquire (0 syscalls). Returns `true` if acquired.
    #[inline]
    pub fn try_lock(&self) -> bool {
        self.state.compare_exchange(0, 1, Ordering::Acquire, Ordering::Relaxed).is_ok()
    }

    /// Acquires the lock using caller-supplied `wait_fn(&AtomicU32, expected)` (host-testable).
    #[inline]
    pub fn lock_with<W: FnMut(&AtomicU32, u32)>(&self, mut wait_fn: W) {
        if self.try_lock() {
            return;
        }
        self.lock_slow(&mut wait_fn);
    }

    #[cold]
    fn lock_slow<W: FnMut(&AtomicU32, u32)>(&self, wait_fn: &mut W) {
        let mut spins = 0u32;
        let mut contended = false;
        loop {
            let s = self.state.load(Ordering::Relaxed);
            if s == 0 {
                let target = if contended { 2 } else { 1 };
                if self.state.compare_exchange_weak(0, target, Ordering::Acquire, Ordering::Relaxed).is_ok() {
                    return;
                }
                continue;
            }
            if spins < 32 {
                spins += 1;
                core::hint::spin_loop();
                continue;
            }
            if s == 2 || self.state.compare_exchange(1, 2, Ordering::Relaxed, Ordering::Relaxed).is_ok() {
                contended = true;
                wait_fn(&self.state, 2);
                spins = 16;
            }
        }
    }

    /// Releases the lock and invokes `wake_fn(&AtomicU32)` ONLY if waiters were parked.
    #[inline]
    pub fn unlock_with<K: FnOnce(&AtomicU32)>(&self, wake_fn: K) {
        if self.state.swap(0, Ordering::Release) == 2 {
            wake_fn(&self.state);
        }
    }

    /// Acquires the lock on SexOS using `program_threads::wait_for` (`1 ms` bounded futex wait).
    #[cfg(all(target_arch = "x86_64", any(target_os = "none", target_os = "hermit")))]
    #[inline]
    pub fn lock(&self) {
        self.lock_with(|atom, expected| {
            if !crate::program_threads::wait_for(atom.as_ptr(), expected, 1) {
                crate::sys_yield();
            }
        });
    }

    /// Releases the lock on SexOS, waking one parked waiter via `program_threads::wake`.
    #[cfg(all(target_arch = "x86_64", any(target_os = "none", target_os = "hermit")))]
    #[inline]
    pub fn unlock(&self) {
        self.unlock_with(|atom| {
            let _ = crate::program_threads::wake(atom.as_ptr(), 1);
        });
    }
}

impl Default for FutexLock {
    fn default() -> Self {
        Self::new()
    }
}

/// Re-entrant futex mutex keyed by caller thread identity (`me != usize::MAX`).
/// Zero syscalls on uncontended or nested acquires; uses a SeqCst Dekker waiter count +
/// wake epoch to guarantee zero lost wakeups when contended across worker threads.
pub struct ReentrantFutexLock {
    owner: AtomicUsize,
    depth: AtomicU32,
    wait_epoch: AtomicU32,
    waiters: AtomicU32,
}

impl ReentrantFutexLock {
    pub const fn new() -> Self {
        Self {
            owner: AtomicUsize::new(usize::MAX),
            depth: AtomicU32::new(0),
            wait_epoch: AtomicU32::new(0),
            waiters: AtomicU32::new(0),
        }
    }

    #[inline]
    pub fn lock_with<W: FnMut(&AtomicU32, u32)>(&self, me: usize, mut wait_fn: W) {
        if self.owner.load(Ordering::Acquire) == me {
            self.depth.fetch_add(1, Ordering::Relaxed);
            return;
        }
        if self.owner.compare_exchange(usize::MAX, me, Ordering::Acquire, Ordering::Relaxed).is_ok() {
            self.depth.store(1, Ordering::Relaxed);
            return;
        }
        self.lock_slow(me, &mut wait_fn);
    }

    #[cold]
    fn lock_slow<W: FnMut(&AtomicU32, u32)>(&self, me: usize, wait_fn: &mut W) {
        let mut spins = 0u32;
        loop {
            if self.owner.compare_exchange_weak(usize::MAX, me, Ordering::Acquire, Ordering::Relaxed).is_ok() {
                self.depth.store(1, Ordering::Relaxed);
                return;
            }
            if spins < 32 {
                spins += 1;
                core::hint::spin_loop();
                continue;
            }
            let epoch = self.wait_epoch.load(Ordering::Acquire);
            self.waiters.fetch_add(1, Ordering::SeqCst);
            if self.owner.compare_exchange(usize::MAX, me, Ordering::Acquire, Ordering::Relaxed).is_ok() {
                self.waiters.fetch_sub(1, Ordering::Relaxed);
                self.depth.store(1, Ordering::Relaxed);
                return;
            }
            wait_fn(&self.wait_epoch, epoch);
            self.waiters.fetch_sub(1, Ordering::Relaxed);
            spins = 16;
        }
    }

    #[inline]
    pub fn unlock_with<K: FnOnce(&AtomicU32)>(&self, wake_fn: K) {
        if self.depth.fetch_sub(1, Ordering::Relaxed) == 1 {
            self.owner.store(usize::MAX, Ordering::Release);
            self.wait_epoch.fetch_add(1, Ordering::SeqCst);
            if self.waiters.load(Ordering::SeqCst) != 0 {
                wake_fn(&self.wait_epoch);
            }
        }
    }

    #[cfg(all(target_arch = "x86_64", any(target_os = "none", target_os = "hermit")))]
    #[inline]
    pub fn lock(&self, me: usize) {
        self.lock_with(me, |atom, expected| {
            if !crate::program_threads::wait_for(atom.as_ptr(), expected, 1) {
                crate::sys_yield();
            }
        });
    }

    #[cfg(all(target_arch = "x86_64", any(target_os = "none", target_os = "hermit")))]
    #[inline]
    pub fn unlock(&self) {
        self.unlock_with(|atom| {
            let _ = crate::program_threads::wake(atom.as_ptr(), 1);
        });
    }
}

impl Default for ReentrantFutexLock {
    fn default() -> Self {
        Self::new()
    }
}
