// SPDX-License-Identifier: GPL-3.0-only
//! Cross-vendor Ring-3 monitored doorbell wait HAL (`WaitDoorbell` / `DoorbellLine`).
//!
//! Eliminates Ring-0 syscall overhead on cross-domain `sex-io-ring` wakeups across both
//! Intel and AMD silicon while preserving strict cache-line isolation against shared-line
//! covert channels (e.g. *(M)WAIT for It*):
//!
//! - **Intel `WAITPKG`** (`CPUID.(EAX=7, ECX=0):ECX[bit 5]`): `UMONITOR` + `UMWAIT` (`C0.1`)
//!   + `TPAUSE` (`C0.1`), e.g. Intel Tiger Lake / Alder Lake / Raptor Lake (Dell x17).
//! - **AMD `MONITORX`** (`CPUID.(EAX=0x8000_0001):ECX[bit 29]`): `MONITORX` + `MWAITX` with
//!   hardware TSC countdown timer (`ECX[1] = 1`, `EBX = max_tsc_delta`), e.g. AMD Zen / Zen 5
//!   (ASUS TUF A14).
//! - **Portable fallback**: `core::hint::spin_loop()` (`PAUSE` on x86-64, `YIELD`/`ISB` on
//!   AArch64) on CPUs without Ring-3 address-monitoring instructions.
//!
//! All x86-64 instructions are emitted via verified raw opcode `.byte` sequences with explicit
//! register constraints so `x86_64-unknown-none`, `x86_64-sex`, and `x86_64-sex-std` targets
//! compile cleanly without requiring `-C target-feature=+waitpkg` or `+mwaitx`.

use core::sync::atomic::{AtomicU32, AtomicU8, Ordering};

use crate::CACHE_LINE_SIZE;

/// Intel `CPUID.(EAX=7, ECX=0):ECX` feature bit for `WAITPKG` (`UMONITOR`/`UMWAIT`/`TPAUSE`).
pub const CPUID_LEAF7_ECX_WAITPKG_BIT: u32 = 1 << 5;

/// AMD `CPUID.(EAX=0x8000_0001):ECX` feature bit for `MONITORX`/`MWAITX`.
pub const CPUID_EXT1_ECX_MONITORX_BIT: u32 = 1 << 29;

/// Intel `UMWAIT`/`TPAUSE` control operand selecting `C0.1` (faster wakeup, always permitted
/// regardless of `IA32_UMWAIT_CONTROL[0]`).
pub const UMWAIT_CONTROL_C01: u32 = 1;

/// Intel `UMWAIT`/`TPAUSE` control operand selecting `C0.2` (deeper power savings; automatically
/// demoted to `C0.1` by hardware if `IA32_UMWAIT_CONTROL[0] == 1`).
pub const UMWAIT_CONTROL_C02: u32 = 0;

/// AMD `MWAITX` `EAX` hint disabling deep C-states (`C0`, fastest wakeup latency).
pub const MWAITX_HINT_C0: u32 = 0xF0;

/// AMD `MWAITX` `EAX` hint requesting shallow `C1` wait state.
pub const MWAITX_HINT_C1: u32 = 0x00;

/// AMD `MWAITX` `ECX` extension bit enabling the 32-bit hardware TSC countdown timer in `EBX`.
pub const MWAITX_ECX_TIMER_ENABLE: u32 = 1 << 1;

/// Default Tier-1 hot `spin_loop()` iteration count (~10-30 ns burst before hardware monitor).
pub const DEFAULT_HOT_SPINS: u32 = 64;

/// Default Tier-2 Ring-3 hardware monitor TSC budget (~4-8 us on 2-4 GHz silicon).
pub const DEFAULT_MAX_TSC_DELTA: u64 = 16_000;

/// Default maximum Tier-2 hardware monitor re-arm rounds (bounds spurious wakeups / fallback).
pub const DEFAULT_MAX_MONITOR_ROUNDS: u32 = 16;

/// Default Tier-3 cooperative yield attempts before returning [`WaitOutcome::TimedOut`].
pub const DEFAULT_TIER3_YIELDS: u32 = 1;

const BACKEND_UNINIT: u8 = 0xFF;

static CACHED_BACKEND: AtomicU8 = AtomicU8::new(BACKEND_UNINIT);

/// Active Ring-3 hardware wait backend detected at runtime.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum WaitBackend {
    /// Portable `core::hint::spin_loop()` fallback.
    PauseSpin = 0,
    /// Intel `WAITPKG` (`UMONITOR` / `UMWAIT C0.1` / `TPAUSE`).
    IntelWaitpkg = 1,
    /// AMD `MONITORX` / `MWAITX` with hardware TSC countdown timer.
    AmdMonitorx = 2,
}

impl WaitBackend {
    #[inline]
    const fn from_raw(raw: u8) -> Self {
        match raw {
            1 => Self::IntelWaitpkg,
            2 => Self::AmdMonitorx,
            _ => Self::PauseSpin,
        }
    }

    /// Returns `true` if this backend uses Ring-3 cache-line hardware monitoring.
    #[inline]
    pub const fn has_hardware_monitor(self) -> bool {
        matches!(self, Self::IntelWaitpkg | Self::AmdMonitorx)
    }
}

/// Pure CPUID feature-bit classifier for [`WaitBackend`].
///
/// Exposed for deterministic cross-architecture unit testing and diagnostics:
/// - Prefers [`WaitBackend::IntelWaitpkg`] when `max_basic_leaf >= 7` and
///   `leaf7_ecx & CPUID_LEAF7_ECX_WAITPKG_BIT != 0`.
/// - Otherwise selects [`WaitBackend::AmdMonitorx`] when `max_ext_leaf >= 0x8000_0001` and
///   `ext1_ecx & CPUID_EXT1_ECX_MONITORX_BIT != 0`.
/// - Otherwise returns [`WaitBackend::PauseSpin`].
#[inline]
pub const fn detect_wait_backend_from_cpuid(
    max_basic_leaf: u32,
    leaf7_ecx: u32,
    max_ext_leaf: u32,
    ext1_ecx: u32,
) -> WaitBackend {
    if max_basic_leaf >= 7 && (leaf7_ecx & CPUID_LEAF7_ECX_WAITPKG_BIT) != 0 {
        WaitBackend::IntelWaitpkg
    } else if max_ext_leaf >= 0x8000_0001 && (ext1_ecx & CPUID_EXT1_ECX_MONITORX_BIT) != 0 {
        WaitBackend::AmdMonitorx
    } else {
        WaitBackend::PauseSpin
    }
}

/// Probes CPUID directly (without consulting the process-wide cache) to identify the
/// best Ring-3 wait backend supported by the current CPU.
#[inline]
pub fn probe_wait_backend_raw() -> WaitBackend {
    #[cfg(target_arch = "x86_64")]
    {
        let max_basic = core::arch::x86_64::__cpuid(0).eax;
        let leaf7_ecx = if max_basic >= 7 {
            core::arch::x86_64::__cpuid_count(7, 0).ecx
        } else {
            0
        };
        let max_ext = core::arch::x86_64::__cpuid(0x8000_0000).eax;
        let ext1_ecx = if max_ext >= 0x8000_0001 {
            core::arch::x86_64::__cpuid_count(0x8000_0001, 0).ecx
        } else {
            0
        };
        detect_wait_backend_from_cpuid(max_basic, leaf7_ecx, max_ext, ext1_ecx)
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        WaitBackend::PauseSpin
    }
}

/// Detects the active Ring-3 wait backend using runtime `CPUID` probing, caching the
/// immutable hardware capability for O(1) lock-free reads on subsequent calls.
#[inline]
pub fn detect_wait_backend() -> WaitBackend {
    let cached = CACHED_BACKEND.load(Ordering::Relaxed);
    if cached != BACKEND_UNINIT {
        return WaitBackend::from_raw(cached);
    }
    let probed = probe_wait_backend_raw();
    CACHED_BACKEND.store(probed as u8, Ordering::Relaxed);
    probed
}

/// Adaptive wait tier that observed a doorbell state transition.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum WaitTier {
    /// Observed immediately before entering Tier 1 spinning.
    Immediate = 0,
    /// Observed during Tier 1 hot `spin_loop()` burst.
    HotSpin = 1,
    /// Observed during Tier 2 Ring-3 hardware monitor (`UMWAIT` / `MWAITX`).
    HardwareMonitor = 2,
    /// Observed during Tier 2 portable `PauseSpin` fallback loop.
    PauseFallback = 3,
    /// Observed during Tier 3 cooperative `yield_fn` escalation.
    Yielded = 4,
}

/// Result of [`DoorbellLine::wait_until_ne`] or [`WaitDoorbell::wait_until_ne`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WaitOutcome {
    /// Doorbell changed from `expected` to `value`.
    Woken {
        /// New doorbell value observed (`value != expected`).
        value: u32,
        /// Tier that observed the change.
        tier: WaitTier,
        /// Effective backend selected for Tier 2.
        backend: WaitBackend,
    },
    /// Doorbell stayed equal to `expected` past Tier 1, Tier 2, and any Tier 3 yields.
    /// The caller should yield/sleep via a kernel notification object.
    TimedOut,
}

impl WaitOutcome {
    /// Returns `true` if the doorbell changed before timing out.
    #[inline]
    pub const fn is_woken(self) -> bool {
        matches!(self, Self::Woken { .. })
    }

    /// Returns `true` if the wait timed out without observing a change.
    #[inline]
    pub const fn is_timed_out(self) -> bool {
        matches!(self, Self::TimedOut)
    }

    /// Returns the new doorbell value if woken, or `None` on timeout.
    #[inline]
    pub const fn value(self) -> Option<u32> {
        match self {
            Self::Woken { value, .. } => Some(value),
            Self::TimedOut => None,
        }
    }

    /// Returns the tier that observed the wakeup, or `None` on timeout.
    #[inline]
    pub const fn tier(self) -> Option<WaitTier> {
        match self {
            Self::Woken { tier, .. } => Some(tier),
            Self::TimedOut => None,
        }
    }
}

/// Tuning parameters for adaptive 3-tier doorbell waiting.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WaitPolicy {
    /// Tier 1: hot `core::hint::spin_loop()` iterations before escalating to Tier 2.
    pub hot_spins: u32,
    /// Tier 2: maximum Ring-3 monitored sleep duration in TSC ticks
    /// (`rdtsc + max_tsc_delta` on Intel `UMWAIT`, `EBX` countdown on AMD `MWAITX`).
    pub max_tsc_delta: u64,
    /// Maximum Tier-2 re-arm rounds (bounds spurious wakeups and `PauseSpin` fallback loops).
    pub max_monitor_rounds: u32,
    /// Optional backend override. Requesting a hardware backend unsupported by this CPU
    /// safely downgrades to [`WaitBackend::PauseSpin`] to prevent `#UD` faults.
    pub backend_override: Option<WaitBackend>,
    /// Intel `UMWAIT` control register (`UMWAIT_CONTROL_C01` or `UMWAIT_CONTROL_C02`).
    /// Bits `31:1` are always masked to zero before issuing `UMWAIT`.
    pub umwait_control: u32,
    /// AMD `MWAITX` `EAX` power-state hint (`MWAITX_HINT_C0` or `MWAITX_HINT_C1`).
    pub mwaitx_hint: u32,
    /// Tier 3: cooperative `yield_fn` calls to perform before returning [`WaitOutcome::TimedOut`].
    /// Set to `0` to return [`WaitOutcome::TimedOut`] immediately after Tier 2 expires.
    pub tier3_yields: u32,
}

impl WaitPolicy {
    /// Balanced low-latency default policy (64 hot spins, 16k TSC Tier-2 monitor, 1 Tier-3 yield).
    pub const fn default_low_latency() -> Self {
        Self {
            hot_spins: DEFAULT_HOT_SPINS,
            max_tsc_delta: DEFAULT_MAX_TSC_DELTA,
            max_monitor_rounds: DEFAULT_MAX_MONITOR_ROUNDS,
            backend_override: None,
            umwait_control: UMWAIT_CONTROL_C01,
            mwaitx_hint: MWAITX_HINT_C0,
            tier3_yields: DEFAULT_TIER3_YIELDS,
        }
    }

    /// Returns a policy that escalates directly to [`WaitOutcome::TimedOut`] after Tier 2
    /// without invoking `yield_fn` (for callers that block on a kernel notification directly).
    pub const fn no_yield() -> Self {
        Self {
            tier3_yields: 0,
            ..Self::default_low_latency()
        }
    }

    /// Resolves the effective wait backend for this CPU, never enabling a hardware instruction
    /// unsupported by the detected silicon.
    #[inline]
    pub fn effective_backend(&self) -> WaitBackend {
        let detected = detect_wait_backend();
        match self.backend_override {
            None => detected,
            Some(WaitBackend::PauseSpin) => WaitBackend::PauseSpin,
            Some(requested) if requested == detected => requested,
            Some(_) => WaitBackend::PauseSpin,
        }
    }
}

impl Default for WaitPolicy {
    #[inline]
    fn default() -> Self {
        Self::default_low_latency()
    }
}

/// Private, 64-byte cache-line-aligned pairwise doorbell atomic (`AtomicU32`).
///
/// Occupying an entire dedicated 64-byte hardware cache line prevents false-sharing wakeup
/// storms and structurally eliminates the *(M)WAIT for It* shared-cache-line covert channel
/// between unrelated Ring-3 domains sharing an address space.
#[repr(C, align(64))]
pub struct DoorbellLine {
    seq: AtomicU32,
    _pad: [u8; CACHE_LINE_SIZE - core::mem::size_of::<AtomicU32>()],
}

impl DoorbellLine {
    /// Creates a new isolated doorbell initialized to `initial`.
    #[inline]
    pub const fn new(initial: u32) -> Self {
        Self {
            seq: AtomicU32::new(initial),
            _pad: [0u8; CACHE_LINE_SIZE - core::mem::size_of::<AtomicU32>()],
        }
    }

    /// Loads the current doorbell value with `Ordering::Acquire`.
    #[inline]
    pub fn load(&self) -> u32 {
        self.seq.load(Ordering::Acquire)
    }

    /// Loads the current doorbell value with `Ordering::Relaxed`.
    #[inline]
    pub fn load_relaxed(&self) -> u32 {
        self.seq.load(Ordering::Relaxed)
    }

    /// Stores a new doorbell value with `Ordering::Release`, triggering any armed
    /// `UMONITOR`/`MONITORX` hardware waiter on this cache line.
    #[inline]
    pub fn store(&self, value: u32) {
        self.seq.store(value, Ordering::Release);
    }

    /// Atomically increments the doorbell sequence counter (`Ordering::Release`) and returns
    /// the new sequence value, waking any peer waiting on the previous value.
    #[inline]
    pub fn ring(&self) -> u32 {
        self.seq.fetch_add(1, Ordering::Release).wrapping_add(1)
    }

    /// Returns a raw pointer to the monitored 32-bit doorbell word (guaranteed 64-byte aligned).
    #[inline]
    pub fn as_ptr(&self) -> *const u32 {
        (&self.seq as *const AtomicU32).cast::<u32>()
    }

    /// Adaptive 3-tier Ring-3 wait until this doorbell differs from `expected`.
    ///
    /// 1. **Tier 1 (Hot Spin):** Executes up to `policy.hot_spins` `spin_loop()` iterations
    ///    for ~10-30 ns wakeups.
    /// 2. **Tier 2 (Ring-3 Hardware Monitor):** On Intel `WAITPKG`, arms `UMONITOR` on this
    ///    private cache line, re-checks the atomic (preventing lost wakeups), and sleeps in
    ///    `UMWAIT C0.1` capped at `rdtsc + max_tsc_delta`. On AMD `MONITORX`, arms `MONITORX`,
    ///    re-checks, and sleeps in `MWAITX` with hardware timer `EBX = remaining_tsc`. On CPUs
    ///    without Ring-3 wait support, executes bounded `spin_loop()` fallback polls.
    /// 3. **Tier 3 (Yield / Timeout):** Invokes `yield_fn` up to `policy.tier3_yields` times,
    ///    re-checking after each call; if still equal to `expected`, returns
    ///    [`WaitOutcome::TimedOut`] so the caller can sleep cleanly on a kernel notification.
    #[inline]
    pub fn wait_until_ne<F: FnMut()>(
        &self,
        expected: u32,
        policy: WaitPolicy,
        yield_fn: F,
    ) -> WaitOutcome {
        let backend = policy.effective_backend();
        let initial = self.load();
        if initial != expected {
            return WaitOutcome::Woken {
                value: initial,
                tier: WaitTier::Immediate,
                backend,
            };
        }
        self.wait_until_ne_slow(expected, policy, backend, yield_fn)
    }

    #[cold]
    #[inline(never)]
    fn wait_until_ne_slow<F: FnMut()>(
        &self,
        expected: u32,
        policy: WaitPolicy,
        backend: WaitBackend,
        mut yield_fn: F,
    ) -> WaitOutcome {
        // Tier 1: Hot spin burst (~10-30 ns wakeup) using Relaxed polling, promoting to
        // a single Acquire load only once a state transition is observed.
        for _ in 0..policy.hot_spins {
            core::hint::spin_loop();
            if self.load_relaxed() != expected {
                let v = self.load();
                if v != expected {
                    return WaitOutcome::Woken {
                        value: v,
                        tier: WaitTier::HotSpin,
                        backend,
                    };
                }
            }
        }

        // Tier 2: Ring-3 hardware monitored wait (zero Ring-0 syscall).
        if policy.max_tsc_delta > 0 && policy.max_monitor_rounds > 0 {
            if let Some(outcome) = self.wait_tier2(expected, policy, backend) {
                return outcome;
            }
        }

        // Tier 3: Optional cooperative yields, then return TimedOut for kernel sleep.
        for _ in 0..policy.tier3_yields {
            yield_fn();
            let v = self.load();
            if v != expected {
                return WaitOutcome::Woken {
                    value: v,
                    tier: WaitTier::Yielded,
                    backend,
                };
            }
        }

        WaitOutcome::TimedOut
    }

    #[inline]
    fn wait_tier2(
        &self,
        expected: u32,
        policy: WaitPolicy,
        backend: WaitBackend,
    ) -> Option<WaitOutcome> {
        #[cfg(target_arch = "x86_64")]
        match backend {
            WaitBackend::IntelWaitpkg => {
                // SAFETY: `effective_backend()` verified `CPUID.07H.0H:ECX.WAITPKG[bit 5] == 1`,
                // `self.as_ptr()` points to our live 64B-aligned atomic, and `control` is masked
                // to bit 0 (`C0.1`/`C0.2`) so reserved bits 31:1 are strictly zero.
                let start = x86_hw::rdtsc();
                let deadline = start.wrapping_add(policy.max_tsc_delta);
                let control = policy.umwait_control & 1;

                for _ in 0..policy.max_monitor_rounds {
                    unsafe {
                        x86_hw::umonitor(self.as_ptr());
                    }
                    let v = self.load();
                    if v != expected {
                        return Some(WaitOutcome::Woken {
                            value: v,
                            tier: WaitTier::HardwareMonitor,
                            backend,
                        });
                    }
                    if x86_hw::rdtsc().wrapping_sub(start) >= policy.max_tsc_delta {
                        break;
                    }
                    let timed_out = unsafe { x86_hw::umwait(deadline, control) };
                    let v = self.load();
                    if v != expected {
                        return Some(WaitOutcome::Woken {
                            value: v,
                            tier: WaitTier::HardwareMonitor,
                            backend,
                        });
                    }
                    if timed_out || x86_hw::rdtsc().wrapping_sub(start) >= policy.max_tsc_delta {
                        break;
                    }
                }
                None
            }
            WaitBackend::AmdMonitorx => {
                // SAFETY: `effective_backend()` verified `CPUID.8000_0001H:ECX.MONITORX[bit 29] == 1`,
                // `self.as_ptr()` is a live 64B-aligned address, `ECX` uses only `MWAITX_ECX_TIMER_ENABLE`,
                // and `timer_ebx` is clamped to `>= 1` so the hardware timer is never disabled.
                let start = x86_hw::rdtsc();

                for _ in 0..policy.max_monitor_rounds {
                    unsafe {
                        x86_hw::monitorx(self.as_ptr());
                    }
                    let v = self.load();
                    if v != expected {
                        return Some(WaitOutcome::Woken {
                            value: v,
                            tier: WaitTier::HardwareMonitor,
                            backend,
                        });
                    }
                    let elapsed = x86_hw::rdtsc().wrapping_sub(start);
                    if elapsed >= policy.max_tsc_delta {
                        break;
                    }
                    let remaining = policy.max_tsc_delta - elapsed;
                    let timer_ebx = remaining.min(u32::MAX as u64).max(1) as u32;
                    unsafe {
                        x86_hw::mwaitx(policy.mwaitx_hint, MWAITX_ECX_TIMER_ENABLE, timer_ebx);
                    }
                    let v = self.load();
                    if v != expected {
                        return Some(WaitOutcome::Woken {
                            value: v,
                            tier: WaitTier::HardwareMonitor,
                            backend,
                        });
                    }
                    if x86_hw::rdtsc().wrapping_sub(start) >= policy.max_tsc_delta {
                        break;
                    }
                }
                None
            }
            WaitBackend::PauseSpin => {
                let start = x86_hw::rdtsc();
                for _ in 0..policy.max_monitor_rounds {
                    core::hint::spin_loop();
                    if self.load_relaxed() != expected {
                        let v = self.load();
                        if v != expected {
                            return Some(WaitOutcome::Woken {
                                value: v,
                                tier: WaitTier::PauseFallback,
                                backend,
                            });
                        }
                    }
                    if x86_hw::rdtsc().wrapping_sub(start) >= policy.max_tsc_delta {
                        break;
                    }
                }
                None
            }
        }

        #[cfg(not(target_arch = "x86_64"))]
        {
            for _ in 0..policy.max_monitor_rounds {
                core::hint::spin_loop();
                if self.load_relaxed() != expected {
                    let v = self.load();
                    if v != expected {
                        return Some(WaitOutcome::Woken {
                            value: v,
                            tier: WaitTier::PauseFallback,
                            backend,
                        });
                    }
                }
            }
            None
        }
    }
}

impl Default for DoorbellLine {
    #[inline]
    fn default() -> Self {
        Self::new(0)
    }
}

/// Cross-vendor Ring-3 `WaitDoorbell` HAL pairing a detected hardware backend with a [`WaitPolicy`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WaitDoorbell {
    backend: WaitBackend,
    policy: WaitPolicy,
}

impl WaitDoorbell {
    /// Detects the active CPU wait backend via runtime `CPUID` and initializes default policy.
    #[inline]
    pub fn detect() -> Self {
        let policy = WaitPolicy::default();
        Self {
            backend: policy.effective_backend(),
            policy,
        }
    }

    /// Constructs a HAL instance with a custom [`WaitPolicy`], gating any backend override
    /// against actual hardware support.
    #[inline]
    pub fn with_policy(policy: WaitPolicy) -> Self {
        Self {
            backend: policy.effective_backend(),
            policy,
        }
    }

    /// Returns the effective hardware wait backend active on this CPU.
    #[inline]
    pub const fn backend(&self) -> WaitBackend {
        self.backend
    }

    /// Returns the configured [`WaitPolicy`].
    #[inline]
    pub const fn policy(&self) -> WaitPolicy {
        self.policy
    }

    /// Waits on `line` until its value differs from `expected` using this HAL's policy and
    /// pre-resolved hardware backend (zero global atomic probe on the hot path).
    #[inline]
    pub fn wait_until_ne<F: FnMut()>(
        &self,
        line: &DoorbellLine,
        expected: u32,
        yield_fn: F,
    ) -> WaitOutcome {
        let initial = line.load();
        if initial != expected {
            return WaitOutcome::Woken {
                value: initial,
                tier: WaitTier::Immediate,
                backend: self.backend,
            };
        }
        line.wait_until_ne_slow(expected, self.policy, self.backend, yield_fn)
    }

    /// Performs a bounded Ring-3 timed pause without monitoring a shared peer doorbell:
    /// - Intel `WAITPKG`: issues `TPAUSE` (`C0.1`/`C0.2`) until `rdtsc + tsc_delta`.
    /// - AMD `MONITORX`: arms `MONITORX` on a private stack-local `DoorbellLine` and issues
    ///   `MWAITX` with timer `EBX = tsc_delta`.
    /// - Fallback: executes bounded `core::hint::spin_loop()` pauses.
    #[inline]
    pub fn timed_pause(&self, tsc_delta: u64) {
        if tsc_delta == 0 {
            return;
        }
        #[cfg(target_arch = "x86_64")]
        match self.backend {
            WaitBackend::IntelWaitpkg => {
                // SAFETY: `self.backend` was verified via CPUID WAITPKG bit 5, and `control`
                // has reserved bits 31:1 masked to zero.
                let deadline = x86_hw::rdtsc().wrapping_add(tsc_delta);
                let control = self.policy.umwait_control & 1;
                unsafe {
                    let _ = x86_hw::tpause(deadline, control);
                }
            }
            WaitBackend::AmdMonitorx => {
                // SAFETY: `self.backend` was verified via CPUID MONITORX bit 29; `scratch` is
                // a private 64B-aligned stack line not shared with any other thread, and
                // `timer_ebx >= 1` ensures the hardware timer fires.
                let scratch = DoorbellLine::new(0);
                let timer_ebx = tsc_delta.min(u32::MAX as u64).max(1) as u32;
                unsafe {
                    x86_hw::monitorx(scratch.as_ptr());
                    x86_hw::mwaitx(self.policy.mwaitx_hint, MWAITX_ECX_TIMER_ENABLE, timer_ebx);
                }
            }
            WaitBackend::PauseSpin => {
                let start = x86_hw::rdtsc();
                let cap = tsc_delta.min(1024);
                for _ in 0..cap {
                    core::hint::spin_loop();
                    if x86_hw::rdtsc().wrapping_sub(start) >= tsc_delta {
                        break;
                    }
                }
            }
        }

        #[cfg(not(target_arch = "x86_64"))]
        {
            let cap = tsc_delta.min(1024);
            for _ in 0..cap {
                core::hint::spin_loop();
            }
        }
    }
}

impl Default for WaitDoorbell {
    #[inline]
    fn default() -> Self {
        Self::detect()
    }
}

/// Low-level x86-64 Ring-3 wait instructions encoded via verified raw opcode bytes so default
/// `x86_64` / `x86_64-sex` / `x86_64-sex-std` targets compile cleanly without `-C target-feature`.
#[cfg(target_arch = "x86_64")]
mod x86_hw {
    use core::arch::asm;

    /// Reads the 64-bit Time Stamp Counter (`RDTSC`).
    #[inline(always)]
    pub fn rdtsc() -> u64 {
        let lo: u32;
        let hi: u32;
        // SAFETY: `rdtsc` is universally available in Ring-3 on x86-64 (unless CR4.TSD=1,
        // which SexOS does not set for userspace).
        unsafe {
            asm!(
                "rdtsc",
                out("eax") lo,
                out("edx") hi,
                options(nomem, nostack, preserves_flags),
            );
        }
        ((hi as u64) << 32) | (lo as u64)
    }

    /// Intel `UMONITOR rax` (`F3 0F AE F0`): arms Ring-3 address monitoring on the cache line
    /// containing `addr`.
    ///
    /// # Safety
    /// Caller must have verified `CPUID.(EAX=7, ECX=0):ECX[bit 5] == 1` (`WAITPKG`) and that
    /// `addr` points to valid readable memory.
    #[inline(always)]
    pub unsafe fn umonitor(addr: *const u32) {
        // Omit `nomem` so LLVM cannot hoist or sink monitored atomic loads across `umonitor`.
        asm!(
            ".byte 0xf3, 0x0f, 0xae, 0xf0",
            in("rax") addr,
            options(nostack, preserves_flags),
        );
    }

    /// Intel `UMWAIT ecx` (`F2 0F AE F1`): enters low-power wait state (`control` bit 0:
    /// `1` = `C0.1`, `0` = `C0.2`) until a store hits the `UMONITOR`ed cache line or TSC
    /// reaches `deadline` (`EDX:EAX`). Returns `true` if `CF == 1` (timeout reached).
    ///
    /// # Safety
    /// Caller must have verified `WAITPKG` support and ensured `(control & !1) == 0`.
    #[inline(always)]
    pub unsafe fn umwait(deadline: u64, control: u32) -> bool {
        let lo = deadline as u32;
        let hi = (deadline >> 32) as u32;
        let cf: u8;
        asm!(
            ".byte 0xf2, 0x0f, 0xae, 0xf1",
            "setc {cf}",
            in("eax") lo,
            in("edx") hi,
            in("ecx") control & 1,
            cf = lateout(reg_byte) cf,
            options(nostack),
        );
        cf != 0
    }

    /// Intel `TPAUSE ecx` (`66 0F AE F1`): enters timed Ring-3 low-power pause (`control`
    /// bit 0: `1` = `C0.1`, `0` = `C0.2`) until TSC reaches `deadline` (`EDX:EAX`).
    /// Returns `true` if `CF == 1` (timeout reached).
    ///
    /// # Safety
    /// Caller must have verified `WAITPKG` support and ensured `(control & !1) == 0`.
    #[inline(always)]
    pub unsafe fn tpause(deadline: u64, control: u32) -> bool {
        let lo = deadline as u32;
        let hi = (deadline >> 32) as u32;
        let cf: u8;
        asm!(
            ".byte 0x66, 0x0f, 0xae, 0xf1",
            "setc {cf}",
            in("eax") lo,
            in("edx") hi,
            in("ecx") control & 1,
            cf = lateout(reg_byte) cf,
            options(nostack),
        );
        cf != 0
    }

    /// AMD `MONITORX` (`0F 01 FA`): arms Ring-3 address monitoring on the cache line
    /// containing `addr` (`RAX = addr`, `ECX = 0`, `EDX = 0`).
    ///
    /// # Safety
    /// Caller must have verified `CPUID.(EAX=0x8000_0001):ECX[bit 29] == 1` (`MONITORX`)
    /// and that `addr` points to valid readable memory.
    #[inline(always)]
    pub unsafe fn monitorx(addr: *const u32) {
        // Omit `nomem` so LLVM cannot reorder monitored atomic loads across `monitorx`.
        asm!(
            ".byte 0x0f, 0x01, 0xfa",
            in("rax") addr,
            in("ecx") 0u32,
            in("edx") 0u32,
            options(nostack, preserves_flags),
        );
    }

    /// AMD `MWAITX` (`0F 01 FB`): enters Ring-3 monitored wait with optional hardware TSC
    /// countdown timer in `EBX`.
    ///
    /// Uses `xchg {tmp}, rbx` around `mwaitx` to satisfy LLVM's reserved-`rbx` constraint in
    /// PIC builds (`x86_64-sex-std` / `x86_64-sex-std-so`) with zero stack touches (`nostack`).
    ///
    /// # Safety
    /// Caller must have verified `MONITORX` support, passed valid `extensions` (bits `31:2`
    /// zero), and ensured `timer_ebx >= 1` when `MWAITX_ECX_TIMER_ENABLE` is set.
    #[inline(always)]
    pub unsafe fn mwaitx(hints: u32, extensions: u32, timer_ebx: u32) {
        asm!(
            "xchg {tmp}, rbx",
            ".byte 0x0f, 0x01, 0xfb",
            "xchg {tmp}, rbx",
            tmp = inout(reg) timer_ebx as u64 => _,
            in("eax") hints & 0xFF,
            in("ecx") extensions & 0x3,
            options(nostack),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::mem::{align_of, size_of};
    use std::sync::Arc;
    use std::thread;
    use std::time::Duration;

    #[test]
    fn doorbell_line_is_isolated_64_byte_cache_line() {
        assert_eq!(size_of::<DoorbellLine>(), 64);
        assert_eq!(align_of::<DoorbellLine>(), 64);

        // Two adjacent DoorbellLines in an array must sit strictly 64 bytes apart.
        let pair = [DoorbellLine::new(0), DoorbellLine::new(0)];
        let p0 = pair[0].as_ptr() as usize;
        let p1 = pair[1].as_ptr() as usize;
        assert_eq!(p0 % 64, 0);
        assert_eq!(p1 % 64, 0);
        assert_eq!(p1 - p0, 64);
    }

    #[test]
    fn cpuid_classifier_identifies_intel_amd_and_fallback() {
        // Intel Tiger Lake / Alder Lake (Dell x17): leaf 7 ECX bit 5 set.
        assert_eq!(
            detect_wait_backend_from_cpuid(0x16, CPUID_LEAF7_ECX_WAITPKG_BIT, 0x8000_0008, 0),
            WaitBackend::IntelWaitpkg
        );
        // AMD Zen 5 (ASUS TUF A14): ext leaf 0x8000_0001 ECX bit 29 set.
        assert_eq!(
            detect_wait_backend_from_cpuid(0x10, 0, 0x8000_0026, CPUID_EXT1_ECX_MONITORX_BIT),
            WaitBackend::AmdMonitorx
        );
        // Legacy CPU lacking leaf 7 and MONITORX bit -> PauseSpin.
        assert_eq!(
            detect_wait_backend_from_cpuid(6, CPUID_LEAF7_ECX_WAITPKG_BIT, 0x8000_0000, CPUID_EXT1_ECX_MONITORX_BIT),
            WaitBackend::PauseSpin
        );
        // Neither bit set -> PauseSpin.
        assert_eq!(
            detect_wait_backend_from_cpuid(0x16, 0, 0x8000_0008, 0),
            WaitBackend::PauseSpin
        );
        // Runtime detection always succeeds and caches cleanly.
        let first = detect_wait_backend();
        let second = detect_wait_backend();
        assert_eq!(first, second);
    }

    #[test]
    fn adaptive_wait_immediate_timeout_and_yield_paths() {
        let doorbell = DoorbellLine::new(42);
        let policy = WaitPolicy {
            hot_spins: 8,
            max_tsc_delta: 200,
            max_monitor_rounds: 4,
            backend_override: Some(WaitBackend::PauseSpin),
            umwait_control: UMWAIT_CONTROL_C01,
            mwaitx_hint: MWAITX_HINT_C0,
            tier3_yields: 2,
        };

        // Already changed -> Immediate wakeup, zero yields.
        let mut yields = 0u32;
        let immediate = doorbell.wait_until_ne(41, policy, || yields += 1);
        assert_eq!(
            immediate,
            WaitOutcome::Woken {
                value: 42,
                tier: WaitTier::Immediate,
                backend: WaitBackend::PauseSpin,
            }
        );
        assert_eq!(yields, 0);

        // Unchanged -> exhausts Tier 1 + Tier 2 + 2 Tier-3 yields -> TimedOut.
        let timed_out = doorbell.wait_until_ne(42, policy, || yields += 1);
        assert_eq!(timed_out, WaitOutcome::TimedOut);
        assert!(timed_out.is_timed_out());
        assert_eq!(yields, 2);

        // Tier 3 yield triggers state change -> Woken(Yielded).
        let mut trigger_calls = 0u32;
        let woken_on_yield = doorbell.wait_until_ne(42, policy, || {
            trigger_calls += 1;
            if trigger_calls == 2 {
                doorbell.ring();
            }
        });
        assert_eq!(
            woken_on_yield,
            WaitOutcome::Woken {
                value: 43,
                tier: WaitTier::Yielded,
                backend: WaitBackend::PauseSpin,
            }
        );
        assert_eq!(trigger_calls, 2);

        // `no_yield()` returns TimedOut without invoking yield_fn.
        let mut no_yield_calls = 0u32;
        let ny = WaitPolicy {
            hot_spins: 4,
            max_tsc_delta: 100,
            max_monitor_rounds: 2,
            ..WaitPolicy::no_yield()
        };
        assert_eq!(
            doorbell.wait_until_ne(43, ny, || no_yield_calls += 1),
            WaitOutcome::TimedOut
        );
        assert_eq!(no_yield_calls, 0);
    }

    #[test]
    fn cross_thread_doorbell_wakeup_and_hal_timed_pause() {
        let hal = WaitDoorbell::detect();
        hal.timed_pause(64);

        let doorbell = Arc::new(DoorbellLine::new(0));
        let producer_line = Arc::clone(&doorbell);

        const ROUNDS: u32 = 256;
        let producer = thread::spawn(move || {
            for r in 1..=ROUNDS {
                // Periodically sleep briefly so the waiter exercises Tier 2 / Tier 3 too.
                if r % 64 == 0 {
                    thread::sleep(Duration::from_micros(50));
                }
                let seq = producer_line.ring();
                assert_eq!(seq, r);
                // Wait until consumer acknowledges even-numbered handshakes? No, consumer
                // tracks latest monotonic sequence, so verify strict monotonic progress.
                while producer_line.load() < r {
                    core::hint::spin_loop();
                }
                thread::yield_now();
            }
        });

        let mut seen = 0u32;
        let mut wakeups = 0u32;
        let mut timeouts = 0u32;
        while seen < ROUNDS {
            match hal.wait_until_ne(&doorbell, seen, thread::yield_now) {
                WaitOutcome::Woken { value, .. } => {
                    assert!(value > seen);
                    seen = value;
                    wakeups += 1;
                }
                WaitOutcome::TimedOut => {
                    timeouts += 1;
                    thread::yield_now();
                }
            }
        }
        producer.join().expect("producer thread join");
        assert_eq!(seen, ROUNDS);
        assert!(wakeups >= 1);
        let _ = timeouts;
    }

    #[test]
    fn unsupported_backend_override_safely_downgrades() {
        // Requesting both hardware backends must never fault on any host architecture.
        let line = DoorbellLine::new(7);
        for requested in [
            WaitBackend::IntelWaitpkg,
            WaitBackend::AmdMonitorx,
            WaitBackend::PauseSpin,
        ] {
            let p = WaitPolicy {
                hot_spins: 2,
                max_tsc_delta: 128,
                max_monitor_rounds: 2,
                backend_override: Some(requested),
                tier3_yields: 0,
                ..WaitPolicy::default()
            };
            let hal = WaitDoorbell::with_policy(p);
            let detected = detect_wait_backend();
            if requested == detected || requested == WaitBackend::PauseSpin {
                assert_eq!(hal.backend(), requested);
            } else {
                assert_eq!(hal.backend(), WaitBackend::PauseSpin);
            }
            assert_eq!(hal.wait_until_ne(&line, 7, || {}), WaitOutcome::TimedOut);
        }
    }
}
