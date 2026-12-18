// SPDX-License-Identifier: GPL-3.0-only
//! SexOS SASOS protection-domain fast-path plugin sandbox (`#![no_std]`).
//!
//! Isolates third-party native plugins (CLAP, LV2, VST3) inside SexOS's single
//! virtual address space using x86_64 Memory Protection Keys (PKU) instead of
//! POSIX process isolation:
//! - **Zero CR3 switch, zero TLB flush**: switching into a plugin domain changes
//!   only the 32-bit PKRU register (~20 cycles via `WRPKRU` in a kernel-blessed
//!   trampoline, or <1,000 cycles via same-core `PDX_CALL`), compared to
//!   5,000–25,000 cycles + TLB shootdown for a POSIX IPC process hop.
//! - **Deterministic cycle watchdog ([`CycleBudgetGuard`])**: measures every
//!   plugin invocation via RDTSC (or injected [`CycleCounter`]) and trips
//!   soft-bypass before a misbehaving third-party plugin can cause an audio xrun.
//! - **Instant dry-pass recovery ([`FaultPolicy`])**: a domain fault (`#PF` on
//!   PKU violation, NaN/Inf poison, or budget overrun) cleanly bypasses only the
//!   faulting plugin while keeping the live multitrack mix glitch-free.

use core::sync::atomic::{AtomicU32, Ordering};

/// Hardware x86_64 Memory Protection Key (`0..=15`), matching SexOS's
/// `kernel/src/pku.rs` key space.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PkuKey(u8);

impl PkuKey {
    /// Kernel key (0).
    pub const KERNEL: Self = Self(0);
    /// Shared zero-copy audio/arena key (matches `kernel/src/pku.rs::SHARED`).
    pub const SHARED_AUDIO: Self = Self(14);
    /// Default untrusted third-party plugin key (matches `kernel/src/pku.rs::UNTRUSTED`).
    pub const UNTRUSTED_PLUGIN: Self = Self(15);

    /// Validates a 4-bit PKU key (`0..=15`).
    #[inline]
    pub const fn new(key: u8) -> Option<Self> {
        if key <= 15 {
            Some(Self(key))
        } else {
            None
        }
    }

    #[inline]
    pub const fn raw(self) -> u8 {
        self.0
    }

    /// Computes the x86_64 32-bit PKRU register mask that denies read+write
    /// (`0b11`) to every key EXCEPT `self` and `shared` (`0b00`).
    ///
    /// In x86_64 PKU:
    /// - bit `2*k`     = AD (Access Disable)
    /// - bit `2*k + 1` = WD (Write Disable)
    #[inline]
    pub const fn pkru_mask_only_self_and_shared(self, shared: PkuKey) -> u32 {
        let mut mask = 0xFFFF_FFFFu32;
        mask &= !(0b11u32 << (self.0 as u32 * 2));
        mask &= !(0b11u32 << (shared.0 as u32 * 2));
        mask
    }

    /// Computes a PKRU mask allowing read+write to `self`, read-only (`WD=1, AD=0`)
    /// to `read_only`, and denying all other keys.
    #[inline]
    pub const fn pkru_mask_with_ro_bus(self, shared_rw: PkuKey, read_only: PkuKey) -> u32 {
        let mut mask = self.pkru_mask_only_self_and_shared(shared_rw);
        // Clear AD bit, keep WD bit set -> read-only access.
        mask &= !(0b01u32 << (read_only.0 as u32 * 2));
        mask |= 0b10u32 << (read_only.0 as u32 * 2);
        mask
    }
}

/// Simulated PKRU register used on non-x86_64 hosts and standard test builds
/// (and in SexOS ring-3 binaries where raw `WRPKRU` is audited out in favor of
/// the kernel trampoline).
static SIMULATED_PKRU: AtomicU32 = AtomicU32::new(0);

/// Reads the current PKRU register (hardware `RDPKRU` when built with
/// `feature = "sexos-pku"` on `x86_64`, otherwise the `#![no_std]` simulation).
#[inline(always)]
pub fn read_pkru() -> u32 {
    #[cfg(all(target_arch = "x86_64", feature = "sexos-pku"))]
    unsafe {
        let pkru: u32;
        core::arch::asm!(
            "xor ecx, ecx",
            "rdpkru",
            out("eax") pkru,
            out("edx") _,
            out("ecx") _,
            options(nomem, nostack, preserves_flags)
        );
        pkru
    }
    #[cfg(not(all(target_arch = "x86_64", feature = "sexos-pku")))]
    {
        SIMULATED_PKRU.load(Ordering::Acquire)
    }
}

/// Writes the PKRU register (hardware `WRPKRU` when built with
/// `feature = "sexos-pku"` on `x86_64`, otherwise the `#![no_std]` simulation).
///
/// # Safety
/// On `x86_64` with `feature = "sexos-pku"`, the caller must ensure:
/// 1. The CPU has PKU enabled (`CR4.PKE == 1`), and
/// 2. The current stack and code pages remain accessible under `mask`, and
/// 3. In production SexOS, this instruction lives only in a kernel-blessed
///    trampoline (ring-3 user binaries are statically verified to omit `WRPKRU`).
#[inline(always)]
pub unsafe fn write_pkru(mask: u32) {
    #[cfg(all(target_arch = "x86_64", feature = "sexos-pku"))]
    {
        core::arch::asm!(
            "xor ecx, ecx",
            "xor edx, edx",
            "wrpkru",
            in("eax") mask,
            out("ecx") _,
            out("edx") _,
            options(nomem, nostack)
        );
    }
    #[cfg(not(all(target_arch = "x86_64", feature = "sexos-pku")))]
    {
        SIMULATED_PKRU.store(mask, Ordering::Release);
    }
}

/// Cycle counter abstraction for deterministic RT watchdog accounting.
pub trait CycleCounter {
    fn read_cycles(&self) -> u64;
}

/// Hardware timestamp counter (`RDTSC` on x86_64, `CNTVCT_EL0` on aarch64).
#[derive(Clone, Copy, Debug, Default)]
pub struct HwCycleCounter;

impl CycleCounter for HwCycleCounter {
    #[inline(always)]
    fn read_cycles(&self) -> u64 {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            core::arch::x86_64::_rdtsc()
        }
        #[cfg(target_arch = "aarch64")]
        unsafe {
            let cnt: u64;
            core::arch::asm!("mrs {}, cntvct_el0", out(reg) cnt, options(nomem, nostack, preserves_flags));
            cnt
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        {
            0
        }
    }
}

/// Deterministic RDTSC cycle watchdog for third-party plugin invocations.
#[derive(Clone, Copy, Debug)]
pub struct CycleBudgetGuard {
    budget_cycles: u64,
    start_cycle: u64,
    last_elapsed: u64,
    max_observed: u64,
    overrun_count: u64,
}

impl CycleBudgetGuard {
    /// Creates a watchdog enforcing `budget_cycles` per audio quantum.
    pub const fn new(budget_cycles: u64) -> Self {
        Self {
            budget_cycles,
            start_cycle: 0,
            last_elapsed: 0,
            max_observed: 0,
            overrun_count: 0,
        }
    }

    #[inline]
    pub const fn budget_cycles(&self) -> u64 {
        self.budget_cycles
    }

    #[inline]
    pub const fn last_elapsed(&self) -> u64 {
        self.last_elapsed
    }

    #[inline]
    pub const fn max_observed(&self) -> u64 {
        self.max_observed
    }

    #[inline]
    pub const fn overrun_count(&self) -> u64 {
        self.overrun_count
    }

    #[inline]
    pub fn begin(&mut self, clock: &impl CycleCounter) {
        self.start_cycle = clock.read_cycles();
    }

    /// Finishes the measurement. Returns `true` if within budget, `false` on overrun.
    #[inline]
    pub fn end(&mut self, clock: &impl CycleCounter) -> bool {
        let elapsed = clock.read_cycles().wrapping_sub(self.start_cycle);
        self.last_elapsed = elapsed;
        if elapsed > self.max_observed {
            self.max_observed = elapsed;
        }
        if elapsed > self.budget_cycles {
            self.overrun_count = self.overrun_count.saturating_add(1);
            false
        } else {
            true
        }
    }
}

/// Recovery behavior when a sandboxed plugin faults or exceeds its cycle budget.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FaultPolicy {
    /// Copy dry input straight to output so the live mix continues without a drop.
    DryPass,
    /// Output digital silence (safe for instruments or resonant filters).
    Silence,
    /// Output silence and permanently quarantine until operator resets the domain.
    Quarantine,
}

/// Fault reported by a plugin protection domain.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DomainFault {
    /// Hardware PKU protection fault (`#PF` with `PF_PK` set).
    PkuViolation,
    /// Plugin produced non-finite samples (NaN / Inf) that would poison the mix bus.
    NonFiniteOutput,
    /// Plugin trapped (divide-by-zero, illegal instruction, null dereference).
    RuntimeTrap,
    /// Plugin returned an explicit error code.
    PluginError(i32),
}

/// Result of a single protection-domain plugin invocation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DomainCallOutcome {
    /// Completed cleanly within cycle budget.
    Ok { elapsed_cycles: u64 },
    /// Exceeded its cycle budget; `tripped_bypass` indicates soft-bypass activation.
    BudgetOverrun {
        elapsed_cycles: u64,
        tripped_bypass: bool,
    },
    /// Domain faulted and [`FaultPolicy`] was applied immediately.
    Faulted(DomainFault),
    /// Domain was already bypassed; [`FaultPolicy`] was applied with zero plugin call.
    Bypassed,
}

/// Compact 8-byte sample-accurate MIDI event inside [`SasosPluginArena`].
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MidiEvent {
    pub sample_offset: u16,
    pub status: u8,
    pub data1: u8,
    pub data2: u8,
    pub _pad: [u8; 3],
}

/// Compact 16-byte sample-accurate parameter automation event inside [`SasosPluginArena`].
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ParamChange {
    pub sample_offset: u32,
    pub param_id: u32,
    pub value: f32,
    pub _pad: u32,
}

/// Zero-copy shared stereo audio + parameter + MIDI event arena between Moan
/// (host domain) and a PKU-isolated CLAP/LV2/VST3 plugin domain.
///
/// Mapped in SexOS's `GLOBAL_VAS` under a shared PKU key (`PkuKey::SHARED_AUDIO`),
/// so both host and plugin read/write the exact same virtual address with zero
/// serialization and zero `memcpy` across domains.
#[repr(C, align(64))]
#[derive(Clone, Debug)]
pub struct SasosPluginArena<const FRAMES: usize, const EVENTS: usize> {
    pub in_left: [f32; FRAMES],
    pub in_right: [f32; FRAMES],
    pub out_left: [f32; FRAMES],
    pub out_right: [f32; FRAMES],
    pub midi_events: [MidiEvent; EVENTS],
    pub param_changes: [ParamChange; EVENTS],
    pub midi_len: usize,
    pub param_len: usize,
    pub active_frames: usize,
}

impl<const FRAMES: usize, const EVENTS: usize> SasosPluginArena<FRAMES, EVENTS> {
    pub const fn new() -> Self {
        Self {
            in_left: [0.0; FRAMES],
            in_right: [0.0; FRAMES],
            out_left: [0.0; FRAMES],
            out_right: [0.0; FRAMES],
            midi_events: [MidiEvent {
                sample_offset: 0,
                status: 0,
                data1: 0,
                data2: 0,
                _pad: [0; 3],
            }; EVENTS],
            param_changes: [ParamChange {
                sample_offset: 0,
                param_id: 0,
                value: 0.0,
                _pad: 0,
            }; EVENTS],
            midi_len: 0,
            param_len: 0,
            active_frames: FRAMES,
        }
    }

    /// Loads dry stereo audio into the arena input buffers for the current quantum.
    #[inline]
    pub fn load_input(&mut self, left: &[f32], right: &[f32]) -> usize {
        let n = FRAMES.min(left.len()).min(right.len());
        self.in_left[..n].copy_from_slice(&left[..n]);
        self.in_right[..n].copy_from_slice(&right[..n]);
        self.active_frames = n;
        n
    }

    /// Appends a sample-accurate MIDI event for the upcoming quantum.
    #[inline]
    pub fn push_midi(&mut self, ev: MidiEvent) -> bool {
        if self.midi_len >= EVENTS {
            return false;
        }
        self.midi_events[self.midi_len] = ev;
        self.midi_len += 1;
        true
    }

    /// Appends a sample-accurate parameter automation change for the upcoming quantum.
    #[inline]
    pub fn push_param(&mut self, change: ParamChange) -> bool {
        if self.param_len >= EVENTS {
            return false;
        }
        self.param_changes[self.param_len] = change;
        self.param_len += 1;
        true
    }

    /// Clears queued MIDI and parameter events after a quantum completes.
    #[inline]
    pub fn clear_events(&mut self) {
        self.midi_len = 0;
        self.param_len = 0;
    }

    /// Instant dry-pass recovery: copies `in_*` to `out_*` for `active_frames`.
    #[inline]
    pub fn copy_dry_to_output(&mut self) {
        let n = self.active_frames.min(FRAMES);
        self.out_left[..n].copy_from_slice(&self.in_left[..n]);
        self.out_right[..n].copy_from_slice(&self.in_right[..n]);
    }

    /// Silences `out_*` for `active_frames`.
    #[inline]
    pub fn silence_output(&mut self) {
        let n = self.active_frames.min(FRAMES);
        self.out_left[..n].fill(0.0);
        self.out_right[..n].fill(0.0);
    }

    /// Verifies that every output sample in `active_frames` is finite (guards
    /// the master mix bus against NaN/Inf propagation from third-party plugins).
    #[inline]
    pub fn output_is_finite(&self) -> bool {
        let n = self.active_frames.min(FRAMES);
        for i in 0..n {
            if !self.out_left[i].is_finite() || !self.out_right[i].is_finite() {
                return false;
            }
        }
        true
    }
}

impl<const FRAMES: usize, const EVENTS: usize> Default for SasosPluginArena<FRAMES, EVENTS> {
    fn default() -> Self {
        Self::new()
    }
}

/// Protection-domain host handle for a single isolated third-party plugin.
#[derive(Clone, Copy, Debug)]
pub struct SasosPluginDomain {
    domain_id: u32,
    host_key: PkuKey,
    plugin_key: PkuKey,
    shared_arena_key: PkuKey,
    fault_policy: FaultPolicy,
    watchdog: CycleBudgetGuard,
    bypassed: bool,
    quarantined: bool,
    fault_count: u64,
    max_consecutive_overruns: u32,
    consecutive_overruns: u32,
}

impl SasosPluginDomain {
    /// Creates a new isolated plugin domain handle.
    pub const fn new(
        domain_id: u32,
        host_key: PkuKey,
        plugin_key: PkuKey,
        shared_arena_key: PkuKey,
        budget_cycles: u64,
        fault_policy: FaultPolicy,
    ) -> Self {
        Self {
            domain_id,
            host_key,
            plugin_key,
            shared_arena_key,
            fault_policy,
            watchdog: CycleBudgetGuard::new(budget_cycles),
            bypassed: false,
            quarantined: false,
            fault_count: 0,
            max_consecutive_overruns: 2,
            consecutive_overruns: 0,
        }
    }

    /// Configures how many consecutive cycle-budget overruns trip soft-bypass.
    #[inline]
    pub const fn with_max_consecutive_overruns(mut self, count: u32) -> Self {
        self.max_consecutive_overruns = if count == 0 { 1 } else { count };
        self
    }

    #[inline]
    pub const fn domain_id(&self) -> u32 {
        self.domain_id
    }

    #[inline]
    pub const fn host_key(&self) -> PkuKey {
        self.host_key
    }

    #[inline]
    pub const fn plugin_key(&self) -> PkuKey {
        self.plugin_key
    }

    #[inline]
    pub const fn shared_arena_key(&self) -> PkuKey {
        self.shared_arena_key
    }

    #[inline]
    pub const fn is_bypassed(&self) -> bool {
        self.bypassed
    }

    #[inline]
    pub const fn is_quarantined(&self) -> bool {
        self.quarantined
    }

    #[inline]
    pub const fn fault_count(&self) -> u64 {
        self.fault_count
    }

    #[inline]
    pub const fn watchdog(&self) -> &CycleBudgetGuard {
        &self.watchdog
    }

    /// Re-enables a soft-bypassed domain (returns `false` if permanently quarantined).
    #[inline]
    pub fn reset_bypass(&mut self) -> bool {
        if self.quarantined {
            return false;
        }
        self.bypassed = false;
        self.consecutive_overruns = 0;
        true
    }

    /// Invokes `plugin_fn` inside the plugin's PKU protection domain with
    /// deterministic RDTSC cycle-budget enforcement and instant fault recovery.
    pub fn invoke<const FRAMES: usize, const EVENTS: usize, C, F>(
        &mut self,
        arena: &mut SasosPluginArena<FRAMES, EVENTS>,
        clock: &C,
        plugin_fn: F,
    ) -> DomainCallOutcome
    where
        C: CycleCounter,
        F: FnOnce(&mut SasosPluginArena<FRAMES, EVENTS>) -> Result<(), DomainFault>,
    {
        if self.bypassed {
            self.apply_fault_policy(arena);
            return DomainCallOutcome::Bypassed;
        }

        let saved_pkru = read_pkru();
        let plugin_pkru = self
            .plugin_key
            .pkru_mask_only_self_and_shared(self.shared_arena_key);

        // Enter plugin protection domain (zero CR3 switch, zero TLB flush).
        // SAFETY: `plugin_pkru` keeps `plugin_key` and `shared_arena_key` open;
        // on non-`sexos-pku` builds this updates the simulated PKRU register.
        unsafe {
            write_pkru(plugin_pkru);
        }

        self.watchdog.begin(clock);
        let result = plugin_fn(arena);
        let within_budget = self.watchdog.end(clock);

        // Immediately restore host protection domain PKRU before any host work.
        unsafe {
            write_pkru(saved_pkru);
        }

        match result {
            Err(fault) => {
                self.trip_fault(arena, fault);
                DomainCallOutcome::Faulted(fault)
            }
            Ok(()) => {
                if !arena.output_is_finite() {
                    self.trip_fault(arena, DomainFault::NonFiniteOutput);
                    return DomainCallOutcome::Faulted(DomainFault::NonFiniteOutput);
                }

                let elapsed = self.watchdog.last_elapsed();
                if within_budget {
                    self.consecutive_overruns = 0;
                    DomainCallOutcome::Ok {
                        elapsed_cycles: elapsed,
                    }
                } else {
                    self.consecutive_overruns = self.consecutive_overruns.saturating_add(1);
                    let tripped = self.consecutive_overruns >= self.max_consecutive_overruns;
                    if tripped {
                        self.bypassed = true;
                        if self.fault_policy == FaultPolicy::Quarantine {
                            self.quarantined = true;
                        }
                        self.apply_fault_policy(arena);
                    }
                    DomainCallOutcome::BudgetOverrun {
                        elapsed_cycles: elapsed,
                        tripped_bypass: tripped,
                    }
                }
            }
        }
    }

    #[inline]
    fn trip_fault<const FRAMES: usize, const EVENTS: usize>(
        &mut self,
        arena: &mut SasosPluginArena<FRAMES, EVENTS>,
        _fault: DomainFault,
    ) {
        self.fault_count = self.fault_count.saturating_add(1);
        self.bypassed = true;
        if self.fault_policy == FaultPolicy::Quarantine {
            self.quarantined = true;
        }
        self.apply_fault_policy(arena);
    }

    #[inline]
    fn apply_fault_policy<const FRAMES: usize, const EVENTS: usize>(
        &self,
        arena: &mut SasosPluginArena<FRAMES, EVENTS>,
    ) {
        match self.fault_policy {
            FaultPolicy::DryPass => arena.copy_dry_to_output(),
            FaultPolicy::Silence | FaultPolicy::Quarantine => arena.silence_output(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::cell::Cell;

    struct MockClock {
        now: Cell<u64>,
    }

    impl MockClock {
        const fn new(start: u64) -> Self {
            Self {
                now: Cell::new(start),
            }
        }

        fn advance(&self, delta: u64) {
            self.now.set(self.now.get().wrapping_add(delta));
        }
    }

    impl CycleCounter for MockClock {
        fn read_cycles(&self) -> u64 {
            self.now.get()
        }
    }

    #[test]
    fn pkru_mask_bit_encoding() {
        let plugin = PkuKey::new(15).unwrap();
        let shared = PkuKey::new(14).unwrap();
        let mask = plugin.pkru_mask_only_self_and_shared(shared);
        // Keys 14 and 15 (bits 28..31) must be 00, all other keys 0..13 must be 11.
        assert_eq!(mask, 0x0FFF_FFFF);

        // Invalid key rejected.
        assert!(PkuKey::new(16).is_none());

        // Read-only bus key (key 5 -> bits 10..11 = 0b10 -> WD=1, AD=0).
        let ro_bus = PkuKey::new(5).unwrap();
        let ro_mask = plugin.pkru_mask_with_ro_bus(shared, ro_bus);
        assert_eq!((ro_mask >> 10) & 0b11, 0b10);
        assert_eq!((ro_mask >> 28) & 0b11, 0b00);
        assert_eq!((ro_mask >> 30) & 0b11, 0b00);
    }

    #[test]
    fn domain_invoke_switches_and_restores_pkru() {
        let host_key = PkuKey::new(5).unwrap();
        let plugin_key = PkuKey::UNTRUSTED_PLUGIN;
        let shared_key = PkuKey::SHARED_AUDIO;

        let initial_pkru = host_key.pkru_mask_only_self_and_shared(shared_key);
        unsafe {
            write_pkru(initial_pkru);
        }

        let mut domain = SasosPluginDomain::new(
            101,
            host_key,
            plugin_key,
            shared_key,
            100_000,
            FaultPolicy::DryPass,
        );
        let mut arena = SasosPluginArena::<32, 16>::new();
        arena.load_input(&[0.5; 32], &[-0.5; 32]);
        assert!(arena.push_midi(MidiEvent {
            sample_offset: 4,
            status: 0x90,
            data1: 60,
            data2: 100,
            _pad: [0; 3],
        }));
        assert!(arena.push_param(ParamChange {
            sample_offset: 0,
            param_id: 7,
            value: 0.75,
            _pad: 0,
        }));

        let clock = MockClock::new(1_000);
        let expected_plugin_pkru = plugin_key.pkru_mask_only_self_and_shared(shared_key);

        let outcome = domain.invoke(&mut arena, &clock, |a| {
            // Inside the plugin domain, PKRU must isolate host memory!
            assert_eq!(read_pkru(), expected_plugin_pkru);
            clock.advance(42_000);
            for i in 0..a.active_frames {
                a.out_left[i] = a.in_left[i] * 0.5;
                a.out_right[i] = a.in_right[i] * 0.5;
            }
            Ok(())
        });

        assert_eq!(
            outcome,
            DomainCallOutcome::Ok {
                elapsed_cycles: 42_000
            }
        );
        // Host PKRU restored immediately on exit.
        assert_eq!(read_pkru(), initial_pkru);
        assert!((arena.out_left[0] - 0.25).abs() < 1e-6);
        assert!((arena.out_right[0] + 0.25).abs() < 1e-6);
    }

    #[test]
    fn watchdog_overrun_trips_soft_bypass_with_dry_pass() {
        let mut domain = SasosPluginDomain::new(
            102,
            PkuKey::new(5).unwrap(),
            PkuKey::UNTRUSTED_PLUGIN,
            PkuKey::SHARED_AUDIO,
            50_000,
            FaultPolicy::DryPass,
        )
        .with_max_consecutive_overruns(2);

        let mut arena = SasosPluginArena::<16, 8>::new();
        arena.load_input(&[0.4; 16], &[-0.4; 16]);
        let clock = MockClock::new(0);

        // First overrun: warning, not bypassed yet.
        let r1 = domain.invoke(&mut arena, &clock, |a| {
            clock.advance(75_000);
            a.out_left.fill(0.1);
            a.out_right.fill(-0.1);
            Ok(())
        });
        assert_eq!(
            r1,
            DomainCallOutcome::BudgetOverrun {
                elapsed_cycles: 75_000,
                tripped_bypass: false,
            }
        );
        assert!(!domain.is_bypassed());

        // Second consecutive overrun: trips soft-bypass and restores dry audio.
        let r2 = domain.invoke(&mut arena, &clock, |a| {
            clock.advance(90_000);
            a.out_left.fill(0.1);
            a.out_right.fill(-0.1);
            Ok(())
        });
        assert_eq!(
            r2,
            DomainCallOutcome::BudgetOverrun {
                elapsed_cycles: 90_000,
                tripped_bypass: true,
            }
        );
        assert!(domain.is_bypassed());
        assert!((arena.out_left[0] - 0.4).abs() < 1e-6);
        assert!((arena.out_right[0] + 0.4).abs() < 1e-6);

        // Subsequent call skips plugin completely and passes dry audio.
        let r3 = domain.invoke(&mut arena, &clock, |_| {
            panic!("bypassed plugin must not be invoked");
        });
        assert_eq!(r3, DomainCallOutcome::Bypassed);
        assert!(domain.reset_bypass());
        assert!(!domain.is_bypassed());
    }

    #[test]
    fn fault_and_nan_poison_recovery() {
        let mut domain = SasosPluginDomain::new(
            103,
            PkuKey::new(5).unwrap(),
            PkuKey::UNTRUSTED_PLUGIN,
            PkuKey::SHARED_AUDIO,
            50_000,
            FaultPolicy::DryPass,
        );
        let mut arena = SasosPluginArena::<16, 8>::new();
        arena.load_input(&[0.6; 16], &[-0.6; 16]);
        let clock = MockClock::new(0);

        // NaN output must be caught and replaced by clean dry pass.
        let r1 = domain.invoke(&mut arena, &clock, |a| {
            clock.advance(1_000);
            a.out_left[0] = f32::NAN;
            Ok(())
        });
        assert_eq!(r1, DomainCallOutcome::Faulted(DomainFault::NonFiniteOutput));
        assert!(domain.is_bypassed());
        assert_eq!(domain.fault_count(), 1);
        assert!((arena.out_left[0] - 0.6).abs() < 1e-6);

        // Quarantine policy silences and refuses reset.
        let mut q_domain = SasosPluginDomain::new(
            104,
            PkuKey::new(5).unwrap(),
            PkuKey::UNTRUSTED_PLUGIN,
            PkuKey::SHARED_AUDIO,
            50_000,
            FaultPolicy::Quarantine,
        );
        let r2 = q_domain.invoke(&mut arena, &clock, |_| Err(DomainFault::PkuViolation));
        assert_eq!(r2, DomainCallOutcome::Faulted(DomainFault::PkuViolation));
        assert!(q_domain.is_quarantined());
        assert_eq!(arena.out_left[0], 0.0);
        assert!(!q_domain.reset_bypass());
    }
}
