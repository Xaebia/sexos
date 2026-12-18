// SPDX-License-Identifier: GPL-3.0-only
//! `#![no_std]` cycle/fuel watchdog and SexOS SASOS PKU arena integration.

use alloc::boxed::Box;
use moan_core::sasos_sandbox::{
    CycleBudgetGuard, CycleCounter, DomainCallOutcome, DomainFault, FaultPolicy, HwCycleCounter,
    PkuKey, SasosPluginArena, SasosPluginDomain,
};

use crate::opcodes::ForgeProgram;
use crate::vm::VibeForgeVm;

/// Fixed quantum frames supported by the zero-copy SASOS plugin arena.
pub const ARENA_FRAMES: usize = 128;
/// Fixed event capacity per quantum inside the SASOS plugin arena.
pub const ARENA_EVENTS: usize = 64;

/// SexOS SASOS PKU-sandboxed host wrapper for executing [`VibeForgeVm`] inside
/// an isolated protection domain with deterministic cycle-budget enforcement
/// and finite-output verification (`arena.output_is_finite()`).
#[derive(Clone, Debug)]
pub struct VibeForgePkuHost {
    domain: SasosPluginDomain,
    arena: Box<SasosPluginArena<ARENA_FRAMES, ARENA_EVENTS>>,
}

impl VibeForgePkuHost {
    /// Creates a new sandboxed host domain with default SexOS PKU keys
    /// (`KERNEL`, `UNTRUSTED_PLUGIN`, `SHARED_AUDIO`).
    pub fn new(domain_id: u32, budget_cycles: u64, fault_policy: FaultPolicy) -> Self {
        Self::new_with_keys(
            domain_id,
            PkuKey::KERNEL,
            PkuKey::UNTRUSTED_PLUGIN,
            PkuKey::SHARED_AUDIO,
            budget_cycles,
            fault_policy,
        )
    }

    /// Creates a new sandboxed host domain with explicit PKU keys.
    pub fn new_with_keys(
        domain_id: u32,
        host_key: PkuKey,
        plugin_key: PkuKey,
        shared_key: PkuKey,
        budget_cycles: u64,
        fault_policy: FaultPolicy,
    ) -> Self {
        Self {
            domain: SasosPluginDomain::new(
                domain_id,
                host_key,
                plugin_key,
                shared_key,
                budget_cycles,
                fault_policy,
            ),
            arena: Box::new(SasosPluginArena::new()),
        }
    }

    #[inline]
    pub fn domain(&self) -> &SasosPluginDomain {
        &self.domain
    }

    #[inline]
    pub fn arena(&self) -> &SasosPluginArena<ARENA_FRAMES, ARENA_EVENTS> {
        &self.arena
    }

    /// Re-enables a soft-bypassed domain (returns `false` if quarantined).
    #[inline]
    pub fn reset_bypass(&mut self) -> bool {
        self.domain.reset_bypass()
    }

    /// Executes `vm.process_quantum(program, ...)` inside the SASOS PKU arena
    /// using the hardware timestamp counter (`HwCycleCounter`).
    pub fn process_hw(
        &mut self,
        vm: &mut VibeForgeVm,
        program: &ForgeProgram,
        in_l: &[f32],
        in_r: &[f32],
        out_l: &mut [f32],
        out_r: &mut [f32],
    ) -> DomainCallOutcome {
        let clock = HwCycleCounter;
        self.process_sandboxed(vm, program, in_l, in_r, out_l, out_r, &clock)
    }

    /// Executes `vm.process_quantum(program, ...)` inside the SASOS PKU arena
    /// using an injected [`CycleCounter`] for deterministic watchdog testing.
    ///
    /// Processes up to [`ARENA_FRAMES`] per chunk with zero heap allocations.
    pub fn process_sandboxed<C: CycleCounter>(
        &mut self,
        vm: &mut VibeForgeVm,
        program: &ForgeProgram,
        in_l: &[f32],
        in_r: &[f32],
        out_l: &mut [f32],
        out_r: &mut [f32],
        clock: &C,
    ) -> DomainCallOutcome {
        self.process_sandboxed_checked(vm, program, in_l, in_r, out_l, out_r, clock, |_| Ok(()))
    }

    /// Sandboxed execution with a post-VM verification/instrumentation hook
    /// inside the PKU domain before `arena.output_is_finite()` is checked.
    pub fn process_sandboxed_checked<C, H>(
        &mut self,
        vm: &mut VibeForgeVm,
        program: &ForgeProgram,
        in_l: &[f32],
        in_r: &[f32],
        out_l: &mut [f32],
        out_r: &mut [f32],
        clock: &C,
        mut post_hook: H,
    ) -> DomainCallOutcome
    where
        C: CycleCounter,
        H: FnMut(&mut SasosPluginArena<ARENA_FRAMES, ARENA_EVENTS>) -> Result<(), DomainFault>,
    {
        let total = in_l.len().min(in_r.len()).min(out_l.len()).min(out_r.len());
        if total == 0 {
            return DomainCallOutcome::Ok { elapsed_cycles: 0 };
        }

        let mut offset = 0usize;
        let mut last_outcome = DomainCallOutcome::Ok { elapsed_cycles: 0 };

        while offset < total {
            let chunk = (total - offset).min(ARENA_FRAMES);
            let n = self
                .arena
                .load_input(&in_l[offset..offset + chunk], &in_r[offset..offset + chunk]);
            self.arena.clear_events();

            let outcome = self.domain.invoke(&mut self.arena, clock, |a| {
                let res = vm.process_quantum(
                    program,
                    &a.in_left[..n],
                    &a.in_right[..n],
                    &mut a.out_left[..n],
                    &mut a.out_right[..n],
                );
                if res.fuel_tripped {
                    return Err(DomainFault::PluginError(-1));
                }
                post_hook(a)
            });

            out_l[offset..offset + n].copy_from_slice(&self.arena.out_left[..n]);
            out_r[offset..offset + n].copy_from_slice(&self.arena.out_right[..n]);
            last_outcome = outcome;
            offset += n;
        }

        last_outcome
    }
}

/// Lightweight `#![no_std]` cycle-budget guard wrapper for direct non-PKU VM execution.
#[derive(Clone, Copy, Debug)]
pub struct StandaloneCycleWatchdog {
    guard: CycleBudgetGuard,
}

impl StandaloneCycleWatchdog {
    pub const fn new(budget_cycles: u64) -> Self {
        Self {
            guard: CycleBudgetGuard::new(budget_cycles),
        }
    }

    #[inline]
    pub fn guard(&self) -> &CycleBudgetGuard {
        &self.guard
    }

    #[inline]
    pub fn run<C: CycleCounter, F: FnOnce()>(&mut self, clock: &C, f: F) -> bool {
        self.guard.begin(clock);
        f();
        self.guard.end(clock)
    }
}
