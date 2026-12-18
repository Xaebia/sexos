// SPDX-License-Identifier: GPL-3.0-only
//! Integration test enforcing zero heap allocations in audio callbacks under
//! BOTH `assert_no_alloc` (debug builds) and `CountingAlloc` (release builds).

use moan_core::sasos_sandbox::{CycleCounter, FaultPolicy};
use moan_vibe_forge::{
    compile_prompt, BlockEffect, BlockInstrument, TestBin, VibeForgeEffect, VibeForgeInstrument,
    VibeForgePkuHost, VibeForgeVm, PITCH_BEND_CONTROL, PLUGIN_BLOCK,
};

#[cfg(debug_assertions)]
#[global_allocator]
static DEBUG_ALLOC: assert_no_alloc::AllocDisabler = assert_no_alloc::AllocDisabler;

#[cfg(not(debug_assertions))]
mod release_alloc {
    use core::cell::Cell;
    use std::alloc::{GlobalAlloc, Layout, System};

    pub struct CountingAlloc;

    std::thread_local! {
        pub static TRACKING: Cell<bool> = const { Cell::new(false) };
        pub static ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
    }

    unsafe impl GlobalAlloc for CountingAlloc {
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            TRACKING.with(|t| {
                if t.get() {
                    ALLOC_COUNT.with(|c| c.set(c.get() + 1));
                }
            });
            System.alloc(layout)
        }

        unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
            TRACKING.with(|t| {
                if t.get() {
                    ALLOC_COUNT.with(|c| c.set(c.get() + 1));
                }
            });
            System.dealloc(ptr, layout)
        }
    }

    #[global_allocator]
    pub static RELEASE_ALLOC: CountingAlloc = CountingAlloc;
}

fn run_no_alloc(f: impl FnOnce()) {
    #[cfg(debug_assertions)]
    {
        assert_no_alloc::assert_no_alloc(f);
    }
    #[cfg(not(debug_assertions))]
    {
        release_alloc::ALLOC_COUNT.with(|c| c.set(0));
        release_alloc::TRACKING.with(|t| t.set(true));
        f();
        release_alloc::TRACKING.with(|t| t.set(false));
        let count = release_alloc::ALLOC_COUNT.with(|c| c.get());
        assert_eq!(count, 0, "audio path performed {count} heap allocations!");
    }
}

struct ZeroClock;
impl CycleCounter for ZeroClock {
    fn read_cycles(&self) -> u64 {
        0
    }
}

#[test]
fn audio_callbacks_zero_alloc_debug_and_release() {
    let inst_prog = compile_prompt("warm wavefolded West Coast pluck");
    let fx_prog = compile_prompt("tape saturator");

    let mut inst = VibeForgeInstrument::new(inst_prog, 48_000.0).unwrap();
    let mut fx = VibeForgeEffect::new(fx_prog.clone(), 48_000.0).unwrap();
    let mut bin = TestBin::new(48_000.0);
    bin.load_slot(0, compile_prompt("tape saturator")).unwrap();
    bin.load_slot(1, compile_prompt("stereo delay fx")).unwrap();

    let mut pku = VibeForgePkuHost::new(42, 500_000, FaultPolicy::DryPass);
    let mut vm = VibeForgeVm::new(48_000.0);
    vm.load_program_meta(&fx_prog);
    vm.snap_params();

    let in_l = [0.25_f32; PLUGIN_BLOCK];
    let in_r = [-0.25_f32; PLUGIN_BLOCK];
    let mut out_l = [0.0_f32; PLUGIN_BLOCK];
    let mut out_r = [0.0_f32; PLUGIN_BLOCK];

    run_no_alloc(|| {
        inst.note_on(60, 127);
        inst.control(PITCH_BEND_CONTROL, 8192);
        inst.set_param(0, 0.5);
        for _ in 0..8 {
            inst.render_block(&mut out_l, &mut out_r);
        }
        inst.note_off(60);
        inst.render_block(&mut out_l, &mut out_r);
        inst.all_notes_off();
        inst.reset();

        fx.set_param(0, 0.7);
        fx.process(&in_l, &in_r, &mut out_l, &mut out_r);
        fx.reset();

        bin.select_slot(1);
        for _ in 0..8 {
            bin.process(&in_l, &in_r, &mut out_l, &mut out_r);
        }

        let _ = pku.process_sandboxed(&mut vm, &fx_prog, &in_l, &in_r, &mut out_l, &mut out_r, &ZeroClock);
    });
}
