// SPDX-License-Identifier: GPL-3.0-only
//! Hardware-tracked clean-FPU context-switch state machine (CVE-2018-3665 immune).
//!
//! All SexOS BOOT services (`sexfiles`, `sexdisplay`, `silk-shell`, `spindle`,
//! `sexdrive`, `sexnet`, ...) are compiled with `-mmx,-sse,-sse2,+soft-float`
//! (`x86_64-sex.json`) and never touch x87/SSE/AVX/AVX-512 state.
//!
//! Instead of `CR0.TS` lazy FPU traps (which are vulnerable to CVE-2018-3665 Lazy FP
//! speculative register leakage and pay ~1,000-cycle `#NM` traps on SIMD apps), this
//! state machine pairs hardware `XGETBV(ECX=1)` (`XINUSE` live dirty-component bitmask)
//! with `XSTATE_BV == 0` init-state tracking:
//!
//! - On switch-out of `old`: if `XGETBV(1) & XCR0 == 0`, the CPU hardware proves `old`
//!   left every FPU/SIMD component in exact architectural init state (`FCW=0x037F`,
//!   `MXCSR=0x1F80`, all vector regs zero). We skip `xsavec64`/`xsaveopt64` completely
//!   and mark both `old` and this core's register file as `CLEAN`.
//! - On switch-in of `next`:
//!   - If `next` is clean and the core is ALREADY `CLEAN` -> **skip `xrstor64` completely**
//!     (zero FPU memory traffic on soft-float service-to-service IPC handoffs!).
//!   - If `next` is clean and the core is DIRTY (previous task used SSE/AVX) -> execute
//!     fast-init `xrstor64(&FPU_INIT)` (`XSTATE_BV == 0`), scrubbing every dirty register
//!     to zero before `next` runs (**zero CVE-2018-3665 speculative leakage!**).
//!   - If `next` is dirty and not already loaded on this core -> restore `next.fpu`.

use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

/// Sentinel value stored in [`CoreFpuSlot`] meaning the CPU's live FPU/SIMD register
/// file is proven to be in exact architectural init state (`XINUSE == 0`).
/// Valid heap-aligned task pointers are always multiples of 8 (never `1`).
pub const CLEAN_SENTINEL: usize = 1;
const UNKNOWN_DIRTY: usize = 0;

/// What the switch-out path must do for the outgoing task.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SaveAction {
    /// Hardware `XINUSE == 0`: skip `XSAVE*`; outgoing state is exact init.
    SkipClean,
    /// Hardware `XINUSE != 0` (or CPU lacks `XGETBV(1)`): execute `XSAVE*` into `old.fpu`.
    SaveDirty,
}

/// What the switch-in path must do for the incoming task.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RestoreAction {
    /// Incoming task's exact state (clean or own dirty) is already live in this core.
    SkipAlreadyLoaded,
    /// Incoming task is clean, but the core holds another task's dirty regs: scrub via
    /// fast-init `xrstor64(&FPU_INIT)` (`XSTATE_BV == 0`) to prevent CVE-2018-3665 leaks.
    ScrubToInit,
    /// Incoming task has saved non-init state: restore from `next.fpu`.
    RestoreSaved,
}

/// Per-core FPU ownership & cleanliness tracker (one cache-local `AtomicUsize` per core).
pub struct CoreFpuSlot {
    owner: AtomicUsize,
}

impl CoreFpuSlot {
    /// Starts conservatively as `UNKNOWN_DIRTY` so the first task on a core always
    /// establishes a known state before entering ring 3.
    pub const fn new() -> Self {
        Self { owner: AtomicUsize::new(UNKNOWN_DIRTY) }
    }

    /// Evaluates switch-out for `old_task` given whether hardware `XGETBV(1)` proved
    /// `XINUSE & XCR0 == 0` (`hw_clean`). Updates `old_clean` and this core's slot.
    #[inline]
    pub fn on_switch_out(&self, old_clean: &AtomicBool, hw_clean: bool) -> SaveAction {
        if hw_clean {
            old_clean.store(true, Ordering::Release);
            self.owner.store(CLEAN_SENTINEL, Ordering::Release);
            SaveAction::SkipClean
        } else {
            old_clean.store(false, Ordering::Release);
            self.owner.store(UNKNOWN_DIRTY, Ordering::Release);
            SaveAction::SaveDirty
        }
    }

    /// Evaluates switch-in for `next_task_id` (non-zero, `!= CLEAN_SENTINEL`) given its
    /// `next_clean` flag. Updates this core's slot to reflect the post-action CPU state.
    #[inline]
    pub fn on_switch_in(&self, next_task_id: usize, next_clean: &AtomicBool) -> RestoreAction {
        let cur = self.owner.load(Ordering::Acquire);
        if cur == next_task_id {
            return RestoreAction::SkipAlreadyLoaded;
        }
        if next_clean.load(Ordering::Acquire) {
            if cur == CLEAN_SENTINEL {
                RestoreAction::SkipAlreadyLoaded
            } else {
                self.owner.store(CLEAN_SENTINEL, Ordering::Release);
                RestoreAction::ScrubToInit
            }
        } else {
            self.owner.store(next_task_id, Ordering::Release);
            RestoreAction::RestoreSaved
        }
    }

    /// Clears this core's slot if it currently names `task_id` (called by `Task::rearm`).
    #[inline]
    pub fn invalidate(&self, task_id: usize) {
        let _ = self.owner.compare_exchange(
            task_id,
            UNKNOWN_DIRTY,
            Ordering::AcqRel,
            Ordering::Acquire,
        );
    }

    /// Marks this core's live register file as clean (e.g. after `gate::unwind` scrubs).
    #[inline]
    pub fn mark_clean(&self) {
        self.owner.store(CLEAN_SENTINEL, Ordering::Release);
    }

    /// Current raw slot value (for diagnostics and unit tests).
    #[inline]
    pub fn raw(&self) -> usize {
        self.owner.load(Ordering::Acquire)
    }
}

impl Default for CoreFpuSlot {
    fn default() -> Self {
        Self::new()
    }
}
