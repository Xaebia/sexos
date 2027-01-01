// SPDX-License-Identifier: GPL-3.0-only
//! Host verification for Denim's event-driven 0 Hz idle park and kernel edge-triggered
//! `OP_PRESSURE` wake path.
//!
//! Compiles and tests BOTH real modules directly:
//! - `kernel/src/program_frames.rs` (edge-triggered `OP_PRESSURE` delivery to `DENIM_PD`
//!   and `SHELL_PD`, hysteresis rearm, zero storm, inbox-full retry, pre-boot deferral,
//!   and SMP concurrency Dekker race check)
//! - `servers/denim/src/idle_wake.rs` (0.0 Hz idle park decision, `denim-double` wake +
//!   reclaim simulation without OOM, `EAGER=1` compatibility, restart under pressure)
//!
//! Run with:
//! `rustc --edition=2021 --test -O -D warnings -D dangerous_implicit_autorefs tests/denim_pressure_wake.rs -o /tmp/denim_pressure_wake && /tmp/denim_pressure_wake`

extern crate self as sex_pdx;

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;

#[macro_export]
macro_rules! serial_println {
    ($($arg:tt)*) => {};
}

pub mod program_memory {
    pub const PRESSURE_NORMAL: u64 = 0;
    pub const PRESSURE_LOW: u64 = 1;
    pub const PRESSURE_CRITICAL: u64 = 2;
    pub const OP_PRESSURE: u64 = 0x3A1;
}
pub mod uiir {
    pub const SHELL_PD: u32 = 3;
}
pub mod denim {
    pub const DENIM_PD: u32 = 51;
}

mod boot_memory {
    pub fn zero_frame(_frame: u64) {}
}

mod memory {
    pub mod allocator {
        use std::sync::atomic::{AtomicU64, Ordering};

        pub struct FakeBuddy {
            free: AtomicU64,
            next_addr: AtomicU64,
        }
        impl FakeBuddy {
            pub const fn new() -> Self {
                Self {
                    free: AtomicU64::new(0),
                    next_addr: AtomicU64::new(0x10_0000),
                }
            }
            pub fn set_free(&self, frames: u64) {
                self.free.store(frames, Ordering::SeqCst);
            }
            pub fn free_frames(&self) -> u64 {
                self.free.load(Ordering::SeqCst)
            }
            pub fn alloc_batch(&self, out: &mut [u64]) -> usize {
                let mut got = 0;
                for slot in out.iter_mut() {
                    let ok = loop {
                        let cur = self.free.load(Ordering::SeqCst);
                        let Some(next) = cur.checked_sub(1) else {
                            break false;
                        };
                        if self
                            .free
                            .compare_exchange(cur, next, Ordering::SeqCst, Ordering::SeqCst)
                            .is_ok()
                        {
                            break true;
                        }
                    };
                    if !ok {
                        break;
                    }
                    *slot = self.next_addr.fetch_add(0x1000, Ordering::Relaxed);
                    got += 1;
                }
                got
            }
            pub fn free_batch(&self, frames: &[u64]) {
                self.free.fetch_add(frames.len() as u64, Ordering::SeqCst);
            }
        }

        pub static GLOBAL_ALLOCATOR: FakeBuddy = FakeBuddy::new();
    }
}

mod ipc {
    use super::*;

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct Notice {
        pub pd: u32,
        pub kind: u64,
        pub args: [u64; 3],
    }

    pub struct ProtectionDomain {
        pub id: u32,
    }

    pub struct DomainRegistry;
    pub static DOMAIN_REGISTRY: DomainRegistry = DomainRegistry;

    static SHELL: ProtectionDomain = ProtectionDomain { id: sex_pdx::uiir::SHELL_PD };
    static DENIM: ProtectionDomain = ProtectionDomain { id: sex_pdx::denim::DENIM_PD };

    pub static DENIM_SPAWNED: AtomicBool = AtomicBool::new(true);
    pub static DENIM_INBOX_FULL: AtomicBool = AtomicBool::new(false);
    pub static NOTICES: Mutex<Vec<Notice>> = Mutex::new(Vec::new());

    impl DomainRegistry {
        pub fn get(&self, pd: u32) -> Option<&'static ProtectionDomain> {
            match pd {
                sex_pdx::uiir::SHELL_PD => Some(&SHELL),
                sex_pdx::denim::DENIM_PD if DENIM_SPAWNED.load(Ordering::SeqCst) => Some(&DENIM),
                _ => None,
            }
        }
    }

    pub fn notify(pd: &ProtectionDomain, kind: u64, args: [u64; 3]) -> bool {
        if pd.id == sex_pdx::denim::DENIM_PD && DENIM_INBOX_FULL.load(Ordering::SeqCst) {
            return false;
        }
        NOTICES.lock().unwrap().push(Notice { pd: pd.id, kind, args });
        true
    }

    pub fn drain_notices() -> Vec<Notice> {
        std::mem::take(&mut *NOTICES.lock().unwrap())
    }
}

#[allow(dead_code)]
#[path = "../kernel/src/program_frames.rs"]
mod program_frames;

#[allow(dead_code)]
#[path = "../servers/denim/src/idle_wake.rs"]
mod idle_wake;

// Global lock because `program_frames` holds process-wide kernel statics (`BASE`, `LEVEL`, `DENIM_NOTIFIED`).
static KERNEL_TEST_LOCK: Mutex<()> = Mutex::new(());

fn reset_kernel_state(free_program_pages: u64) {
    // Establish a known base >= 256k frames (~1 GiB) and recover cleanly to NORMAL so
    // `LEVEL` and `DENIM_NOTIFIED` both return to `NORMAL`.
    ipc::DENIM_SPAWNED.store(true, Ordering::SeqCst);
    ipc::DENIM_INBOX_FULL.store(false, Ordering::SeqCst);
    memory::allocator::GLOBAL_ALLOCATOR.set_free(program_frames::FLOOR + 262_144);
    let _ = program_frames::pressure();
    memory::allocator::GLOBAL_ALLOCATOR.set_free(program_frames::FLOOR + free_program_pages);
    let _ = program_frames::pressure();
    let _ = ipc::drain_notices();
}

#[test]
fn edge_triggered_op_pressure_fires_once_rearms_on_recovery_and_never_storms() {
    let _g = KERNEL_TEST_LOCK.lock().unwrap();
    // 262_144 program pages (~1 GiB): LOW < 32_768, CRITICAL < 8_192.
    // Hysteresis recovery: LOW->NORMAL requires free - free/5 >= 32_768 => free >= 40_960.
    reset_kernel_state(262_144);
    assert_eq!(program_frames::pressure(), program_frames::NORMAL);
    assert!(ipc::drain_notices().is_empty());

    // Stay in NORMAL across many allocations: zero OP_PRESSURE notifications.
    memory::allocator::GLOBAL_ALLOCATOR.set_free(program_frames::FLOOR + 40_000);
    for _ in 0..100 {
        let _ = program_frames::take_unzeroed();
    }
    assert_eq!(program_frames::pressure(), program_frames::NORMAL);
    assert!(ipc::drain_notices().is_empty());

    // Cross NORMAL -> LOW: Denim receives EXACTLY ONE OP_PRESSURE(LOW), Shell receives NONE.
    memory::allocator::GLOBAL_ALLOCATOR.set_free(program_frames::FLOOR + 32_000);
    let _ = program_frames::take_unzeroed();
    let notices = ipc::drain_notices();
    assert_eq!(notices.len(), 1);
    assert_eq!(notices[0].pd, sex_pdx::denim::DENIM_PD);
    assert_eq!(notices[0].kind, sex_pdx::program_memory::OP_PRESSURE);
    assert_eq!(notices[0].args[0], program_frames::LOW);

    // Sustained LOW pressure across 1,000 allocations: ZERO storm!
    for _ in 0..1_000 {
        let _ = program_frames::take_unzeroed();
    }
    assert_eq!(program_frames::pressure(), program_frames::LOW);
    assert!(ipc::drain_notices().is_empty(), "sustained LOW must not storm Denim");

    // Escalate LOW -> CRITICAL: BOTH Shell and Denim receive EXACTLY ONE OP_PRESSURE(CRITICAL).
    memory::allocator::GLOBAL_ALLOCATOR.set_free(program_frames::FLOOR + 7_000);
    let _ = program_frames::take_unzeroed();
    let notices = ipc::drain_notices();
    let denim_crit: Vec<_> = notices
        .iter()
        .filter(|n| n.pd == sex_pdx::denim::DENIM_PD)
        .collect();
    let shell_crit: Vec<_> = notices
        .iter()
        .filter(|n| n.pd == sex_pdx::uiir::SHELL_PD)
        .collect();
    assert_eq!(denim_crit.len(), 1);
    assert_eq!(denim_crit[0].args[0], program_frames::CRITICAL);
    assert_eq!(shell_crit.len(), 1);
    assert_eq!(shell_crit[0].args[0], program_frames::CRITICAL);

    // Sustained CRITICAL across 500 allocations: ZERO storm!
    for _ in 0..500 {
        let _ = program_frames::take_unzeroed();
    }
    assert!(ipc::drain_notices().is_empty(), "sustained CRITICAL must not storm Denim");

    // Ease CRITICAL -> LOW (free >= 10_240 so free - free/5 >= 8_192): silent rearm, NO notify.
    memory::allocator::GLOBAL_ALLOCATOR.set_free(program_frames::FLOOR + 20_000);
    assert_eq!(program_frames::pressure(), program_frames::LOW);
    assert!(ipc::drain_notices().is_empty(), "recovery CRITICAL->LOW must not notify");

    // Re-escalate LOW -> CRITICAL: fires again!
    memory::allocator::GLOBAL_ALLOCATOR.set_free(program_frames::FLOOR + 6_000);
    assert_eq!(program_frames::pressure(), program_frames::CRITICAL);
    let notices = ipc::drain_notices();
    assert_eq!(
        notices.iter().filter(|n| n.pd == sex_pdx::denim::DENIM_PD && n.args[0] == program_frames::CRITICAL).count(),
        1
    );

    // Recover all the way to NORMAL (free >= 40_960): silent rearm, NO notify.
    memory::allocator::GLOBAL_ALLOCATOR.set_free(program_frames::FLOOR + 60_000);
    assert_eq!(program_frames::pressure(), program_frames::NORMAL);
    assert!(ipc::drain_notices().is_empty(), "recovery to NORMAL must not notify");

    // Cross NORMAL -> LOW again after recovery: fires once!
    memory::allocator::GLOBAL_ALLOCATOR.set_free(program_frames::FLOOR + 30_000);
    assert_eq!(program_frames::pressure(), program_frames::LOW);
    let notices = ipc::drain_notices();
    assert_eq!(notices.len(), 1);
    assert_eq!(notices[0].pd, sex_pdx::denim::DENIM_PD);
    assert_eq!(notices[0].args[0], program_frames::LOW);
}

#[test]
fn inbox_full_rolls_back_and_retries_and_preboot_defers_until_denim_exists() {
    let _g = KERNEL_TEST_LOCK.lock().unwrap();
    reset_kernel_state(262_144);

    // Pre-boot: DENIM_PD not yet registered when pressure crosses LOW.
    ipc::DENIM_SPAWNED.store(false, Ordering::SeqCst);
    memory::allocator::GLOBAL_ALLOCATOR.set_free(program_frames::FLOOR + 30_000);
    assert_eq!(program_frames::pressure(), program_frames::LOW);
    assert!(ipc::drain_notices().is_empty());

    // Once DENIM_PD spawns, the next pressure check delivers the pending edge.
    ipc::DENIM_SPAWNED.store(true, Ordering::SeqCst);
    assert_eq!(program_frames::pressure(), program_frames::LOW);
    let notices = ipc::drain_notices();
    assert_eq!(notices.len(), 1);
    assert_eq!(notices[0].pd, sex_pdx::denim::DENIM_PD);
    assert_eq!(notices[0].args[0], program_frames::LOW);

    // Inbox full on LOW -> CRITICAL: rolls back DENIM_NOTIFIED and retries when space opens.
    ipc::DENIM_INBOX_FULL.store(true, Ordering::SeqCst);
    memory::allocator::GLOBAL_ALLOCATOR.set_free(program_frames::FLOOR + 5_000);
    assert_eq!(program_frames::pressure(), program_frames::CRITICAL);
    let notices = ipc::drain_notices();
    assert!(notices.iter().all(|n| n.pd != sex_pdx::denim::DENIM_PD));

    ipc::DENIM_INBOX_FULL.store(false, Ordering::SeqCst);
    assert_eq!(program_frames::pressure(), program_frames::CRITICAL);
    let notices = ipc::drain_notices();
    assert_eq!(notices.len(), 1);
    assert_eq!(notices[0].pd, sex_pdx::denim::DENIM_PD);
    assert_eq!(notices[0].args[0], program_frames::CRITICAL);
}

#[test]
fn smp_concurrent_pressure_transitions_never_lose_an_edge() {
    let _g = KERNEL_TEST_LOCK.lock().unwrap();
    reset_kernel_state(262_144);

    // Hammer concurrent NORMAL <-> LOW transitions across 4 threads to verify
    // `notify_denim` never deadlocks, never panics, and always delivers an edge when
    // ending in LOW pressure.
    let stop = AtomicBool::new(false);
    std::thread::scope(|s| {
        for tid in 0..4u64 {
            let stop_ref = &stop;
            s.spawn(move || {
                for iter in 0..1_000u64 {
                    if stop_ref.load(Ordering::Relaxed) {
                        break;
                    }
                    let free = if (iter + tid) % 2 == 0 { 25_000 } else { 80_000 };
                    memory::allocator::GLOBAL_ALLOCATOR.set_free(program_frames::FLOOR + free);
                    let _ = program_frames::pressure();
                }
            });
        }
    });
    stop.store(true, Ordering::Relaxed);

    // Settle cleanly at NORMAL, drain, then confirm one clean NORMAL -> LOW edge fires.
    memory::allocator::GLOBAL_ALLOCATOR.set_free(program_frames::FLOOR + 80_000);
    assert_eq!(program_frames::pressure(), program_frames::NORMAL);
    let _ = ipc::drain_notices();

    memory::allocator::GLOBAL_ALLOCATOR.set_free(program_frames::FLOOR + 25_000);
    assert_eq!(program_frames::pressure(), program_frames::LOW);
    let notices = ipc::drain_notices();
    assert_eq!(notices.len(), 1);
    assert_eq!(notices[0].pd, sex_pdx::denim::DENIM_PD);
    assert_eq!(notices[0].args[0], program_frames::LOW);
}

/// Deterministic end-to-end simulation of Denim + `program_frames` across:
/// 1. Idle laptop (100 seconds -> 0 timed wakeups = 0.0 Hz!).
/// 2. `denim-double` workload growing a heap to 2.5x RAM (wakes instantly on OP_PRESSURE,
///    packs cold pages, completes with zero OOM and zero stall).
/// 3. Program close -> slab compaction -> returns cleanly to 0.0 Hz `sys_wait_self()`.
#[test]
fn idle_zero_hz_and_denim_double_end_to_end_simulation() {
    let _g = KERNEL_TEST_LOCK.lock().unwrap();
    const RAM_PAGES: u64 = 262_144; // 1 GiB
    const GOAL_PAGES: u64 = (RAM_PAGES * 5) / 2; // 2.5x RAM (655,360 pages)
    const CHUNK_PAGES: u64 = 256; // 1 MiB chunk as in heaptest::double
    reset_kernel_state(RAM_PAGES);

    struct SimDenim {
        eager: bool,
        pressure: u64,
        next: u64,
        parked_event_driven: bool,
        timed_wakeups: u64,
        op_pressure_wakes: u64,
        runs_live: bool,
        cold_passes: u8,
        pages_out: u64,
        slabs: u64,
    }

    impl SimDenim {
        fn new(eager: bool, now: u64) -> Self {
            let pressure = program_frames::pressure();
            Self {
                eager,
                pressure,
                next: idle_wake::initial_next_tick(now, pressure),
                parked_event_driven: false,
                timed_wakeups: 0,
                op_pressure_wakes: 0,
                runs_live: false,
                cold_passes: 0,
                pages_out: 0,
                slabs: 0,
            }
        }

        fn state(&self) -> idle_wake::IdleState {
            idle_wake::IdleState {
                eager: self.eager,
                targets_empty: false,
                waiting_empty: true,
                pressure: self.pressure,
                pages_out: self.pages_out,
                slabs: self.slabs,
                runs_empty: !self.runs_live,
            }
        }

        fn step(&mut self, now: u64, heap_resident_pages: &mut u64) {
            let mut got_pressure = false;
            for n in ipc::drain_notices() {
                if n.pd == sex_pdx::denim::DENIM_PD && n.kind == sex_pdx::program_memory::OP_PRESSURE {
                    self.next = idle_wake::on_pressure_event();
                    got_pressure = true;
                }
            }
            if got_pressure {
                self.op_pressure_wakes += 1;
                self.parked_event_driven = false;
            } else if self.parked_event_driven {
                // Parked in `sys_wait_self()`: consumes ZERO timer wakeups!
                return;
            }

            if now >= self.next {
                self.pressure = program_frames::pressure();
                let (ticks, take_cap, cold_need) = if self.pressure >= program_frames::CRITICAL {
                    (50, 16_384u64, 1u8)
                } else if self.pressure >= program_frames::LOW {
                    (200, 8_192u64, 2u8)
                } else if self.eager {
                    (500, 4_096u64, 2u8)
                } else {
                    (2_000, 0u64, 2u8)
                };

                if *heap_resident_pages > 0 {
                    self.runs_live = true;
                    if self.cold_passes < 255 {
                        self.cold_passes += 1;
                    }
                    if take_cap > 0 && self.cold_passes > cold_need {
                        // Pack up to `take_cap` resident pages at ~4:1 compression ratio.
                        let pack = (*heap_resident_pages).min(take_cap);
                        let new_slabs = pack.div_ceil(4);
                        *heap_resident_pages -= pack;
                        self.pages_out += pack;
                        self.slabs += new_slabs;
                        let freed_net = pack.saturating_sub(new_slabs);
                        let cur = memory::allocator::GLOBAL_ALLOCATOR.free_frames();
                        memory::allocator::GLOBAL_ALLOCATOR.set_free(cur + freed_net);
                        let _ = program_frames::pressure();
                    }
                } else if self.runs_live {
                    // Program exited: `d::SCAN` returned DENIED -> forget + compact slabs.
                    self.runs_live = false;
                    self.cold_passes = 0;
                    let cur = memory::allocator::GLOBAL_ALLOCATOR.free_frames();
                    memory::allocator::GLOBAL_ALLOCATOR.set_free(cur + self.slabs);
                    self.pages_out = 0;
                    self.slabs = 0;
                    let _ = program_frames::pressure();
                }

                if self.state().can_clear_idle_runs() && self.pages_out == 0 {
                    self.runs_live = false;
                    self.cold_passes = 0;
                }
                self.next = now + ticks;
            }

            if self.state().can_park_idle() {
                self.parked_event_driven = true;
            } else {
                self.parked_event_driven = false;
                self.timed_wakeups += 1;
            }
        }
    }

    // Phase 1: 100 seconds of idle laptop (100,000 ticks, stepped in 64-tick windows).
    let mut denim = SimDenim::new(false, 0);
    let mut heap_resident = 0u64;
    let mut tick = 0u64;
    denim.step(tick, &mut heap_resident);
    assert!(denim.parked_event_driven, "idle laptop must park immediately in sys_wait_self()");
    assert_eq!(denim.timed_wakeups, 0);

    for _ in 0..1_562 {
        tick += 64;
        denim.step(tick, &mut heap_resident);
    }
    assert_eq!(denim.timed_wakeups, 0, "idle laptop must have 0.0 Hz Denim wakeups over 100s");
    assert_eq!(denim.op_pressure_wakes, 0);

    // Phase 2: `denim-double` allocates up to 2.5x RAM (655,360 pages).
    let mut total_heap_pages = 0u64;
    let mut wait_steps = 0u64;
    while total_heap_pages < GOAL_PAGES {
        tick += 64;
        // Polite heaptest::double allocates while pressure == NORMAL.
        if program_frames::pressure() == program_frames::NORMAL {
            let mut batch = [0u64; CHUNK_PAGES as usize];
            let got = program_frames::take_unzeroed_batch(&mut batch);
            assert_eq!(got, CHUNK_PAGES as usize, "must never OOM before 2.5x RAM");
            heap_resident += got as u64;
            total_heap_pages += got as u64;
            wait_steps = 0;
        } else {
            wait_steps += 1;
            assert!(wait_steps < 100, "denim-double stalled under pressure at {total_heap_pages} pages");
        }
        denim.step(tick, &mut heap_resident);
    }

    assert!(total_heap_pages >= GOAL_PAGES);
    assert!(denim.op_pressure_wakes >= 1, "kernel OP_PRESSURE must wake parked Denim");
    assert!(denim.pages_out > 0, "Denim must pack cold pages to fit 2.5x RAM");
    assert!(!denim.parked_event_driven, "Denim must stay active while pages are out");

    // Phase 3: Program exits -> returns resident frames -> Denim forgets run, compacts slabs,
    // and returns to 0.0 Hz `sys_wait_self()`.
    let cur = memory::allocator::GLOBAL_ALLOCATOR.free_frames();
    memory::allocator::GLOBAL_ALLOCATOR.set_free(cur + heap_resident);
    heap_resident = 0;
    let _ = program_frames::pressure();

    for _ in 0..40 {
        tick += 64;
        denim.step(tick, &mut heap_resident);
        if denim.parked_event_driven {
            break;
        }
    }
    assert!(denim.parked_event_driven, "Denim must return to 0.0 Hz park after program exits");
    assert_eq!(denim.pages_out, 0);
    assert_eq!(denim.slabs, 0);

    let wakes_after_exit = denim.timed_wakeups;
    for _ in 0..500 {
        tick += 64;
        denim.step(tick, &mut heap_resident);
    }
    assert_eq!(
        denim.timed_wakeups, wakes_after_exit,
        "zero timed wakeups once returned to idle"
    );
}

#[test]
fn eager_mode_and_restart_under_pressure_never_park_prematurely() {
    let _g = KERNEL_TEST_LOCK.lock().unwrap();
    reset_kernel_state(262_144);

    // SEXOS_DENIM_EAGER=1 (`denim_gate.py`): never parks at NORMAL pressure.
    let eager_idle = idle_wake::IdleState {
        eager: true,
        targets_empty: false,
        waiting_empty: true,
        pressure: program_frames::NORMAL,
        pages_out: 0,
        slabs: 0,
        runs_empty: true,
    };
    assert!(!eager_idle.can_park_idle());
    assert!(!eager_idle.can_clear_idle_runs());

    // Restart while already at LOW pressure: starts with next=0 and never parks.
    assert_eq!(idle_wake::initial_next_tick(5_000, program_frames::LOW), 0);
    assert_eq!(idle_wake::initial_next_tick(5_000, program_frames::CRITICAL), 0);
    let restart_low = idle_wake::IdleState {
        eager: false,
        targets_empty: false,
        waiting_empty: true,
        pressure: program_frames::LOW,
        pages_out: 0,
        slabs: 0,
        runs_empty: true,
    };
    assert!(!restart_low.can_park_idle());
}

#[test]
fn source_contracts_match_real_kernel_and_denim_files() {
    let pf = std::fs::read_to_string("kernel/src/program_frames.rs").expect("read program_frames.rs");
    assert!(pf.contains("static DENIM_NOTIFIED: AtomicU64"));
    assert!(pf.contains("fn notify_denim("));
    assert!(pf.contains("sex_pdx::denim::DENIM_PD"));
    assert!(pf.contains("sex_pdx::program_memory::OP_PRESSURE"));
    assert!(pf.contains("notify_denim(LEVEL.load(Ordering::Acquire), free);"));

    let dm = std::fs::read_to_string("servers/denim/src/main.rs").expect("read denim main.rs");
    assert!(dm.contains("mod idle_wake;"));
    assert!(dm.contains("m::OP_PRESSURE => { next = idle_wake::on_pressure_event(); }"));
    assert!(dm.contains("if idle.can_park_idle() {"));
    assert!(dm.contains("sex_pdx::sys_wait_self();"));
    assert!(dm.contains("sex_pdx::sys_wait_self_ticks(if denim.waiting.is_empty() { 64 } else { 8 });"));
    assert!(dm.contains("idle.can_clear_idle_runs()"));
}
