// SPDX-License-Identifier: GPL-3.0-only
//! Workers: more tasks for a running program (`sex_pdx::program_threads`).
//!
//! A worker shares its program's domain, so it has the same key, memory and
//! authority; starting one mints nothing. It belongs to one run: when the run ends
//! every worker is told to exit, and the run cannot be retired (its frames reused)
//! until every worker is Dead. A worker that faults ends the whole run.
//!
//! Worker tasks are kept and reused: a queue may still hold a pointer to a task that
//! just died, so a task's memory is never freed, only re-armed once it is Dead.
use crate::scheduler::{task_ownership::{ParkResult, Phase}, Task, SCHEDULERS};
use alloc::boxed::Box;
use core::sync::atomic::Ordering;
use sex_kernel_rules::program_lifecycle::workers as w;
use sex_pdx::program_threads as t;
use spin::Mutex;

struct Table(w::WorkerState<*mut Task>);
// Task pointers are owned by this table for good; tasks synchronise through their atomics.
unsafe impl Send for Table {}
static TABLE: Mutex<Table> = Mutex::new(Table(w::WorkerState::new()));

/// Interrupts are off in syscalls; a holder on another core may be waiting for this
/// one to answer a shootdown, so answer while waiting.
fn table() -> spin::MutexGuard<'static, Table> {
    loop {
        if let Some(held) = TABLE.try_lock() { return held; }
        crate::smp::tlb::service();
        core::hint::spin_loop();
    }
}

fn dead(task: *mut Task) -> bool {
    let s = unsafe { (*task).state.snapshot() };
    matches!(s.phase, Phase::Constructed | Phase::Dead) && s.owner_core.is_none()
}

/// Syscall 83 `SPAWN_ON`: a driver service's worker on core r8 (wrapped to the cores
/// online). rsi = entry, rdx = stack top, r10 = argument → rsi = worker id.
pub fn spawn_service(regs: &mut crate::interrupts::SyscallRegs) -> u64 {
    let pd = crate::core_local::CoreLocal::get().current_pd_ref();
    let (entry, stack, arg, core) = (regs.rsi, regs.rdx, regs.r10, regs.r8);
    regs.rsi = 0;
    // A BOOT service that drives a device: it may start workers pinned to cores, one per
    // device queue. Its workers end when the service is ended (`end`).
    if !crate::device_irq::holds_lease(pd.id) { return t::DENIED; }
    // Task ids for driver workers: just under the program runs' range (0x4000_0000 up),
    // above every BOOT task. Dead workers are reused, so the range never runs out in
    // practice; if it does, SPAWN_ON is refused.
    let online = crate::smp::ONLINE.load(Ordering::Acquire) as u64;
    let Some((id, target_core)) = table().0.alloc_service_task(core, online) else { return t::FULL };
    match spawn_on(pd, w::SERVICE_RUN, id, entry, stack, arg, Some(target_core)) {
        Ok(id) => { regs.rsi = id; t::OK }
        Err(e) => e,
    }
}

/// Starts a worker for `target`'s run `run`. The caller holds the program table and
/// has checked that `run` is the row's live run, so no end can race this.
pub fn spawn(pd: &crate::capability::ProtectionDomain, run: u32, id: u32, entry: u64, stack: u64, arg: u64) -> Result<u64, u64> {
    spawn_on(pd, run, id, entry, stack, arg, None)
}

fn spawn_on(pd: &crate::capability::ProtectionDomain, run: u32, id: u32, entry: u64, stack: u64, arg: u64, core: Option<u32>) -> Result<u64, u64> {
    let mut table = table();
    let now = crate::interrupts::TICKS.load(Ordering::Relaxed);
    let (task, home) = table.0.workers.spawn_slot::<{ SCHEDULERS.len() }>(
        pd.id, run, entry, stack, now, t::MAX_WORKERS, core, (t::INVALID, t::FULL, t::RETRY), dead,
        |task| unsafe { (*task).home.load(Ordering::Acquire) },
        |loads| w::choose_core(crate::smp::logical_home(pd.id as u64), crate::smp::program_cores(), loads, crate::smp::program_core),
        || Box::leak(Box::new(Task::with_kernel_stack(id, entry, stack, pd, true, w::WORKER_KSTACK_BYTES))) as *mut Task,
    )?;
    unsafe {
        (*task).rearm(id, entry, stack, pd);
        // The argument arrives in rdi: the forged frame's seventh slot from its base.
        *((*task).context.kstack_top as *mut u64).add(6) = arg;
        (*task).context.rdi = arg;
        (*task).home.store(home, Ordering::Release);
    }
    drop(table);
    let core = crate::core_local::CoreLocal::get().core_id as usize;
    if !SCHEDULERS[core].activate_task(task) { return Err(t::DENIED); }
    crate::serial_println!("[program.worker.start] target={} run={} worker={} core={}", pd.id, run, id, unsafe { (*task).home.load(Ordering::Relaxed) });
    Ok(id as u64)
}

/// Whether `task` is one of a program's workers.
pub fn is_worker(task: *mut Task) -> bool { table().0.workers.worker_row(task).is_some() }

/// A live worker of `target` that `pick` chooses.
pub fn find(target: u32, pick: impl Fn(*mut Task) -> bool) -> Option<*mut Task> {
    table().0.workers.find_live(target, dead, pick)
}

/// The run of `target` has ended: every worker is told to exit. Blocked and queued
/// ones die without running again; one running on a core is switched out at its next tick.
pub fn end(target: u32) {
    let mut table = table();
    table.0.clear_target_waiters(target);
    table.0.workers.for_each_target(target, |run, task| unsafe {
        if (*task).state.exit() {
            crate::scheduler::purge_handoff_for_task(task);
            crate::scheduler::unpark_thread(task);
            crate::serial_println!("[program.worker.end] target={} run={} worker={}", target, run, (*task).id);
        }
    });
}

/// Every worker of `target` is Dead (or never started), so the run's memory may go.
pub fn all_dead(target: u32) -> bool { table().0.workers.all_dead(target, dead) }

/// A task faulted and is being ended. A worker's fault ends its whole run.
pub fn faulted(task: *mut Task) {
    let Some(target) = table().0.workers.worker_row(task) else { return };
    let Some(pd) = crate::ipc::DOMAIN_REGISTRY.get(target) else { return };
    let main = pd.main_task.load(Ordering::Acquire);
    if !main.is_null() && unsafe { (*main).state.exit() } {
        crate::scheduler::purge_handoff_for_task(main);
        crate::scheduler::unpark_thread(main);
        crate::serial_println!("[program.worker.fault] target={} worker={} run_ended=1", target, unsafe { (*task).id });
    }
}

fn wake_at(target: u32, at: u64, most: u64) -> u64 {
    table().0.wake_at(target, at, most, |task| {
        unsafe { (*task).wait_deadline.cancel(); }
        crate::scheduler::unpark_thread(task);
    })
}

/// Core 0's timer, every tick: timed waits whose deadline has passed wake up. Skipped
/// if the table is busy; the next tick looks again.
pub fn poll(now: u64) {
    let Some(mut table) = TABLE.try_lock() else { return };
    table.0.poll_waiters(
        |task| unsafe { (*task).wait_deadline.take_due(now).is_some() },
        crate::scheduler::unpark_thread,
    );
}

/// Syscall 83. May not return (EXIT, or WAIT that sleeps).
pub fn call(regs: &mut crate::interrupts::SyscallRegs, op: u64, a: u64, b: u64, c: u64) -> u64 {
    let core = crate::core_local::CoreLocal::get();
    let pd = core.current_pd_ref();
    let current = SCHEDULERS[core.core_id as usize].current_task.load(Ordering::Acquire);
    regs.rsi = 0;
    match op {
        t::SPAWN => match crate::app_resources::spawn_worker(pd, a, b, c) {
            Ok(id) => { regs.rsi = id; t::OK }
            // Denim's pages come back first; the program's spawn tries again.
            Err(crate::app_resource_state::RECALL) => { crate::denim::recall(pd.id); t::RETRY }
            Err(e) => e,
        },
        t::CORES => {
            if crate::app_resources::live_run(pd).is_err() { return t::DENIED; }
            regs.rsi = crate::smp::program_cores().max(1) as u64;
            t::OK
        }
        t::EXIT => {
            if current.is_null() || table().0.workers.worker_row(current) != Some(pd.id) { return t::DENIED; }
            // The worker stops before its joiner hears: once this task is exited no core
            // runs it again, and the store and wake below happen in its last syscall.
            unsafe { (*current).state.exit(); }
            if w::is_valid_exit_notify(a) && crate::syscalls::user_bytes_writable(a, 4) {
                crate::smap::user(|| unsafe { core::ptr::write_volatile(a as *mut u32, 1) });
                wake_at(pd.id, a, u64::MAX);
            }
            // A clean end: reason 0, so the run goes on.
            regs.rdi = 0;
            unsafe { crate::scheduler::finish_current_task(regs as *const _) }
        }
        t::WAIT => {
            if !w::is_valid_wait_addr(a) || !crate::syscalls::user_bytes_readable(a, 4) || current.is_null() { return t::INVALID; }
            if crate::app_resources::live_run(pd).is_err() { return t::DENIED; }
            {
                let mut tbl = table();
                // Checked under the table lock, which every WAKE takes: a value changed
                // and woken after this read finds the waiter registered.
                let val = crate::smap::user(|| unsafe { core::ptr::read_volatile(a as *const u32) });
                // A timed wait: `poll` wakes it once the deadline passes. Long waits wake
                // early at the deadline cap; the caller checks its clock and waits again.
                if !tbl.0.try_register_wait(pd.id, current, a, val, b, c, |ticks| unsafe {
                    (*current).wait_deadline.cancel();
                    if let Some(t) = ticks { (*current).wait_deadline.arm(crate::interrupts::TICKS.load(Ordering::Relaxed), t); }
                }) { return t::AGAIN; }
            }
            match unsafe { (*current).state.park(core.core_id) } {
                ParkResult::WakeConsumed => {
                    unsafe { (*current).wait_deadline.cancel(); }
                    table().0.remove_waiter(current);
                    t::OK
                }
                ParkResult::Blocked | ParkResult::Exited => {
                    regs.rax = t::OK;
                    unsafe { crate::scheduler::yield_and_switch(regs as *const _) }
                }
                ParkResult::NotOwner => panic!("PROGRAM_WAIT_WITHOUT_OWNER"),
            }
        }
        t::TLS => {
            // A user address only: the kernel never reads through FS, but a kernel
            // pointer here would be a value no user code should hold.
            if current.is_null() || !w::is_valid_tls_base(a) { return t::INVALID; }
            if crate::app_resources::live_run(pd).is_err() { return t::DENIED; }
            unsafe {
                (*current).context.fs_base = a;
                crate::core_local::CoreLocal::get().last_fs_base.store(a, Ordering::Relaxed);
                x86_64::registers::model_specific::FsBase::write(x86_64::VirtAddr::new(a));
            }
            t::OK
        }
        t::WAKE => {
            if !w::is_valid_wait_addr(a) { return t::INVALID; }
            regs.rsi = wake_at(pd.id, a, b);
            t::OK
        }
        _ => t::INVALID,
    }
}
