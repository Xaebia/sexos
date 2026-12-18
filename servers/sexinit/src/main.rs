// SPDX-License-Identifier: GPL-3.0-only
//! `sexinit`: Ring-3 runit-style init supervisor daemon for SexOS.
//!
//! Policy lives here; the microkernel keeps Stage-0 mechanism only (MMU/IOMMU/PKU,
//! IPC, static capability sealing `runtime_mint=0`, and hardware device leases).
//!
//! Responsibilities:
//! - Holds the live declarative [`ServiceTable`] (seeded from `default_sexos_table()`,
//!   self-healed via [`Doctor::fix`] on startup).
//! - Computes validated topological parallel boot waves (`plan_boot_waves`).
//! - Runs the [`Supervisor`] exponential-backoff + quarantine state machine at 20 Hz
//!   (50 ms idle ticks, zero busy-spin).
//! - Serves typed PDX control messages (`OP_PING`, `OP_STATUS_SUMMARY`, `OP_DOCTOR`,
//!   `OP_FIX`, `OP_REPORT_EXIT`, `OP_RESTART`, `OP_UNQUARANTINE`) for `silk-shell`
//!   and `sv`.

#![no_std]
#![no_main]

extern crate alloc;

use core::panic::PanicInfo;
use sex_init::{
    default_sexos_table, plan_boot_waves, Doctor, ServiceState, ServiceTable, Supervisor,
    SupervisorAction, TantalizeScheduler,
};
use sex_pdx::{
    display_boot, get_ticks, pdx_reply, pdx_try_listen_raw, serial_println, sys_set_state,
    sys_wait_self_ticks, SVC_STATE_LISTENING,
};

// ── Heap ───────────────────────────────────────────────────────────────────

const HEAP_BYTES: usize = 512 * 1024;
#[repr(align(4096))]
struct HeapBytes([u8; HEAP_BYTES]);
static mut HEAP: HeapBytes = HeapBytes([0; HEAP_BYTES]);

#[global_allocator]
static ALLOCATOR: linked_list_allocator::LockedHeap = linked_list_allocator::LockedHeap::empty();

#[panic_handler]
fn panic(info: &PanicInfo) -> ! {
    serial_println!("[sexinit.panic] {}", info);
    loop {
        let _ = sys_wait_self_ticks(64);
    }
}

// ── PDX Control Protocol ───────────────────────────────────────────────────

/// Own listen slot (standard self-inbox slot 0).
const LISTEN_SLOT: u64 = 0;
/// Supervisor timer cadence: 50 ms (20 Hz), zero busy-spin.
const TICK_INTERVAL_MS: u64 = 50;

/// Ping: returns `(wave_count << 32) | entry_count`.
const OP_PING: u64 = 0x5000;
/// Status summary: returns packed `(total << 48) | (enabled << 32) | (running << 16) | quarantined`.
const OP_STATUS_SUMMARY: u64 = 0x5001;
/// Run `sv doctor` without mutating: returns number of diagnostics (0 = healthy).
const OP_DOCTOR: u64 = 0x5002;
/// Run `sv fix`: returns number of repairs applied.
const OP_FIX: u64 = 0x5003;
/// Report service exit (`arg1 = pd_id`, `arg2 = exit_code as u64`): returns 1 if quarantined, 0 otherwise.
const OP_REPORT_EXIT: u64 = 0x5004;
/// Request clean restart (`arg1 = pd_id`): returns 1 if scheduled, 0 if unknown PD.
const OP_RESTART: u64 = 0x5005;
/// Clear crash-loop quarantine (`arg1 = pd_id`): returns 1 if cleared, 0 otherwise.
const OP_UNQUARANTINE: u64 = 0x5006;
/// Notify `sexinit` that `[boot.desktop.shown]` has painted; unlocks deferred `PostDesktop` work.
const OP_DESKTOP_SHOWN: u64 = 0x5007;
/// Query `TantalizeScheduler` stage counts: `(prewarm << 32) | (essential << 16) | post_desktop`.
const OP_TANTALIZE_STATS: u64 = 0x5008;

/// Map well-known SexOS Protection Domain IDs (`kernel/src/init.rs`) to service names.
fn pd_to_name(pd_id: u32) -> Option<&'static str> {
    match pd_id {
        1 => Some("sexdisplay"),
        2 => Some("sexdrive"),
        3 => Some("silk-shell"),
        4 => Some("sexinput"),
        5 => Some("sexusb"),
        6 => Some("silkbar"),
        7 => Some("linen"),
        9 => Some("quil"),
        10 => Some("sexbell"),
        11 => Some("sexfiles"),
        12 => Some("spindle"),
        13 => Some("sexnet"),
        15 => Some("kaleidoscope"),
        50 => Some("sexacpi"),
        51 => Some("denim"),
        52 => Some("cufflinks"),
        53 => Some("sexgpu-nv"),
        54 => Some("saddle"),
        _ => None,
    }
}

fn pack_summary(table: &ServiceTable, sup: &Supervisor) -> u64 {
    let total = (table.entries.len().min(0xFFFF)) as u64;
    let enabled = (table.entries.iter().filter(|e| e.enabled).count().min(0xFFFF)) as u64;
    let running = (sup
        .records
        .values()
        .filter(|r| matches!(r.state, ServiceState::Running))
        .count()
        .min(0xFFFF)) as u64;
    let quarantined = (sup
        .records
        .values()
        .filter(|r| matches!(r.state, ServiceState::Quarantined { .. }))
        .count()
        .min(0xFFFF)) as u64;
    (total << 48) | (enabled << 32) | (running << 16) | quarantined
}

fn handle_message(
    table: &mut ServiceTable,
    sup: &mut Supervisor,
    tantalize: &mut Option<TantalizeScheduler>,
    quiet_desktop: bool,
    now_ms: u64,
    op: u64,
    arg1: u64,
    arg2: u64,
) -> u64 {
    match op {
        OP_PING => {
            let waves = plan_boot_waves(table).map(|p| p.waves.len() as u64).unwrap_or(0);
            (waves << 32) | (table.entries.len() as u64 & 0xFFFF_FFFF)
        }
        OP_STATUS_SUMMARY => pack_summary(table, sup),
        OP_DOCTOR => {
            let report = Doctor::diagnose(table, sup, quiet_desktop);
            report.diagnostics.len() as u64
        }
        OP_FIX => {
            let report = Doctor::fix(table, sup, quiet_desktop);
            for r in &report.repairs {
                serial_println!("[sexinit.fix] subject={} detail={}", r.subject, r.description);
            }
            report.repairs.len() as u64
        }
        OP_REPORT_EXIT => {
            let pd_id = arg1 as u32;
            let exit_code = arg2 as i32;
            let Some(name) = pd_to_name(pd_id) else {
                return 0;
            };
            let Some(entry) = table.get(name).cloned() else {
                return 0;
            };
            match sup.report_exit(&entry, exit_code, now_ms) {
                Some(SupervisorAction::Quarantined { name, reason }) => {
                    serial_println!("[sexinit.quarantined] service={} pd={} reason={}", name, pd_id, reason);
                    1
                }
                _ => {
                    if let Some(rec) = sup.record(name) {
                        if let ServiceState::Backoff { delay_ms, retry_at_ms } = rec.state {
                            serial_println!(
                                "[sexinit.backoff] service={} pd={} delay_ms={} retry_at_ms={}",
                                name, pd_id, delay_ms, retry_at_ms
                            );
                        }
                    }
                    0
                }
            }
        }
        OP_RESTART => {
            let pd_id = arg1 as u32;
            let Some(name) = pd_to_name(pd_id) else {
                return 0;
            };
            if !table.contains(name) {
                return 0;
            }
            let _ = sup.request_restart(name);
            serial_println!("[sexinit.restart] service={} pd={}", name, pd_id);
            1
        }
        OP_UNQUARANTINE => {
            let pd_id = arg1 as u32;
            let Some(name) = pd_to_name(pd_id) else {
                return 0;
            };
            if sup.unquarantine(name) {
                serial_println!("[sexinit.unquarantine] service={} pd={}", name, pd_id);
                1
            } else {
                0
            }
        }
        OP_DESKTOP_SHOWN => {
            if let Some(sched) = tantalize.as_mut() {
                if sched.on_desktop_shown(now_ms) {
                    serial_println!("[sexinit.tantalize.desktop_shown] ms={}", now_ms);
                    for item in sched.poll_ready(now_ms) {
                        serial_println!(
                            "[sexinit.tantalize.launch] service={} stage={} prio={}",
                            item.name,
                            item.stage.as_str(),
                            item.priority
                        );
                    }
                    return 1;
                }
            }
            0
        }
        OP_TANTALIZE_STATS => {
            if let Some(sched) = tantalize.as_ref() {
                let (pre, ess, post) = sched.counts_by_stage();
                ((pre as u64) << 32) | ((ess as u64) << 16) | (post as u64)
            } else {
                0
            }
        }
        _ => u64::MAX,
    }
}

#[no_mangle]
pub extern "C" fn _start() -> ! {
    unsafe {
        let heap_ptr = core::ptr::addr_of_mut!(HEAP.0) as *mut u8;
        ALLOCATOR.lock().init(heap_ptr, HEAP_BYTES);
    }

    let quiet = display_boot::quiet_desktop();
    let mut table = default_sexos_table();
    let mut sup = Supervisor::from_table(&table);

    // Self-heal on startup so the supervisor never boots with a broken DAG.
    let fix_report = Doctor::fix(&mut table, &mut sup, quiet);
    if !fix_report.repairs.is_empty() {
        serial_println!("[sexinit.boot.fix] repairs={}", fix_report.repairs.len());
    }

    match plan_boot_waves(&table) {
        Ok(plan) => {
            serial_println!(
                "[sexinit.boot.plan] waves={} disabled={} quiet={}",
                plan.waves.len(),
                plan.disabled.len(),
                quiet as u8
            );
            for w in &plan.waves {
                serial_println!("[sexinit.wave] wave={} count={}", w.wave, w.entries.len());
            }
        }
        Err(errs) => {
            serial_println!("[sexinit.boot.plan.err] count={}", errs.len());
        }
    }

    // Seed initial running state for core Stage-0 domains already active at handoff.
    let boot_now = get_ticks();
    let mut tantalize = TantalizeScheduler::from_table(&table, boot_now).ok();
    if let Some(sched) = tantalize.as_mut() {
        let (pre, ess, post) = sched.counts_by_stage();
        serial_println!(
            "[sexinit.tantalize.plan] prewarm={} essential={} post_desktop={}",
            pre,
            ess,
            post
        );
        for item in sched.poll_ready(boot_now) {
            serial_println!(
                "[sexinit.tantalize.launch] service={} stage={} prio={}",
                item.name,
                item.stage.as_str(),
                item.priority
            );
        }
    }
    for (pd_id, name) in [
        (1u32, "sexdisplay"),
        (2, "sexdrive"),
        (3, "silk-shell"),
        (4, "sexinput"),
        (5, "sexusb"),
        (6, "silkbar"),
        (10, "sexbell"),
        (11, "sexfiles"),
        (13, "sexnet"),
    ] {
        sup.mark_running(name, pd_id, boot_now);
        if let Some(sched) = tantalize.as_mut() {
            sched.mark_ready(name, boot_now);
        }
    }

    unsafe {
        sys_set_state(SVC_STATE_LISTENING);
    }
    serial_println!("[sexinit.ready] listening=1");

    loop {
        let now_ms = get_ticks();

        // Drain pending control calls without blocking the supervision timer.
        while let Some(msg) = pdx_try_listen_raw(LISTEN_SLOT) {
            let reply = handle_message(
                &mut table,
                &mut sup,
                &mut tantalize,
                quiet,
                now_ms,
                msg.arg0,
                msg.arg1,
                msg.arg2,
            );
            if msg.caller_pd != 0 {
                let _ = pdx_reply(msg.caller_pd, reply);
            }
        }

        // Release any newly-unblocked concurrent boot wave items (or PostDesktop
        // background services once desktop_shown or fallback deadline is reached).
        if let Some(sched) = tantalize.as_mut() {
            for item in sched.poll_ready(now_ms) {
                serial_println!(
                    "[sexinit.tantalize.launch] service={} stage={} prio={}",
                    item.name,
                    item.stage.as_str(),
                    item.priority
                );
            }
        }

        // Advance exponential backoff timers and emit ready restarts.
        for action in sup.tick(now_ms) {
            if let SupervisorAction::Start { name } = action {
                serial_println!("[sexinit.action.start] service={}", name);
            }
        }

        let _ = sys_wait_self_ticks(TICK_INTERVAL_MS);
    }
}
