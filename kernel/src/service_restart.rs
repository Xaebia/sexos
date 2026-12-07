// SPDX-License-Identifier: GPL-3.0-only
//! A service that ends starts again as it first was. BOOT keeps a copy of every page
//! the service owns before it first runs; a restart puts those pages back, forgets the
//! old run's messages and replies, and points the same task at the same entry. The
//! domain, its key and every capability it holds stay as BOOT made them: nothing is
//! minted, so a restart can never grant more than the first run had.
//!
//! Drivers are supervised as well as restarted. One that holds a message for longer
//! than its hang limit without coming back to its inbox is ended as a fault would end
//! it. Before a driver runs again its devices are reset: bus mastering off, IOMMU loans
//! ended, a function-level reset where the device has one, then BOOT's config and
//! masked interrupt vectors put back. Calls made while it is down are refused (callers
//! retry), and a caller whose call the dead run took gets `PEER_RESTARTED` from a
//! service that answers every call, so it can send it again: exactly one answer each.
//!
//! Pure lifecycle policy, watchdog state, crash-loop accounting, and hotswap page
//! staging live in `crate::service_lifecycle`; this module keeps Ring-0 PD/task
//! teardown, page-table/frame handoff, and lock orchestration.

use core::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use spin::Mutex;

pub(crate) use crate::service_lifecycle::{
    answers_every_call, desk_limit, desk_verdict, hang_limit, Desk, SADDLE_PD,
};
use crate::service_lifecycle::{
    classify_peer_life, code_base, coordinated_restart, peer_restarted_reply, resets_devices,
    swap_image_pages, CallerNotify, DeadAction, Liveness, PeerLifeKind, PendingSwap,
    RestartTracker, ServiceRecord, SwapError, SwapSegment, Watchdog, DESKTOP, MAX_RESTARTS,
    SERVICES, SLOT_BYTES,
};

static SERVICE: [Mutex<ServiceRecord>; SERVICES] = [const { Mutex::new(ServiceRecord::empty()) }; SERVICES];
// BOOT publishes immutable identity separately; self count cannot contend with its own rearm.
static SERVICE_IDS: [AtomicU32; SERVICES] = [const { AtomicU32::new(0) }; SERVICES];
static RESTARTS: [AtomicU32; SERVICES] = [const { AtomicU32::new(0) }; SERVICES];
static LOOP: [AtomicU32; SERVICES] = [const { AtomicU32::new(0) }; SERVICES];
static TRACKER: RestartTracker = RestartTracker::new();
static WATCHDOG: Watchdog = Watchdog::new();
/// Domains asked to end at their next syscall, as a fault would end them (one bit each).
static END_REQUESTS: AtomicU64 = AtomicU64::new(0);
static PENDING: Mutex<PendingSwap> = Mutex::new(PendingSwap::empty());
static PENDING_PD: AtomicU32 = AtomicU32::new(0);

/// Syscall entry: a desk service's code ran. Written at most once a tick.
#[inline(always)]
pub fn ran(pd: u32) {
    WATCHDOG.note_ran(pd, crate::interrupts::TICKS.load(Ordering::Relaxed));
}

/// From the inbox syscalls: `pd` looked at its inbox and took a message (or not).
pub fn inbox(pd: u32, took: bool) {
    WATCHDOG.note_inbox(pd, crate::interrupts::TICKS.load(Ordering::Relaxed), took);
}

/// Whether `pd` holds a message it took and has not come back to its inbox since.
pub fn holding(pd: u32) -> bool {
    WATCHDOG.holding(pd)
}

/// Whether calls to `pd` are refused because it is down. Checked under its credit lock.
pub fn down(pd: u32) -> bool {
    WATCHDOG.is_down(pd)
}

/// Test builds: stop `pd` at its syscalls from now on, as a driver stuck on its device.
pub fn freeze(pd: u32) {
    WATCHDOG.freeze(pd);
}

pub fn frozen(pd: u32) -> bool {
    WATCHDOG.is_frozen(pd)
}

fn read_pte(va: u64) -> Option<u64> {
    let leaf = crate::boot_memory::existing_leaf_address(va)?;
    Some(unsafe { core::ptr::read_volatile(leaf as *const u64) })
}

/// At BOOT, before the service first runs: remember every writable page it owns as it is now.
pub fn capture(pd_id: u32, domain_id: u8) {
    if pd_id == 0 {
        return;
    }
    let pd = crate::ipc::DOMAIN_REGISTRY.get(pd_id).expect("SERVICE_RESTART_DOMAIN");
    let main = pd.main_task.load(Ordering::Acquire);
    assert!(!main.is_null(), "SERVICE_RESTART_TASK");
    let (index, mut s) = SERVICE
        .iter()
        .enumerate()
        .map(|(i, m)| (i, m.lock()))
        .find(|(_, s)| s.pd == 0)
        .expect("SERVICE_RESTART_SLOTS");
    assert!(s.capture_pages(domain_id, pd.pku_key, read_pte), "SERVICE_RESTART_PAGES");
    // One reservation holds every copy.
    let copies = crate::boot_memory::backing(s.count as u64 * 4096);
    s.bind_pristine(copies, crate::boot_memory::copy_frame);
    s.pd = pd_id;
    s.entry = unsafe { (*main).context.rip };
    s.stack_top = unsafe { (*main).context.rsp };
    crate::device_irq::snapshot(pd_id);
    SERVICE_IDS[index].store(pd_id,Ordering::Release);
    crate::serial_println!(
        "[boot.service.restartable] pd={} task={} pages={} entry={:#x}",
        pd_id,
        unsafe { (*main).id },
        s.count,
        s.entry
    );
}

/// A service keeps `pages` of its own pages from `va` across its restarts: a restart
/// leaves them as the last run wrote them, so the next run can pick its session up.
/// Only pages BOOT captured for this very service, at most 4.
pub fn keep(pd: u32, va: u64, pages: u64) -> bool {
    if pd == 0 {
        return false;
    }
    let Some(mut s) = SERVICE.iter().map(|m| m.lock()).find(|s| s.pd == pd) else {
        return false;
    };
    s.keep_pages(va, pages, read_pte, crate::boot_memory::copy_frame)
}

/// Whether `pd` is a service that starts again when its task ends: restartable, and
/// not given up on. Its demand pages and its place as a holder outlive each run.
pub fn starts_again(pd: u32) -> bool {
    SERVICE_IDS
        .iter()
        .position(|id| pd != 0 && id.load(Ordering::Acquire) == pd)
        .is_some_and(|i| !TRACKER.is_gave_up(i))
}

/// Whether `pd` is a service given up on: it runs no more and holds nothing of any run.
pub fn gone(pd: u32) -> bool {
    SERVICE_IDS
        .iter()
        .position(|id| pd != 0 && id.load(Ordering::Acquire) == pd)
        .is_some_and(|i| TRACKER.is_gave_up(i))
}

/// How many times the service in domain `pd` has been started again.
pub fn restarts_of(pd: u32) -> u32 {
    SERVICE_IDS.iter().position(|id|pd!=0&&id.load(Ordering::Acquire)==pd)
        .map_or(0, |i| RESTARTS[i].load(Ordering::Acquire))
}

/// Snapshot only a genuinely held route, under the same lock as peer rearm.
pub fn peer_state(
    holder: &crate::capability::ProtectionDomain,
    slot: u64,
) -> Result<sex_pdx::crash_log::PeerState, u64> {
    use crate::scheduler::task_ownership::Phase;
    use sex_pdx::crash_log::{self as w, PeerLife as L, PeerState};
    let slot = crate::capability_slot::decode_capability_slot(slot).ok_or(w::INVALID)?;
    let target = match holder.find_capability(slot).map(|c| c.data) {
        Some(crate::capability::CapabilityData::Domain(pd))=>pd,_=>return Err(w::DENIED)
    };
    let mut contended = false;
    for index in 0..SERVICES {
        let Some(service) = SERVICE[index].try_lock() else {
            contended = true;
            continue;
        };
        if service.pd == 0 || service.pd != target {
            continue;
        }
        let domain = crate::ipc::DOMAIN_REGISTRY.get(target).ok_or(w::NOT_FOUND)?;
        let main = unsafe { domain.main_task.load(Ordering::Acquire).as_ref() }.ok_or(w::INVALID)?;
        if main.id == 0
            || main.context.pd_id != target as u64
            || main.context.pd_ptr != domain as *const _
        {
            return Err(w::INVALID);
        }
        let state = main.state.snapshot();
        let ending=target<64 && END_REQUESTS.load(Ordering::Acquire)&(1u64<<target)!=0;
        let kind = classify_peer_life(
            TRACKER.is_gave_up(index),
            state.exited,
            state.phase == Phase::Dead,
            state.owner_core.is_some(),
            ending,
            state.fault_blocked,
            state.phase == Phase::Constructed,
        )
        .ok_or(w::INVALID)?;
        let life = match kind {
            PeerLifeKind::GaveUp => L::GaveUp,
            PeerLifeKind::Dead => L::Dead,
            PeerLifeKind::Exited => L::Exited,
            PeerLifeKind::Ending => L::Ending,
            PeerLifeKind::FaultBlocked => L::FaultBlocked,
            PeerLifeKind::Starting => L::Starting,
            PeerLifeKind::Live => L::Live,
        };
        let epoch = (RESTARTS[index].load(Ordering::Acquire) as u64).checked_add(1).ok_or(w::INVALID)?;
        return Ok(PeerState { epoch, life });
    }
    Err(if contended{w::RETRY}else{w::NOT_FOUND})
}

/// Ask domain `pd` to end at its next syscall, and wake it so it makes one.
pub fn request_end(pd: u32) {
    if pd == 0 || pd >= 64 {
        return;
    }
    END_REQUESTS.fetch_or(1 << pd, Ordering::AcqRel);
    if let Some(domain) = crate::ipc::DOMAIN_REGISTRY.get(pd) {
        crate::scheduler::unpark_thread(domain.main_task.load(Ordering::Acquire));
    }
}

/// From syscall entry: whether the caller was asked to end (and forget the request).
pub fn end_requested(pd: u32) -> bool {
    if pd == 0 || pd >= 64 || END_REQUESTS.load(Ordering::Relaxed) & (1 << pd) == 0 {
        return false;
    }
    END_REQUESTS.fetch_and(!(1 << pd), Ordering::AcqRel) & (1 << pd) != 0
}

/// From the timer, IF masked: a service whose task has ended starts again.
/// Returns whether a service end is still being handled (or a slot was busy).
pub fn poll() -> bool {
    let mut busy = false;
    for index in 0..SERVICES {
        busy |= poll_one(index);
    }
    // New crash records (a fault, this restart) go to Files for the disk ring.
    crate::crash_log::poll();
    for pd_id in DESKTOP {
        let mut held = false;
        let slot = (0..SERVICES).find(|&i| match SERVICE[i].try_lock() {
            Some(s) => s.pd == pd_id,
            None => {
                held = true;
                false
            }
        });
        if held || slot.is_some_and(|i| !TRACKER.is_gave_up(i)) {
            continue;
        }
        let Some(pd) = crate::ipc::DOMAIN_REGISTRY.get(pd_id) else { continue };
        let main = pd.main_task.load(Ordering::Acquire);
        if main.is_null() {
            continue;
        }
        let state = unsafe { (*main).state.snapshot() };
        if state.exited
            && state.phase == crate::scheduler::task_ownership::Phase::Dead
            && TRACKER.try_stop_desktop()
        {
            crate::console::stop(format_args!(
                "{} ended and keeps ending. The desktop cannot go on without it, so the machine restarts.",
                sex_pdx::crash_log::domain_name(pd_id)
            ));
        }
    }
    busy
}

/// Stage a validated, relocated, PKU-scanned PIE ELF for restartable server `target_pd` and end it cleanly.
pub fn replace_image(target_pd: u32, elf: &[u8]) -> Result<u64, u64> {
    use sex_pdx::crash_log as w;
    let err = |r: &str, c: u64| {
        crate::serial_println!("[service.hotswap.err] pd={} reason={}", target_pd, r);
        Err(c)
    };
    let Some(index) = SERVICE_IDS
        .iter()
        .position(|id| target_pd != 0 && id.load(Ordering::Acquire) == target_pd)
    else {
        return err("not_restartable", w::NOT_FOUND);
    };
    let Some(domain) = crate::ipc::DOMAIN_REGISTRY.get(target_pd) else {
        return err("no_domain", w::NOT_FOUND);
    };
    let (pkey, base) = (domain.pku_key, code_base(target_pd as u8));
    let Ok(parsed) = crate::program_image::parse(elf, SLOT_BYTES) else {
        return err("bad_elf", w::INVALID);
    };
    let segs: alloc::vec::Vec<SwapSegment> = parsed.segments[..parsed.count]
        .iter()
        .map(|s| SwapSegment {
            window: s.window,
            memory: s.memory,
            writable: s.writable,
            executable: s.executable,
        })
        .collect();
    let Some(image_pages) = swap_image_pages(&segs) else {
        return err(SwapError::TooManyPages.reason(), w::INVALID);
    };
    let Some(mut pending) = PENDING.try_lock() else {
        return err("busy", w::RETRY);
    };
    if pending.pd != 0 {
        return err("busy", w::RETRY);
    }
    let (mut frames, mut pristines, mut ptes, mut exec) = (
        alloc::vec![0u64; image_pages],
        alloc::vec![0u64; image_pages],
        alloc::vec![0u64; image_pages],
        alloc::vec![false; image_pages],
    );
    let entry = match pending.stage_image(
        target_pd,
        base + parsed.entry,
        base,
        pkey,
        &segs,
        &mut frames,
        &mut pristines,
        &mut ptes,
        &mut exec,
        crate::program_frames::take,
        crate::program_frames::give,
        |f| {
            crate::program_image::fill(elf, &parsed, base, |page, inside, bytes| {
                f.get(page as usize)
                    .copied()
                    .filter(|&x| x != 0)
                    .map(|x| crate::boot_memory::write_frames(x + inside as u64, bytes))
                    .is_some()
            })
            .map_err(|step| {
                if step == crate::program_image::Fill::Segment {
                    SwapError::FillSegment
                } else {
                    SwapError::FillRelocation
                }
            })
        },
        |f, ex| {
            let hhdm = crate::HHDM_REQUEST.response().map(|r| r.offset).ok_or(SwapError::NoHhdm)?;
            let code = |page: u64| {
                f.get(page as usize)
                    .copied()
                    .filter(|&x| x != 0 && ex[page as usize])
                    .map(|x| unsafe { core::slice::from_raw_parts((x + hhdm) as *const u8, 4096) })
            };
            if sex_pdx::program_code::scan_pages(image_pages as u64, code).is_some() {
                return Err(SwapError::KeyInstruction);
            }
            Ok(())
        },
        crate::boot_memory::arena_leaf,
        crate::boot_memory::copy_frame,
    ) {
        Ok(e) => e,
        Err(e) => {
            let code = match e {
                SwapError::NoMemory | SwapError::NoPageTable => w::FULL,
                SwapError::KeyInstruction => w::DENIED,
                _ => w::INVALID,
            };
            return err(e.reason(), code);
        }
    };
    PENDING_PD.store(target_pd, Ordering::Release);
    drop(pending);
    TRACKER.clear_gave_up(index);
    LOOP[index].store(0, Ordering::Release);
    request_end(target_pd);
    crate::serial_println!("[service.hotswap.ok] pd={} entry={:#x} bytes={}", target_pd, entry, elf.len());
    Ok(entry)
}

fn apply_swap(s: &mut ServiceRecord, pd: &crate::capability::ProtectionDomain, swap: &PendingSwap) {
    s.apply_swap(
        pd.pku_key,
        swap,
        |va| {
            let leaf = crate::boot_memory::existing_leaf_address(va)?;
            Some((leaf, unsafe { core::ptr::read_volatile(leaf as *const u64) }))
        },
        |leaf, val| unsafe { core::ptr::write_volatile(leaf as *mut u64, val) },
    );
    crate::smp::tlb::flush_pages(usize::MAX, core::iter::empty());
}

fn poll_one(index: usize) -> bool {
    let Some(mut s) = SERVICE[index].try_lock() else { return true };
    if s.pd == 0 || TRACKER.is_gave_up(index) {
        return false;
    }
    let Some(pd) = crate::ipc::DOMAIN_REGISTRY.get(s.pd) else { return false };
    let main = pd.main_task.load(Ordering::Acquire);
    if main.is_null() {
        return false;
    }
    let state = unsafe { (*main).state.snapshot() };
    let now = crate::interrupts::TICKS.load(Ordering::Relaxed);
    if !state.exited {
        // A driver that took a message and has not been back to its inbox for its limit
        // (or leaves a full inbox untouched) is stuck: end it, as a fault would.
        let parked = state.blocked && !state.pending && state.owner_core.is_none();
        match WATCHDOG.check_live(s.pd, now, pd.inbox.queued(), parked) {
            Liveness::Fine => {}
            Liveness::DeskSlow { held_ticks } => {
                crate::serial_println!(
                    "[service.slow] pd={} held_ticks={} queued={} parked={}",
                    s.pd, held_ticks, pd.inbox.queued(), parked as u8
                );
            }
            Liveness::DeskHung { held_ticks } | Liveness::DriverHung { held_ticks }
                if unsafe { (*main).state.exit() } =>
            {
                let desk = desk_limit(s.pd) != 0;
                crate::scheduler::purge_handoff_for_task(main);
                crate::serial_println!(
                    "[service.hung] pd={} held_ticks={} queued={}{}",
                    s.pd, held_ticks, pd.inbox.queued(), if desk { " desk=1" } else { "" }
                );
                let msg = if desk { "no answer (stuck)" } else { "no answer (hung)" };
                crate::crash_log::fault(s.pd, 0xfd, unsafe { (*main).context.rip }, 0, held_ticks, msg);
                crate::scheduler::unpark_thread(main);
                return true;
            }
            Liveness::DeskHung { .. } | Liveness::DriverHung { .. } => {}
        }
        return false;
    }
    if state.phase != crate::scheduler::task_ownership::Phase::Dead || state.owner_core.is_some() {
        return true;
    }
    let late = match TRACKER.step_dead(
        index,
        now,
        LOOP[index].load(Ordering::Relaxed),
        crate::program_workers::all_dead(s.pd),
    ) {
        DeadAction::GiveUp => {
            WATCHDOG.set_down(s.pd);
            crate::scheduler::purge_handoff_for_pd(s.pd);
            let _ = crate::ipc_v2::syscall::teardown_pd(s.pd, sex_pdx::endpoint::E_CLOSED);
            crate::crash_log::service(s.pd, MAX_RESTARTS, true);
            return false;
        }
        action @ (DeadAction::ResetWindowAndBegin | DeadAction::BeginReset) => {
            if action == DeadAction::ResetWindowAndBegin {
                LOOP[index].store(0, Ordering::Relaxed);
            }
            // First the device: no more DMA, no loans, and a reset where it has one.
            WATCHDOG.set_down(s.pd);
            crate::scheduler::purge_handoff_for_pd(s.pd);
            // Worker tasks the dead run started (per-core driver queues) end with it.
            crate::program_workers::end(s.pd);
            let v2_woken = crate::ipc_v2::syscall::teardown_pd(s.pd, sex_pdx::endpoint::E_RESTARTED);
            if v2_woken != 0 {
                crate::serial_println!("[service.restart.ipc_v2] pd={} woken={}", s.pd, v2_woken);
            }
            crate::pci_command::quiesce(pd);
            crate::iommu::revoke(s.pd);
            crate::lease_handover::holder_died(pd);
            let flr = resets_devices(s.pd) && crate::device_irq::reset_begin(s.pd);
            TRACKER.begin_reset(index, now, flr);
            return true;
        }
        DeadAction::Waiting => return true,
        DeadAction::Ready { late } => late,
    };
    // Calls are refused from the tick this service went down, and an admission still
    // under way holds the inbox lock: once this takes it, every accepted call is seen.
    // A caller of a service that answers every call is waiting for each one: it hears
    // that the run it called is gone, once, and may send the same call again. Each
    // needs room for that answer; this runs in the timer, so it waits for no lock, and
    // a caller that keeps its answers unread for a whole second is passed over.
    let mut notify = CallerNotify::default();
    let reply = peer_restarted_reply(s.pd, sex_pdx::crash_log::PEER_RESTARTED);
    let tell = |caller: u32| {
        if !answers_every_call(s.pd) {
            return true;
        }
        let Some(c) = crate::ipc::DOMAIN_REGISTRY.get(caller) else { return true };
        notify.notify_one(s.pd, late, || {
            let sent = c.inbox.try_answer(reply);
            if sent == Some(true) {
                crate::scheduler::unpark_thread(c.main_task.load(Ordering::Acquire));
            }
            sent
        })
    };
    if pd.inbox.try_tell(tell).is_none() {
        return true;
    }
    if notify.missed != 0 {
        crate::serial_println!("[service.restart.callers.missed] pd={} missed={}", s.pd, notify.missed);
    }
    crate::device_irq::reset_end(s.pd);
    if PENDING_PD.load(Ordering::Acquire) == s.pd {
        let Some(mut swap) = PENDING.try_lock() else { return true };
        if swap.pd == s.pd {
            apply_swap(&mut s, pd, &swap);
            swap.pd = 0;
            PENDING_PD.store(0, Ordering::Release);
        }
    }
    // Pages the dead run lent to programs leave their sight before the new run reuses them.
    if crate::app_resources::end_loans_of(s.pd).is_none() {
        return true;
    }
    s.restore_pristine(crate::boot_memory::copy_frame);
    // Requests to the dead run, and answers it was owed, belong to that run.
    let (dropped, _) = pd.inbox.clear();
    WATCHDOG.reset_for_restart(s.pd, now);
    let count = RESTARTS[index].fetch_add(1, Ordering::Relaxed) + 1;
    let id = unsafe { (*main).id };
    unsafe { (*main).rearm(id, s.entry, s.stack_top, pd) };
    WATCHDOG.clear_down(s.pd);
    TRACKER.finish_restart(index, now);
    LOOP[index].fetch_add(1, Ordering::Relaxed);
    let admitted = crate::scheduler::SCHEDULERS[0].activate_task(main);
    crate::serial_println!(
        "[service.restarted] pd={} task={} restarts={} pages={} dropped_messages={} admitted={}",
        s.pd, id, count, s.count, dropped, admitted as u8
    );
    if notify.told != 0 {
        crate::serial_println!("[service.restart.callers] pd={} told={}", s.pd, notify.told);
    }
    crate::crash_log::service(s.pd, count, false);
    // A new Shell starts from nothing: Display starts again too, so that it forgets
    // the old windows and announces itself ready to the new Shell.
    if let Some(dependent) = coordinated_restart(s.pd) {
        request_end(dependent);
    }
    false
}
