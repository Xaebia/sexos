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
use crate::scheduler::task_ownership::Phase;
use crate::{boot_memory, crash_log, device_irq, interrupts, ipc::DOMAIN_REGISTRY, program_frames, program_workers, scheduler};
use core::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use spin::Mutex;

/// Code and data of one service fit its 16 MiB slot; the stack is 64 KiB under its top
/// (as BOOT maps it; it grows on touch below that, `service_stack`, and pages it grew
/// stay as the last run left them).
const SLOT_BYTES: u64 = 0x0100_0000;
const STACK_BYTES: u64 = 64 * 1024;
const STACK_PAGES: usize = (STACK_BYTES / 4096) as usize;
const MAX_PAGES: usize = 4096;
/// A service that keeps dying is left down rather than restarted forever: this many
/// restarts, each within `CRASH_LOOP_TICKS` of the one before. A service that runs
/// that long between faults starts a new count, so a long uptime never runs out.
const MAX_RESTARTS: u32 = 8;
const CRASH_LOOP_TICKS: u64 = 60_000;
const PTE_FRAME: u64 = 0x000f_ffff_ffff_f000;
/// Sentinel `Page::pristine` for a writable page that was all-zero at boot (BSS/stack):
/// restored via `zero_frame` on restart without allocating or copying a backing frame.
/// (`0` remains "kept across restarts"; physical frame addresses are always 4 KiB-aligned.)
const ZERO_PAGE: u64 = 1;

#[derive(Clone, Copy)]
struct Page { frame: u64, pristine: u64 }
/// `kept`: frames of the pages the run asked to keep, in the order it asked. A hot swap
/// moves them to `carried`, and the new image's own keep calls, in the same order, take
/// their contents: a swap is a restart, so a session or ledger survives it as it would one.
struct Service { pd: u32, entry: u64, stack_top: u64, pages: [Page; MAX_PAGES], count: usize, kept: [u64; KEPT], carried: [u64; KEPT] }
const KEPT: usize = 32;
// Net, Files, Input, Bell, Display, Shell, Denim, Saddle, Drive, USB, ACPI, Cufflinks, GPU.
const SERVICES: usize = 13;
static SERVICE: [Mutex<Service>; SERVICES] = [const { Mutex::new(Service { pd: 0, entry: 0, stack_top: 0, pages: [Page { frame: 0, pristine: 0 }; MAX_PAGES], count: 0, kept: [0; KEPT], carried: [0; KEPT] }) }; SERVICES];
// BOOT publishes immutable identity separately; self count cannot contend with its own rearm.
static SERVICE_IDS: [AtomicU32; SERVICES] = [const { AtomicU32::new(0) }; SERVICES];
static RESTARTS: [AtomicU32; SERVICES] = [const { AtomicU32::new(0) }; SERVICES];
static LOOP: [AtomicU32; SERVICES] = [const { AtomicU32::new(0) }; SERVICES];
static LAST_RESTART: [AtomicU64; SERVICES] = [const { AtomicU64::new(0) }; SERVICES];
static GAVE_UP: [AtomicBool; SERVICES] = [const { AtomicBool::new(false) }; SERVICES];
/// The tick a dead service's device reset settles; 0 while it is not being reset.
static RESET_AT: [AtomicU64; SERVICES] = [const { AtomicU64::new(0) }; SERVICES];

const DISPLAY_PD: u32 = 1;
const DRIVE_PD: u32 = 2;
const SHELL_PD: u32 = 3;
const INPUT_PD: u32 = 4;
const USB_PD: u32 = 5;
const BELL_PD: u32 = 10;
const FILES_PD: u32 = 11;
const NET_PD: u32 = 13;
/// `sex_pdx::pci_command::SADDLE_PD` (init.rs asserts they match).
pub(crate) const SADDLE_PD: u32 = 54;
/// How long a service may hold one message before it counts as hung, in ticks; 0: not
/// watched. Drive's own command deadline is 30 s, so it gets longer than that.
pub(crate) fn hang_limit(pd: u32) -> u64 {
    match pd { DRIVE_PD => 45_000, INPUT_PD | USB_PD | BELL_PD | NET_PD => 10_000, _ => 0 }
}
/// Files, Display and Shell can be busy for a long time without coming back to their
/// inbox (a big save, a slow frame under emulation), so holding a message is not enough
/// to call them hung: `desk_verdict` also asks whether their own code has run. 60 s.
pub(crate) fn desk_limit(pd: u32) -> u64 { if desk_index(pd).is_some() { 60_000 } else { 0 } }
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Desk { Fine, Slow, Hung }
/// `took`: the tick it took the message it still holds; `ran`: the tick its code last made
/// a syscall; `parked`: its task is blocked, with no wake pending and on no core.
/// Hung only when all three say so: holding past the limit, no syscall for the whole
/// limit, and parked now. A task that is computing (on a core or queued) is only Slow:
/// it is reported, never ended. A task waiting for an answer is never holding (each
/// receive, and the reply wait, marks the inbox visited).
pub(crate) fn desk_verdict(limit: u64, now: u64, took: u64, ran: u64, parked: bool) -> Desk {
    if limit == 0 || took == 0 || now.saturating_sub(took) <= limit { return Desk::Fine; }
    if parked && now.saturating_sub(ran) > limit { Desk::Hung } else { Desk::Slow }
}
/// By desk service (Files, Display, Shell): the tick its code last made a syscall, one
/// cache line each so the cores they run on never share it.
#[repr(align(64))]
struct Stamp(AtomicU64);
static RAN_AT: [Stamp; 3] = [const { Stamp(AtomicU64::new(0)) }; 3];
static SLOW_AT: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
#[inline(always)]
fn desk_index(pd: u32) -> Option<usize> { [FILES_PD, DISPLAY_PD, SHELL_PD].iter().position(|&id| id == pd) }
/// Syscall entry: a desk service's code ran. Written at most once a tick.
#[inline(always)]
pub fn ran(pd: u32) {
    let Some(i) = desk_index(pd) else { return };
    let now = interrupts::TICKS.load(Ordering::Relaxed);
    if RAN_AT[i].0.load(Ordering::Relaxed) != now { RAN_AT[i].0.store(now, Ordering::Relaxed); }
}
/// Services that answer every call they take, so every owed reply was really awaited.
pub(crate) fn answers_every_call(pd: u32) -> bool { matches!(pd, DRIVE_PD | USB_PD) }
/// Drivers whose devices get a function-level reset before they run again (Saddle too,
/// for the outside drivers it hosts; not Display: that would drop the firmware's screen).
fn resets_devices(pd: u32) -> bool { matches!(pd, DRIVE_PD | USB_PD | BELL_PD | NET_PD | SADDLE_PD) }

/// By domain id: the tick it last looked at its inbox, and whether it then took something.
static INBOX_AT: [AtomicU64; 64] = [const { AtomicU64::new(0) }; 64];
/// By domain id: the tick the watch first saw calls waiting in its inbox (0: none).
static QUEUED_SINCE: [AtomicU64; 64] = [const { AtomicU64::new(0) }; 64];
static HOLDING: [AtomicBool; 64] = [const { AtomicBool::new(false) }; 64];
/// Domains that are down (dead, or being reset): calls to them are refused until they run.
static DOWN: AtomicU64 = AtomicU64::new(0);
/// Test builds: domains stopped mid-request by the hang probe.
static FROZEN: AtomicU64 = AtomicU64::new(0);
/// Domains asked to end at their next syscall, as a fault would end them (one bit each).
static END_REQUESTS: AtomicU64 = AtomicU64::new(0);

fn service_index(pd: u32) -> Option<usize> {
    SERVICE_IDS.iter().position(|id|pd!=0&&id.load(Ordering::Acquire)==pd)
}

/// From the inbox syscalls: `pd` looked at its inbox and took a message (or not).
pub fn inbox(pd: u32, took: bool) {
    if pd == 0 || pd >= 64 { return; }
    INBOX_AT[pd as usize].store(interrupts::TICKS.load(Ordering::Relaxed), Ordering::Relaxed);
    HOLDING[pd as usize].store(took, Ordering::Relaxed);
}
/// Whether `pd` holds a message it took and has not come back to its inbox since.
pub fn holding(pd: u32) -> bool { pd != 0 && pd < 64 && HOLDING[pd as usize].load(Ordering::Relaxed) }
/// Whether calls to `pd` are refused because it is down. Checked under its credit lock.
pub fn down(pd: u32) -> bool { pd != 0 && pd < 64 && DOWN.load(Ordering::Acquire) & 1 << pd != 0 }
/// Test builds: stop `pd` at its syscalls from now on, as a driver stuck on its device.
pub fn freeze(pd: u32) { if pd != 0 && pd < 64 { FROZEN.fetch_or(1 << pd, Ordering::AcqRel); } }
pub fn frozen(pd: u32) -> bool { pd != 0 && pd < 64 && FROZEN.load(Ordering::Relaxed) & 1 << pd != 0 }

fn code_base(domain_id: u8) -> u64 { 0x4000_0000 + (domain_id as u64).saturating_sub(1) * SLOT_BYTES }
fn stack_top(domain_id: u8) -> u64 { 0x7000_0000_0000 + (domain_id as u64).saturating_sub(1) * SLOT_BYTES + 0x0010_0000 }

/// At BOOT, before the service first runs: remember every writable page it owns as it is now.
pub fn capture(pd_id: u32, domain_id: u8) {
    if pd_id == 0 { return; }
    let pd = DOMAIN_REGISTRY.get(pd_id).expect("SERVICE_RESTART_DOMAIN");
    let main = pd.main_task.load(Ordering::Acquire);
    assert!(!main.is_null(), "SERVICE_RESTART_TASK");
    let (index, mut s) = SERVICE.iter().enumerate().map(|(i, m)| (i, m.lock())).find(|(_, s)| s.pd == 0).expect("SERVICE_RESTART_SLOTS");
    let (base, top) = (code_base(domain_id), stack_top(domain_id));
    let mut non_zero = 0usize;
    for (start, end) in [(base, base + SLOT_BYTES), (top - STACK_BYTES, top)] {
        boot_memory::for_each_leaf(start, end, |leaf| {
            let value = unsafe { core::ptr::read_volatile(leaf as *const u64) };
            // Present, writable, user, on this service's key: its own writable page.
            if value & 7 != 7 || (value >> 59) & 15 != pd.pku_key as u64 { return; }
            assert!(s.count < MAX_PAGES, "SERVICE_RESTART_PAGES");
            let frame = value & PTE_FRAME;
            let pristine = if boot_memory::frame_is_zero(frame) { ZERO_PAGE } else { non_zero += 1; 0 };
            let n = s.count;
            s.pages[n] = Page { frame, pristine };
            s.count += 1;
        });
    }
    // One reservation holds every non-zero pristine copy; zero BSS/stack pages need none.
    let count = s.count;
    if non_zero > 0 {
        let mut dst = boot_memory::backing(non_zero as u64 * 4096);
        for page in s.pages[..count].iter_mut().filter(|p| p.pristine == 0) {
            page.pristine = dst;
            boot_memory::copy_frame(page.frame, dst);
            dst += 4096;
        }
    }
    (s.pd, s.entry, s.stack_top) = (pd_id, unsafe { (*main).context.rip }, unsafe { (*main).context.rsp });
    device_irq::snapshot(pd_id);
    SERVICE_IDS[index].store(pd_id,Ordering::Release);
    crate::serial_println!("[boot.service.restartable] pd={} task={} pages={} entry={:#x}", pd_id, unsafe { (*main).id }, s.count, s.entry);
}

/// A service keeps `pages` of its own pages from `va` across its restarts: a restart
/// leaves them as the last run wrote them, so the next run can pick its session up.
/// Only pages BOOT captured for this very service, at most 4.
pub fn keep(pd: u32, va: u64, pages: u64) -> bool {
    if pd == 0 || va & 0xfff != 0 || !(1..=4).contains(&pages) { return false; }
    let Some(mut s) = SERVICE.iter().map(|m| m.lock()).find(|s| s.pd == pd) else { return false };
    let mut found = [usize::MAX; 4];
    for (n, slot) in found.iter_mut().enumerate().take(pages as usize) {
        let Some(leaf) = boot_memory::existing_leaf_address(va + n as u64 * 4096) else { return false };
        let frame = unsafe { core::ptr::read_volatile(leaf as *const u64) } & PTE_FRAME;
        let Some(i) = s.pages[..s.count].iter().position(|p| p.frame == frame) else { return false };
        *slot = i;
    }
    for i in found.into_iter().filter(|&i| i != usize::MAX) {
        s.pages[i].pristine = 0;
        let frame = s.pages[i].frame;
        if s.kept.contains(&frame) { continue; }
        // Past KEPT pages the page is still kept for crash restarts, just not carried by a swap.
        let Some(n) = s.kept.iter().position(|&f| f == 0) else { continue };
        s.kept[n] = frame;
        // The run before a hot swap kept a page here: its contents come with it.
        if s.carried[n] != 0 { boot_memory::copy_frame(s.carried[n], frame); s.carried[n] = 0; }
    }
    true
}

/// Whether `pd` is a service that starts again when its task ends: restartable, and
/// not given up on. Its demand pages and its place as a holder outlive each run.
pub fn starts_again(pd: u32) -> bool { service_index(pd).is_some_and(|i| !GAVE_UP[i].load(Ordering::Acquire)) }
/// Whether `pd` is a service given up on: it runs no more and holds nothing of any run.
pub fn gone(pd: u32) -> bool { service_index(pd).is_some_and(|i| GAVE_UP[i].load(Ordering::Acquire)) }
/// How many times the service in domain `pd` has been started again.
pub fn restarts_of(pd: u32) -> u32 { service_index(pd).map_or(0, |i| RESTARTS[i].load(Ordering::Acquire)) }

/// Snapshot only a genuinely held route, under the same lock as peer rearm.
pub fn peer_state(holder: &crate::capability::ProtectionDomain, slot: u64) -> Result<sex_pdx::crash_log::PeerState, u64> {
    use sex_pdx::crash_log::{self as w, PeerLife as L, PeerState};
    let slot = crate::capability_slot::decode_capability_slot(slot).ok_or(w::INVALID)?;
    let target = match holder.find_capability(slot).map(|c| c.data) { Some(crate::capability::CapabilityData::Domain(pd))=>pd,_=>return Err(w::DENIED) };
    let mut contended = false;
    for index in 0..SERVICES {
        let Some(service) = SERVICE[index].try_lock() else { contended = true; continue };
        if service.pd == 0 || service.pd != target { continue; }
        let domain = DOMAIN_REGISTRY.get(target).ok_or(w::NOT_FOUND)?;
        let main = unsafe { domain.main_task.load(Ordering::Acquire).as_ref() }.ok_or(w::INVALID)?;
        if main.id == 0 || main.context.pd_id != target as u64 || main.context.pd_ptr != domain as *const _ { return Err(w::INVALID); }
        let state = main.state.snapshot();
        let ending=target<64 && END_REQUESTS.load(Ordering::Acquire)&(1u64<<target)!=0;
        let life = if GAVE_UP[index].load(Ordering::Acquire) { L::GaveUp }
            else if state.exited { if state.phase == Phase::Dead && state.owner_core.is_none() { L::Dead } else { L::Exited } }
            else if state.phase == Phase::Dead { return Err(w::INVALID); }
            else if ending { L::Ending } else if state.fault_blocked { L::FaultBlocked }
            else if state.phase == Phase::Constructed { L::Starting } else { L::Live };
        let epoch = (RESTARTS[index].load(Ordering::Acquire) as u64).checked_add(1).ok_or(w::INVALID)?;
        return Ok(PeerState { epoch, life });
    }
    Err(if contended{w::RETRY}else{w::NOT_FOUND})
}

/// Ask domain `pd` to end at its next syscall, and wake it so it makes one.
pub fn request_end(pd: u32) {
    if pd == 0 || pd >= 64 { return; }
    END_REQUESTS.fetch_or(1 << pd, Ordering::AcqRel);
    if let Some(domain) = DOMAIN_REGISTRY.get(pd) { scheduler::unpark_thread(domain.main_task.load(Ordering::Acquire)); }
}
/// From syscall entry: whether the caller was asked to end (and forget the request).
pub fn end_requested(pd: u32) -> bool {
    pd != 0 && pd < 64 && END_REQUESTS.load(Ordering::Relaxed) & (1 << pd) != 0
        && END_REQUESTS.fetch_and(!(1 << pd), Ordering::AcqRel) & (1 << pd) != 0
}

/// Display and Shell hold the whole desktop. Both start again in place; one that
/// keeps dying is given up on, and then the machine stops (screen, record,
/// restart) instead of leaving a frozen desktop.
const DESKTOP: [u32; 2] = [DISPLAY_PD, SHELL_PD];
static DESKTOP_STOPPED: AtomicBool = AtomicBool::new(false);

/// From the timer, IF masked: a service whose task has ended starts again.
/// Returns whether a service end is still being handled (or a slot was busy).
pub fn poll() -> bool {
    let busy = (0..SERVICES).fold(false, |b, i| b | poll_one(i));
    // New crash records (a fault, this restart) go to Files for the disk ring.
    crash_log::poll();
    for pd_id in DESKTOP {
        let mut held = false;
        let slot = (0..SERVICES).find(|&i| match SERVICE[i].try_lock() { Some(s) => s.pd == pd_id, None => { held = true; false } });
        if held || slot.is_some_and(|i| !GAVE_UP[i].load(Ordering::Relaxed)) { continue; }
        let Some(main) = DOMAIN_REGISTRY.get(pd_id).and_then(|pd| unsafe { pd.main_task.load(Ordering::Acquire).as_ref() }) else { continue };
        let state = main.state.snapshot();
        if state.exited && state.phase == Phase::Dead && !DESKTOP_STOPPED.swap(true, Ordering::AcqRel) {
            crate::console::stop(format_args!("{} ended and keeps ending. The desktop cannot go on without it, so the machine restarts.",
                sex_pdx::crash_log::domain_name(pd_id)));
        }
    }
    busy
}

#[derive(Clone, Copy)]
struct SwapPage { leaf: u64, pte: u64, pristine: u64 }
struct PendingSwap { pd: u32, entry: u64, count: usize, pages: [SwapPage; MAX_PAGES] }
static PENDING: Mutex<PendingSwap> = Mutex::new(PendingSwap { pd: 0, entry: 0, count: 0, pages: [SwapPage { leaf: 0, pte: 0, pristine: 0 }; MAX_PAGES] });
static PENDING_PD: AtomicU32 = AtomicU32::new(0);

#[derive(Clone, Copy, Default)]
struct StagePage { frame: u64, pte: u64, pristine: u64, exec: bool }
struct SwapStage(alloc::vec::Vec<StagePage>);
impl Drop for SwapStage {
    fn drop(&mut self) {
        for p in &self.0 {
            if p.frame > ZERO_PAGE { program_frames::give(p.frame); }
            if p.pristine > ZERO_PAGE { program_frames::give(p.pristine); }
        }
    }
}

/// Stage a validated, relocated, PKU-scanned PIE ELF for restartable server `target_pd` and end it cleanly.
pub fn replace_image(target_pd: u32, elf: &[u8]) -> Result<u64, u64> {
    match stage_image(target_pd, elf) {
        Ok(entry) => { crate::serial_println!("[service.hotswap.ok] pd={} entry={:#x} bytes={}", target_pd, entry, elf.len()); Ok(entry) }
        Err((r, c)) => { crate::serial_println!("[service.hotswap.err] pd={} reason={}", target_pd, r); Err(c) }
    }
}

fn stage_image(target_pd: u32, elf: &[u8]) -> Result<u64, (&'static str, u64)> {
    use sex_pdx::crash_log as w;
    let index = service_index(target_pd).ok_or(("not_restartable", w::NOT_FOUND))?;
    let pkey = DOMAIN_REGISTRY.get(target_pd).ok_or(("no_domain", w::NOT_FOUND))?.pku_key;
    let base = code_base(target_pd as u8);
    let parsed = crate::program_image::parse(elf, SLOT_BYTES).map_err(|_| ("bad_elf", w::INVALID))?;
    let segs = &parsed.segments[..parsed.count];
    let seg_range = |s: &crate::program_image::Segment| (s.window / 4096) as usize..((s.window + s.memory - 1) / 4096) as usize + 1;
    let (image_pages, writable_pages) = segs.iter().fold((0usize, 0usize), |(img, wr), s| {
        let r = seg_range(s);
        (img.max(r.end), wr + if s.writable { r.len() } else { 0 })
    });
    if image_pages == 0 || image_pages > MAX_PAGES || writable_pages + STACK_PAGES > MAX_PAGES { return Err(("too_many_pages", w::INVALID)); }
    let mut pending = PENDING.try_lock().filter(|p| p.pd == 0).ok_or(("busy", w::RETRY))?;
    let mut st = SwapStage(alloc::vec![StagePage::default(); image_pages]);
    for s in segs {
        for idx in seg_range(s) {
            if st.0[idx].frame == 0 {
                let f = program_frames::take().ok_or(("no_memory", w::FULL))?;
                st.0[idx].frame = f;
                st.0[idx].pte = f | 5 | ((pkey as u64) << 59) | if s.writable { 2 } else { 0 } | if !s.executable { 1 << 63 } else { 0 };
            }
            st.0[idx].exec |= s.executable;
        }
    }
    let frame = |page: u64| st.0.get(page as usize).map(|p| p.frame).filter(|&f| f != 0);
    if let Err(step) = crate::program_image::fill(elf, &parsed, base, |page, inside, bytes| frame(page).map(|f| boot_memory::write_frames(f + inside as u64, bytes)).is_some()) {
        return Err((if step == crate::program_image::Fill::Segment { "segment" } else { "relocation" }, w::INVALID));
    }
    let hhdm = crate::HHDM_REQUEST.response().ok_or(("no_hhdm", w::INVALID))?.offset;
    let code = |page: u64| st.0.get(page as usize).filter(|p| p.frame != 0 && p.exec).map(|p| unsafe { core::slice::from_raw_parts((p.frame + hhdm) as *const u8, 4096) });
    if sex_pdx::program_code::scan_pages(image_pages as u64, code).is_some() { return Err(("key_instruction", w::DENIED)); }
    let mut count = 0usize;
    for (idx, p) in st.0.iter_mut().enumerate().filter(|(_, p)| p.frame != 0) {
        let leaf = boot_memory::arena_leaf(base + idx as u64 * 4096, pkey).ok_or(("no_pt", w::FULL))?;
        if p.pte & 2 != 0 {
            p.pristine = if boot_memory::frame_is_zero(p.frame) { ZERO_PAGE } else {
                let pf = program_frames::take().ok_or(("no_memory", w::FULL))?;
                boot_memory::copy_frame(p.frame, pf);
                pf
            };
        }
        pending.pages[count] = SwapPage { leaf, pte: p.pte, pristine: p.pristine };
        count += 1;
    }
    let entry = base + parsed.entry;
    (pending.entry, pending.count, pending.pd) = (entry, count, target_pd);
    PENDING_PD.store(target_pd, Ordering::Release);
    drop(pending);
    st.0.clear();
    GAVE_UP[index].store(false, Ordering::Release);
    LOOP[index].store(0, Ordering::Release);
    request_end(target_pd);
    Ok(entry)
}

fn apply_swap(s: &mut Service, pd: &crate::capability::ProtectionDomain, swap: &PendingSwap) {
    let (mut stack, mut n_stack, base) = ([Page { frame: 0, pristine: 0 }; STACK_PAGES], 0usize, code_base(s.pd as u8));
    for va in (s.stack_top.saturating_sub(STACK_BYTES)..s.stack_top).step_by(4096) {
        let Some(leaf) = boot_memory::existing_leaf_address(va) else { continue };
        let frame = unsafe { core::ptr::read_volatile(leaf as *const u64) } & PTE_FRAME;
        if let Some(&p) = s.pages[..s.count].iter().find(|p| p.frame == frame) {
            if n_stack < stack.len() { stack[n_stack] = p; n_stack += 1; }
        }
    }
    boot_memory::for_each_leaf(base, base + SLOT_BYTES, |leaf| {
        let val = unsafe { core::ptr::read_volatile(leaf as *const u64) };
        if val & 5 == 5 && (val >> 59) & 15 == pd.pku_key as u64 { unsafe { core::ptr::write_volatile(leaf as *mut u64, 0); } }
    });
    let mut n = 0usize;
    for sp in &swap.pages[..swap.count] {
        unsafe { core::ptr::write_volatile(sp.leaf as *mut u64, sp.pte); }
        if sp.pristine != 0 && n < MAX_PAGES { s.pages[n] = Page { frame: sp.pte & PTE_FRAME, pristine: sp.pristine }; n += 1; }
    }
    for &p in &stack[..n_stack] { if n < MAX_PAGES { s.pages[n] = p; n += 1; } }
    (s.count, s.entry) = (n, swap.entry);
    // The old image's kept frames are unmapped now, but still hold what it kept.
    (s.carried, s.kept) = (s.kept, [0; KEPT]);
    crate::smp::tlb::flush_pages(usize::MAX, core::iter::empty());
}

unsafe fn end_hung(pd_id: u32, main: *mut scheduler::Task, held: u64, queued: usize, desk: bool) -> bool {
    if !(*main).state.exit() { return false; }
    scheduler::purge_handoff_for_task(main);
    if desk { crate::serial_println!("[service.hung] pd={} held_ticks={} queued={} desk=1", pd_id, held, queued); }
    else { crate::serial_println!("[service.hung] pd={} held_ticks={} queued={}", pd_id, held, queued); }
    crash_log::fault(pd_id, 0xfd, (*main).context.rip, 0, held, if desk { "no answer (stuck)" } else { "no answer (hung)" });
    scheduler::unpark_thread(main);
    true
}

fn poll_one(index: usize) -> bool {
    let Some(mut s) = SERVICE[index].try_lock() else { return true };
    if s.pd == 0 || GAVE_UP[index].load(Ordering::Relaxed) { return false; }
    let Some(pd) = DOMAIN_REGISTRY.get(s.pd) else { return false };
    let main = pd.main_task.load(Ordering::Acquire);
    if main.is_null() { return false; }
    let (state, now) = (unsafe { (*main).state.snapshot() }, interrupts::TICKS.load(Ordering::Relaxed));
    if !state.exited {
        // A driver that took a message and has not been back to its inbox for its limit
        // (or leaves a full inbox untouched) is stuck: end it, as a fault would.
        let (limit, at, held) = (hang_limit(s.pd), INBOX_AT[s.pd as usize].load(Ordering::Relaxed), HOLDING[s.pd as usize].load(Ordering::Relaxed));
        // Queued work counts from when the watch first saw it, not from the last empty
        // look: a driver parked idle for minutes is not late for a call that just came.
        let (queued, qlen) = (&QUEUED_SINCE[s.pd as usize], pd.inbox.queued());
        if qlen == 0 { queued.store(0, Ordering::Relaxed); }
        else if queued.load(Ordering::Relaxed) == 0 { queued.store(now, Ordering::Relaxed); }
        let since = if held { at } else { match queued.load(Ordering::Relaxed) { 0 => now, q => q.max(at) } };
        if let Some(i) = desk_index(s.pd).filter(|_| held) {
            let parked = state.blocked && !state.pending && state.owner_core.is_none();
            match desk_verdict(desk_limit(s.pd), now, at, RAN_AT[i].0.load(Ordering::Relaxed), parked) {
                Desk::Fine => {}
                Desk::Slow => if SLOW_AT[i].swap(at, Ordering::Relaxed) != at {
                    crate::serial_println!("[service.slow] pd={} held_ticks={} queued={} parked={}", s.pd, now - at, qlen, parked as u8);
                },
                Desk::Hung => if unsafe { end_hung(s.pd, main, now - at, qlen, true) } { return true; },
            }
        }
        return limit != 0 && at != 0 && now.saturating_sub(since) > limit && unsafe { end_hung(s.pd, main, now - since, qlen, false) };
    }
    if state.phase != Phase::Dead || state.owner_core.is_some() { return true; }
    if now.saturating_sub(LAST_RESTART[index].load(Ordering::Relaxed)) > CRASH_LOOP_TICKS { LOOP[index].store(0, Ordering::Relaxed); }
    if LOOP[index].load(Ordering::Relaxed) >= MAX_RESTARTS {
        GAVE_UP[index].store(true, Ordering::Relaxed);
        DOWN.fetch_or(1 << s.pd, Ordering::AcqRel);
        scheduler::purge_handoff_for_pd(s.pd);
        let _ = crate::ipc_v2::syscall::teardown_pd(s.pd, sex_pdx::endpoint::E_CLOSED);
        crash_log::service(s.pd, MAX_RESTARTS, true);
        return false;
    }
    // First the device: no more DMA, no loans, and a reset where it has one.
    let reset_at = RESET_AT[index].load(Ordering::Relaxed);
    if reset_at == 0 {
        DOWN.fetch_or(1 << s.pd, Ordering::AcqRel);
        scheduler::purge_handoff_for_pd(s.pd);
        // Worker tasks the dead run started (per-core driver queues) end with it.
        program_workers::end(s.pd);
        let v2_woken = crate::ipc_v2::syscall::teardown_pd(s.pd, sex_pdx::endpoint::E_RESTARTED);
        if v2_woken != 0 { crate::serial_println!("[service.restart.ipc_v2] pd={} woken={}", s.pd, v2_woken); }
        crate::pci_command::quiesce(pd);
        crate::iommu::revoke(s.pd);
        crate::lease_handover::holder_died(pd);
        let flr = resets_devices(s.pd) && device_irq::reset_begin(s.pd);
        RESET_AT[index].store(now + if flr { 100 } else { 1 }, Ordering::Relaxed);
        return true;
    }
    if now < reset_at || !program_workers::all_dead(s.pd) { return true; }
    // Calls are refused from the tick this service went down, and an admission still
    // under way holds the inbox lock: once this takes it, every accepted call is seen.
    // A caller of a service that answers every call is waiting for each one: it hears
    // that the run it called is gone, once, and may send the same call again. Each
    // needs room for that answer; this runs in the timer, so it waits for no lock, and
    // a caller that keeps its answers unread for a whole second is passed over.
    let (late, mut told, mut missed) = (now > reset_at + 1000, 0, 0);
    let tell = |caller: u32| {
        if !answers_every_call(s.pd) { return true; }
        let Some(c) = DOMAIN_REGISTRY.get(caller) else { return true };
        match c.inbox.try_answer([1, s.pd as u64, sex_pdx::crash_log::PEER_RESTARTED, 0, 0, 0]) {
            Some(true) => { scheduler::unpark_thread(c.main_task.load(Ordering::Acquire)); told += 1; true }
            _ if late => { missed += 1; true }
            _ => false,
        }
    };
    if pd.inbox.try_tell(tell).is_none() { return true; }
    if missed != 0 { crate::serial_println!("[service.restart.callers.missed] pd={} missed={}", s.pd, missed); }
    device_irq::reset_end(s.pd);
    if PENDING_PD.load(Ordering::Acquire) == s.pd {
        let Some(mut swap) = PENDING.try_lock() else { return true };
        if swap.pd == s.pd { apply_swap(&mut s, pd, &swap); swap.pd = 0; PENDING_PD.store(0, Ordering::Release); }
    }
    // Pages the dead run lent to programs leave their sight before the new run reuses them.
    if crate::app_resources::end_loans_of(s.pd).is_none() { return true; }
    for page in &s.pages[..s.count] {
        if page.pristine == ZERO_PAGE { boot_memory::zero_frame(page.frame); }
        else if page.pristine != 0 { boot_memory::copy_frame(page.pristine, page.frame); }
    }
    // Requests to the dead run, and answers it was owed, belong to that run.
    let (dropped, _) = pd.inbox.clear();
    FROZEN.fetch_and(!(1 << s.pd), Ordering::AcqRel);
    INBOX_AT[s.pd as usize].store(now, Ordering::Relaxed);
    HOLDING[s.pd as usize].store(false, Ordering::Relaxed);
    QUEUED_SINCE[s.pd as usize].store(0, Ordering::Relaxed);
    let (count, id) = (RESTARTS[index].fetch_add(1, Ordering::Relaxed) + 1, unsafe { (*main).id });
    unsafe { (*main).rearm(id, s.entry, s.stack_top, pd); }
    DOWN.fetch_and(!(1 << s.pd), Ordering::AcqRel);
    RESET_AT[index].store(0, Ordering::Relaxed);
    LOOP[index].fetch_add(1, Ordering::Relaxed);
    LAST_RESTART[index].store(now, Ordering::Relaxed);
    let admitted = scheduler::SCHEDULERS[0].activate_task(main);
    crate::serial_println!("[service.restarted] pd={} task={} restarts={} pages={} dropped_messages={} admitted={}", s.pd, id, count, s.count, dropped, admitted as u8);
    if told != 0 { crate::serial_println!("[service.restart.callers] pd={} told={}", s.pd, told); }
    crash_log::service(s.pd, count, false);
    // A new Shell starts from nothing: Display starts again too, so that it forgets
    // the old windows and announces itself ready to the new Shell.
    if s.pd == SHELL_PD { request_end(DISPLAY_PD); }
    false
}
