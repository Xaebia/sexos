// SPDX-License-Identifier: GPL-3.0-only
//! Pure, hardware-free service restart lifecycle state machine, watchdog liveness policy,
//! crash-loop window accounting, service descriptor tables, and hotswap page-staging rules.
//!
//! Nothing here touches page tables, hardware devices, or kernel locks directly; the kernel's
//! `service_restart` module supplies callbacks for Ring-0 PTE reads/writes, frame copies, and
//! lock orchestration.

use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};

/// Code and data of one service fit its 16 MiB slot; the stack is 64 KiB under its top
/// (as BOOT maps it; it grows on touch below that, `service_stack`, and pages it grew
/// stay as the last run left them).
pub const SLOT_BYTES: u64 = 0x0100_0000;
pub const STACK_BYTES: u64 = 64 * 1024;
pub const MAX_PAGES: usize = 4096;
/// A service that keeps dying is left down rather than restarted forever: this many
/// restarts, each within `CRASH_LOOP_TICKS` of the one before. A service that runs
/// that long between faults starts a new count, so a long uptime never runs out.
pub const MAX_RESTARTS: u32 = 8;
pub const CRASH_LOOP_TICKS: u64 = 60_000;
pub const PTE_FRAME: u64 = 0x000f_ffff_ffff_f000;
pub const KEPT: usize = 32;
// Net, Files, Input, Bell, Display, Shell, Denim, Saddle, Drive, USB, ACPI, Cufflinks, GPU.
pub const SERVICES: usize = 13;

pub const DISPLAY_PD: u32 = 1;
pub const DRIVE_PD: u32 = 2;
pub const SHELL_PD: u32 = 3;
pub const INPUT_PD: u32 = 4;
pub const USB_PD: u32 = 5;
pub const BELL_PD: u32 = 10;
pub const FILES_PD: u32 = 11;
pub const NET_PD: u32 = 13;
/// `sex_pdx::pci_command::SADDLE_PD` (init.rs asserts they match).
pub const SADDLE_PD: u32 = 54;

/// Display and Shell hold the whole desktop. Both start again in place; one that
/// keeps dying is given up on, and then the machine stops (screen, record,
/// restart) instead of leaving a frozen desktop.
pub const DESKTOP: [u32; 2] = [DISPLAY_PD, SHELL_PD];

/// How long a service may hold one message before it counts as hung, in ticks; 0: not
/// watched. Drive's own command deadline is 30 s, so it gets longer than that.
pub fn hang_limit(pd: u32) -> u64 {
    match pd {
        DRIVE_PD => 45_000,
        INPUT_PD | USB_PD | BELL_PD | NET_PD => 10_000,
        _ => 0,
    }
}

/// Files, Display and Shell can be busy for a long time without coming back to their
/// inbox (a big save, a slow frame under emulation), so holding a message is not enough
/// to call them hung: `desk_verdict` also asks whether their own code has run. 60 s.
pub fn desk_limit(pd: u32) -> u64 {
    if matches!(pd, FILES_PD | DISPLAY_PD | SHELL_PD) {
        60_000
    } else {
        0
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Desk {
    Fine,
    Slow,
    Hung,
}

/// `took`: the tick it took the message it still holds; `ran`: the tick its code last made
/// a syscall; `parked`: its task is blocked, with no wake pending and on no core.
/// Hung only when all three say so: holding past the limit, no syscall for the whole
/// limit, and parked now. A task that is computing (on a core or queued) is only Slow:
/// it is reported, never ended. A task waiting for an answer is never holding (each
/// receive, and the reply wait, marks the inbox visited).
pub fn desk_verdict(limit: u64, now: u64, took: u64, ran: u64, parked: bool) -> Desk {
    if limit == 0 || took == 0 || now.saturating_sub(took) <= limit {
        return Desk::Fine;
    }
    if parked && now.saturating_sub(ran) > limit {
        Desk::Hung
    } else {
        Desk::Slow
    }
}

#[inline(always)]
pub fn desk_index(pd: u32) -> Option<usize> {
    match pd {
        FILES_PD => Some(0),
        DISPLAY_PD => Some(1),
        SHELL_PD => Some(2),
        _ => None,
    }
}

/// Services that answer every call they take, so every owed reply was really awaited.
pub fn answers_every_call(pd: u32) -> bool {
    matches!(pd, DRIVE_PD | USB_PD)
}

/// Drivers whose devices get a function-level reset before they run again (Saddle too,
/// for the outside drivers it hosts; not Display: that would drop the firmware's screen).
pub fn resets_devices(pd: u32) -> bool {
    matches!(pd, DRIVE_PD | USB_PD | BELL_PD | NET_PD | SADDLE_PD)
}

/// A new Shell starts from nothing: Display starts again too, so that it forgets
/// the old windows and announces itself ready to the new Shell.
pub fn coordinated_restart(pd: u32) -> Option<u32> {
    if pd == SHELL_PD {
        Some(DISPLAY_PD)
    } else {
        None
    }
}

pub fn code_base(domain_id: u8) -> u64 {
    0x4000_0000 + (domain_id as u64).saturating_sub(1) * SLOT_BYTES
}

pub fn stack_top(domain_id: u8) -> u64 {
    0x7000_0000_0000 + (domain_id as u64).saturating_sub(1) * SLOT_BYTES + 0x0010_0000
}

pub fn capture_ranges(domain_id: u8) -> [(u64, u64); 2] {
    let (base, top) = (code_base(domain_id), stack_top(domain_id));
    [(base, base + SLOT_BYTES), (top - STACK_BYTES, top)]
}

/// Present, user, on this service's key: its own page.
pub fn is_own_user_pte(pte: u64, pku_key: u8) -> bool {
    pte & 5 == 5 && (pte >> 59) & 15 == pku_key as u64
}

/// Read-only pages (code, constants, fonts) cannot change, so a restart has
/// nothing to put back there; only writable pages are copied.
pub fn own_writable_frame(pte: u64, pku_key: u8) -> Option<u64> {
    if is_own_user_pte(pte, pku_key) && pte & 2 != 0 {
        Some(pte & PTE_FRAME)
    } else {
        None
    }
}

/// Build an x86_64 leaf PTE for a hotswapped user page with PKU key and W/NX flags.
pub fn swap_pte(frame: u64, pkey: u8, writable: bool, executable: bool) -> u64 {
    frame
        | 5
        | ((pkey as u64) << 59)
        | if writable { 2 } else { 0 }
        | if !executable { 1 << 63 } else { 0 }
}

pub fn reset_settle_ticks(flr: bool) -> u64 {
    if flr {
        100
    } else {
        1
    }
}

pub fn caller_notify_late(now: u64, reset_at: u64) -> bool {
    now > reset_at + 1000
}

pub fn peer_restarted_reply(pd: u32, peer_restarted_code: u64) -> [u64; 6] {
    [1, pd as u64, peer_restarted_code, 0, 0, 0]
}

/// Result of checking a live service against its watchdog deadlines.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Liveness {
    Fine,
    DeskSlow { held_ticks: u64 },
    DeskHung { held_ticks: u64 },
    DriverHung { held_ticks: u64 },
}

/// By desk service (Files, Display, Shell): the tick its code last made a syscall, one
/// cache line each so the cores they run on never share it.
#[repr(align(64))]
struct Stamp(AtomicU64);

/// Lock-free per-domain watchdog, down/frozen masks, and desk-activity timestamps.
pub struct Watchdog {
    ran_at: [Stamp; 3],
    slow_at: [AtomicU64; 3],
    inbox_at: [AtomicU64; 64],
    queued_since: [AtomicU64; 64],
    holding: [AtomicBool; 64],
    down: AtomicU64,
    frozen: AtomicU64,
}

impl Watchdog {
    pub const fn new() -> Self {
        Self {
            ran_at: [const { Stamp(AtomicU64::new(0)) }; 3],
            slow_at: [const { AtomicU64::new(0) }; 3],
            inbox_at: [const { AtomicU64::new(0) }; 64],
            queued_since: [const { AtomicU64::new(0) }; 64],
            holding: [const { AtomicBool::new(false) }; 64],
            down: AtomicU64::new(0),
            frozen: AtomicU64::new(0),
        }
    }

    /// Syscall entry: a desk service's code ran. Written at most once a tick.
    #[inline(always)]
    pub fn note_ran(&self, pd: u32, now: u64) {
        let Some(i) = desk_index(pd) else { return };
        if self.ran_at[i].0.load(Ordering::Relaxed) != now {
            self.ran_at[i].0.store(now, Ordering::Relaxed);
        }
    }

    /// From the inbox syscalls: `pd` looked at its inbox and took a message (or not).
    pub fn note_inbox(&self, pd: u32, now: u64, took: bool) {
        if pd == 0 || pd >= 64 {
            return;
        }
        self.inbox_at[pd as usize].store(now, Ordering::Relaxed);
        self.holding[pd as usize].store(took, Ordering::Relaxed);
    }

    /// Whether `pd` holds a message it took and has not come back to its inbox since.
    pub fn holding(&self, pd: u32) -> bool {
        pd != 0 && pd < 64 && self.holding[pd as usize].load(Ordering::Relaxed)
    }

    pub fn set_down(&self, pd: u32) {
        if pd != 0 && pd < 64 {
            self.down.fetch_or(1 << pd, Ordering::AcqRel);
        }
    }

    pub fn clear_down(&self, pd: u32) {
        if pd != 0 && pd < 64 {
            self.down.fetch_and(!(1 << pd), Ordering::AcqRel);
        }
    }

    /// Whether calls to `pd` are refused because it is down. Checked under its credit lock.
    pub fn is_down(&self, pd: u32) -> bool {
        pd != 0 && pd < 64 && self.down.load(Ordering::Acquire) & (1 << pd) != 0
    }

    /// Test builds: stop `pd` at its syscalls from now on, as a driver stuck on its device.
    pub fn freeze(&self, pd: u32) {
        if pd != 0 && pd < 64 {
            self.frozen.fetch_or(1 << pd, Ordering::AcqRel);
        }
    }

    pub fn is_frozen(&self, pd: u32) -> bool {
        pd != 0 && pd < 64 && self.frozen.load(Ordering::Relaxed) & (1 << pd) != 0
    }

    /// Clear watchdog state for a service that is about to start a fresh run.
    pub fn reset_for_restart(&self, pd: u32, now: u64) {
        if pd == 0 || pd >= 64 {
            return;
        }
        self.frozen.fetch_and(!(1 << pd), Ordering::AcqRel);
        self.inbox_at[pd as usize].store(now, Ordering::Relaxed);
        self.holding[pd as usize].store(false, Ordering::Relaxed);
        self.queued_since[pd as usize].store(0, Ordering::Relaxed);
    }

    /// Evaluate whether a live service is healthy, slow, or hung.
    pub fn check_live(&self, pd: u32, now: u64, queued_msgs: usize, parked: bool) -> Liveness {
        let limit = hang_limit(pd);
        let at = self.inbox_at[pd as usize].load(Ordering::Relaxed);
        // Queued work counts from when the watch first saw it, not from the last empty
        // look: a driver parked idle for minutes is not late for a call that just came.
        let queued = &self.queued_since[pd as usize];
        if queued_msgs == 0 {
            queued.store(0, Ordering::Relaxed);
        } else if queued.load(Ordering::Relaxed) == 0 {
            queued.store(now, Ordering::Relaxed);
        }
        let is_holding = self.holding[pd as usize].load(Ordering::Relaxed);
        let since = if is_holding {
            at
        } else {
            match queued.load(Ordering::Relaxed) {
                0 => now,
                q => q.max(at),
            }
        };
        if let Some(i) = desk_index(pd).filter(|_| is_holding) {
            match desk_verdict(
                desk_limit(pd),
                now,
                at,
                self.ran_at[i].0.load(Ordering::Relaxed),
                parked,
            ) {
                Desk::Fine => {}
                Desk::Slow => {
                    if self.slow_at[i].swap(at, Ordering::Relaxed) != at {
                        return Liveness::DeskSlow {
                            held_ticks: now - at,
                        };
                    }
                }
                Desk::Hung => {
                    return Liveness::DeskHung {
                        held_ticks: now - at,
                    };
                }
            }
        }
        if limit != 0 && at != 0 && now.saturating_sub(since) > limit {
            return Liveness::DriverHung {
                held_ticks: now - since,
            };
        }
        Liveness::Fine
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CrashLoop {
    Proceed,
    ResetWindow,
    GiveUp,
}

/// Evaluate whether a dead service should reset its crash-loop window, give up, or restart.
pub fn crash_loop_decision(now: u64, last_restart: u64, loop_count: u32) -> CrashLoop {
    if now.saturating_sub(last_restart) > CRASH_LOOP_TICKS {
        CrashLoop::ResetWindow
    } else if loop_count >= MAX_RESTARTS {
        CrashLoop::GiveUp
    } else {
        CrashLoop::Proceed
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResetPhase {
    Begin,
    Waiting,
    Ready { late: bool },
}

/// Evaluate the device-reset and worker-drain phase of a restarting service.
pub fn reset_phase(reset_at: u64, now: u64, workers_dead: bool) -> ResetPhase {
    if reset_at == 0 {
        ResetPhase::Begin
    } else if now < reset_at || !workers_dead {
        ResetPhase::Waiting
    } else {
        ResetPhase::Ready {
            late: caller_notify_late(now, reset_at),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeadAction {
    /// Crash-loop window expired: reset `LOOP[index]` to 0 and begin reset.
    ResetWindowAndBegin,
    /// Exceeded `MAX_RESTARTS` within `CRASH_LOOP_TICKS`: service is now given up on.
    GiveUp,
    /// Enter the device-reset / worker-drain phase.
    BeginReset,
    /// Still waiting for device reset settle or worker drain.
    Waiting,
    /// Device reset and worker drain finished; proceed with caller notification & rearm.
    Ready { late: bool },
}

/// Lock-free per-service lifecycle state: crash-loop timestamps, gave-up flags,
/// device-reset settle deadlines, and desktop-stop latch.
pub struct RestartTracker {
    last_restart: [AtomicU64; SERVICES],
    gave_up: [AtomicBool; SERVICES],
    reset_at: [AtomicU64; SERVICES],
    desktop_stopped: AtomicBool,
}

impl RestartTracker {
    pub const fn new() -> Self {
        Self {
            last_restart: [const { AtomicU64::new(0) }; SERVICES],
            gave_up: [const { AtomicBool::new(false) }; SERVICES],
            reset_at: [const { AtomicU64::new(0) }; SERVICES],
            desktop_stopped: AtomicBool::new(false),
        }
    }

    pub fn is_gave_up(&self, index: usize) -> bool {
        self.gave_up[index].load(Ordering::Acquire)
    }

    pub fn clear_gave_up(&self, index: usize) {
        self.gave_up[index].store(false, Ordering::Release);
    }

    /// Evaluate the next transition for a dead service slot.
    pub fn step_dead(
        &self,
        index: usize,
        now: u64,
        loop_count: u32,
        workers_dead: bool,
    ) -> DeadAction {
        let mut reset_window = false;
        match crash_loop_decision(now, self.last_restart[index].load(Ordering::Relaxed), loop_count)
        {
            CrashLoop::ResetWindow => reset_window = true,
            CrashLoop::GiveUp => {
                self.gave_up[index].store(true, Ordering::Relaxed);
                return DeadAction::GiveUp;
            }
            CrashLoop::Proceed => {}
        }
        match reset_phase(self.reset_at[index].load(Ordering::Relaxed), now, workers_dead) {
            ResetPhase::Begin if reset_window => DeadAction::ResetWindowAndBegin,
            ResetPhase::Begin => DeadAction::BeginReset,
            ResetPhase::Waiting => DeadAction::Waiting,
            ResetPhase::Ready { late } => DeadAction::Ready { late },
        }
    }

    pub fn begin_reset(&self, index: usize, now: u64, flr: bool) {
        self.reset_at[index].store(now + reset_settle_ticks(flr), Ordering::Relaxed);
    }

    pub fn finish_restart(&self, index: usize, now: u64) {
        self.reset_at[index].store(0, Ordering::Relaxed);
        self.last_restart[index].store(now, Ordering::Relaxed);
    }

    /// Latch a fatal desktop-service stop once.
    pub fn try_stop_desktop(&self) -> bool {
        !self.desktop_stopped.swap(true, Ordering::AcqRel)
    }
}

/// Accounting for notifying callers of a restarting service that answers every call.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CallerNotify {
    pub told: usize,
    pub missed: usize,
}

impl CallerNotify {
    /// Process one waiting caller: deliver the restart answer if the service answers every
    /// call, or pass over the caller if the notification deadline has expired (`late`).
    pub fn notify_one(
        &mut self,
        pd: u32,
        late: bool,
        mut try_deliver: impl FnMut() -> Option<bool>,
    ) -> bool {
        if !answers_every_call(pd) {
            return true;
        }
        match try_deliver() {
            Some(true) => {
                self.told += 1;
                true
            }
            _ if late => {
                self.missed += 1;
                true
            }
            _ => false,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SwapError {
    TooManyPages,
    NoMemory,
    FillSegment,
    FillRelocation,
    NoHhdm,
    KeyInstruction,
    NoPageTable,
}

impl SwapError {
    pub const fn reason(self) -> &'static str {
        match self {
            Self::TooManyPages => "too_many_pages",
            Self::NoMemory => "no_memory",
            Self::FillSegment => "segment",
            Self::FillRelocation => "relocation",
            Self::NoHhdm => "no_hhdm",
            Self::KeyInstruction => "key_instruction",
            Self::NoPageTable => "no_pt",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PeerLifeKind {
    GaveUp,
    Dead,
    Exited,
    Ending,
    FaultBlocked,
    Starting,
    Live,
}

/// Classify a peer service's externally visible lifecycle state from its task snapshot.
pub fn classify_peer_life(
    gave_up: bool,
    exited: bool,
    is_dead: bool,
    has_owner: bool,
    ending: bool,
    fault_blocked: bool,
    constructed: bool,
) -> Option<PeerLifeKind> {
    if gave_up {
        Some(PeerLifeKind::GaveUp)
    } else if exited {
        Some(if is_dead && !has_owner {
            PeerLifeKind::Dead
        } else {
            PeerLifeKind::Exited
        })
    } else if is_dead {
        None
    } else if ending {
        Some(PeerLifeKind::Ending)
    } else if fault_blocked {
        Some(PeerLifeKind::FaultBlocked)
    } else if constructed {
        Some(PeerLifeKind::Starting)
    } else {
        Some(PeerLifeKind::Live)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Page {
    pub frame: u64,
    pub pristine: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SwapPage {
    pub leaf: u64,
    pub pte: u64,
    pub pristine: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SwapSegment {
    pub window: u64,
    pub memory: u64,
    pub writable: bool,
    pub executable: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SwapStageError {
    NoPageTable,
    NoMemory,
}

/// Validate ELF segment bounds for a hotswap image and return its page span.
pub fn swap_image_pages(segments: &[SwapSegment]) -> Option<usize> {
    let (mut image_pages, mut writable_pages) = (0usize, 0usize);
    for seg in segments {
        let first = (seg.window / 4096) as usize;
        let last = ((seg.window + seg.memory - 1) / 4096) as usize;
        image_pages = image_pages.max(last + 1);
        if seg.writable {
            writable_pages += last - first + 1;
        }
    }
    if image_pages == 0
        || image_pages > MAX_PAGES
        || writable_pages + (STACK_BYTES / 4096) as usize > MAX_PAGES
    {
        return None;
    }
    Some(image_pages)
}

/// Allocate physical frames and construct leaf PTEs for every page covered by `segments`.
pub fn populate_swap_frames(
    segments: &[SwapSegment],
    pkey: u8,
    frames: &mut [u64],
    ptes: &mut [u64],
    exec: &mut [bool],
    mut alloc_frame: impl FnMut() -> Option<u64>,
) -> bool {
    for seg in segments {
        let first = (seg.window / 4096) as usize;
        let last = ((seg.window + seg.memory - 1) / 4096) as usize;
        for idx in first..=last {
            if frames[idx] == 0 {
                let Some(f) = alloc_frame() else { return false };
                frames[idx] = f;
                ptes[idx] = swap_pte(f, pkey, seg.writable, seg.executable);
            }
            exec[idx] |= seg.executable;
        }
    }
    true
}

/// Staging buffer for a pending live hotswap image.
pub struct PendingSwap {
    pub pd: u32,
    pub entry: u64,
    pub count: usize,
    pub pages: [SwapPage; MAX_PAGES],
}

impl PendingSwap {
    pub const fn empty() -> Self {
        Self {
            pd: 0,
            entry: 0,
            count: 0,
            pages: [SwapPage {
                leaf: 0,
                pte: 0,
                pristine: 0,
            }; MAX_PAGES],
        }
    }

    /// Resolve leaf page-table entries, copy pristine writable frames, and publish the swap.
    #[allow(clippy::too_many_arguments)]
    pub fn commit_pages(
        &mut self,
        pd: u32,
        entry: u64,
        base: u64,
        pkey: u8,
        frames: &[u64],
        ptes: &[u64],
        pristines: &mut [u64],
        mut arena_leaf: impl FnMut(u64, u8) -> Option<u64>,
        mut alloc_frame: impl FnMut() -> Option<u64>,
        mut copy_frame: impl FnMut(u64, u64),
    ) -> Result<(), SwapStageError> {
        let mut count = 0usize;
        for idx in 0..frames.len() {
            if frames[idx] == 0 {
                continue;
            }
            let Some(leaf) = arena_leaf(base + idx as u64 * 4096, pkey) else {
                return Err(SwapStageError::NoPageTable);
            };
            if ptes[idx] & 2 != 0 {
                let Some(pf) = alloc_frame() else {
                    return Err(SwapStageError::NoMemory);
                };
                copy_frame(frames[idx], pf);
                pristines[idx] = pf;
            }
            self.pages[count] = SwapPage {
                leaf,
                pte: ptes[idx],
                pristine: pristines[idx],
            };
            count += 1;
        }
        self.entry = entry;
        self.count = count;
        self.pd = pd;
        Ok(())
    }

    /// Execute the full hotswap staging transaction (allocate frames, fill ELF segments,
    /// scan executable pages, commit leaf PTEs + pristine copies), freeing all allocated
    /// frames automatically if any step fails.
    #[allow(clippy::too_many_arguments)]
    pub fn stage_image(
        &mut self,
        pd: u32,
        entry: u64,
        base: u64,
        pkey: u8,
        segments: &[SwapSegment],
        frames: &mut [u64],
        pristines: &mut [u64],
        ptes: &mut [u64],
        exec: &mut [bool],
        mut take_frame: impl FnMut() -> Option<u64>,
        mut give_frame: impl FnMut(u64),
        mut fill_image: impl FnMut(&[u64]) -> Result<(), SwapError>,
        mut scan_code: impl FnMut(&[u64], &[bool]) -> Result<(), SwapError>,
        mut arena_leaf: impl FnMut(u64, u8) -> Option<u64>,
        mut copy_frame: impl FnMut(u64, u64),
    ) -> Result<u64, SwapError> {
        let mut rollback = |f: &[u64], p: &[u64]| {
            for &x in f.iter().chain(p.iter()) {
                if x != 0 {
                    give_frame(x);
                }
            }
        };
        if !populate_swap_frames(segments, pkey, frames, ptes, exec, &mut take_frame) {
            rollback(frames, pristines);
            return Err(SwapError::NoMemory);
        }
        if let Err(e) = fill_image(frames) {
            rollback(frames, pristines);
            return Err(e);
        }
        if let Err(e) = scan_code(frames, exec) {
            rollback(frames, pristines);
            return Err(e);
        }
        if let Err(e) = self.commit_pages(
            pd,
            entry,
            base,
            pkey,
            frames,
            ptes,
            pristines,
            &mut arena_leaf,
            &mut take_frame,
            &mut copy_frame,
        ) {
            rollback(frames, pristines);
            return Err(match e {
                SwapStageError::NoPageTable => SwapError::NoPageTable,
                SwapStageError::NoMemory => SwapError::NoMemory,
            });
        }
        Ok(entry)
    }
}

/// `kept`: frames of the pages the run asked to keep, in the order it asked. A hot swap
/// moves them to `carried`, and the new image's own keep calls, in the same order, take
/// their contents: a swap is a restart, so a session or ledger survives it as it would one.
pub struct ServiceRecord {
    pub pd: u32,
    pub entry: u64,
    pub stack_top: u64,
    pub pages: [Page; MAX_PAGES],
    pub count: usize,
    pub kept: [u64; KEPT],
    pub carried: [u64; KEPT],
}

impl ServiceRecord {
    pub const fn empty() -> Self {
        Self {
            pd: 0,
            entry: 0,
            stack_top: 0,
            pages: [Page {
                frame: 0,
                pristine: 0,
            }; MAX_PAGES],
            count: 0,
            kept: [0; KEPT],
            carried: [0; KEPT],
        }
    }

    /// Scan `domain_id`'s code and stack ranges and record every writable page owned by `pku_key`.
    /// Returns `false` if the page count would exceed `MAX_PAGES`.
    pub fn capture_pages(
        &mut self,
        domain_id: u8,
        pku_key: u8,
        mut read_pte: impl FnMut(u64) -> Option<u64>,
    ) -> bool {
        for (start, end) in capture_ranges(domain_id) {
            for va in (start..end).step_by(4096) {
                let Some(pte) = read_pte(va) else { continue };
                let Some(frame) = own_writable_frame(pte, pku_key) else {
                    continue;
                };
                if self.count >= MAX_PAGES {
                    return false;
                }
                let n = self.count;
                self.pages[n] = Page { frame, pristine: 0 };
                self.count += 1;
            }
        }
        true
    }

    /// Bind contiguous backing frames as pristine copies for every captured page.
    pub fn bind_pristine(&mut self, backing: u64, mut copy_frame: impl FnMut(u64, u64)) {
        for (i, page) in self.pages[..self.count].iter_mut().enumerate() {
            page.pristine = backing + i as u64 * 4096;
            copy_frame(page.frame, page.pristine);
        }
    }

    /// Restore all non-kept writable pages from their pristine copies.
    pub fn restore_pristine(&self, mut copy_frame: impl FnMut(u64, u64)) {
        for page in self.pages[..self.count].iter().filter(|p| p.pristine != 0) {
            copy_frame(page.pristine, page.frame);
        }
    }

    /// Mark `pages` (1..=4) starting at page-aligned `va` as kept across restarts and swaps.
    pub fn keep_pages(
        &mut self,
        va: u64,
        pages: u64,
        mut read_pte: impl FnMut(u64) -> Option<u64>,
        mut copy_frame: impl FnMut(u64, u64),
    ) -> bool {
        if va & 0xfff != 0 || !(1..=4).contains(&pages) {
            return false;
        }
        let mut found = [usize::MAX; 4];
        for (n, slot) in found.iter_mut().enumerate().take(pages as usize) {
            let Some(pte) = read_pte(va + n as u64 * 4096) else {
                return false;
            };
            let frame = pte & PTE_FRAME;
            let Some(i) = self.pages[..self.count]
                .iter()
                .position(|p| p.frame == frame)
            else {
                return false;
            };
            *slot = i;
        }
        for i in found.into_iter().filter(|&i| i != usize::MAX) {
            self.pages[i].pristine = 0;
            let frame = self.pages[i].frame;
            if self.kept.contains(&frame) {
                continue;
            }
            // Past KEPT pages the page is still kept for crash restarts, just not carried by a swap.
            let Some(n) = self.kept.iter().position(|&f| f == 0) else {
                continue;
            };
            self.kept[n] = frame;
            // The run before a hot swap kept a page here: its contents come with it.
            if self.carried[n] != 0 {
                copy_frame(self.carried[n], frame);
                self.carried[n] = 0;
            }
        }
        true
    }

    /// Replace the service's mapped code/data pages with `swap`, preserving stack pages and
    /// carrying `kept` frames across the image transition.
    pub fn apply_swap(
        &mut self,
        pku_key: u8,
        swap: &PendingSwap,
        mut read_leaf: impl FnMut(u64) -> Option<(u64, u64)>,
        mut write_leaf: impl FnMut(u64, u64),
    ) {
        let mut stack = [Page {
            frame: 0,
            pristine: 0,
        }; (STACK_BYTES / 4096) as usize];
        let mut n_stack = 0usize;
        let base = code_base(self.pd as u8);
        for va in (self.stack_top.saturating_sub(STACK_BYTES)..self.stack_top).step_by(4096) {
            let Some((_, val)) = read_leaf(va) else { continue };
            let frame = val & PTE_FRAME;
            if let Some(&p) = self.pages[..self.count].iter().find(|p| p.frame == frame) {
                if n_stack < stack.len() {
                    stack[n_stack] = p;
                    n_stack += 1;
                }
            }
        }
        for va in (base..base + SLOT_BYTES).step_by(4096) {
            let Some((leaf, val)) = read_leaf(va) else {
                continue;
            };
            if is_own_user_pte(val, pku_key) {
                write_leaf(leaf, 0);
            }
        }
        let mut n = 0usize;
        for sp in &swap.pages[..swap.count] {
            write_leaf(sp.leaf, sp.pte);
            if sp.pristine != 0 && n < MAX_PAGES {
                self.pages[n] = Page {
                    frame: sp.pte & PTE_FRAME,
                    pristine: sp.pristine,
                };
                n += 1;
            }
        }
        for &p in &stack[..n_stack] {
            if n < MAX_PAGES {
                self.pages[n] = p;
                n += 1;
            }
        }
        self.count = n;
        self.entry = swap.entry;
        // The old image's kept frames are unmapped now, but still hold what it kept.
        self.carried = self.kept;
        self.kept = [0; KEPT];
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn service_descriptor_tables_and_coordinated_restart() {
        assert_eq!(hang_limit(DRIVE_PD), 45_000);
        for pd in [INPUT_PD, USB_PD, BELL_PD, NET_PD] {
            assert_eq!(hang_limit(pd), 10_000);
        }
        for pd in [DISPLAY_PD, SHELL_PD, FILES_PD, SADDLE_PD, 99] {
            assert_eq!(hang_limit(pd), 0);
        }
        for pd in [FILES_PD, DISPLAY_PD, SHELL_PD] {
            assert_eq!(desk_limit(pd), 60_000);
            assert!(desk_index(pd).is_some());
        }
        assert_eq!(desk_limit(DRIVE_PD), 0);
        assert_eq!(desk_index(DRIVE_PD), None);
        assert!(answers_every_call(DRIVE_PD));
        assert!(answers_every_call(USB_PD));
        assert!(!answers_every_call(NET_PD));
        assert!(resets_devices(SADDLE_PD));
        assert!(!resets_devices(DISPLAY_PD));
        assert_eq!(coordinated_restart(SHELL_PD), Some(DISPLAY_PD));
        assert_eq!(coordinated_restart(DISPLAY_PD), None);
    }

    #[test]
    fn desk_verdict_distinguishes_fine_slow_and_hung() {
        assert_eq!(desk_verdict(0, 100_000, 1, 1, true), Desk::Fine);
        assert_eq!(desk_verdict(60_000, 100_000, 0, 1, true), Desk::Fine);
        assert_eq!(desk_verdict(60_000, 60_001, 1, 1, true), Desk::Fine);
        assert_eq!(desk_verdict(60_000, 60_002, 1, 1, false), Desk::Slow);
        assert_eq!(desk_verdict(60_000, 60_002, 1, 100, true), Desk::Slow);
        assert_eq!(desk_verdict(60_000, 60_002, 1, 1, true), Desk::Hung);
    }

    #[test]
    fn watchdog_desk_slow_fires_once_and_driver_hang_respects_queue_time() {
        let w = Watchdog::new();
        // Desk service holding past 60s while computing: Slow once, then Fine on repeat poll.
        w.note_inbox(SHELL_PD, 100, true);
        w.note_ran(SHELL_PD, 100);
        assert_eq!(
            w.check_live(SHELL_PD, 60_101, 0, false),
            Liveness::DeskSlow { held_ticks: 60_001 }
        );
        assert_eq!(w.check_live(SHELL_PD, 60_200, 0, false), Liveness::Fine);
        // Once parked without syscalls past limit, it becomes DeskHung.
        assert_eq!(
            w.check_live(SHELL_PD, 60_200, 0, true),
            Liveness::DeskHung { held_ticks: 60_100 }
        );

        // Idle driver that checked inbox at t=100, gets a queued message at t=50_000:
        // not hung until t > 60_000.
        w.note_inbox(NET_PD, 100, false);
        assert_eq!(w.check_live(NET_PD, 50_000, 1, true), Liveness::Fine);
        assert_eq!(w.check_live(NET_PD, 60_000, 1, true), Liveness::Fine);
        assert_eq!(
            w.check_live(NET_PD, 60_001, 1, true),
            Liveness::DriverHung { held_ticks: 10_001 }
        );
    }

    #[test]
    fn watchdog_down_frozen_and_restart_reset() {
        let w = Watchdog::new();
        w.set_down(NET_PD);
        assert!(w.is_down(NET_PD));
        assert!(!w.is_down(0));
        assert!(!w.is_down(64));
        w.clear_down(NET_PD);
        assert!(!w.is_down(NET_PD));

        w.freeze(DRIVE_PD);
        w.note_inbox(DRIVE_PD, 500, true);
        assert!(w.is_frozen(DRIVE_PD));
        assert!(w.holding(DRIVE_PD));
        w.reset_for_restart(DRIVE_PD, 900);
        assert!(!w.is_frozen(DRIVE_PD));
        assert!(!w.holding(DRIVE_PD));
    }

    #[test]
    fn crash_loop_window_and_reset_phase_transitions() {
        assert_eq!(crash_loop_decision(1_000, 500, 0), CrashLoop::Proceed);
        assert_eq!(
            crash_loop_decision(1_000, 500, MAX_RESTARTS),
            CrashLoop::GiveUp
        );
        // Running longer than CRASH_LOOP_TICKS resets the counter even at MAX_RESTARTS.
        assert_eq!(
            crash_loop_decision(100_000, 1_000, MAX_RESTARTS),
            CrashLoop::ResetWindow
        );

        assert_eq!(reset_phase(0, 100, true), ResetPhase::Begin);
        assert_eq!(reset_phase(200, 199, true), ResetPhase::Waiting);
        assert_eq!(reset_phase(200, 200, false), ResetPhase::Waiting);
        assert_eq!(
            reset_phase(200, 200, true),
            ResetPhase::Ready { late: false }
        );
        assert_eq!(
            reset_phase(200, 1201, true),
            ResetPhase::Ready { late: true }
        );
        assert_eq!(reset_settle_ticks(true), 100);
        assert_eq!(reset_settle_ticks(false), 1);
    }

    #[test]
    fn peer_life_classification_covers_all_states() {
        assert_eq!(
            classify_peer_life(true, false, false, false, false, false, false),
            Some(PeerLifeKind::GaveUp)
        );
        assert_eq!(
            classify_peer_life(false, true, true, false, false, false, false),
            Some(PeerLifeKind::Dead)
        );
        assert_eq!(
            classify_peer_life(false, true, true, true, false, false, false),
            Some(PeerLifeKind::Exited)
        );
        assert_eq!(
            classify_peer_life(false, false, true, false, false, false, false),
            None
        );
        assert_eq!(
            classify_peer_life(false, false, false, false, true, false, false),
            Some(PeerLifeKind::Ending)
        );
        assert_eq!(
            classify_peer_life(false, false, false, false, false, true, false),
            Some(PeerLifeKind::FaultBlocked)
        );
        assert_eq!(
            classify_peer_life(false, false, false, false, false, false, true),
            Some(PeerLifeKind::Starting)
        );
        assert_eq!(
            classify_peer_life(false, false, false, false, false, false, false),
            Some(PeerLifeKind::Live)
        );
    }

    #[test]
    fn pte_helpers_and_swap_segment_bounds() {
        let pkey = 7u8;
        let rw_pte = swap_pte(0x20_000, pkey, true, false);
        assert!(is_own_user_pte(rw_pte, pkey));
        assert!(!is_own_user_pte(rw_pte, pkey + 1));
        assert_eq!(own_writable_frame(rw_pte, pkey), Some(0x20_000));
        assert_ne!(rw_pte & (1 << 63), 0);

        let rx_pte = swap_pte(0x30_000, pkey, false, true);
        assert!(is_own_user_pte(rx_pte, pkey));
        assert_eq!(own_writable_frame(rx_pte, pkey), None);
        assert_eq!(rx_pte & (1 << 63), 0);

        let ok = [
            SwapSegment {
                window: 0,
                memory: 4096,
                writable: false,
                executable: true,
            },
            SwapSegment {
                window: 4096,
                memory: 8192,
                writable: true,
                executable: false,
            },
        ];
        assert_eq!(swap_image_pages(&ok), Some(3));
        assert_eq!(swap_image_pages(&[]), None);
        let too_big = [SwapSegment {
            window: 0,
            memory: (MAX_PAGES as u64) * 4096,
            writable: true,
            executable: false,
        }];
        assert_eq!(swap_image_pages(&too_big), None);
    }

    #[test]
    fn pending_swap_commit_and_service_record_keep_carry_flow() {
        let mut rec = Box::new(ServiceRecord::empty());
        rec.pd = 10;
        rec.stack_top = stack_top(10);
        let base = code_base(10);
        let pkey = 3u8;

        // Capture one writable code-slot page and one stack page.
        let rw_va = base + 0x1000;
        let stk_va = rec.stack_top - 4096;
        assert!(rec.capture_pages(10, pkey, |va| {
            if va == rw_va {
                Some(swap_pte(0x100_000, pkey, true, false))
            } else if va == stk_va {
                Some(swap_pte(0x200_000, pkey, true, false))
            } else {
                None
            }
        }));
        assert_eq!(rec.count, 2);

        let mut copies = Vec::new();
        rec.bind_pristine(0x800_000, |src, dst| copies.push((src, dst)));
        assert_eq!(copies, vec![(0x100_000, 0x800_000), (0x200_000, 0x801_000)]);

        // Keep the data page so it is not overwritten on restore and is carried across swap.
        assert!(rec.keep_pages(
            rw_va,
            1,
            |va| (va == rw_va).then_some(swap_pte(0x100_000, pkey, true, false)),
            |_, _| panic!("no carried frame yet"),
        ));
        assert_eq!(rec.kept[0], 0x100_000);
        assert_eq!(rec.pages[0].pristine, 0);

        // Stage a 2-page swap (RX page 0, RW page 1).
        let segs = [
            SwapSegment {
                window: 0,
                memory: 4096,
                writable: false,
                executable: true,
            },
            SwapSegment {
                window: 4096,
                memory: 4096,
                writable: true,
                executable: false,
            },
        ];
        let mut frames = [0u64; 2];
        let mut ptes = [0u64; 2];
        let mut exec = [false; 2];
        let mut next_frame = 0x500_000u64;
        assert!(populate_swap_frames(
            &segs,
            pkey,
            &mut frames,
            &mut ptes,
            &mut exec,
            || {
                let f = next_frame;
                next_frame += 4096;
                Some(f)
            }
        ));
        assert_eq!(exec, [true, false]);

        let mut pristines = [0u64; 2];
        let mut swap = Box::new(PendingSwap::empty());
        assert_eq!(
            swap.commit_pages(
                10,
                base + 0x40,
                base,
                pkey,
                &frames,
                &ptes,
                &mut pristines,
                |va, _| Some(va + 0x9000_0000),
                || {
                    let f = next_frame;
                    next_frame += 4096;
                    Some(f)
                },
                |_, _| {},
            ),
            Ok(())
        );
        assert_eq!(swap.count, 2);
        assert_eq!(swap.pd, 10);

        // Apply swap: old page unmapped, new pages written, stack preserved, kept -> carried.
        let mut writes = Vec::new();
        rec.apply_swap(
            pkey,
            &swap,
            |va| {
                if va == rw_va {
                    Some((0xAAAA, swap_pte(0x100_000, pkey, true, false)))
                } else if va == stk_va {
                    Some((0xBBBB, swap_pte(0x200_000, pkey, true, false)))
                } else {
                    None
                }
            },
            |leaf, val| writes.push((leaf, val)),
        );
        assert_eq!(rec.entry, base + 0x40);
        assert_eq!(rec.count, 2); // 1 new writable page + 1 preserved stack page
        assert_eq!(rec.carried[0], 0x100_000);
        assert_eq!(rec.kept[0], 0);
        assert_eq!(writes[0], (0xAAAA, 0));

        // New run calls keep_pages on its new RW frame (0x501_000): receives carried 0x100_000!
        let mut carry_copies = Vec::new();
        assert!(rec.keep_pages(
            rw_va,
            1,
            |va| (va == rw_va).then_some(swap_pte(0x501_000, pkey, true, false)),
            |src, dst| carry_copies.push((src, dst)),
        ));
        assert_eq!(carry_copies, vec![(0x100_000, 0x501_000)]);
        assert_eq!(rec.carried[0], 0);
        assert_eq!(rec.kept[0], 0x501_000);
    }

    #[test]
    fn pending_swap_commit_reports_missing_page_table_and_oom() {
        let mut swap = Box::new(PendingSwap::empty());
        let frames = [0x10_000];
        let ptes = [swap_pte(0x10_000, 1, true, false)];
        let mut pristines = [0u64; 1];
        assert_eq!(
            swap.commit_pages(
                10,
                0x4000_0000,
                0x4000_0000,
                1,
                &frames,
                &ptes,
                &mut pristines,
                |_, _| None,
                || Some(0x20_000),
                |_, _| {},
            ),
            Err(SwapStageError::NoPageTable)
        );
        assert_eq!(
            swap.commit_pages(
                10,
                0x4000_0000,
                0x4000_0000,
                1,
                &frames,
                &ptes,
                &mut pristines,
                |va, _| Some(va),
                || None,
                |_, _| {},
            ),
            Err(SwapStageError::NoMemory)
        );
    }

    #[test]
    fn restart_tracker_and_caller_notify_state_machine() {
        let tracker = RestartTracker::new();
        assert!(!tracker.is_gave_up(0));
        assert_eq!(tracker.step_dead(0, 1_000, 0, true), DeadAction::BeginReset);
        tracker.begin_reset(0, 1_000, true);
        assert_eq!(tracker.step_dead(0, 1_050, 0, true), DeadAction::Waiting);
        assert_eq!(tracker.step_dead(0, 1_100, 0, false), DeadAction::Waiting);
        assert_eq!(
            tracker.step_dead(0, 1_100, 0, true),
            DeadAction::Ready { late: false }
        );
        assert_eq!(
            tracker.step_dead(0, 2_101, 0, true),
            DeadAction::Ready { late: true }
        );
        tracker.finish_restart(0, 1_100);
        // Exceeding MAX_RESTARTS within window gives up.
        assert_eq!(
            tracker.step_dead(0, 2_000, MAX_RESTARTS, true),
            DeadAction::GiveUp
        );
        assert!(tracker.is_gave_up(0));
        tracker.clear_gave_up(0);
        assert!(!tracker.is_gave_up(0));
        // Past CRASH_LOOP_TICKS resets the window.
        assert_eq!(
            tracker.step_dead(0, 100_000, MAX_RESTARTS, true),
            DeadAction::ResetWindowAndBegin
        );
        // Desktop stop latches exactly once.
        assert!(tracker.try_stop_desktop());
        assert!(!tracker.try_stop_desktop());

        // CallerNotify: non-answering service is ignored; answering service tracks told/missed.
        let mut notify = CallerNotify::default();
        assert!(notify.notify_one(NET_PD, false, || panic!("not called")));
        assert!(notify.notify_one(DRIVE_PD, false, || Some(true)));
        assert!(!notify.notify_one(DRIVE_PD, false, || Some(false)));
        assert!(notify.notify_one(DRIVE_PD, true, || None));
        assert_eq!(notify, CallerNotify { told: 1, missed: 1 });
    }

    #[test]
    fn stage_image_rolls_back_all_frames_on_failure() {
        let mut swap = Box::new(PendingSwap::empty());
        let segs = [
            SwapSegment {
                window: 0,
                memory: 4096,
                writable: false,
                executable: true,
            },
            SwapSegment {
                window: 4096,
                memory: 4096,
                writable: true,
                executable: false,
            },
        ];
        let mut frames = [0u64; 2];
        let mut pristines = [0u64; 2];
        let mut ptes = [0u64; 2];
        let mut exec = [false; 2];
        let mut next = 0x10_000u64;
        let mut freed = Vec::new();
        let res = swap.stage_image(
            10,
            0x4000_0040,
            0x4000_0000,
            2,
            &segs,
            &mut frames,
            &mut pristines,
            &mut ptes,
            &mut exec,
            || {
                let f = next;
                next += 4096;
                Some(f)
            },
            |f| freed.push(f),
            |_| Ok(()),
            |_, _| Err(SwapError::KeyInstruction),
            |va, _| Some(va),
            |_, _| {},
        );
        assert_eq!(res, Err(SwapError::KeyInstruction));
        assert_eq!(SwapError::KeyInstruction.reason(), "key_instruction");
        assert_eq!(freed, vec![0x10_000, 0x11_000]);
        assert_eq!(swap.pd, 0);
    }
}
