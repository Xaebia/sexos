// SPDX-License-Identifier: GPL-3.0-only
//! Moonshot #4, L0: a sequential snapshot/restore of one pure program record.
//!
//! This is deliberately small and closed-world. A program record owns one 2 MiB
//! window whose leaf page table (`program_records::Record.leaves`) is its own; its
//! capability table is the shared empty sealed table and it has no device, IPC or
//! timer authority. `snapshot` copies that leaf table (4 KiB), the saved user
//! context (`TaskContext`, 0xD8 bytes, and the 168-byte syscall-entry frame the
//! context switch restores from) and FPU state, clears W in the live leaf and pins
//! the original frames in a small reference ledger. A write then takes a page fault
//! with error 7 (present+write+user); `handle_cow` copies the 4 KiB page into a
//! fresh frame, updates only this leaf and flushes the VA. `restore` reinstalls the
//! leaf and context and jumps back to the instruction after the snapshot syscall.
//! `drop` commits the live branch: the original read-only bits are put back on
//! pages that were not copied, snapshot-only frames are returned, and the ledger is
//! cleared.
//!
//! No protection domain, view, capability, process object or device state is
//! cloned. One snapshot exists at a time; the syscall is available only to the
//! currently present program record (never a BOOT service, app row or driver).
//! The record's task is the only task allowed to restore/drop it. This is the
//! smallest falsifiable shape from RESULT.md §4.2; it is not a concurrent fork.

use core::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use spin::Mutex;

use crate::fpu::FpuState;
use crate::interrupts::SyscallRegs;
use crate::scheduler::{Task, TaskContext};

/// The program ABI (`sex-pdx::world_snapshot`) uses the same values.
pub const SYS_WORLD: u64 = 112;
pub const OP_SNAPSHOT: u64 = 0;
pub const OP_RESTORE: u64 = 1;
pub const OP_DROP: u64 = 2;
/// L1: create two worlds at this boundary. The caller returns in world 0 with
/// rax = 0 and in world 1 with rax = 1 (both resume after this syscall).
pub const OP_FORK: u64 = 3;
/// L1: cooperatively save this world and resume `rsi` (0 or 1).
pub const OP_SWITCH: u64 = 4;
/// Errors set bit 63, so a restored tag (`0`, `1`, ...) can never be mistaken for one.
pub const ERR_BIT: u64 = 1 << 63;
pub const ERR_INVALID: u64 = ERR_BIT | 1;
pub const ERR_DENIED: u64 = ERR_BIT | 2;
pub const ERR_STATE: u64 = ERR_BIT | 3;
pub const ERR_BUSY: u64 = ERR_BIT | 4;
pub const ERR_NOMEM: u64 = ERR_BIT | 5;

const PAGE: u64 = 4096;
const SPAN_BYTES: u64 = PAGE * LEAF_ENTRIES as u64; // 2 MiB
/// One leaf page table holds 512 x 8-byte PTEs.
pub const LEAF_ENTRIES: usize = 512;
/// A 2 MiB record window has at most WINDOW_PAGES image pages + 4 stack pages.
/// One snapshot pins those frames (2 refs) and branch writes can add one each.
const MAX_TRACKED: usize = 768;
const FRAME_MASK: u64 = 0x000f_ffff_ffff_f000;
const PRESENT: u64 = 1;
const WRITE: u64 = 2;
const USER: u64 = 4;
/// The only PTE bits the processor may change behind our back (accessed/dirty).
const CPU_OWNED: u64 = 0x60;

const _: () = assert!(core::mem::size_of::<TaskContext>() == 0xd8);
const _: () = assert!(core::mem::size_of::<TaskContext>() == 27 * 8);
const _: () = assert!(core::mem::size_of::<FpuState>() >= 512);

#[derive(Clone, Copy)]
struct Tracked {
    frame: u64,
    refs: u32,
}

struct WorldSnapshot {
    active: bool,
    owner_pd: u32,
    owner_task: u32,
    leaf_va: u64,
    /// Address of the 168-byte restore frame (Task.kstack_top - 168).
    ksp_base: u64,
    /// Original leaf: every PTE exactly as it was before W was cleared.
    leaf: [u64; LEAF_ENTRIES],
    /// 15 GPRs + dummy + RIP,CS,RFLAGS,RSP,SS, laid out as switch_to expects.
    frame: [u64; 21],
    /// A copy of the task's TaskContext (27 u64) at the snapshot boundary.
    ctx: [u64; 27],
    fpu: FpuState,
    /// Frame reference ledger for the active snapshot only.
    tracked: [Tracked; MAX_TRACKED],
    tracked_len: usize,
    snapshots: u64,
    restores: u64,
    commits: u64,
    cow_faults: u64,
}

static STATE: Mutex<WorldSnapshot> = Mutex::new(WorldSnapshot {
    active: false,
    owner_pd: 0,
    owner_task: 0,
    leaf_va: 0,
    ksp_base: 0,
    leaf: [0; LEAF_ENTRIES],
    frame: [0; 21],
    ctx: [0; 27],
    fpu: FpuState::INIT,
    tracked: [Tracked { frame: 0, refs: 0 }; MAX_TRACKED],
    tracked_len: 0,
    snapshots: 0,
    restores: 0,
    commits: 0,
    cow_faults: 0,
});

/// Fast path for the page-fault vector: most faults are not ours.
static ENABLED: AtomicBool = AtomicBool::new(false);
static OWNER: AtomicU32 = AtomicU32::new(0);

// ---------------------------------------------------------------------------
// L1: two persistent leaf worlds in one Program record.
//
// L0 has one snapshot leaf plus one live leaf. L1 keeps one leaf image per
// world (both over the same 2 MiB record window) and one saved context/FPU
// image per world. A switch copies the current leaf image in, loads the
// target leaf image, and resumes the target's saved syscall boundary. A COW
// write changes only the current world's leaf; the other world's leaf still
// names the shared frame, and the frame ledger counts references across all
// world leaves. No protection domain, view, capability, scheduler task or
// device is cloned.
// ---------------------------------------------------------------------------

const WORLDS: usize = 2;
const ARM_WORDS: usize = LEAF_ENTRIES / 64;

struct ForkWorld {
    valid: bool,
    /// Pages armed read-only for this world, one bit per leaf entry. A bit is
    /// cleared when this world takes its COW copy, so another world still sees
    /// its own armed bit.
    armed: [u64; ARM_WORDS],
    leaf: [u64; LEAF_ENTRIES],
    frame: [u64; 21],
    ctx: [u64; 27],
    fpu: FpuState,
}

impl ForkWorld {
    const fn empty() -> Self {
        ForkWorld {
            valid: false,
            armed: [0; ARM_WORDS],
            leaf: [0; LEAF_ENTRIES],
            frame: [0; 21],
            ctx: [0; 27],
            fpu: FpuState::INIT,
        }
    }
}

struct ForkState {
    active: bool,
    owner_pd: u32,
    owner_task: u32,
    leaf_va: u64,
    /// The record's original (world 0) leaf page table.
    orig_leaves: *mut u64,
    /// World 1's private leaf page table; `views::WORLD_VIEWS[1]` points to it.
    shadow_leaves: *mut u64,
    shadow_frame: u64,
    ksp_base: u64,
    current: usize,
    worlds: [ForkWorld; WORLDS],
    /// References across every valid world leaf, plus the live leaf of the
    /// current world (because that world's leaf is kept in sync with it).
    tracked: [Tracked; MAX_TRACKED],
    tracked_len: usize,
    forks: u64,
    switches: u64,
    commits: u64,
    cow_faults: u64,
    freed_frames: u64,
}

impl ForkState {
    const fn empty() -> Self {
        ForkState {
            active: false,
            owner_pd: 0,
            owner_task: 0,
            leaf_va: 0,
            orig_leaves: core::ptr::null_mut(),
            shadow_leaves: core::ptr::null_mut(),
            shadow_frame: 0,
            ksp_base: 0,
            current: 0,
            worlds: [ForkWorld::empty(), ForkWorld::empty()],
            tracked: [Tracked { frame: 0, refs: 0 }; MAX_TRACKED],
            tracked_len: 0,
            forks: 0,
            switches: 0,
            commits: 0,
            cow_faults: 0,
            freed_frames: 0,
        }
    }
}

// The fork state is only touched under FORK; raw leaf pointers are stable
// kernel/HHDM addresses for the record window's page tables.
unsafe impl Send for ForkState {}

static FORK: Mutex<ForkState> = Mutex::new(ForkState::empty());
static FORK_ENABLED: AtomicBool = AtomicBool::new(false);
static FORK_OWNER: AtomicU32 = AtomicU32::new(0);
/// The protection view the active fork world runs in; 0 means no world view.
/// Kept separate from the FORK lock because dispatch can query it from an IRQ
/// while the lock is held.
static FORK_VIEW: AtomicU32 = AtomicU32::new(0);

/// The active world's view for `pd`, without taking FORK. `program_tenancy::
/// before_dispatch` calls this before choosing the ordinary row view.
pub fn active_view(pd: u32) -> Option<usize> {
    if !FORK_ENABLED.load(Ordering::Acquire) {
        return None;
    }
    let view = FORK_VIEW.load(Ordering::Acquire) as usize;
    if view == 0 || FORK_OWNER.load(Ordering::Acquire) != pd {
        return None;
    }
    crate::views::WORLD_VIEWS.contains(&view).then_some(view)
}

fn hhdm_offset() -> u64 {
    crate::HHDM_REQUEST.response().expect("WORLD_HHDM").offset
}

/// The leaf PTE a snapshot leaves armed: present+writable becomes present only.
fn armed(orig: u64) -> u64 {
    if orig & (PRESENT | WRITE) == PRESENT | WRITE {
        orig & !WRITE
    } else {
        orig
    }
}

fn snapshot_has(leaf: &[u64; LEAF_ENTRIES], frame: u64) -> bool {
    leaf.iter()
        .any(|&p| p & PRESENT != 0 && p & FRAME_MASK == frame)
}

fn tracked_find(s: &WorldSnapshot, frame: u64) -> Option<usize> {
    s.tracked[..s.tracked_len]
        .iter()
        .position(|t| t.frame == frame)
}

fn tracked_add(s: &mut WorldSnapshot, frame: u64, refs: u32) -> bool {
    if let Some(i) = tracked_find(s, frame) {
        s.tracked[i].refs = s.tracked[i].refs.saturating_add(refs);
        return true;
    }
    if s.tracked_len == MAX_TRACKED {
        return false;
    }
    s.tracked[s.tracked_len] = Tracked { frame, refs };
    s.tracked_len += 1;
    true
}

/// Drop one reference. Returns the frame when it was the last one.
fn tracked_release(s: &mut WorldSnapshot, frame: u64) -> Option<u64> {
    let i = tracked_find(s, frame)?;
    let refs = s.tracked[i].refs.checked_sub(1)?;
    if refs != 0 {
        s.tracked[i].refs = refs;
        return None;
    }
    s.tracked_len -= 1;
    s.tracked[i] = s.tracked[s.tracked_len];
    Some(frame)
}

fn fw_tracked_find(s: &ForkState, frame: u64) -> Option<usize> {
    s.tracked[..s.tracked_len]
        .iter()
        .position(|t| t.frame == frame)
}

fn fw_tracked_add(s: &mut ForkState, frame: u64, refs: u32) -> bool {
    if let Some(i) = fw_tracked_find(s, frame) {
        s.tracked[i].refs = s.tracked[i].refs.saturating_add(refs);
        return true;
    }
    if s.tracked_len == MAX_TRACKED {
        return false;
    }
    s.tracked[s.tracked_len] = Tracked { frame, refs };
    s.tracked_len += 1;
    true
}

/// Drop one reference; returns the frame when it was the last one. Unlike L0,
/// the L1 ledger spans two worlds, so the last reference really can disappear.
fn fw_tracked_release(s: &mut ForkState, frame: u64) -> Option<u64> {
    let i = fw_tracked_find(s, frame)?;
    let refs = s.tracked[i].refs.checked_sub(1)?;
    if refs != 0 {
        s.tracked[i].refs = refs;
        return None;
    }
    s.tracked_len -= 1;
    s.tracked[i] = s.tracked[s.tracked_len];
    Some(frame)
}

fn fw_leaf_has(leaf: &[u64; LEAF_ENTRIES], frame: u64) -> bool {
    leaf.iter()
        .any(|&p| p & PRESENT != 0 && p & FRAME_MASK == frame)
}

fn fw_live_has(leaves: *const u64, frame: u64) -> bool {
    (0..LEAF_ENTRIES).any(|i| {
        let p = unsafe { core::ptr::read_volatile(leaves.add(i)) };
        p & PRESENT != 0 && p & FRAME_MASK == frame
    })
}

fn fw_arm_get(w: &ForkWorld, idx: usize) -> bool {
    w.armed[idx >> 6] & (1u64 << (idx & 63)) != 0
}

fn fw_arm_clear(w: &mut ForkWorld, idx: usize) {
    w.armed[idx >> 6] &= !(1u64 << (idx & 63));
}

/// Capture the syscall-entry user frame and TaskContext into one L1 world.
/// This is the same 21-qword switch frame L0 stores; rax is left as 0 and the
/// caller writes the world's entry/return tag when it first makes the frame.
unsafe fn capture_fork_context(
    regs: &SyscallRegs,
    task: *mut Task,
    ksp_base: u64,
    w: &mut ForkWorld,
) {
    let base = regs as *const SyscallRegs as u64 + 72;
    let r = |i: u64| core::ptr::read_volatile((base + i * 8) as *const u64);
    let (r15, r14, r13, r12) = (r(0), r(1), r(2), r(3));
    let (rbx, rbp, pkru) = (r(4), r(5), r(6));
    let (r9, r8, r10, rdx, rsi, rdi) = (r(7), r(8), r(9), r(10), r(11), r(12));
    let (rip, rflags, rsp) = (r(14), r(15), r(16));

    let f = &mut w.frame;
    f[0] = 0;
    f[1] = rbx;
    f[2] = rip;
    f[3] = rdx;
    f[4] = rbp;
    f[5] = rsi;
    f[6] = rdi;
    f[7] = r8;
    f[8] = r9;
    f[9] = r10;
    f[10] = rflags;
    f[11] = r12;
    f[12] = r13;
    f[13] = r14;
    f[14] = r15;
    f[15] = 0;
    f[16] = rip;
    f[17] = 0x2b;
    f[18] = rflags;
    f[19] = rsp;
    f[20] = 0x23;

    core::ptr::copy_nonoverlapping(
        &(*task).context as *const TaskContext as *const u64,
        w.ctx.as_mut_ptr(),
        27,
    );
    let c = &mut *(w.ctx.as_mut_ptr() as *mut TaskContext);
    c.r15 = r15;
    c.r14 = r14;
    c.r13 = r13;
    c.r12 = r12;
    c.r11 = rflags;
    c.r10 = r10;
    c.r9 = r9;
    c.r8 = r8;
    c.rdi = rdi;
    c.rsi = rsi;
    c.rbp = rbp;
    c.rdx = rdx;
    c.rcx = rip;
    c.rbx = rbx;
    c.rax = 0;
    c.dummy_error_code = 0;
    c.pkru = pkru;
    c.rip = rip;
    c.cs = 0x2b;
    c.rflags = rflags;
    c.rsp = rsp;
    c.ss = 0x23;
    c.kstack_top = ksp_base;
}

/// Read the syscall-entry frame's user registers. `regs_ptr + 72` is the original
/// rbp slot: the same layout `scheduler::yield_and_switch` saves from (push order:
/// r15..rbp, PKRU, r9..rax, RIP, RFLAGS; then user RSP).
unsafe fn capture_context(
    s: &mut WorldSnapshot,
    regs: &SyscallRegs,
    task: *mut Task,
    ksp_base: u64,
) {
    let base = regs as *const SyscallRegs as u64 + 72;
    let w = |i: u64| core::ptr::read_volatile((base + i * 8) as *const u64);
    let (r15, r14, r13, r12) = (w(0), w(1), w(2), w(3));
    let (rbx, rbp, pkru) = (w(4), w(5), w(6));
    let (r9, r8, r10, rdx, rsi, rdi) = (w(7), w(8), w(9), w(10), w(11), w(12));
    let (rip, rflags, rsp) = (w(14), w(15), w(16));

    let f = &mut s.frame;
    f[0] = 0; // rax when a RESTORE resumes this frame; each restore writes its tag here
    f[1] = rbx;
    f[2] = rip; // rcx slot (SYSCALL clobbered rcx with the return RIP)
    f[3] = rdx;
    f[4] = rbp;
    f[5] = rsi;
    f[6] = rdi;
    f[7] = r8;
    f[8] = r9;
    f[9] = r10;
    f[10] = rflags; // r11 slot
    f[11] = r12;
    f[12] = r13;
    f[13] = r14;
    f[14] = r15;
    f[15] = 0; // dummy error code
    f[16] = rip;
    f[17] = 0x2b; // user CS
    f[18] = rflags;
    f[19] = rsp;
    f[20] = 0x23; // user SS

    // The whole TaskContext (0xD8 bytes) is part of the snapshot. Fill it from the
    // live one for pd_ptr/pd_id/fs_base/gate_aux, and from the entry frame for the
    // registers and return state (exactly what yield_and_switch records).
    core::ptr::copy_nonoverlapping(
        &(*task).context as *const TaskContext as *const u64,
        s.ctx.as_mut_ptr(),
        27,
    );
    let c = &mut *(s.ctx.as_mut_ptr() as *mut TaskContext);
    c.r15 = r15;
    c.r14 = r14;
    c.r13 = r13;
    c.r12 = r12;
    c.r11 = rflags;
    c.r10 = r10;
    c.r9 = r9;
    c.r8 = r8;
    c.rdi = rdi;
    c.rsi = rsi;
    c.rbp = rbp;
    c.rdx = rdx;
    c.rcx = rip;
    c.rbx = rbx;
    c.rax = 0;
    c.dummy_error_code = 0;
    c.pkru = pkru;
    c.rip = rip;
    c.cs = 0x2b;
    c.rflags = rflags;
    c.rsp = rsp;
    c.ss = 0x23;
    c.kstack_top = ksp_base;
}

#[inline(never)]
unsafe fn snapshot(regs: &mut SyscallRegs) -> u64 {
    let pd = crate::core_local::CoreLocal::get().current_pd();
    if !crate::program_records::is_record(pd as u64) {
        return ERR_DENIED;
    }
    if FORK_ENABLED.load(Ordering::Acquire) {
        return ERR_BUSY;
    }
    if !crate::program_records::world_tenant(pd as u64) {
        return ERR_STATE;
    }
    let Some((leaf_va, leaves)) = crate::program_records::world_window(pd as u64) else {
        return ERR_STATE;
    };
    let core = crate::core_local::CoreLocal::get().core_id as usize;
    let task = crate::scheduler::SCHEDULERS[core]
        .current_task
        .load(Ordering::Acquire);
    if task.is_null() {
        return ERR_STATE;
    }

    let mut s = STATE.lock();
    if s.active {
        return ERR_BUSY;
    }

    let mut present = 0usize;
    let mut armed_count = 0usize;
    for i in 0..LEAF_ENTRIES {
        let v = core::ptr::read_volatile(leaves.add(i));
        if v & PRESENT == 0 {
            continue;
        }
        if v & USER == 0 {
            return ERR_STATE;
        }
        present += 1;
        if v & WRITE != 0 {
            armed_count += 1;
        }
    }
    if present == 0 || present > MAX_TRACKED / 2 {
        return ERR_STATE;
    }

    // Build the ledger first, unchanged if anything below cannot proceed. Frames
    // in one record window are distinct; a duplicate would break this 1:1 pin.
    s.tracked_len = 0;
    for i in 0..LEAF_ENTRIES {
        let v = core::ptr::read_volatile(leaves.add(i));
        if v & PRESENT == 0 {
            continue;
        }
        let frame = v & FRAME_MASK;
        if tracked_find(&s, frame).is_some() {
            s.tracked_len = 0;
            return ERR_STATE;
        }
        let at = s.tracked_len;
        s.tracked[at] = Tracked { frame, refs: 2 }; // live leaf + snapshot leaf
        s.tracked_len = at + 1;
    }

    core::ptr::copy_nonoverlapping(leaves as *const u64, s.leaf.as_mut_ptr(), LEAF_ENTRIES);
    s.owner_pd = pd;
    s.owner_task = (*task).id;
    s.leaf_va = leaf_va;
    let ksp_base = (*task).kstack_top.wrapping_sub(168);
    s.ksp_base = ksp_base;
    capture_context(&mut s, regs, task, ksp_base);
    crate::fpu::save(&mut s.fpu);

    // Arm every originally-writable leaf: clear W only. The canonical leaf table is
    // this record's own (reserve_table), so no view/twin-view machinery is involved.
    for i in 0..LEAF_ENTRIES {
        let orig = s.leaf[i];
        if orig & (PRESENT | WRITE) == PRESENT | WRITE {
            core::ptr::write_volatile(leaves.add(i), orig & !WRITE);
        }
    }
    if armed_count != 0 {
        let base = leaf_va;
        let leaf = &s.leaf;
        crate::smp::tlb::flush_pages(
            armed_count,
            (0..LEAF_ENTRIES)
                .filter(|&i| leaf[i] & (PRESENT | WRITE) == PRESENT | WRITE)
                .map(move |i| base + i as u64 * PAGE),
        );
    }

    s.active = true;
    s.snapshots += 1;
    ENABLED.store(true, Ordering::Release);
    OWNER.store(pd, Ordering::Release);
    crate::serial_println!(
        "[worldsnapshot.snapshot] pd={} task={} leaf={:#x} present={} armed={} tracked={} snapshot_total={}",
        pd, (*task).id, leaf_va, present, armed_count, s.tracked_len, s.snapshots);
    0
}

/// A present+write user fault on an armed snapshot page: give the branch its own
/// 4 KiB frame and update only this record's leaf. True means "retry the access".
pub fn handle_cow(pd: u32, addr: u64, error: u64) -> bool {
    if FORK_ENABLED.load(Ordering::Acquire) {
        if FORK_OWNER.load(Ordering::Acquire) != pd {
            return false;
        }
        return handle_fork_cow(pd, addr, error);
    }
    if error != PRESENT | WRITE | USER {
        return false;
    }
    if !ENABLED.load(Ordering::Acquire) || OWNER.load(Ordering::Acquire) != pd {
        return false;
    }
    let mut s = STATE.lock();
    if !s.active || s.owner_pd != pd {
        return false;
    }
    if addr < s.leaf_va || addr >= s.leaf_va + SPAN_BYTES {
        return false;
    }
    let idx = ((addr - s.leaf_va) / PAGE) as usize;
    if idx >= LEAF_ENTRIES {
        return false;
    }
    let orig = s.leaf[idx];
    // Only a page that was writable before the snapshot is COW. A write to code or
    // read-only data stays a real protection fault and ends the record as before.
    if orig & (PRESENT | WRITE) != PRESENT | WRITE {
        return false;
    }
    let Some((_, leaves)) = crate::program_records::world_window(pd as u64) else {
        return false;
    };
    let live = unsafe { core::ptr::read_volatile(leaves.add(idx)) };
    // The processor may have set Accessed (and, before arming, Dirty) in this entry.
    // Everything except those two bits must be our armed PTE.
    if live & !CPU_OWNED != armed(orig) & !CPU_OWNED {
        return false;
    } // not our armed PTE (stale or not a snapshot page)
    let Some(new_frame) = crate::program_frames::take() else {
        return false;
    };
    let old_frame = orig & FRAME_MASK;
    crate::boot_memory::copy_frame(old_frame, new_frame);
    if !tracked_add(&mut s, new_frame, 1) {
        crate::program_frames::give(new_frame);
        return false;
    }
    let new_pte = (orig & !FRAME_MASK) | new_frame | WRITE;
    unsafe {
        core::ptr::write_volatile(leaves.add(idx), new_pte);
    }
    // The snapshot's reference keeps the old frame. (It stays >= 1 by construction.)
    let _ = tracked_release(&mut s, old_frame);
    crate::smp::tlb::flush(addr);
    s.cow_faults += 1;
    if s.cow_faults <= 16 || s.cow_faults.is_power_of_two() {
        crate::serial_println!(
            "[worldsnapshot.cow] pd={} idx={} old={:#x} new={:#x} faults={} copied=4096",
            pd,
            idx,
            old_frame,
            new_frame,
            s.cow_faults
        );
    }
    true
}

/// L1 COW: only the running world's leaf changes. The other world's leaf still
/// names the old frame, so the ledger's reference count decides whether the old
/// frame is returned (it is not when the other world still holds it).
fn handle_fork_cow(pd: u32, addr: u64, error: u64) -> bool {
    if error != PRESENT | WRITE | USER {
        return false;
    }
    let mut s = FORK.lock();
    if !s.active || s.owner_pd != pd || s.current >= WORLDS {
        return false;
    }
    let leaf_va = s.leaf_va;
    if addr < leaf_va || addr >= leaf_va + SPAN_BYTES {
        return false;
    }
    let idx = ((addr - leaf_va) / PAGE) as usize;
    if idx >= LEAF_ENTRIES || !fw_arm_get(&s.worlds[s.current], idx) {
        return false;
    }
    let Some((_, leaves)) = crate::program_records::world_window(pd as u64) else {
        return false;
    };
    let live = unsafe { core::ptr::read_volatile(leaves.add(idx)) };
    if live & PRESENT == 0 || live & WRITE != 0 {
        return false; // faulting on a page that is not one of our armed read-only pages
    }
    let old_frame = live & FRAME_MASK;
    let Some(new_frame) = crate::program_frames::take() else {
        return false;
    };
    crate::boot_memory::copy_frame(old_frame, new_frame);
    if !fw_tracked_add(&mut s, new_frame, 1) {
        crate::program_frames::give(new_frame);
        return false;
    }
    let new_pte = (live & !FRAME_MASK) | new_frame | WRITE;
    unsafe {
        core::ptr::write_volatile(leaves.add(idx), new_pte);
    }
    let cur = s.current;
    s.worlds[cur].leaf[idx] = new_pte;
    fw_arm_clear(&mut s.worlds[cur], idx);
    crate::smp::tlb::flush(addr);
    // The snapshot's old frame may have no other world left (both children wrote
    // this page). Only then is it truly unreachable and safe to return.
    if let Some(dead) = fw_tracked_release(&mut s, old_frame) {
        crate::program_frames::give(dead);
    }
    s.cow_faults += 1;
    if s.cow_faults <= 16 || s.cow_faults.is_power_of_two() {
        crate::serial_println!(
            "[worldsnapshot.cow] pd={} world={} idx={} old={:#x} new={:#x} faults={} copied=4096",
            pd,
            s.current,
            idx,
            old_frame,
            new_frame,
            s.cow_faults
        );
    }
    true
}

/// Reinstall the snapshot leaf (read-only armed) after a RESTORE. Called with the
/// lock held. All old leaves are gone before old branch-only frames are returned.
fn restore_leaf(s: &mut WorldSnapshot, leaves: *mut u64) {
    for i in 0..LEAF_ENTRIES {
        unsafe {
            core::ptr::write_volatile(leaves.add(i), armed(s.leaf[i]));
        }
    }
    // Every PTE in the window changed (or may have): one full flush is the safe,
    // tiny version; it also covers stale translations of replaced branch frames.
    crate::smp::tlb::flush_pages(usize::MAX, core::iter::empty());
    // Frames the branch allocated are not part of the snapshot leaf: they have no
    // reference left and can go back to the frame pool after the flush.
    for i in 0..s.tracked_len {
        let frame = s.tracked[i].frame;
        if !snapshot_has(&s.leaf, frame) {
            crate::program_frames::give(frame);
        }
    }
    // Rebuild exactly: every snapshot leaf frame has the snapshot reference plus
    // this live-leaf reference.
    s.tracked_len = 0;
    for i in 0..LEAF_ENTRIES {
        let orig = s.leaf[i];
        if orig & PRESENT != 0 {
            let _ = tracked_add(s, orig & FRAME_MASK, 2);
        }
    }
}

#[inline(never)]
unsafe fn restore(_regs: &mut SyscallRegs, tag: u64) -> u64 {
    if tag & ERR_BIT != 0 {
        return ERR_INVALID;
    }
    let pd = crate::core_local::CoreLocal::get().current_pd();
    if !crate::program_records::is_record(pd as u64) {
        return ERR_DENIED;
    }
    let core = crate::core_local::CoreLocal::get().core_id as usize;
    let task = crate::scheduler::SCHEDULERS[core]
        .current_task
        .load(Ordering::Acquire);
    if task.is_null() {
        return ERR_STATE;
    }
    let mut s = STATE.lock();
    if !s.active || s.owner_pd != pd || s.owner_task != (*task).id {
        return ERR_STATE;
    }
    let Some((leaf_va, leaves)) = crate::program_records::world_window(pd as u64) else {
        return ERR_STATE;
    };
    if leaf_va != s.leaf_va {
        return ERR_STATE;
    }

    restore_leaf(&mut s, leaves);

    let mut frame = s.frame;
    frame[0] = tag; // the restored syscall's return value
    let ksp_base = s.ksp_base;
    let mut ctx = s.ctx;
    // The saved context belongs to this same task; only kstack_top is ours.
    let c = &mut *(ctx.as_mut_ptr() as *mut TaskContext);
    c.kstack_top = ksp_base;
    core::ptr::copy_nonoverlapping(frame.as_ptr(), ksp_base as *mut u64, frame.len());
    core::ptr::copy_nonoverlapping(
        ctx.as_ptr(),
        &mut (*task).context as *mut TaskContext as *mut u64,
        27,
    );
    crate::gdt::update_tss_rsp0(x86_64::VirtAddr::new(ksp_base + 168));
    crate::fpu::restore(&s.fpu);
    s.restores += 1;
    crate::serial_println!(
        "[worldsnapshot.restore] pd={} task={} tag={} restores={} leaf={:#x}",
        pd,
        (*task).id,
        tag,
        s.restores,
        leaf_va
    );
    drop(s);
    // Same path a switch takes into this task, but we already built its frame:
    // finish_switch sees no outgoing task and the current FPU owner, then switch_to
    // loads FS base/gate aux/PKRU, pops all 15 GPRs and iretq-returns to user mode.
    crate::scheduler::Scheduler::switch_to(core::ptr::null_mut(), &(*task).context);
    // switch_to never returns: the old kernel-stack frames above are abandoned.
    // (The compiler still needs a value; this is unreachable.)
    #[allow(unreachable_code)]
    {
        ERR_STATE
    }
}

#[inline(never)]
unsafe fn drop_snapshot(regs: &mut SyscallRegs) -> u64 {
    let _ = regs;
    let pd = crate::core_local::CoreLocal::get().current_pd();
    if !crate::program_records::is_record(pd as u64) {
        return ERR_DENIED;
    }
    let core = crate::core_local::CoreLocal::get().core_id as usize;
    let task = crate::scheduler::SCHEDULERS[core]
        .current_task
        .load(Ordering::Acquire);
    if task.is_null() {
        return ERR_STATE;
    }
    let mut s = STATE.lock();
    if !s.active || s.owner_pd != pd || s.owner_task != (*task).id {
        return ERR_STATE;
    }
    let Some((leaf_va, leaves)) = crate::program_records::world_window(pd as u64) else {
        return ERR_STATE;
    };
    if leaf_va != s.leaf_va {
        return ERR_STATE;
    }

    // Commit the live branch. Pages never copied still point at the snapshot's
    // frame with W clear: put their original W back. Pages that were COW-copied are
    // already writable and stay as the branch left them.
    for i in 0..LEAF_ENTRIES {
        let live = core::ptr::read_volatile(leaves.add(i));
        if live & !CPU_OWNED == armed(s.leaf[i]) & !CPU_OWNED {
            core::ptr::write_volatile(leaves.add(i), s.leaf[i]);
        }
    }
    crate::smp::tlb::flush_pages(usize::MAX, core::iter::empty());
    // Any frame of the snapshot no branch leaf uses any more is snapshot-only now.
    for i in 0..LEAF_ENTRIES {
        let orig = s.leaf[i];
        if orig & PRESENT == 0 {
            continue;
        }
        let frame = orig & FRAME_MASK;
        let mut live = false;
        for j in 0..LEAF_ENTRIES {
            if core::ptr::read_volatile(leaves.add(j)) & FRAME_MASK == frame {
                live = true;
                break;
            }
        }
        if !live {
            crate::program_frames::give(frame);
        }
    }
    s.tracked_len = 0;
    s.active = false;
    s.commits += 1;
    ENABLED.store(false, Ordering::Release);
    OWNER.store(0, Ordering::Release);
    crate::serial_println!(
        "[worldsnapshot.drop] pd={} commits={} snapshots={} restores={} cow_faults={} cow_bytes={}",
        pd,
        s.commits,
        s.snapshots,
        s.restores,
        s.cow_faults,
        s.cow_faults * PAGE
    );
    0
}

/// A record's pages are being returned (`program_records::free_pages`). Drop any
/// active snapshot of it first: snapshot-only frames go back now; frames the live
/// leaf still names are left for free_pages, which is about to return every one.
pub fn record_releasing(pd: u32, leaves: *mut u64) {
    if FORK_ENABLED.load(Ordering::Acquire) {
        let mut s = FORK.lock();
        if !s.active || s.owner_pd != pd {
            return;
        }
        let cur = s.current;
        let leaf_va = s.leaf_va;
        let orig_leaves = s.orig_leaves;
        let shadow_frame = s.shadow_frame;
        if cur == 1 {
            unsafe { core::ptr::copy_nonoverlapping(leaves as *const u64, orig_leaves, LEAF_ENTRIES) };
        }
        let orig_frame = orig_leaves as u64 - hhdm_offset();
        let _ = crate::views::point_world_leaf(crate::views::WORLD_VIEWS[0], leaf_va, orig_frame);
        let _ = crate::views::point_world_leaf(crate::views::WORLD_VIEWS[1], leaf_va, orig_frame);
        let old_len = s.tracked_len;
        for i in 0..old_len {
            let frame = s.tracked[i].frame;
            if !fw_live_has(leaves, frame) {
                crate::program_frames::give(frame);
            }
        }
        s.tracked_len = 0;
        s.active = false;
        for w in s.worlds.iter_mut() {
            w.valid = false;
        }
        x86_64::instructions::interrupts::without_interrupts(|| {
            assert!(crate::program_records::world_set_leaf(pd as u64, orig_leaves).is_some(), "WORLDS_RELEASE_LEAF");
            FORK_VIEW.store(0, Ordering::Release);
        });
        s.shadow_frame = 0;
        s.shadow_leaves = core::ptr::null_mut();
        s.orig_leaves = core::ptr::null_mut();
        FORK_ENABLED.store(false, Ordering::Release);
        FORK_OWNER.store(0, Ordering::Release);
        crate::serial_println!(
            "[worldsnapshot.release] pd={} world={} shadow_freed=1 lent={}",
            pd,
            cur,
            crate::program_frames::lent()
        );
        drop(s);
        crate::smp::tlb::flush_pages(usize::MAX, core::iter::empty());
        crate::memory::allocator::GLOBAL_ALLOCATOR.free(shadow_frame, 0);
        return;
    }
    if !ENABLED.load(Ordering::Acquire) {
        return;
    }
    let mut s = STATE.lock();
    if !s.active || s.owner_pd != pd {
        return;
    }
    for i in 0..LEAF_ENTRIES {
        let orig = s.leaf[i];
        if orig & PRESENT == 0 {
            continue;
        }
        let frame = orig & FRAME_MASK;
        let mut live = false;
        for j in 0..LEAF_ENTRIES {
            if unsafe { core::ptr::read_volatile(leaves.add(j)) } & FRAME_MASK == frame {
                live = true;
                break;
            }
        }
        if !live {
            crate::program_frames::give(frame);
        }
    }
    s.tracked_len = 0;
    s.active = false;
    ENABLED.store(false, Ordering::Release);
    OWNER.store(0, Ordering::Release);
}

/// L1 fork: snapshot the current Program record world twice. World 0 is the
/// caller and returns 0 now; world 1 is suspended at the same instruction and
/// will return 1 the first time it is switched to. Both have a private leaf
/// image over the same 2 MiB window, with all originally-writable pages armed
/// read-only. The shared frame ledger counts both leaves (refs = 2).
#[inline(never)]
unsafe fn fork_worlds(regs: &mut SyscallRegs) -> u64 {
    let pd = crate::core_local::CoreLocal::get().current_pd();
    if !crate::program_records::is_record(pd as u64) {
        return ERR_DENIED;
    }
    if !crate::program_records::world_tenant(pd as u64) {
        return ERR_STATE;
    }
    if ENABLED.load(Ordering::Acquire) || FORK_ENABLED.load(Ordering::Acquire) {
        return ERR_BUSY;
    }
    let Some((leaf_va, leaves)) = crate::program_records::world_window(pd as u64) else {
        return ERR_STATE;
    };
    let core = crate::core_local::CoreLocal::get().core_id as usize;
    let task = crate::scheduler::SCHEDULERS[core]
        .current_task
        .load(Ordering::Acquire);
    if task.is_null() {
        return ERR_STATE;
    }

    let mut s = FORK.lock();
    if s.active {
        return ERR_BUSY;
    }
    // In-place reset. Assigning `ForkWorld::empty()` made two ~7.2 KiB
    // temporaries and overflowed the 16 KiB record kernel stack on entry.
    s.worlds[0].valid = false;
    s.worlds[1].valid = false;
    s.worlds[0].armed = [0; ARM_WORDS];
    s.worlds[1].armed = [0; ARM_WORDS];
    s.tracked_len = 0;
    let mut present = 0usize;
    for i in 0..LEAF_ENTRIES {
        let v = core::ptr::read_volatile(leaves.add(i));
        if v & PRESENT == 0 {
            continue;
        }
        if v & USER == 0 {
            s.tracked_len = 0;
            return ERR_STATE;
        }
        let frame = v & FRAME_MASK;
        if fw_tracked_find(&s, frame).is_some() {
            s.tracked_len = 0;
            return ERR_STATE;
        }
        if s.tracked_len == MAX_TRACKED {
            s.tracked_len = 0;
            return ERR_STATE;
        }
        let at = s.tracked_len;
        s.tracked[at] = Tracked { frame, refs: 2 };
        s.tracked_len = at + 1;
        present += 1;
        if present > MAX_TRACKED / 2 {
            s.tracked_len = 0;
            return ERR_STATE;
        }
    }
    if present == 0 {
        s.tracked_len = 0;
        return ERR_STATE;
    }

    for i in 0..LEAF_ENTRIES {
        s.worlds[0].leaf[i] = core::ptr::read_volatile(leaves.add(i));
    }
    s.worlds[0].valid = true;
    s.worlds[1].valid = true;
    let mut armed_count = 0usize;
    // L2: both worlds get a real protection view. World 0 keeps the record's
    // original leaf; world 1 gets a private leaf copy (one page-table frame).
    // Set the view paths before arming so a failure changes nothing in the leaf.
    let hhdm = hhdm_offset();
    if leaf_va & (SPAN_BYTES - 1) != 0 {
        s.tracked_len = 0;
        return ERR_STATE;
    }
    let Some(shadow_frame) = crate::memory::allocator::GLOBAL_ALLOCATOR.alloc(0) else {
        s.tracked_len = 0;
        return ERR_NOMEM;
    };
    let shadow_leaves = (shadow_frame + hhdm) as *mut u64;
    let orig_frame = leaves as u64 - hhdm;
    let _ = crate::views::open(crate::views::WORLD_VIEWS[0], leaf_va);
    let _ = crate::views::open(crate::views::WORLD_VIEWS[1], leaf_va);
    if !crate::views::point_world_leaf(crate::views::WORLD_VIEWS[0], leaf_va, orig_frame)
        || !crate::views::point_world_leaf(crate::views::WORLD_VIEWS[1], leaf_va, shadow_frame)
    {
        crate::memory::allocator::GLOBAL_ALLOCATOR.free(shadow_frame, 0);
        s.tracked_len = 0;
        return ERR_STATE;
    }
    for i in 0..LEAF_ENTRIES {
        let v = s.worlds[0].leaf[i];
        if v & (PRESENT | WRITE) == PRESENT | WRITE {
            let a = v & !WRITE;
            s.worlds[0].leaf[i] = a;
            s.worlds[0].armed[i >> 6] |= 1u64 << (i & 63);
            armed_count += 1;
            core::ptr::write_volatile(leaves.add(i), a);
        }
    }
    let (w0, w1) = s.worlds.split_at_mut(1);
    w1[0].leaf.copy_from_slice(&w0[0].leaf);
    w1[0].armed = w0[0].armed;
    // Publish the armed leaf to world 1's private table. The two views now
    // point at distinct leaves and distinct roots, so a switch never copies a leaf.
    core::ptr::copy_nonoverlapping(leaves as *const u64, shadow_leaves, LEAF_ENTRIES);
    s.orig_leaves = leaves;
    s.shadow_leaves = shadow_leaves;
    s.shadow_frame = shadow_frame;

    let ksp_base = (*task).kstack_top.wrapping_sub(168);
    capture_fork_context(regs, task, ksp_base, &mut s.worlds[0]);
    s.worlds[1].frame = s.worlds[0].frame;
    s.worlds[1].ctx = s.worlds[0].ctx;
    // World 1 wakes at the same instruction, but as the child: rax = 1.
    s.worlds[1].frame[0] = 1;
    (*(s.worlds[1].ctx.as_mut_ptr() as *mut TaskContext)).rax = 1;
    crate::fpu::save(&mut s.worlds[0].fpu);
    s.worlds[1].fpu.0 = s.worlds[0].fpu.0;

    s.owner_pd = pd;
    s.owner_task = (*task).id;
    s.leaf_va = leaf_va;
    s.ksp_base = ksp_base;
    s.current = 0;
    s.forks += 1;
    s.switches = 0;
    s.cow_faults = 0;
    s.freed_frames = 0;
    s.active = true;
    FORK_ENABLED.store(true, Ordering::Release);
    FORK_OWNER.store(pd, Ordering::Release);
    crate::smp::tlb::flush_pages(usize::MAX, core::iter::empty());
    FORK_VIEW.store(crate::views::WORLD_VIEWS[0] as u32, Ordering::Release);
    crate::views::enter(crate::views::WORLD_VIEWS[0]);
    crate::serial_println!(
        "[worldsnapshot.view] pd={} world=0 view={} pcid={}",
        pd,
        crate::views::WORLD_VIEWS[0],
        crate::views::current_pcid()
    );
    crate::serial_println!(
        "[worldsnapshot.fork] pd={} task={} leaf={:#x} present={} armed={} worlds={} tracked={} forks={} lent={} view0={} view1={}",
        pd,
        (*task).id,
        leaf_va,
        present,
        armed_count,
        WORLDS,
        s.tracked_len,
        s.forks,
        crate::program_frames::lent(),
        crate::views::WORLD_VIEWS[0],
        crate::views::WORLD_VIEWS[1]
    );
    0
}

/// L1 cooperative switch: save the current world's leaf + context + FPU and
/// resume the target world's saved syscall boundary (rax = its saved value).
#[inline(never)]
unsafe fn switch_world(regs: &mut SyscallRegs, target: u64) -> u64 {
    let pd = crate::core_local::CoreLocal::get().current_pd();
    if !crate::program_records::is_record(pd as u64) {
        return ERR_DENIED;
    }
    if !crate::program_records::world_tenant(pd as u64) {
        return ERR_STATE;
    }
    if !FORK_ENABLED.load(Ordering::Acquire) || FORK_OWNER.load(Ordering::Acquire) != pd {
        return ERR_STATE;
    }
    let Some((leaf_va, leaves)) = crate::program_records::world_window(pd as u64) else {
        return ERR_STATE;
    };
    let core = crate::core_local::CoreLocal::get().core_id as usize;
    let task = crate::scheduler::SCHEDULERS[core]
        .current_task
        .load(Ordering::Acquire);
    if task.is_null() {
        return ERR_STATE;
    }
    let mut s = FORK.lock();
    if !s.active || s.owner_pd != pd || s.owner_task != (*task).id || leaf_va != s.leaf_va {
        return ERR_STATE;
    }
    if target as usize >= WORLDS || target as usize == s.current || !s.worlds[target as usize].valid {
        return ERR_INVALID;
    }
    let cur = s.current;
    let ksp_base = s.ksp_base;
    capture_fork_context(regs, task, ksp_base, &mut s.worlds[cur]);
    crate::fpu::save(&mut s.worlds[cur].fpu);
    core::ptr::copy_nonoverlapping(leaves as *const u64, s.worlds[cur].leaf.as_mut_ptr(), LEAF_ENTRIES);

    let tgt = target as usize;
    let tgt_leaves = if tgt == 0 { s.orig_leaves } else { s.shadow_leaves };
    // The switch is atomic with dispatch: publish the target view and leaf
    // together. `views::enter` is a CR3/PCID switch, not a leaf copy or flush.
    x86_64::instructions::interrupts::without_interrupts(|| {
        s.current = tgt;
        s.switches += 1;
        assert!(crate::program_records::world_set_leaf(pd as u64, tgt_leaves).is_some(), "WORLDS_LEAF");
        FORK_VIEW.store(crate::views::WORLD_VIEWS[tgt] as u32, Ordering::Release);
    });
    core::ptr::copy_nonoverlapping(s.worlds[tgt].frame.as_ptr(), ksp_base as *mut u64, 21);
    core::ptr::copy_nonoverlapping(
        s.worlds[tgt].ctx.as_ptr(),
        &mut (*task).context as *mut TaskContext as *mut u64,
        27,
    );
    crate::gdt::update_tss_rsp0(x86_64::VirtAddr::new(ksp_base + 168));
    crate::fpu::restore(&s.worlds[tgt].fpu);
    crate::serial_println!(
        "[worldsnapshot.switch] pd={} task={} from={} to={} switches={} leaf={:#x} view={}",
        pd,
        (*task).id,
        cur,
        tgt,
        s.switches,
        leaf_va,
        crate::views::WORLD_VIEWS[tgt]
    );
    drop(s);
    crate::views::enter(crate::views::WORLD_VIEWS[tgt]);
    crate::serial_println!(
        "[worldsnapshot.view] pd={} world={} view={} pcid={}",
        pd,
        tgt,
        crate::views::WORLD_VIEWS[tgt],
        crate::views::current_pcid()
    );
    crate::scheduler::Scheduler::switch_to(core::ptr::null_mut(), &(*task).context);
    #[allow(unreachable_code)]
    {
        ERR_STATE
    }
}

/// L1 commit: keep the current world's leaf as the record's live leaf, make
/// every still-armed page writable again, drop the other world, and return
/// every frame whose last world reference went away.
#[inline(never)]
unsafe fn drop_fork(_regs: &mut SyscallRegs) -> u64 {
    let pd = crate::core_local::CoreLocal::get().current_pd();
    if !crate::program_records::is_record(pd as u64) {
        return ERR_DENIED;
    }
    let Some((leaf_va, leaves)) = crate::program_records::world_window(pd as u64) else {
        return ERR_STATE;
    };
    let core = crate::core_local::CoreLocal::get().core_id as usize;
    let task = crate::scheduler::SCHEDULERS[core]
        .current_task
        .load(Ordering::Acquire);
    if task.is_null() {
        return ERR_STATE;
    }
    let mut s = FORK.lock();
    if !s.active || s.owner_pd != pd || s.owner_task != (*task).id {
        return ERR_STATE;
    }
    let cur = s.current;
    let orig_leaves = s.orig_leaves;
    let shadow_frame = s.shadow_frame;
    let mut armed = 0usize;
    for i in 0..LEAF_ENTRIES {
        if fw_arm_get(&s.worlds[cur], i) {
            let v = core::ptr::read_volatile(leaves.add(i));
            if v & PRESENT != 0 {
                core::ptr::write_volatile(leaves.add(i), v | WRITE);
            }
            armed += 1;
        }
    }
    // Commit whichever world won. World 1's shadow leaf becomes the record's
    // ordinary leaf (copy just its 512 PTEs, then drop the leaf-table frame).
    if cur == 1 {
        core::ptr::copy_nonoverlapping(leaves as *const u64, orig_leaves, LEAF_ENTRIES);
    }
    // Leave both reserved views pointing at the committed (original) leaf so
    // no root still names the shadow page-table frame we are about to free.
    let orig_frame = orig_leaves as u64 - hhdm_offset();
    let _ = crate::views::point_world_leaf(crate::views::WORLD_VIEWS[0], leaf_va, orig_frame);
    let _ = crate::views::point_world_leaf(crate::views::WORLD_VIEWS[1], leaf_va, orig_frame);
    s.worlds[cur].armed = [0; ARM_WORDS];
    crate::smp::tlb::flush_pages(usize::MAX, core::iter::empty());
    let old_len = s.tracked_len;
    let mut freed = 0u64;
    for i in 0..old_len {
        let frame = s.tracked[i].frame;
        if !fw_live_has(leaves, frame) {
            crate::program_frames::give(frame);
            freed += 1;
        }
    }
    s.tracked_len = 0;
    s.worlds[cur].valid = false;
    s.worlds[1 - cur].valid = false;
    s.active = false;
    s.commits += 1;
    s.freed_frames += freed;
    x86_64::instructions::interrupts::without_interrupts(|| {
        assert!(crate::program_records::world_set_leaf(pd as u64, orig_leaves).is_some(), "WORLDS_DROP_LEAF");
        FORK_VIEW.store(0, Ordering::Release);
    });
    FORK_ENABLED.store(false, Ordering::Release);
    FORK_OWNER.store(0, Ordering::Release);
    crate::serial_println!(
        "[worldsnapshot.drop] pd={} world={} commits={} forks={} switches={} cow_faults={} cow_bytes={} freed_frames={} armed_on_commit={} lent={} view=0",
        pd,
        cur,
        s.commits,
        s.forks,
        s.switches,
        s.cow_faults,
        s.cow_faults * PAGE,
        freed,
        armed,
        crate::program_frames::lent()
    );
    s.shadow_frame = 0;
    s.shadow_leaves = core::ptr::null_mut();
    s.orig_leaves = core::ptr::null_mut();
    drop(s);
    crate::views::enter(0);
    crate::serial_println!(
        "[worldsnapshot.view] pd={} world=commit view=0 pcid={}",
        pd,
        crate::views::current_pcid()
    );
    crate::memory::allocator::GLOBAL_ALLOCATOR.free(shadow_frame, 0);
    0
}

pub unsafe fn syscall(regs: &mut SyscallRegs) -> u64 {
    match regs.rdi {
        OP_SNAPSHOT => snapshot(regs),
        OP_RESTORE => restore(regs, regs.rsi),
        OP_DROP => {
            if FORK_ENABLED.load(Ordering::Acquire) {
                drop_fork(regs)
            } else {
                drop_snapshot(regs)
            }
        }
        OP_FORK => fork_worlds(regs),
        OP_SWITCH => switch_world(regs, regs.rsi),
        _ => ERR_INVALID,
    }
}
