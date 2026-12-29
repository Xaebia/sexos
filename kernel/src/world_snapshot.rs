// SPDX-License-Identifier: GPL-3.0-only
//! Two worlds for one program record (SYS_WORLD, `sex_pdx::world_snapshot`).
//!
//! A record owns its 2 MiB window, holds no routes and has one task, so its whole state is
//! its pages, its registers and its FPU. SNAPSHOT and FORK park a second world: a copy of
//! the leaf entries, the syscall's saved registers and the FPU. Written pages are copied on
//! first touch into frames from the record pool. RESTORE throws the live world away and
//! starts the parked one again, SWITCH trades the two, DROP keeps the live one.
//!
//! The registers are the ones `syscall_entry` pushed, so entering a world is writing them
//! back and returning from the syscall: no context switch, TSS or task state is touched.
//! One record at a time may have a second world. Records run on one core only, and the
//! record lock covers their pages.
use crate::{fpu::{self, FpuState}, interrupts::SyscallRegs, program_records as records};
use core::sync::atomic::{AtomicU32, Ordering};
use sex_kernel_rules::world_leaf::{arm, orphan, own, shared, COW, FRAME};
use sex_pdx::world_snapshot as w;
use spin::Mutex;

const PAGES: usize = 512;
/// What `syscall_entry` pushed: r15..rbp (6), pkru (1), in-place `SyscallRegs` (9), user RSP (1).
const SAVED: usize = 17;
/// `SyscallRegs.rax` slot inside `saved` (after r15..rbp and pkru).
const RAX: usize = 7;
struct Worlds {
    parked: [u64; PAGES],
    regs: [[u64; SAVED]; 2],
    fpu: [FpuState; 2],
    live: usize,
    forked: bool,
    copies: u64,
}
static WORLDS: Mutex<Worlds> = Mutex::new(Worlds {
    parked: [0; PAGES], regs: [[0; SAVED]; 2], fpu: [const { FpuState::INIT }; 2], live: 0, forked: false, copies: 0,
});
/// The record with a second world, 0 for none: all that other page faults read.
static OWNER: AtomicU32 = AtomicU32::new(0);

unsafe fn leaf(leaves: *mut u64, page: usize) -> u64 { leaves.add(page).read_volatile() }

/// A record's first write to a page since its fork: true means run the write again.
pub fn handle_cow(pd: u32, addr: u64, error: u64) -> bool {
    if error != 7 || OWNER.load(Ordering::Acquire) != pd { return false; }
    let _held = records::lock();
    let Some((base, leaves)) = records::world_window(pd as u64) else { return false };
    let page = (addr.wrapping_sub(base) >> 12) as usize;
    if page >= PAGES { return false; }
    let mut worlds = WORLDS.lock();
    let entry = unsafe { leaf(leaves, page) };
    if entry & COW == 0 { return false; }
    let mut frame = entry & FRAME;
    if shared(entry, worlds.parked[page]) {
        let Some(copy) = records::pool_take() else { return false };
        crate::boot_memory::copy_frame(frame, copy);
        frame = copy;
        worlds.copies += 1;
    }
    unsafe { leaves.add(page).write_volatile(own(entry, frame)); }
    crate::views::invalidate(addr & !0xFFF);
    true
}

/// Ends the parked world: frames only it names go back, and the live pages are writable
/// again. The caller holds the record lock.
pub fn release(pd: u32, leaves: *mut u64) {
    if OWNER.load(Ordering::Acquire) != pd { return; }
    let worlds = WORLDS.lock();
    for (page, &parked) in worlds.parked.iter().enumerate() {
        let entry = unsafe { leaf(leaves, page) };
        orphan(parked, entry).map(records::pool_give);
        unsafe { leaves.add(page).write_volatile(own(entry, entry)); }
    }
    crate::views::invalidate(u64::MAX);
    OWNER.store(0, Ordering::Release);
}

pub unsafe fn syscall(regs: &mut SyscallRegs) -> u64 {
    let pd = crate::core_local::CoreLocal::get().current_pd();
    let (op, arg) = (regs.rdi, regs.rsi);
    x86_64::instructions::interrupts::without_interrupts(|| {
        let _held = records::lock();
        let Some((_, leaves)) = records::world_window(pd as u64) else { return w::ERR_DENIED };
        let saved = core::slice::from_raw_parts_mut((regs as *mut SyscallRegs as *mut u64).sub(RAX), SAVED);
        let status = run(pd, leaves, saved, op, arg);
        let copies = WORLDS.lock().copies;
        crate::serial_println!("[world] pd={} op={} arg={} status={:#x} copies={} pool_free={}",
            pd, op, arg, status, copies, records::pool_free());
        status
    })
}

unsafe fn run(pd: u32, leaves: *mut u64, saved: &mut [u64], op: u64, arg: u64) -> u64 {
    let owner = OWNER.load(Ordering::Acquire);
    let mut guard = WORLDS.lock();
    let worlds = &mut *guard;
    let (live, other) = (worlds.live, 1 - worlds.live);
    match op {
        w::OP_SNAPSHOT | w::OP_FORK if owner != 0 => return w::ERR_BUSY,
        w::OP_SNAPSHOT | w::OP_FORK => {
            for (page, parked) in worlds.parked.iter_mut().enumerate() {
                *parked = arm(leaf(leaves, page));
                leaves.add(page).write_volatile(*parked);
            }
            worlds.regs[1].copy_from_slice(saved);
            worlds.regs[1][RAX] = 1; // what the parked world's own call returns
            fpu::save(&mut worlds.fpu[1]);
            (worlds.live, worlds.forked, worlds.copies) = (0, op == w::OP_FORK, 0);
            OWNER.store(pd, Ordering::Release);
        }
        _ if owner != pd => return w::ERR_STATE,
        w::OP_DROP => { drop(guard); release(pd, leaves); return 0; }
        w::OP_RESTORE if !worlds.forked && arg & w::ERR_BIT == 0 => {
            for (page, &parked) in worlds.parked.iter().enumerate() {
                orphan(leaf(leaves, page), parked).map(records::pool_give);
                leaves.add(page).write_volatile(parked);
            }
            saved.copy_from_slice(&worlds.regs[1]);
            saved[RAX] = arg;
            fpu::restore(&worlds.fpu[1]);
        }
        w::OP_SWITCH if worlds.forked && arg == other as u64 => {
            for (page, parked) in worlds.parked.iter_mut().enumerate() {
                let entry = leaf(leaves, page);
                leaves.add(page).write_volatile(*parked);
                *parked = entry;
            }
            worlds.regs[live].copy_from_slice(saved);
            worlds.regs[live][RAX] = 0;
            fpu::save(&mut worlds.fpu[live]);
            saved.copy_from_slice(&worlds.regs[other]);
            fpu::restore(&worlds.fpu[other]);
            worlds.live = other;
        }
        _ => return w::ERR_INVALID,
    }
    crate::views::invalidate(u64::MAX);
    if matches!(op, w::OP_RESTORE | w::OP_SWITCH) { saved[RAX] } else { 0 }
}
