// SPDX-License-Identifier: MIT
//! ports/mesa/winsys/sexos_nvk_platform.h on SexOS: the few system calls the
//! NVK GPU service client needs, over sex-pdx. Part of the runtime archive a
//! Mesa program links.
//!
//! Limit, to solve with the program runtime before windows (WSI): the GPU
//! service answers on the domain's one inbox. Calls here are serialized and
//! wait for the service's reply; messages from anyone else that arrive in
//! between are kept (up to KEPT) for the program's own loop, which takes them
//! with sexos_nvk_platform_take.
use core::ffi::c_void;
use core::sync::atomic::{AtomicBool, Ordering};
use sex_pdx::nvidia_gpu::{GPU_PD, SWEEP_SLOT};
use sex_pdx::PdxMessage;

const OK: u32 = 0;
const NO_ROUTE: u32 = 1;
const TIMEOUT: u32 = 2;
const KEPT: usize = 64;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Message {
    pub type_id: u64,
    pub caller_pd: u64,
    pub args: [u64; 3],
}

struct State {
    kept: [Message; KEPT],
    head: usize,
    count: usize,
}

static BUSY: AtomicBool = AtomicBool::new(false);
static mut STATE: State = State { kept: [Message { type_id: 0, caller_pd: 0, args: [0; 3] }; KEPT], head: 0, count: 0 };

struct Guard;

fn lock() -> Guard {
    while BUSY.compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed).is_err() {
        sex_pdx::sys_yield();
    }
    Guard
}

impl Drop for Guard {
    fn drop(&mut self) {
        BUSY.store(false, Ordering::Release);
    }
}

fn keep(m: &PdxMessage) {
    // SAFETY: only called with BUSY held.
    let s = unsafe { &mut *core::ptr::addr_of_mut!(STATE) };
    if s.count == KEPT {
        // Oldest goes: a program that never takes its messages loses them.
        s.head = (s.head + 1) % KEPT;
        s.count -= 1;
    }
    s.kept[(s.head + s.count) % KEPT] =
        Message { type_id: m.type_id, caller_pd: u64::from(m.caller_pd), args: [m.arg0, m.arg1, m.arg2] };
    s.count += 1;
}

/// # Safety
/// `reply` points to a writable word.
#[no_mangle]
pub unsafe extern "C" fn sexos_nvk_platform_call(
    opcode: u64, a0: u64, a1: u64, a2: u64, timeout_ms: u64, reply: *mut u64,
) -> u32 {
    let _guard = lock();
    let deadline = sex_pdx::get_ticks().saturating_add(timeout_ms);
    let mut cur = match sex_pdx::ipc_recv::pdx_call_recv(SWEEP_SLOT, opcode, a0, a1, a2) {
        Ok(m) => m,
        Err(_) => return NO_ROUTE,
    };
    loop {
        if let Some(m) = cur {
            if m.type_id == 1 && m.caller_pd == GPU_PD {
                reply.write(m.arg0);
                return OK;
            }
            keep(&m);
        }
        if sex_pdx::get_ticks() > deadline {
            return TIMEOUT;
        }
        cur = sex_pdx::pdx_try_listen_raw(0);
        if cur.is_none() {
            sex_pdx::sys_yield();
        }
    }
}

/// One message that arrived during a GPU service call, oldest first.
///
/// # Safety
/// `out` points to a writable Message.
#[no_mangle]
pub unsafe extern "C" fn sexos_nvk_platform_take(out: *mut Message) -> bool {
    let _guard = lock();
    let s = &mut *core::ptr::addr_of_mut!(STATE);
    if s.count == 0 {
        return false;
    }
    out.write(s.kept[s.head]);
    s.head = (s.head + 1) % KEPT;
    s.count -= 1;
    true
}

/// Offer heap pages to `lender` via `SYS_DMA` `OP_OFFER`.
/// Matches `sex_pdx::dma_lend::offer_to` register-for-register so `ports/mesa`
/// compiles cleanly on `master` before the GPU memory loan PR lands.
fn dma_offer_to(lender: u32, va: u64, bytes: u64, access: u64) -> Result<(), u64> {
    let status: u64;
    unsafe {
        core::arch::asm!(
            "syscall",
            inlateout("rax") sex_pdx::dma_lend::SYS_DMA => status,
            in("rdi") sex_pdx::dma_lend::OP_OFFER,
            inlateout("rsi") va => _,
            inlateout("rdx") bytes => _,
            inlateout("r10") u64::from(lender) => _,
            inlateout("r8") access => _,
            out("rcx") _,
            out("r11") _,
            options(nostack),
        );
    }
    if status != 0 { Err(status) } else { Ok(()) }
}

#[no_mangle]
pub extern "C" fn sexos_nvk_platform_offer(pages: *mut c_void, bytes: u64) -> u64 {
    let access = sex_pdx::dma_lend::DEVICE_READ | sex_pdx::dma_lend::DEVICE_WRITE;
    match dma_offer_to(GPU_PD, pages as u64, bytes, access) {
        Ok(()) => 0,
        Err(status) => status.max(1),
    }
}

#[no_mangle]
pub extern "C" fn sexos_nvk_platform_yield() {
    sex_pdx::sys_yield();
}

#[no_mangle]
pub extern "C" fn sexos_nvk_platform_now_ms() -> u64 {
    sex_pdx::get_ticks()
}
