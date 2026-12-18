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
    // A program with a sex_app window reads its events from the sex_app
    // mailbox. Without this, every Shell event (close, keys, resize) that
    // arrives while a GPU call waits for its reply is lost to the window.
    sex_app::mailbox::put(*m);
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

// Minimal Silk Shell window bridge (Stage N4) backed by sex_app::Window.
static mut WINDOW: Option<sex_app::Window> = None;

/// # Safety
/// `title` is either null or a NUL-terminated UTF-8/ASCII string; `out_w` and
/// `out_h` are nullable pointers to writable `u32`s.
#[no_mangle]
pub unsafe extern "C" fn sexos_nvk_window_open(
    title: *const core::ffi::c_char,
    out_w: *mut u32,
    out_h: *mut u32,
) -> bool {
    let slot = &mut *core::ptr::addr_of_mut!(WINDOW);
    if slot.is_none() {
        let mut win = sex_app::Window::open();
        if !title.is_null() {
            let mut len = 0usize;
            while len < 64 && *title.add(len) != 0 {
                len += 1;
            }
            let bytes = core::slice::from_raw_parts(title as *const u8, len);
            win.title(bytes);
        }
        *slot = Some(win);
    }
    if let Some(win) = slot.as_ref() {
        let (w, h) = win.size();
        if !out_w.is_null() {
            out_w.write(w as u32);
        }
        if !out_h.is_null() {
            out_h.write(h as u32);
        }
        return true;
    }
    false
}

static mut LAST_PRESENT_MS: u64 = 0;

/// # Safety
/// `bgra` points to at least `w * h` readable `u32` pixels in `0xAARRGGBB`
/// (`VK_FORMAT_B8G8R8A8_UNORM` little-endian) order.
///
/// Uses mailbox cadence (`VK_PRESENT_MODE_MAILBOX_KHR` semantics): the GPU
/// renders unthrottled (360+ FPS) while `sexdisplay` receives the freshest
/// completed frame at panel cadence (~60 Hz, every 16 ms), eliminating the
/// synchronous compositor IPC stall between frames.
#[no_mangle]
pub unsafe extern "C" fn sexos_nvk_window_present_bgra(
    bgra: *const u32,
    w: u32,
    h: u32,
) -> bool {
    if bgra.is_null() || w == 0 || h == 0 {
        return false;
    }
    let slot = &mut *core::ptr::addr_of_mut!(WINDOW);
    let Some(win) = slot.as_mut() else { return false };
    let now = sex_pdx::get_ticks();
    let last = *core::ptr::addr_of!(LAST_PRESENT_MS);
    if last != 0 && now.wrapping_sub(last) < 16 {
        return true;
    }
    *core::ptr::addr_of_mut!(LAST_PRESENT_MS) = now;
    let count = (w as usize).saturating_mul(h as usize);
    let dst = win.pixels();
    let copy_n = count.min(dst.len());
    let src = core::slice::from_raw_parts(bgra, copy_n);
    dst[..copy_n].copy_from_slice(src);
    win.show_pixels(w as usize, h as usize);
    while let Some(ev) = win.poll() {
        match ev {
            sex_app::Event::Close => return false,
            sex_app::Event::Key(k) if k.code == 0x1b => return false,
            _ => {}
        }
    }
    true
}

#[no_mangle]
pub unsafe extern "C" fn sexos_nvk_window_close() {
    let slot = &mut *core::ptr::addr_of_mut!(WINDOW);
    *slot = None;
}

/// Call `sexdisplay` (PD 1) over `SLOT_DISPLAY` for `OP_SWAPCHAIN_*` WSI operations.
///
/// # Safety
/// `reply` points to a writable `u64` (or null if reply value is ignored).
#[no_mangle]
pub unsafe extern "C" fn sexos_nvk_display_call(
    opcode: u64,
    a0: u64,
    a1: u64,
    a2: u64,
    timeout_ms: u64,
    reply: *mut u64,
) -> u32 {
    let _guard = lock();
    let deadline = sex_pdx::get_ticks().saturating_add(timeout_ms);
    let mut cur = match sex_pdx::ipc_recv::pdx_call_recv(sex_pdx::SLOT_DISPLAY, opcode, a0, a1, a2) {
        Ok(m) => m,
        Err(_) => return NO_ROUTE,
    };
    loop {
        if let Some(m) = cur {
            if m.type_id == 1 && m.caller_pd == sex_pdx::nvidia_desktop_strip::DISPLAY_PD {
                if !reply.is_null() {
                    reply.write(m.arg0);
                }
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

/// Export the open `sex_app::Window`'s `surface_id`, dimensions, and mapped shared
/// `pixel_region` buffer (`DmaLend` zero-copy swapchain backing).
///
/// # Safety
/// Non-null output pointers must be writable.
#[no_mangle]
pub unsafe extern "C" fn sexos_nvk_window_surface_info(
    out_surface_id: *mut u32,
    out_w: *mut u32,
    out_h: *mut u32,
    out_pixels: *mut *mut u32,
    out_bytes: *mut u64,
) -> bool {
    let slot = &*core::ptr::addr_of!(WINDOW);
    let Some(win) = slot.as_ref() else {
        return false;
    };
    let (w, h) = win.size();
    let px = win.pixels();
    if !out_surface_id.is_null() {
        out_surface_id.write(win.surface() as u32);
    }
    if !out_w.is_null() {
        out_w.write(w as u32);
    }
    if !out_h.is_null() {
        out_h.write(h as u32);
    }
    if !out_pixels.is_null() {
        out_pixels.write(px.as_mut_ptr());
    }
    if !out_bytes.is_null() {
        out_bytes.write((px.len() * core::mem::size_of::<u32>()) as u64);
    }
    true
}

/// Poll pending `sex_app::Window` events; returns `false` if Close or Escape occurred.
#[no_mangle]
pub unsafe extern "C" fn sexos_nvk_window_poll() -> bool {
    let slot = &mut *core::ptr::addr_of_mut!(WINDOW);
    let Some(win) = slot.as_mut() else {
        return false;
    };
    while let Some(ev) = win.poll() {
        match ev {
            sex_app::Event::Close => return false,
            sex_app::Event::Key(k) if k.code == 0x1b => return false,
            _ => {}
        }
    }
    true
}
