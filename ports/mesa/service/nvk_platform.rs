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

/// The service's answer to this program's one open call. Another task of the program (a
/// file being written, the window's events) may have been handed it: it leaves what is not
/// its own in the sex_app mailbox.
fn is_answer(m: &PdxMessage) -> bool {
    m.type_id == 1 && m.caller_pd == GPU_PD
}

/// # Safety
/// `reply` points to a writable word.
#[no_mangle]
pub unsafe extern "C" fn sexos_nvk_platform_call(
    opcode: u64, a0: u64, a1: u64, a2: u64, timeout_ms: u64, reply: *mut u64,
) -> u32 {
    let _guard = lock();
    let deadline = sex_pdx::get_ticks().saturating_add(timeout_ms);
    // Calls are serialized, so an answer that waits here now came too late for an older one.
    while sex_app::mailbox::take(is_answer).is_some() {}
    let mut cur = match sex_pdx::ipc_recv::pdx_call_recv(SWEEP_SLOT, opcode, a0, a1, a2) {
        Ok(m) => m,
        Err(_) => return NO_ROUTE,
    };
    loop {
        if let Some(m) = cur {
            if is_answer(&m) {
                reply.write(m.arg0);
                return OK;
            }
            keep(&m);
        }
        if sex_pdx::get_ticks() > deadline {
            sex_pdx::serial_record!("[nvk.call] no answer op={:#x} a0={:#x} after {} ms", opcode, a0, timeout_ms);
            return TIMEOUT;
        }
        cur = sex_app::mailbox::take(is_answer).or_else(|| sex_pdx::pdx_try_listen_raw(0));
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

/// This program's late-input page, or null on a system without one.
#[no_mangle]
pub extern "C" fn sexos_nvk_platform_late_page() -> *const c_void {
    sex_pdx::late_input::client().map_or(core::ptr::null(), |page| page.cast())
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

/// # Safety
/// `bgra` points to at least `w * h` readable `u32` pixels in `0xAARRGGBB`
/// (`VK_FORMAT_B8G8R8A8_UNORM` little-endian) order.
///
/// Uses mailbox cadence (`VK_PRESENT_MODE_MAILBOX_KHR` semantics): the GPU
/// renders unthrottled (360+ FPS) while `sexdisplay` receives the freshest
/// completed frame each time Display has taken the previous one, eliminating the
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
    // Mailbox: skip this frame only while Display has not yet taken the page
    // shown last (no fixed 16 ms pace, so frames follow the panel, and the one
    // shown is never older than the last Display took).
    if !win.ready() {
        return true;
    }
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

/// # Safety
/// Called from the presenting thread only, like the other window calls.
#[no_mangle]
pub unsafe extern "C" fn sexos_nvk_window_show_only(w: u32, h: u32) -> bool {
    let slot = &mut *core::ptr::addr_of_mut!(WINDOW);
    let Some(win) = slot.as_mut() else { return false };
    if w == 0 || h == 0 || (w as usize) * (h as usize) > win.room() { return false; }
    // Display already repaints on the present itself; this only tells it the
    // window has content. Never wait for it (no fixed pace either).
    if win.ready() { win.show_pixels(w as usize, h as usize); }
    // Display's answers to presents sent without waiting stay ours, not the window's.
    take_display_answers();
    while let Some(ev) = win.poll() {
        match ev {
            sex_app::Event::Close => return false,
            sex_app::Event::Key(k) if k.code == 0x1b => return false,
            _ => {}
        }
    }
    true
}

/// Display's swapchain answers: OK (0), COMPOSED ("SWCC" tag) or an error (bit 63).
const SWAPCHAIN_COMPOSED: u64 = 0x5357_4343_0000_0001;
/// How long a present waits for Display's answer before taking the copy path.
const DISPLAY_ANSWER_MS: u64 = 20;

fn is_display_answer(m: &sex_pdx::PdxMessage) -> bool {
    let v = m.arg0;
    m.type_id == 1 && m.caller_pd == sex_pdx::display_ready::DISPLAY_PD_ID
        && (v == 0 || v == SWAPCHAIN_COMPOSED || v >> 63 == 1)
}

/// Display's answers to presents sent without waiting: how many came, the newest.
static mut ANSWERS: (u32, u64) = (0, 0);

/// Moves waiting messages out of the inbox: Display's answers are counted,
/// everything else stays for the window's own loop.
fn take_display_answers() {
    while let Some(m) = sex_pdx::pdx_try_listen_raw(0) {
        if is_display_answer(&m) {
            unsafe { let a = &mut *core::ptr::addr_of_mut!(ANSWERS); a.0 = a.0.saturating_add(1); a.1 = m.arg0; }
        } else {
            sex_app::mailbox::put(m);
        }
    }
}

/// # Safety
/// `words` points to 3 readable `u64`s.
#[no_mangle]
pub unsafe extern "C" fn sexos_nvk_display_send(opcode: u64, words: *const u64) -> bool {
    if words.is_null() { return false; }
    let w = core::slice::from_raw_parts(words, 3);
    sex_pdx::pdx_call_checked(sex_pdx::SLOT_DISPLAY, opcode, w[0], w[1], w[2]).is_ok()
}

/// # Safety
/// `last` is null or points to a writable `u64`.
#[no_mangle]
pub unsafe extern "C" fn sexos_nvk_display_answers(last: *mut u64) -> u32 {
    take_display_answers();
    let a = core::mem::replace(&mut *core::ptr::addr_of_mut!(ANSWERS), (0, 0));
    if a.0 != 0 && !last.is_null() { last.write(a.1); }
    a.0
}

/// # Safety
/// `words` points to 3 readable `u64`s and `out_reply` to a writable `u64` (or null).
#[no_mangle]
pub unsafe extern "C" fn sexos_nvk_display_call(
    _user: *mut core::ffi::c_void,
    opcode: u64,
    words: *const u64,
    out_reply: *mut u64,
) -> bool {
    if words.is_null() {
        return false;
    }
    let w = core::slice::from_raw_parts(words, 3);
    if sex_pdx::pdx_call_checked(sex_pdx::SLOT_DISPLAY, opcode, w[0], w[1], w[2]).is_err() {
        return false;
    }
    let until = sex_pdx::get_ticks().saturating_add(DISPLAY_ANSWER_MS);
    loop {
        while let Some(m) = sex_pdx::pdx_try_listen_raw(0) {
            let v = m.arg0;
            if is_display_answer(&m) {
                if !out_reply.is_null() {
                    out_reply.write(v);
                }
                return true;
            }
            // Keys, resizes and other answers stay for the window's own loop.
            sex_app::mailbox::put(m);
        }
        if sex_pdx::get_ticks() >= until {
            return false;
        }
        sex_pdx::sys_yield();
    }
}

/// As `sexos_nvk_window_present_bgra` without its 16 ms pace: 1 shown, 0 Display is still
/// busy with the last picture (nothing copied), -1 the window is closed.
///
/// # Safety
/// `bgra` points to at least `w * h` readable pixels.
#[no_mangle]
pub unsafe extern "C" fn sexos_nvk_window_show_bgra(bgra: *const u32, w: u32, h: u32) -> i32 {
    let Some(win) = (*core::ptr::addr_of_mut!(WINDOW)).as_mut() else { return -1 };
    if bgra.is_null() || w == 0 || h == 0 {
        return -1;
    }
    while let Some(ev) = win.poll() {
        if matches!(ev, sex_app::Event::Close) {
            return -1;
        }
    }
    if !win.ready() {
        return 0;
    }
    let (w, h) = (w as usize, h as usize);
    let dst = win.frame(w, h);
    let n = dst.len();
    dst.copy_from_slice(core::slice::from_raw_parts(bgra, n));
    win.show_frame(w, h);
    1
}

/// True once Display draws the picture shown last.
#[no_mangle]
pub unsafe extern "C" fn sexos_nvk_window_shown() -> bool {
    (*core::ptr::addr_of!(WINDOW)).as_ref().is_some_and(|win| win.ready())
}

#[no_mangle]
pub unsafe extern "C" fn sexos_nvk_window_close() {
    let slot = &mut *core::ptr::addr_of_mut!(WINDOW);
    *slot = None;
}
