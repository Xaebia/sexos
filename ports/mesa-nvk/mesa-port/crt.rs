// SPDX-License-Identifier: MIT
//! The SexOS std entry has already established TLS and the process environment.
//! LLD wraps its call to main so C constructors and libc exit hooks also run.
use core::ffi::{c_char, c_int, c_void, CStr};
use sex_pdx::app_lifecycle::{catalog, SELF_CATALOG_SLOT};
use sex_pdx::dma_lend::{offer_to, DEVICE_READ, DEVICE_WRITE};
use sex_pdx::ipc_recv::pdx_call_recv;
use sex_pdx::nvidia_gpu::{v3, GPU_PD, SWEEP_SLOT};
use sex_pdx::program_memory::{grow, MAX_PAGES_PER_CALL, PAGE};
use sex_std as _;

extern "C" {
    fn __real_main(argc: c_int, argv: *mut *mut c_char) -> c_int;
}

#[no_mangle]
pub unsafe extern "C" fn __wrap_main(argc: isize, argv: *const *const c_char) -> ! {
    // _start owns and leaks the null-terminated array. Give C a writable copy
    // of the pointers, just as a normal sex-libc program receives.
    let mut args: Vec<*mut c_char> = core::slice::from_raw_parts(argv, argc as usize)
        .iter().map(|&p| p.cast_mut()).collect();
    args.push(core::ptr::null_mut());
    sex_libc::posix::run(__real_main, &mut args)
}

#[no_mangle]
pub unsafe extern "C" fn sexos_nvk_probe_log(msg: *const c_char) {
    if msg.is_null() {
        return;
    }
    let bytes = CStr::from_ptr(msg).to_bytes();
    let text = core::str::from_utf8(bytes).unwrap_or("<non-utf8>");
    sex_pdx::serial_record!("[mesa.nvk.probe] {}", text);
}

#[no_mangle]
pub extern "C" fn sexos_nvk_probe_self_owner() -> u32 {
    catalog(SELF_CATALOG_SLOT).map(|i| i.target_pd).unwrap_or(0)
}

#[no_mangle]
pub extern "C" fn sexos_nvk_probe_gpu_slot() -> u64 {
    SWEEP_SLOT as u64
}

#[no_mangle]
pub extern "C" fn sexos_nvk_probe_v3_call(
    opcode: u64,
    arg0: u64,
    arg1: u64,
    arg2: u64,
) -> u64 {
    const TIMEOUT_MS: u64 = 3000;
    let deadline = sex_pdx::get_ticks().saturating_add(TIMEOUT_MS);
    let mut cur = match pdx_call_recv(SWEEP_SLOT, opcode, arg0, arg1, arg2) {
        Ok(m) => m,
        Err(_) => return v3::INVALID,
    };
    loop {
        if let Some(m) = cur {
            if m.type_id == 1 && m.caller_pd == GPU_PD {
                return m.arg0;
            }
        }
        if sex_pdx::get_ticks() > deadline {
            return v3::INVALID;
        }
        cur = sex_pdx::pdx_try_listen_raw(0);
        if cur.is_none() {
            sex_pdx::sys_yield();
        }
    }
}

#[no_mangle]
pub extern "C" fn sexos_nvk_probe_alloc_pages(pages: usize) -> *mut c_void {
    if pages == 0 || pages as u64 > MAX_PAGES_PER_CALL {
        return core::ptr::null_mut();
    }
    let pages_u64 = pages as u64;
    let bytes = match pages_u64.checked_mul(PAGE) {
        Some(b) => b,
        None => return core::ptr::null_mut(),
    };
    let mem = match grow(pages_u64) {
        Ok(m) if m.pages >= pages_u64 => m,
        _ => return core::ptr::null_mut(),
    };
    let base = mem.end() - bytes;
    // SAFETY: `base..base + bytes` are newly grown writable pages of this run.
    unsafe {
        core::ptr::write_bytes(base as *mut u8, 0, bytes as usize);
    }
    core::sync::atomic::fence(core::sync::atomic::Ordering::SeqCst);
    if let Err(status) = offer_to(GPU_PD, base, bytes, DEVICE_READ | DEVICE_WRITE) {
        sex_pdx::serial_record!(
            "[mesa.nvk.probe] offer_to failed base={:#x} pages={} status={:#x}",
            base,
            pages,
            status
        );
        return core::ptr::null_mut();
    }
    base as *mut c_void
}

#[no_mangle]
pub extern "C" fn sexos_nvk_probe_yield() {
    sex_pdx::sys_yield();
}

#[no_mangle]
pub extern "C" fn sexos_nvk_probe_ticks_ms() -> u64 {
    sex_pdx::get_ticks()
}

/// POSIX `stpcpy` needed by Mesa `libvtn.a` (`vtn_opencl.c`).
#[no_mangle]
pub unsafe extern "C" fn stpcpy(mut dst: *mut c_char, mut src: *const c_char) -> *mut c_char {
    loop {
        let ch = *src;
        *dst = ch;
        if ch == 0 {
            return dst;
        }
        dst = dst.add(1);
        src = src.add(1);
    }
}

/// POSIX `open_memstream` backed by a sink `sex-libc` `FILE *` so Mesa's
/// `u_memstream_open` / `NirInstrPrinter::new()` succeeds cleanly on SexOS.
#[no_mangle]
pub unsafe extern "C" fn open_memstream(
    bufp: *mut *mut c_char,
    sizep: *mut usize,
) -> *mut c_void {
    extern "C" {
        fn fdopen(fd: c_int, mode: *const c_char) -> *mut c_void;
        fn malloc(size: usize) -> *mut c_void;
    }
    if !bufp.is_null() {
        let empty = malloc(1) as *mut c_char;
        if !empty.is_null() {
            *empty = 0;
        }
        *bufp = empty;
    }
    if !sizep.is_null() {
        *sizep = 0;
    }
    fdopen(-1, b"w\0".as_ptr().cast())
}

/// Forward C `assert()` failures straight to the SexOS boot log before exiting.
#[no_mangle]
pub unsafe extern "C" fn __assert_fail(
    expr: *const c_char,
    file: *const c_char,
    line: c_int,
    func: *const c_char,
) -> ! {
    let s = |p: *const c_char| {
        if p.is_null() {
            "<null>"
        } else {
            CStr::from_ptr(p).to_str().unwrap_or("<utf8>")
        }
    };
    sex_pdx::serial_record!(
        "[mesa.nvk.probe] ASSERT {}:{} ({}): {}",
        s(file),
        line,
        s(func),
        s(expr)
    );
    sex_pdx::task_finish(134);
}
