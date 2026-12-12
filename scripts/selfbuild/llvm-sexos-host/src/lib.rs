// SPDX-License-Identifier: GPL-3.0-only
//! Host runtime glue for LLVM 22.1.8 tools (`clang`, `llvm-ar`) on `x86_64-sex-std.json`.
//!
//! `crates/sex-std` and `crates/sex-libc` already provide the C/POSIX guest layer inside
//! the program's own folder and authority grants. This wrapper crate supplies the small
//! remaining musl/Unix surface `libLLVMSupport` and `libc++` reference (`statvfs`, `wait4`,
//! `pipe`, `__cxa_thread_atexit`) without touching `crates/sex-libc` or `crates/sex-std`.
//! Signals, rlimits/rusage, uid/passwd, `uname`, `readv`/`writev` and link/chmod calls now
//! come from sex-libc (posix_ext, pthread_ext); `touch_all` keeps them linked.
#![allow(clippy::missing_safety_doc)]
#![allow(non_camel_case_types)]

pub use sex_libc;
pub use sex_std;

use std::ffi::{c_char, c_int, c_uint, c_ulong, c_void, CString};

/// Runs an LLVM tool `main(argc, argv)` with an explicit `argv[0]` tool name (since
/// `x86_64-sex-std` seeds `std::env::args()` element 0 as `"program"`, whereas `llvm-ar`
/// and `clang` inspect `argv[0]` to select driver mode).
pub fn run_llvm_tool(
    default_argv0: &str,
    entry: unsafe extern "C" fn(c_int, *mut *mut c_char) -> c_int,
) -> ! {
    #[cfg(target_os = "hermit")]
    {
        std::hint::black_box(unix_shims::touch_all());
        let mut raw_args: Vec<String> = std::env::args().collect();
        if raw_args.is_empty() {
            raw_args.push(default_argv0.to_string());
        } else {
            raw_args[0] = default_argv0.to_string();
        }
        let c_args: Vec<CString> = raw_args
            .into_iter()
            .map(|a| CString::new(a).unwrap_or_default())
            .collect();
        let mut argv: Vec<*mut c_char> = c_args.iter().map(|s| s.as_ptr() as *mut c_char).collect();
        argv.push(core::ptr::null_mut());
        // `sex_libc::posix::run` seeds `environ`, calls `sex_libc::cxx::run_constructors()`,
        // invokes `entry(argc, argv)`, and flushes/exits cleanly via `sex_libc::posix::exit`.
        sex_libc::posix::run(entry, &mut argv)
    }
    #[cfg(not(target_os = "hermit"))]
    {
        let _ = (default_argv0, entry);
        eprintln!("llvm-sexos-host is built for x86_64-sex-std.json");
        std::process::exit(1);
    }
}

#[cfg(target_os = "hermit")]
mod unix_shims {
    use super::*;

    const EINVAL: c_int = 22;
    const ENOSYS: c_int = 38;
    const ESRCH: c_int = 3;

    unsafe fn set_errno(e: c_int) {
        unsafe { *sex_libc::__errno_location() = e };
    }

    // ---- Signals (no-ops: SexOS programs have no Unix signals) ----------------------------

    #[no_mangle]
    pub unsafe extern "C" fn killpg(_pgrp: c_int, _sig: c_int) -> c_int {
        unsafe { set_errno(ESRCH) };
        -1
    }

    #[no_mangle]
    pub extern "C" fn getppid() -> c_int {
        1
    }

    #[no_mangle]
    pub extern "C" fn alarm(_seconds: c_uint) -> c_uint {
        0
    }

    // ---- Resource limits, usage, wait4, process metadata ---------------------------------

    #[repr(C)]
    pub struct rusage {
        ru_utime: [i64; 2],
        ru_stime: [i64; 2],
        rest: [i64; 14],
    }

    #[no_mangle]
    pub unsafe extern "C" fn wait4(
        pid: c_int,
        status: *mut c_int,
        options: c_int,
        usage: *mut rusage,
    ) -> c_int {
        if !usage.is_null() {
            unsafe {
                core::ptr::write_bytes(usage.cast::<u8>(), 0, core::mem::size_of::<rusage>())
            };
        }
        unsafe { sex_libc::posix_process::waitpid(pid, status, options) }
    }

    // ---- Filesystem & path helpers within the program's own folder -----------------------

    #[repr(C)]
    pub struct statvfs {
        f_bsize: c_ulong,
        f_frsize: c_ulong,
        f_blocks: u64,
        f_bfree: u64,
        f_bavail: u64,
        f_files: u64,
        f_ffree: u64,
        f_favail: u64,
        f_fsid: c_ulong,
        __f_unused: c_int,
        f_flag: c_ulong,
        f_namemax: c_ulong,
        __f_spare: [c_int; 6],
    }

    fn fill_statvfs(out: *mut statvfs) -> c_int {
        if out.is_null() {
            unsafe { set_errno(EINVAL) };
            return -1;
        }
        unsafe {
            *out = statvfs {
                f_bsize: 4096,
                f_frsize: 4096,
                f_blocks: 262_144,
                f_bfree: 196_608,
                f_bavail: 196_608,
                f_files: 65_536,
                f_ffree: 60_000,
                f_favail: 60_000,
                f_fsid: 1,
                __f_unused: 0,
                f_flag: 0,
                f_namemax: 255,
                __f_spare: [0; 6],
            };
        }
        0
    }

    #[no_mangle]
    pub unsafe extern "C" fn statvfs(_path: *const c_char, buf: *mut statvfs) -> c_int {
        fill_statvfs(buf)
    }

    #[no_mangle]
    pub unsafe extern "C" fn fstatvfs(_fd: c_int, buf: *mut statvfs) -> c_int {
        fill_statvfs(buf)
    }

    #[no_mangle]
    pub unsafe extern "C" fn posix_fallocate(fd: c_int, offset: i64, len: i64) -> c_int {
        if offset < 0 || len <= 0 {
            return EINVAL;
        }
        let end = offset.saturating_add(len);
        let mut st: sex_libc::posix::stat = unsafe { core::mem::zeroed() };
        if unsafe { sex_libc::posix::fstat(fd, &mut st) } != 0 {
            return unsafe { *sex_libc::__errno_location() };
        }
        if st.st_size < end && unsafe { sex_libc::posix::ftruncate(fd, end) } != 0 {
            return unsafe { *sex_libc::__errno_location() };
        }
        0
    }

    #[no_mangle]
    pub extern "C" fn lockf(_fd: c_int, _cmd: c_int, _len: i64) -> c_int {
        0
    }

    #[no_mangle]
    pub unsafe extern "C" fn pipe(_pipefd: *mut c_int) -> c_int {
        unsafe { set_errno(ENOSYS) };
        -1
    }

    #[no_mangle]
    pub unsafe extern "C" fn pipe2(_pipefd: *mut c_int, _flags: c_int) -> c_int {
        unsafe { set_errno(ENOSYS) };
        -1
    }

    // ---- String / error / dlopen / C++ thread-exit shims ---------------------------------

    // `strerror_r` (XSI), `dladdr` and the dl* loader come from sex-libc.

    #[no_mangle]
    pub unsafe extern "C" fn __xpg_strerror_r(
        errnum: c_int,
        buf: *mut c_char,
        buflen: usize,
    ) -> c_int {
        unsafe { sex_libc::string::strerror_r(errnum, buf, buflen) }
    }

    #[no_mangle]
    pub unsafe extern "C" fn __cxa_thread_atexit(
        _dtor: unsafe extern "C" fn(*mut c_void),
        _obj: *mut c_void,
        _dso_symbol: *mut c_void,
    ) -> c_int {
        0
    }

    #[no_mangle]
    pub unsafe extern "C" fn __cxa_thread_atexit_impl(
        _dtor: unsafe extern "C" fn(*mut c_void),
        _obj: *mut c_void,
        _dso_symbol: *mut c_void,
    ) -> c_int {
        0
    }

    #[inline(never)]
    pub fn touch_all() -> usize {
        (sex_libc::posix_ext::readv as *const () as usize)
            ^ (sex_libc::posix_ext::writev as *const () as usize)
            ^ (sex_libc::pthread_ext::sigaction as *const () as usize)
            ^ (sex_libc::pthread_ext::sigemptyset as *const () as usize)
            ^ (sex_libc::pthread_ext::sigfillset as *const () as usize)
            ^ (sex_libc::pthread_ext::sigaddset as *const () as usize)
            ^ (sex_libc::pthread_ext::sigdelset as *const () as usize)
            ^ (sex_libc::pthread_ext::sigismember as *const () as usize)
            ^ (sex_libc::pthread_ext::sigprocmask as *const () as usize)
            ^ (sex_libc::pthread_ext::pthread_sigmask as *const () as usize)
            ^ (sex_libc::pthread_ext::sigaltstack as *const () as usize)
            ^ (killpg as *const () as usize)
            ^ (alarm as *const () as usize)
            ^ (sex_libc::posix_ext::getrlimit as *const () as usize)
            ^ (sex_libc::posix_ext::setrlimit as *const () as usize)
            ^ (sex_libc::posix_ext::getrusage as *const () as usize)
            ^ (wait4 as *const () as usize)
            ^ (sex_libc::posix_ext::getpagesize as *const () as usize)
            ^ (sex_libc::posix_ext::getuid as *const () as usize)
            ^ (sex_libc::posix_ext::geteuid as *const () as usize)
            ^ (sex_libc::posix_ext::getgid as *const () as usize)
            ^ (sex_libc::posix_ext::getegid as *const () as usize)
            ^ (getppid as *const () as usize)
            ^ (sex_libc::posix_ext::getpgrp as *const () as usize)
            ^ (sex_libc::posix_ext::umask as *const () as usize)
            ^ (sex_libc::posix_ext::uname as *const () as usize)
            ^ (sex_libc::posix_ext::getpwuid as *const () as usize)
            ^ (sex_libc::posix_ext::getpwuid_r as *const () as usize)
            ^ (sex_libc::posix_ext::getpwnam as *const () as usize)
            ^ (sex_libc::posix_ext::getpwnam_r as *const () as usize)
            ^ (sex_libc::posix::realpath as *const () as usize)
            ^ (sex_libc::posix_ext::readlink as *const () as usize)
            ^ (sex_libc::posix_ext::symlink as *const () as usize)
            ^ (sex_libc::posix_ext::link as *const () as usize)
            ^ (sex_libc::posix_ext::chmod as *const () as usize)
            ^ (sex_libc::posix_ext::fchmod as *const () as usize)
            ^ (sex_libc::posix_ext::chown as *const () as usize)
            ^ (sex_libc::posix_ext::fchown as *const () as usize)
            ^ (sex_libc::posix::utimes as *const () as usize)
            ^ (sex_libc::posix::futimens as *const () as usize)
            ^ (sex_libc::posix::utimensat as *const () as usize)
            ^ (statvfs as *const () as usize)
            ^ (fstatvfs as *const () as usize)
            ^ (posix_fallocate as *const () as usize)
            ^ (sex_libc::posix::flock as *const () as usize)
            ^ (lockf as *const () as usize)
            ^ (pipe as *const () as usize)
            ^ (pipe2 as *const () as usize)
            ^ (sex_libc::string::strerror_r as *const () as usize)
            ^ (__xpg_strerror_r as *const () as usize)
            ^ (sex_libc::posix::dlopen as *const () as usize)
            ^ (sex_libc::posix::dlsym as *const () as usize)
            ^ (sex_libc::posix::dlclose as *const () as usize)
            ^ (sex_libc::posix::dlerror as *const () as usize)
            ^ (sex_libc::cxx::dladdr as *const () as usize)
            ^ (__cxa_thread_atexit as *const () as usize)
            ^ (__cxa_thread_atexit_impl as *const () as usize)
    }
}
