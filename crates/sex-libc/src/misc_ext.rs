// SPDX-License-Identifier: GPL-3.0-only
//! `<strings.h>` leftovers, the rest of `<wctype.h>`, and C11 `<threads.h>` (a thin
//! layer over `pthread.rs`, as in musl).
use crate::pthread as p;
use crate::{c_char, c_int, c_long, c_void};

macro_rules! export {
    ($($item:item)*) => { $( #[cfg_attr(any(target_os = "none", target_os = "hermit"), no_mangle)] $item )* };
}

export! {
    pub unsafe extern "C" fn bzero(d: *mut c_void, n: usize) { unsafe { core::ptr::write_bytes(d as *mut u8, 0, n) } }
    pub unsafe extern "C" fn bcopy(s: *const c_void, d: *mut c_void, n: usize) { unsafe { core::ptr::copy(s as *const u8, d as *mut u8, n) } }
    pub extern "C" fn ffs(x: c_int) -> c_int { if x == 0 { 0 } else { x.trailing_zeros() as c_int + 1 } }
    pub extern "C" fn ffsl(x: c_long) -> c_int { if x == 0 { 0 } else { x.trailing_zeros() as c_int + 1 } }
    pub extern "C" fn ffsll(x: i64) -> c_int { if x == 0 { 0 } else { x.trailing_zeros() as c_int + 1 } }
    pub unsafe extern "C" fn index(s: *const c_char, c: c_int) -> *mut c_char { unsafe { crate::string::strchr(s, c) } }
    pub unsafe extern "C" fn rindex(s: *const c_char, c: c_int) -> *mut c_char { unsafe { crate::string::strrchr(s, c) } }
}

// ── <wctype.h>: Unicode classes from Rust's char tables ───────────────────────

fn wide(c: u32, test: fn(char) -> bool) -> c_int { char::from_u32(c).is_some_and(test) as c_int }

export! {
    pub extern "C" fn iswblank(c: u32) -> c_int { (c == 0x20 || c == 0x09 || char::from_u32(c).is_some_and(|ch| ch != '\u{a0}' && ch != '\u{2007}' && ch != '\u{202f}' && ch.is_whitespace() && !matches!(ch, '\n'..='\r' | '\u{85}' | '\u{2028}' | '\u{2029}'))) as c_int }
    pub extern "C" fn iswcntrl(c: u32) -> c_int { wide(c, char::is_control) }
    pub extern "C" fn iswdigit(c: u32) -> c_int { (b'0' as u32..=b'9' as u32).contains(&c) as c_int }
    pub extern "C" fn iswxdigit(c: u32) -> c_int { wide(c, |ch| ch.is_ascii_hexdigit()) }
    pub extern "C" fn iswprint(c: u32) -> c_int { wide(c, |ch| !ch.is_control() && !matches!(ch, '\u{2028}' | '\u{2029}' | '\u{fff9}'..='\u{fffb}')) }
    pub extern "C" fn iswgraph(c: u32) -> c_int { (iswprint(c) != 0 && !char::from_u32(c).is_some_and(char::is_whitespace)) as c_int }
    pub extern "C" fn towlower(c: u32) -> u32 { simple_case(c, true) }
    pub extern "C" fn towupper(c: u32) -> u32 { simple_case(c, false) }
}

/// One-to-one case mapping (C's towlower/towupper cannot grow a string).
fn simple_case(c: u32, lower: bool) -> u32 {
    let Some(ch) = char::from_u32(c) else { return c };
    let it: &mut dyn Iterator<Item = char> = if lower { &mut ch.to_lowercase() } else { &mut ch.to_uppercase() };
    match (it.next(), it.next()) {
        (Some(one), None) => one as u32,
        _ => c,
    }
}

const CLASSES: [&[u8]; 12] = [b"alnum", b"alpha", b"blank", b"cntrl", b"digit", b"graph", b"lower", b"print", b"punct", b"space", b"upper", b"xdigit"];

export! {
    /// A class handle is its index + 1 (0 = unknown class).
    pub unsafe extern "C" fn wctype(name: *const c_char) -> usize {
        let n = unsafe { crate::stdio::c_str(name) };
        CLASSES.iter().position(|c| *c == n).map_or(0, |i| i + 1)
    }
    pub extern "C" fn iswctype(c: u32, class: usize) -> c_int {
        use crate::locale as l;
        match class {
            1 => l::iswalnum(c), 2 => l::iswalpha(c), 3 => iswblank(c), 4 => iswcntrl(c),
            5 => iswdigit(c), 6 => iswgraph(c), 7 => l::iswlower(c), 8 => iswprint(c),
            9 => l::iswpunct(c), 10 => l::iswspace(c), 11 => l::iswupper(c), 12 => iswxdigit(c),
            _ => 0,
        }
    }
    /// Mappings: 1 tolower, 2 toupper.
    pub unsafe extern "C" fn wctrans(name: *const c_char) -> usize {
        match unsafe { crate::stdio::c_str(name) } { b"tolower" => 1, b"toupper" => 2, _ => 0 }
    }
    pub extern "C" fn towctrans(c: u32, t: usize) -> u32 { match t { 1 => towlower(c), 2 => towupper(c), _ => c } }
}

// ── C11 <threads.h> over pthreads ────────────────────────────────────────────
// thrd_success 0, thrd_busy 1, thrd_error 2, thrd_nomem 3, thrd_timedout 4.

fn thrd(r: c_int) -> c_int {
    match r { 0 => 0, p::EBUSY => 1, p::ETIMEDOUT => 4, crate::ENOMEM | p::EAGAIN => 3, _ => 2 }
}
type ThrdStart = unsafe extern "C" fn(*mut c_void) -> c_int;

// Weak so ports that compile Mesa/C11 `threads_posix.c` (`libmesa_util_c11.a`)
// override cleanly without duplicate-symbol errors regardless of CGU layout.
macro_rules! export_weak {
    ($($item:item)*) => {
        $(
            #[cfg_attr(any(target_os = "none", target_os = "hermit"), no_mangle, linkage = "weak")]
            $item
        )*
    };
}

export_weak! {
    pub unsafe extern "C" fn thrd_create(out: *mut p::pthread_t, f: ThrdStart, arg: *mut c_void) -> c_int {
        // The C11 start returns int: carried through the pointer-sized result.
        let start: unsafe extern "C" fn(*mut c_void) -> *mut c_void = unsafe { core::mem::transmute(f) };
        thrd(unsafe { p::pthread_create(out, core::ptr::null(), start, arg) })
    }
    pub extern "C" fn thrd_current() -> p::pthread_t { p::pthread_self() }
    pub extern "C" fn thrd_equal(a: p::pthread_t, b: p::pthread_t) -> c_int { p::pthread_equal(a, b) }
    pub unsafe extern "C" fn thrd_detach(t: p::pthread_t) -> c_int { thrd(unsafe { p::pthread_detach(t) }) }
    pub unsafe extern "C" fn thrd_join(t: p::pthread_t, res: *mut c_int) -> c_int {
        let mut out = core::ptr::null_mut();
        let r = unsafe { p::pthread_join(t, &mut out) };
        if r == 0 && !res.is_null() { unsafe { *res = out as usize as c_int } }
        thrd(r)
    }
    pub unsafe extern "C" fn thrd_exit(res: c_int) -> ! { unsafe { p::pthread_exit(res as usize as *mut c_void) } }
    pub extern "C" fn thrd_yield() { p::sched_yield(); }
    pub unsafe extern "C" fn thrd_sleep(d: *const crate::time::timespec, _rem: *mut crate::time::timespec) -> c_int {
        let ns = unsafe { (*d).tv_sec as u64 * 1_000_000_000 + (*d).tv_nsec as u64 };
        let ms = ns.div_ceil(1_000_000);
        static NEVER: core::sync::atomic::AtomicU32 = core::sync::atomic::AtomicU32::new(0);
        if ms > 0 { sex_pdx::program_threads::wait_for(NEVER.as_ptr(), 0, ms); }
        0
    }
    /// mtx_plain 0, mtx_recursive 1, mtx_timed 2.
    pub unsafe extern "C" fn mtx_init(m: *mut p::pthread_mutex_t, kind: c_int) -> c_int {
        let attr = p::pthread_mutexattr_t { kind: if kind & 1 != 0 { p::PTHREAD_MUTEX_RECURSIVE as u32 } else { 0 } };
        thrd(unsafe { p::pthread_mutex_init(m, &attr) })
    }
    pub unsafe extern "C" fn mtx_lock(m: *mut p::pthread_mutex_t) -> c_int { thrd(unsafe { p::pthread_mutex_lock(m) }) }
    pub unsafe extern "C" fn mtx_trylock(m: *mut p::pthread_mutex_t) -> c_int { thrd(unsafe { p::pthread_mutex_trylock(m) }) }
    pub unsafe extern "C" fn mtx_timedlock(m: *mut p::pthread_mutex_t, at: *const crate::time::timespec) -> c_int { thrd(unsafe { crate::pthread_ext::pthread_mutex_timedlock(m, at) }) }
    pub unsafe extern "C" fn mtx_unlock(m: *mut p::pthread_mutex_t) -> c_int { thrd(unsafe { p::pthread_mutex_unlock(m) }) }
    pub unsafe extern "C" fn mtx_destroy(m: *mut p::pthread_mutex_t) { unsafe { p::pthread_mutex_destroy(m) }; }
    pub unsafe extern "C" fn cnd_init(c: *mut p::pthread_cond_t) -> c_int { thrd(unsafe { p::pthread_cond_init(c, core::ptr::null()) }) }
    pub unsafe extern "C" fn cnd_signal(c: *mut p::pthread_cond_t) -> c_int { thrd(unsafe { p::pthread_cond_signal(c) }) }
    pub unsafe extern "C" fn cnd_broadcast(c: *mut p::pthread_cond_t) -> c_int { thrd(unsafe { p::pthread_cond_broadcast(c) }) }
    pub unsafe extern "C" fn cnd_wait(c: *mut p::pthread_cond_t, m: *mut p::pthread_mutex_t) -> c_int { thrd(unsafe { p::pthread_cond_wait(c, m) }) }
    pub unsafe extern "C" fn cnd_timedwait(c: *mut p::pthread_cond_t, m: *mut p::pthread_mutex_t, at: *const crate::time::timespec) -> c_int { thrd(unsafe { p::pthread_cond_timedwait(c, m, at) }) }
    pub unsafe extern "C" fn cnd_destroy(c: *mut p::pthread_cond_t) { unsafe { p::pthread_cond_destroy(c) }; }
    pub unsafe extern "C" fn tss_create(k: *mut p::pthread_key_t, dtor: Option<unsafe extern "C" fn(*mut c_void)>) -> c_int { thrd(unsafe { p::pthread_key_create(k, dtor) }) }
    pub unsafe extern "C" fn tss_delete(k: p::pthread_key_t) { unsafe { p::pthread_key_delete(k) }; }
    pub unsafe extern "C" fn tss_get(k: p::pthread_key_t) -> *mut c_void { unsafe { p::pthread_getspecific(k) } }
    pub unsafe extern "C" fn tss_set(k: p::pthread_key_t, v: *mut c_void) -> c_int { thrd(unsafe { p::pthread_setspecific(k, v) }) }
    pub unsafe extern "C" fn call_once(flag: *mut p::pthread_once_t, f: unsafe extern "C" fn()) { unsafe { p::pthread_once(flag, f) }; }
    /// C11 timespec_get with TIME_UTC (1).
    pub unsafe extern "C" fn timespec_get(ts: *mut crate::time::timespec, base: c_int) -> c_int {
        if base != 1 { return 0; }
        unsafe { crate::time::clock_gettime(0, ts) };
        base
    }
}

// ── Linux auxiliary vector & syscall() bridge ────────────────────────────────

static mut AUX_RANDOM: [u8; 16] = *b"sexos-auxv-rnd!\0";
static AUX_RANDOM_INIT: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(false);
static AUX_PLATFORM: &[u8] = b"x86_64\0";

#[cfg_attr(any(target_os = "none", target_os = "hermit"), no_mangle)]
pub extern "C" fn getauxval(kind: crate::c_ulong) -> crate::c_ulong {
    const AT_PAGESZ: crate::c_ulong = 6;
    const AT_UID: crate::c_ulong = 11;
    const AT_EUID: crate::c_ulong = 12;
    const AT_GID: crate::c_ulong = 13;
    const AT_EGID: crate::c_ulong = 14;
    const AT_PLATFORM: crate::c_ulong = 15;
    const AT_HWCAP: crate::c_ulong = 16;
    const AT_CLKTCK: crate::c_ulong = 17;
    const AT_SECURE: crate::c_ulong = 23;
    const AT_RANDOM: crate::c_ulong = 25;
    match kind {
        AT_PAGESZ => 4096,
        AT_UID | AT_EUID | AT_GID | AT_EGID => 1000,
        AT_PLATFORM => AUX_PLATFORM.as_ptr() as crate::c_ulong,
        AT_HWCAP => 0x178b_fbff, // SSE2 / FXSR / FPU baseline
        AT_CLKTCK => 100,
        AT_SECURE => 0,
        AT_RANDOM => {
            if !AUX_RANDOM_INIT.swap(true, core::sync::atomic::Ordering::AcqRel) {
                #[cfg(target_os = "hermit")]
                unsafe {
                    let _ = crate::posix::getrandom(core::ptr::addr_of_mut!(AUX_RANDOM).cast(), 16, 0);
                }
            }
            core::ptr::addr_of!(AUX_RANDOM) as crate::c_ulong
        }
        _ => {
            crate::set_errno(crate::ENOENT);
            0
        }
    }
}

/// Variadic Linux x86_64 `syscall(number, ...)` dispatcher for ports (rg/jq/sqlite3/curl).
#[cfg_attr(any(target_os = "none", target_os = "hermit"), no_mangle)]
pub unsafe extern "C" fn syscall(number: c_long, mut ap: ...) -> c_long {
    const SYS_FUTEX: c_long = 202;
    const SYS_CLOCK_GETTIME: c_long = 228;
    #[cfg(target_os = "hermit")] const SYS_GETTID: c_long = 186;
    #[cfg(target_os = "hermit")] const SYS_EPOLL_CREATE: c_long = 213;
    #[cfg(target_os = "hermit")] const SYS_GETDENTS64: c_long = 217;
    #[cfg(target_os = "hermit")] const SYS_EPOLL_WAIT: c_long = 232;
    #[cfg(target_os = "hermit")] const SYS_EPOLL_CTL: c_long = 233;
    #[cfg(target_os = "hermit")] const SYS_EVENTFD: c_long = 284;
    #[cfg(target_os = "hermit")] const SYS_EVENTFD2: c_long = 290;
    #[cfg(target_os = "hermit")] const SYS_EPOLL_CREATE1: c_long = 291;
    #[cfg(target_os = "hermit")] const SYS_DUP3: c_long = 292;
    #[cfg(target_os = "hermit")] const SYS_PIPE2: c_long = 293;
    #[cfg(target_os = "hermit")] const SYS_GETRANDOM: c_long = 318;
    const FUTEX_WAIT: c_int = 0;
    const FUTEX_WAKE: c_int = 1;
    const FUTEX_PRIVATE_FLAG: c_int = 128;

    match number {
        SYS_CLOCK_GETTIME => {
            let clk = unsafe { ap.next_arg::<c_int>() };
            let ts = unsafe { ap.next_arg::<*mut crate::time::timespec>() };
            unsafe { crate::time::clock_gettime(clk, ts) as c_long }
        }
        SYS_FUTEX => {
            let uaddr = unsafe { ap.next_arg::<*mut u32>() };
            let op = unsafe { ap.next_arg::<c_int>() } & !FUTEX_PRIVATE_FLAG;
            let val = unsafe { ap.next_arg::<u32>() };
            if uaddr.is_null() {
                crate::set_errno(crate::EFAULT);
                return -1;
            }
            match op {
                FUTEX_WAIT => {
                    let timeout = unsafe { ap.next_arg::<*const crate::time::timespec>() };
                    let ms = if timeout.is_null() {
                        0
                    } else {
                        let t = unsafe { &*timeout };
                        (t.tv_sec.max(0) as u64).saturating_mul(1000).saturating_add((t.tv_nsec.max(0) as u64).div_ceil(1_000_000))
                    };
                    if !sex_pdx::program_threads::wait_for(uaddr, val, ms) {
                        crate::set_errno(crate::EAGAIN);
                        return -1;
                    }
                    0
                }
                FUTEX_WAKE => sex_pdx::program_threads::wake(uaddr, val as u64) as c_long,
                _ => {
                    crate::set_errno(crate::ENOSYS);
                    -1
                }
            }
        }
        #[cfg(target_os = "hermit")]
        SYS_GETTID => crate::posix_ext::gettid() as c_long,
        #[cfg(target_os = "hermit")]
        SYS_EPOLL_CREATE => {
            let sz = unsafe { ap.next_arg::<c_int>() };
            crate::posix_net::epoll_create(sz) as c_long
        }
        #[cfg(target_os = "hermit")]
        SYS_EPOLL_CREATE1 => {
            let fl = unsafe { ap.next_arg::<c_int>() };
            crate::posix_net::epoll_create1(fl) as c_long
        }
        #[cfg(target_os = "hermit")]
        SYS_EPOLL_CTL => {
            let ep = unsafe { ap.next_arg::<c_int>() };
            let op = unsafe { ap.next_arg::<c_int>() };
            let fd = unsafe { ap.next_arg::<c_int>() };
            let ev = unsafe { ap.next_arg::<*mut crate::ipc::epoll_event>() };
            unsafe { crate::posix_net::epoll_ctl(ep, op, fd, ev) as c_long }
        }
        #[cfg(target_os = "hermit")]
        SYS_EPOLL_WAIT => {
            let ep = unsafe { ap.next_arg::<c_int>() };
            let ev = unsafe { ap.next_arg::<*mut crate::ipc::epoll_event>() };
            let max = unsafe { ap.next_arg::<c_int>() };
            let to = unsafe { ap.next_arg::<c_int>() };
            unsafe { crate::posix_net::epoll_wait(ep, ev, max, to) as c_long }
        }
        #[cfg(target_os = "hermit")]
        SYS_GETDENTS64 => {
            let fd = unsafe { ap.next_arg::<c_int>() };
            let dirp = unsafe { ap.next_arg::<*mut c_void>() };
            let cnt = unsafe { ap.next_arg::<usize>() };
            unsafe { crate::posix::getdents64(fd, dirp, cnt) as c_long }
        }
        #[cfg(target_os = "hermit")]
        SYS_EVENTFD | SYS_EVENTFD2 => {
            let init = unsafe { ap.next_arg::<crate::c_uint>() };
            let flags = if number == SYS_EVENTFD2 { unsafe { ap.next_arg::<c_int>() } } else { 0 };
            crate::posix::eventfd(init, flags) as c_long
        }
        #[cfg(target_os = "hermit")]
        SYS_PIPE2 => {
            let fds = unsafe { ap.next_arg::<*mut c_int>() };
            let fl = unsafe { ap.next_arg::<c_int>() };
            unsafe { crate::posix::pipe2(fds, fl) as c_long }
        }
        #[cfg(target_os = "hermit")]
        SYS_DUP3 => {
            let old = unsafe { ap.next_arg::<c_int>() };
            let new = unsafe { ap.next_arg::<c_int>() };
            let _fl = unsafe { ap.next_arg::<c_int>() };
            unsafe { crate::posix::dup2(old, new) as c_long }
        }
        #[cfg(target_os = "hermit")]
        SYS_GETRANDOM => {
            let buf = unsafe { ap.next_arg::<*mut c_void>() };
            let len = unsafe { ap.next_arg::<usize>() };
            let fl = unsafe { ap.next_arg::<u32>() };
            unsafe { crate::posix::getrandom(buf, len, fl) as c_long }
        }
        _ => {
            crate::set_errno(crate::ENOSYS);
            -1
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bits_and_classes() {
        assert_eq!(ffs(0), 0);
        assert_eq!(ffs(8), 4);
        assert_eq!(ffsll(1 << 40), 41);
        assert_eq!(towupper('ß' as u32), 'ß' as u32, "no one-to-one upper case");
        assert_eq!(towlower('Ä' as u32), 'ä' as u32);
        assert_eq!(iswblank(' ' as u32), 1);
        assert_eq!(iswblank('\n' as u32), 0);
        let cls = unsafe { wctype(c"digit".as_ptr()) };
        assert_eq!(iswctype('7' as u32, cls), 1);
        assert_eq!(iswctype('x' as u32, cls), 0);
        assert_eq!(unsafe { wctype(c"nope".as_ptr()) }, 0);
        assert_eq!(getauxval(6), 4096);
        assert_eq!(getauxval(11), 1000);
        assert_ne!(getauxval(25), 0);
        assert_eq!(getauxval(9999), 0);
    }
}
