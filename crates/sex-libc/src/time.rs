// SPDX-License-Identifier: GPL-3.0-only
//! `<time.h>`. Time comes from the program, which reads SexOS's clock: C code
//! gets the program's view of time and nothing more.
use crate::{c_char, c_int, c_long};

/// Nanoseconds since 1970-01-01 UTC, and since the program started.
static mut WALL: Option<fn() -> (i64, u64)> = None;

/// Sets the clock: returns (Unix time in nanoseconds, monotonic nanoseconds).
pub fn set_clock(clock: fn() -> (i64, u64)) {
    unsafe { WALL = Some(clock) };
}

/// Sets the clock only if the program set none. Does nothing in a sex-std program, whose
/// real clock is already the default: a library's fallback clock (sex-media's, written
/// for no_std apps) must not replace it, or every C timer already set stops firing.
pub fn set_clock_default(clock: fn() -> (i64, u64)) {
    #[cfg(target_os = "hermit")]
    { let _ = clock; }
    #[cfg(not(target_os = "hermit"))]
    unsafe { if (*core::ptr::addr_of!(WALL)).is_none() { WALL = Some(clock) } };
}

fn now() -> (i64, u64) {
    #[cfg(target_os = "hermit")]
    if unsafe { WALL }.is_none() { return crate::posix::clock(); }
    unsafe { WALL }.map_or((0, 0), |f| f())
}

#[repr(C)]
pub struct timespec {
    pub tv_sec: i64,
    pub tv_nsec: c_long,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct tm {
    pub tm_sec: c_int,
    pub tm_min: c_int,
    pub tm_hour: c_int,
    pub tm_mday: c_int,
    pub tm_mon: c_int,
    pub tm_year: c_int,
    pub tm_wday: c_int,
    pub tm_yday: c_int,
    pub tm_isdst: c_int,
    pub tm_gmtoff: c_long,
    pub tm_zone: *const c_char,
}


/// CLOCK_REALTIME (0) and CLOCK_REALTIME_COARSE (5) return wall time; monotonic clocks
/// (1, 2, 3, 4, 6, 7) return monotonic time; invalid clock IDs fail with EINVAL.
#[cfg_attr(any(target_os = "none", target_os = "hermit"), no_mangle)]
pub unsafe extern "C" fn clock_gettime(id: c_int, ts: *mut timespec) -> c_int {
    if ts.is_null() { crate::set_errno(crate::EFAULT); return -1; }
    let (wall, mono) = now();
    let ns = match id {
        0 | 5 => wall,
        1 | 2 | 3 | 4 | 6 | 7 => mono as i64,
        _ => { crate::set_errno(crate::EINVAL); return -1; }
    };
    unsafe {
        (*ts).tv_sec = ns.div_euclid(1_000_000_000);
        (*ts).tv_nsec = ns.rem_euclid(1_000_000_000) as c_long;
    }
    0
}

#[cfg_attr(any(target_os = "none", target_os = "hermit"), no_mangle)]
pub unsafe extern "C" fn time(out: *mut i64) -> i64 {
    let t = now().0.div_euclid(1_000_000_000);
    if !out.is_null() {
        unsafe { *out = t };
    }
    t
}

/// `gettimeofday` for programs without the POSIX layer (libvpx times its encoder
/// passes with it); hermit programs get `posix_net`'s.
#[cfg(target_os = "none")]
#[repr(C)]
pub struct timeval { pub tv_sec: i64, pub tv_usec: i64 }
#[cfg(target_os = "none")]
#[no_mangle]
pub unsafe extern "C" fn gettimeofday(tv: *mut timeval, _tz: *mut core::ffi::c_void) -> c_int {
    if !tv.is_null() {
        let ns = now().0;
        unsafe { *tv = timeval { tv_sec: ns.div_euclid(1_000_000_000), tv_usec: ns.rem_euclid(1_000_000_000) / 1000 } };
    }
    0
}

/// Every clock counts from the system tick: one millisecond.
#[cfg_attr(any(target_os = "none", target_os = "hermit"), no_mangle)]
pub unsafe extern "C" fn clock_getres(_id: c_int, ts: *mut timespec) -> c_int {
    if !ts.is_null() { unsafe { (*ts).tv_sec = 0; (*ts).tv_nsec = 1_000_000 }; }
    0
}

/// `<sys/times.h>`: a program's time is its running time (there are no child
/// processes, and user and system time are not told apart), in `sysconf(_SC_CLK_TCK)`
/// ticks of 10 ms.
#[repr(C)]
pub struct tms { pub tms_utime: c_long, pub tms_stime: c_long, pub tms_cutime: c_long, pub tms_cstime: c_long }
#[cfg_attr(any(target_os = "none", target_os = "hermit"), no_mangle)]
pub unsafe extern "C" fn times(out: *mut tms) -> c_long {
    let ticks = (now().1 / 10_000_000) as c_long;
    if !out.is_null() { unsafe { *out = tms { tms_utime: ticks, tms_stime: 0, tms_cutime: 0, tms_cstime: 0 } }; }
    ticks
}

/// CLOCKS_PER_SEC is 1,000,000 in musl.
#[cfg_attr(any(target_os = "none", target_os = "hermit"), no_mangle)]
pub extern "C" fn clock() -> c_long {
    (now().1 / 1000) as c_long
}

fn days_from_civil(y: i64, m: i64, d: i64) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let doy = (153 * ((m + 9) % 12) + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146097 + doe - 719468
}

pub fn civil(t: i64) -> tm {
    let days = t.div_euclid(86400);
    let secs = t.rem_euclid(86400);
    let z = days + 719468;
    let era = z.div_euclid(146097);
    let doe = z - era * 146097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + (m <= 2) as i64;
    let yday = days - days_from_civil(y, 1, 1);
    tm {
        tm_sec: (secs % 60) as c_int,
        tm_min: (secs / 60 % 60) as c_int,
        tm_hour: (secs / 3600) as c_int,
        tm_mday: d as c_int,
        tm_mon: (m - 1) as c_int,
        tm_year: (y - 1900) as c_int,
        tm_wday: (days + 4).rem_euclid(7) as c_int,
        tm_yday: yday as c_int,
        tm_isdst: 0,
        tm_gmtoff: 0,
        tm_zone: core::ptr::null(),
    }
}

#[cfg_attr(any(target_os = "none", target_os = "hermit"), no_mangle)]
pub unsafe extern "C" fn gmtime_r(t: *const i64, out: *mut tm) -> *mut tm {
    unsafe { *out = civil(*t) };
    out
}

/// SexOS keeps civil time in UTC; local time is UTC.
#[cfg_attr(any(target_os = "none", target_os = "hermit"), no_mangle)]
pub unsafe extern "C" fn localtime_r(t: *const i64, out: *mut tm) -> *mut tm {
    unsafe { gmtime_r(t, out) }
}

/// The zone C names for local time (`tzname`, `timezone`, `daylight`, `tzset`): UTC,
/// like `localtime_r`. ICU's putil reads these to name the default zone.
#[cfg_attr(any(target_os = "none", target_os = "hermit"), no_mangle)]
#[allow(non_upper_case_globals)]
pub static mut tzname: [*const c_char; 2] = [c"UTC".as_ptr(), c"UTC".as_ptr()];
/// Seconds west of UTC.
#[cfg_attr(any(target_os = "none", target_os = "hermit"), no_mangle)]
#[allow(non_upper_case_globals)]
pub static mut timezone: c_long = 0;
#[cfg_attr(any(target_os = "none", target_os = "hermit"), no_mangle)]
#[allow(non_upper_case_globals)]
pub static mut daylight: c_int = 0;
/// Nothing to read: local time is UTC (`TZ` is not consulted).
#[cfg_attr(any(target_os = "none", target_os = "hermit"), no_mangle)]
pub extern "C" fn tzset() {}

/// Local time is UTC, so `timegm` is `mktime`.
#[cfg_attr(any(target_os = "none", target_os = "hermit"), no_mangle)]
pub unsafe extern "C" fn timegm(t: *mut tm) -> i64 { unsafe { mktime(t) } }

#[cfg_attr(any(target_os = "none", target_os = "hermit"), no_mangle)]
pub unsafe extern "C" fn mktime(t: *mut tm) -> i64 {
    let t = unsafe { &mut *t };
    let months = t.tm_year as i64 * 12 + t.tm_mon as i64;
    let (y, m) = (1900 + months.div_euclid(12), months.rem_euclid(12) + 1);
    let secs = days_from_civil(y, m, 1) * 86400 + (t.tm_mday as i64 - 1) * 86400 + t.tm_hour as i64 * 3600 + t.tm_min as i64 * 60 + t.tm_sec as i64;
    *t = civil(secs);
    secs
}

const DAYS: [&[u8]; 7] = [b"Sunday", b"Monday", b"Tuesday", b"Wednesday", b"Thursday", b"Friday", b"Saturday"];
const MONTHS: [&[u8]; 12] = [b"January", b"February", b"March", b"April", b"May", b"June", b"July", b"August", b"September", b"October", b"November", b"December"];

/// strftime's output so far, cut off at its capacity.
struct Out { buf: [u8; 256], n: usize }
impl Out {
    fn bytes(&mut self, b: &[u8]) { for &c in b { if self.n < self.buf.len() { self.buf[self.n] = c; self.n += 1; } } }
    /// A number, padded with `pad` to `width` places.
    fn num(&mut self, v: i64, width: usize, pad: u8) {
        if v < 0 { self.bytes(b"-"); }
        let mut d = [pad; 20];
        let (mut x, mut k) = (v.unsigned_abs(), 0);
        while x > 0 || k == 0 { d[19 - k] = b'0' + (x % 10) as u8; x /= 10; k += 1; }
        let k = k.max(width).min(20);
        self.bytes(&d[20 - k..]);
    }
}

/// Week of the year with weeks starting on `first` (0 Sunday, 1 Monday), as %U/%W.
fn week(t: &tm, first: i64) -> i64 { (t.tm_yday as i64 + 7 - (t.tm_wday as i64 - first).rem_euclid(7)) / 7 }

fn format(o: &mut Out, fmt: &[u8], t: &tm) {
    let year = t.tm_year as i64 + 1900;
    let wday = (t.tm_wday as usize).min(6);
    let mon = (t.tm_mon as usize).min(11);
    let mut i = 0;
    while i < fmt.len() {
        if fmt[i] != b'%' || i + 1 >= fmt.len() { o.bytes(&fmt[i..i + 1]); i += 1; continue; }
        // C99's E and O modifiers name the same fields in the C locale.
        let mut c = fmt[i + 1];
        if (c == b'E' || c == b'O') && i + 2 < fmt.len() { i += 1; c = fmt[i + 1]; }
        match c {
            b'Y' | b'G' => o.num(year, 4, b'0'),
            b'y' | b'g' => o.num(year.rem_euclid(100), 2, b'0'),
            b'C' => o.num(year.div_euclid(100), 2, b'0'),
            b'm' => o.num(t.tm_mon as i64 + 1, 2, b'0'),
            b'd' => o.num(t.tm_mday as i64, 2, b'0'),
            b'e' => o.num(t.tm_mday as i64, 2, b' '),
            b'H' => o.num(t.tm_hour as i64, 2, b'0'),
            b'I' => o.num((t.tm_hour as i64 + 11) % 12 + 1, 2, b'0'),
            b'M' => o.num(t.tm_min as i64, 2, b'0'),
            b'S' => o.num(t.tm_sec as i64, 2, b'0'),
            b'j' => o.num(t.tm_yday as i64 + 1, 3, b'0'),
            b'u' => o.num(if t.tm_wday == 0 { 7 } else { t.tm_wday as i64 }, 1, b'0'),
            b'w' => o.num(t.tm_wday as i64, 1, b'0'),
            b'U' => o.num(week(t, 0), 2, b'0'),
            b'W' | b'V' => o.num(week(t, 1), 2, b'0'),
            b'a' => o.bytes(&DAYS[wday][..3]),
            b'A' => o.bytes(DAYS[wday]),
            b'b' | b'h' => o.bytes(&MONTHS[mon][..3]),
            b'B' => o.bytes(MONTHS[mon]),
            b'p' => o.bytes(if t.tm_hour < 12 { b"AM" } else { b"PM" }),
            b'c' => format(o, b"%a %b %e %H:%M:%S %Y", t),
            b'x' | b'D' => format(o, b"%m/%d/%y", t),
            b'X' | b'T' => format(o, b"%H:%M:%S", t),
            b'r' => format(o, b"%I:%M:%S %p", t),
            b'R' => format(o, b"%H:%M", t),
            b'F' => format(o, b"%Y-%m-%d", t),
            b'z' => o.bytes(b"+0000"),
            b'Z' => o.bytes(b"UTC"),
            b'n' => o.bytes(b"\n"),
            b't' => o.bytes(b"\t"),
            b'%' => o.bytes(b"%"),
            _ => {}
        }
        i += 2;
    }
}

/// `strftime` in the C locale, in UTC: every C99 conversion.
#[cfg_attr(any(target_os = "none", target_os = "hermit"), no_mangle)]
pub unsafe extern "C" fn strftime(out: *mut c_char, cap: usize, fmt: *const c_char, t: *const tm) -> usize {
    let fmt = unsafe { core::slice::from_raw_parts(fmt.cast::<u8>(), crate::string::strnlen(fmt, usize::MAX)) };
    let mut o = Out { buf: [0; 256], n: 0 };
    format(&mut o, fmt, unsafe { &*t });
    let n = o.n;
    if n + 1 > cap {
        return 0;
    }
    unsafe {
        core::ptr::copy_nonoverlapping(o.buf.as_ptr(), out.cast::<u8>(), n);
        *out.add(n) = 0;
    }
    n
}

/// One `struct tm` that `gmtime` and `localtime` share, as C says.
static mut SHARED_TM: tm = tm { tm_sec: 0, tm_min: 0, tm_hour: 0, tm_mday: 0, tm_mon: 0, tm_year: 0, tm_wday: 0, tm_yday: 0, tm_isdst: 0, tm_gmtoff: 0, tm_zone: core::ptr::null() };

#[cfg_attr(any(target_os = "none", target_os = "hermit"), no_mangle)]
pub unsafe extern "C" fn gmtime(t: *const i64) -> *mut tm {
    unsafe { gmtime_r(t, core::ptr::addr_of_mut!(SHARED_TM)) }
}

#[cfg_attr(any(target_os = "none", target_os = "hermit"), no_mangle)]
pub unsafe extern "C" fn localtime(t: *const i64) -> *mut tm {
    unsafe { localtime_r(t, core::ptr::addr_of_mut!(SHARED_TM)) }
}

/// `asctime_r`: "Thu Jan  1 00:00:00 1970\n" into a 26-byte buffer.
#[cfg_attr(any(target_os = "none", target_os = "hermit"), no_mangle)]
pub unsafe extern "C" fn asctime_r(t: *const tm, buf: *mut c_char) -> *mut c_char {
    const DAYS: [&[u8; 3]; 7] = [b"Sun", b"Mon", b"Tue", b"Wed", b"Thu", b"Fri", b"Sat"];
    const MONTHS: [&[u8; 3]; 12] = [b"Jan", b"Feb", b"Mar", b"Apr", b"May", b"Jun", b"Jul", b"Aug", b"Sep", b"Oct", b"Nov", b"Dec"];
    let t = unsafe { &*t };
    let year = t.tm_year as i64 + 1900;
    if !(0..=9999).contains(&year) { crate::set_errno(75); return core::ptr::null_mut(); } // EOVERFLOW
    let mut out = [0u8; 26];
    out[..3].copy_from_slice(DAYS[t.tm_wday.rem_euclid(7) as usize]);
    out[3] = b' ';
    out[4..7].copy_from_slice(MONTHS[t.tm_mon.rem_euclid(12) as usize]);
    let two = |v: c_int, pad: u8| { let v = v.clamp(0, 99) as u8; [if v < 10 { pad } else { b'0' + v / 10 }, b'0' + v % 10] };
    out[7] = b' ';
    out[8..10].copy_from_slice(&two(t.tm_mday, b' '));
    out[10] = b' ';
    out[11..13].copy_from_slice(&two(t.tm_hour, b'0'));
    out[13] = b':';
    out[14..16].copy_from_slice(&two(t.tm_min, b'0'));
    out[16] = b':';
    out[17..19].copy_from_slice(&two(t.tm_sec, b'0'));
    out[19] = b' ';
    for (i, d) in [1000, 100, 10, 1].iter().enumerate() { out[20 + i] = b'0' + (year / d % 10) as u8; }
    out[24] = b'\n';
    unsafe { core::ptr::copy_nonoverlapping(out.as_ptr(), buf.cast::<u8>(), 26) };
    buf
}

static mut ASC: [c_char; 26] = [0; 26];

#[cfg_attr(any(target_os = "none", target_os = "hermit"), no_mangle)]
pub unsafe extern "C" fn asctime(t: *const tm) -> *mut c_char {
    unsafe { asctime_r(t, core::ptr::addr_of_mut!(ASC).cast()) }
}

#[cfg_attr(any(target_os = "none", target_os = "hermit"), no_mangle)]
pub unsafe extern "C" fn ctime_r(t: *const i64, buf: *mut c_char) -> *mut c_char {
    let mut parts = civil(0);
    if unsafe { localtime_r(t, &mut parts) }.is_null() { return core::ptr::null_mut(); }
    unsafe { asctime_r(&parts, buf) }
}

#[cfg_attr(any(target_os = "none", target_os = "hermit"), no_mangle)]
pub unsafe extern "C" fn ctime(t: *const i64) -> *mut c_char {
    unsafe { ctime_r(t, core::ptr::addr_of_mut!(ASC).cast()) }
}

#[cfg_attr(any(target_os = "none", target_os = "hermit"), no_mangle)]
pub extern "C" fn difftime(end: i64, start: i64) -> f64 { (end - start) as f64 }

fn parse_uint(s: &[u8], max_digits: usize, min: i64, max: i64) -> Option<(i64, usize)> {
    let mut n = 0usize;
    let mut val = 0i64;
    while n < s.len() && n < max_digits && s[n].is_ascii_digit() {
        val = val * 10 + (s[n] - b'0') as i64;
        n += 1;
    }
    if n == 0 || val < min || val > max { None } else { Some((val, n)) }
}

fn match_ci_word(s: &[u8], list: &[&[u8]]) -> Option<(usize, usize)> {
    // Prefer longest match (full name before 3-letter abbreviation).
    for (idx, &full) in list.iter().enumerate() {
        if s.len() >= full.len() && s[..full.len()].eq_ignore_ascii_case(full) {
            return Some((idx, full.len()));
        }
    }
    for (idx, &full) in list.iter().enumerate() {
        if s.len() >= 3 && s[..3].eq_ignore_ascii_case(&full[..3]) {
            return Some((idx, 3));
        }
    }
    None
}

fn parse_fmt(s: &[u8], fmt: &[u8], t: &mut tm, ampm: &mut Option<bool>) -> Option<usize> {
    let mut si = 0usize;
    let mut fi = 0usize;
    while fi < fmt.len() {
        if fmt[fi].is_ascii_whitespace() {
            while fi < fmt.len() && fmt[fi].is_ascii_whitespace() { fi += 1; }
            while si < s.len() && s[si].is_ascii_whitespace() { si += 1; }
            continue;
        }
        if fmt[fi] != b'%' {
            if si >= s.len() || s[si] != fmt[fi] { return None; }
            si += 1;
            fi += 1;
            continue;
        }
        if fi + 1 >= fmt.len() { return None; }
        let mut c = fmt[fi + 1];
        let mut step = 2usize;
        if (c == b'E' || c == b'O') && fi + 2 < fmt.len() {
            c = fmt[fi + 2];
            step = 3;
        }
        match c {
            b'%' => {
                if si >= s.len() || s[si] != b'%' { return None; }
                si += 1;
            }
            b'n' | b't' => {
                while si < s.len() && s[si].is_ascii_whitespace() { si += 1; }
            }
            b'Y' => {
                let (v, used) = parse_uint(&s[si..], 4, 0, 9999)?;
                t.tm_year = (v - 1900) as c_int;
                si += used;
            }
            b'y' => {
                let (v, used) = parse_uint(&s[si..], 2, 0, 99)?;
                t.tm_year = (if v <= 68 { v + 100 } else { v }) as c_int;
                si += used;
            }
            b'C' => {
                let (v, used) = parse_uint(&s[si..], 2, 0, 99)?;
                let rem = (t.tm_year as i64 + 1900).rem_euclid(100);
                t.tm_year = (v * 100 + rem - 1900) as c_int;
                si += used;
            }
            b'm' => {
                let (v, used) = parse_uint(&s[si..], 2, 1, 12)?;
                t.tm_mon = (v - 1) as c_int;
                si += used;
            }
            b'd' | b'e' => {
                if c == b'e' {
                    while si < s.len() && s[si] == b' ' { si += 1; }
                }
                let (v, used) = parse_uint(&s[si..], 2, 1, 31)?;
                t.tm_mday = v as c_int;
                si += used;
            }
            b'H' => {
                let (v, used) = parse_uint(&s[si..], 2, 0, 23)?;
                t.tm_hour = v as c_int;
                *ampm = None;
                si += used;
            }
            b'I' => {
                let (v, used) = parse_uint(&s[si..], 2, 1, 12)?;
                t.tm_hour = (v % 12) as c_int;
                if *ampm == Some(true) { t.tm_hour += 12; }
                si += used;
            }
            b'M' => {
                let (v, used) = parse_uint(&s[si..], 2, 0, 59)?;
                t.tm_min = v as c_int;
                si += used;
            }
            b'S' => {
                let (v, used) = parse_uint(&s[si..], 2, 0, 60)?;
                t.tm_sec = v as c_int;
                si += used;
            }
            b'j' => {
                let (v, used) = parse_uint(&s[si..], 3, 1, 366)?;
                t.tm_yday = (v - 1) as c_int;
                si += used;
            }
            b'w' => {
                let (v, used) = parse_uint(&s[si..], 1, 0, 6)?;
                t.tm_wday = v as c_int;
                si += used;
            }
            b'u' => {
                let (v, used) = parse_uint(&s[si..], 1, 1, 7)?;
                t.tm_wday = if v == 7 { 0 } else { v as c_int };
                si += used;
            }
            b'a' | b'A' => {
                let (idx, used) = match_ci_word(&s[si..], &DAYS)?;
                t.tm_wday = idx as c_int;
                si += used;
            }
            b'b' | b'B' | b'h' => {
                let (idx, used) = match_ci_word(&s[si..], &MONTHS)?;
                t.tm_mon = idx as c_int;
                si += used;
            }
            b'p' => {
                if s[si..].len() < 2 { return None; }
                if s[si..si + 2].eq_ignore_ascii_case(b"am") {
                    if t.tm_hour >= 12 { t.tm_hour -= 12; }
                    *ampm = Some(false);
                } else if s[si..si + 2].eq_ignore_ascii_case(b"pm") {
                    if t.tm_hour < 12 { t.tm_hour += 12; }
                    *ampm = Some(true);
                } else {
                    return None;
                }
                si += 2;
            }
            b'T' | b'X' => si += parse_fmt(&s[si..], b"%H:%M:%S", t, ampm)?,
            b'R' => si += parse_fmt(&s[si..], b"%H:%M", t, ampm)?,
            b'D' | b'x' => si += parse_fmt(&s[si..], b"%m/%d/%y", t, ampm)?,
            b'F' => si += parse_fmt(&s[si..], b"%Y-%m-%d", t, ampm)?,
            b'r' => si += parse_fmt(&s[si..], b"%I:%M:%S %p", t, ampm)?,
            b'c' => si += parse_fmt(&s[si..], b"%a %b %e %H:%M:%S %Y", t, ampm)?,
            b'z' => {
                if si >= s.len() { return None; }
                if s[si] == b'Z' || s[si] == b'z' {
                    t.tm_gmtoff = 0;
                    si += 1;
                } else if s[si] == b'+' || s[si] == b'-' {
                    let sign = if s[si] == b'-' { -1i64 } else { 1i64 };
                    si += 1;
                    let (hh, u1) = parse_uint(&s[si..], 2, 0, 23)?;
                    si += u1;
                    let mut mm = 0i64;
                    if si < s.len() && s[si] == b':' { si += 1; }
                    if let Some((m, u2)) = parse_uint(&s[si..], 2, 0, 59) {
                        mm = m;
                        si += u2;
                    }
                    t.tm_gmtoff = (sign * (hh * 3600 + mm * 60)) as c_long;
                } else {
                    return None;
                }
            }
            b'Z' => {
                let start = si;
                while si < s.len() && s[si].is_ascii_alphabetic() { si += 1; }
                if si == start { return None; }
                let z = &s[start..si];
                if z.eq_ignore_ascii_case(b"UTC") || z.eq_ignore_ascii_case(b"GMT") || z.eq_ignore_ascii_case(b"Z") {
                    t.tm_gmtoff = 0;
                }
            }
            b's' => {
                let neg = s.get(si) == Some(&b'-');
                if neg { si += 1; }
                let (v, used) = parse_uint(&s[si..], 19, 0, i64::MAX)?;
                si += used;
                *t = civil(if neg { -v } else { v });
            }
            _ => return None,
        }
        fi += step;
    }
    Some(si)
}

/// Parses date/time string `s` according to `fmt` into `tm`, returning a pointer to
/// the first unparsed character in `s`, or NULL on failure.
#[cfg_attr(any(target_os = "none", target_os = "hermit"), no_mangle)]
pub unsafe extern "C" fn strptime(s: *const c_char, fmt: *const c_char, tm: *mut tm) -> *mut c_char {
    if s.is_null() || fmt.is_null() || tm.is_null() { return core::ptr::null_mut(); }
    let s_bytes = unsafe { core::slice::from_raw_parts(s.cast::<u8>(), crate::string::strnlen(s, usize::MAX)) };
    let fmt_bytes = unsafe { core::slice::from_raw_parts(fmt.cast::<u8>(), crate::string::strnlen(fmt, usize::MAX)) };
    let mut ampm = None;
    let out = unsafe { &mut *tm };
    match parse_fmt(s_bytes, fmt_bytes, out, &mut ampm) {
        Some(used) => unsafe { s.add(used) as *mut c_char },
        None => core::ptr::null_mut(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn asctime_format() {
        let mut buf = [0 as c_char; 26];
        let t = civil(1_778_242_000);
        unsafe { asctime_r(&t, buf.as_mut_ptr()) };
        let text: alloc::vec::Vec<u8> = buf[..25].iter().map(|&c| c as u8).collect();
        assert_eq!(&text, b"Fri May  8 12:06:40 2026\n");
    }
    #[test]
    fn civil_round_trip() {
        let t = civil(1_778_242_000); // 2026-05-08
        assert_eq!((t.tm_year + 1900, t.tm_mon + 1, t.tm_mday), (2026, 5, 8));
        let mut c = t;
        assert_eq!(unsafe { mktime(&mut c) }, 1_778_242_000);
        assert_eq!(civil(0).tm_wday, 4, "1970-01-01 was a Thursday");
        assert_eq!(civil(951_782_400).tm_mday, 29, "2000-02-29");
        let mut out = [0 as c_char; 32];
        let n = unsafe { strftime(out.as_mut_ptr(), 32, b"%F %T\0".as_ptr().cast(), &civil(86_399)) };
        let s: Vec<u8> = out[..n].iter().map(|&c| c as u8).collect();
        assert_eq!(s, b"1970-01-01 23:59:59");
        let n = unsafe { strftime(out.as_mut_ptr(), 32, b"%c|%p|%j\0".as_ptr().cast(), &civil(86_399)) };
        let s: Vec<u8> = out[..n].iter().map(|&c| c as u8).collect();
        assert_eq!(s, b"Thu Jan  1 23:59:59 1970|PM|001");
    }

    #[test]
    fn strptime_parses_iso_http_and_12h() {
        let zero_tm = || tm {
            tm_sec: 0, tm_min: 0, tm_hour: 0, tm_mday: 0, tm_mon: 0, tm_year: 0,
            tm_wday: 0, tm_yday: 0, tm_isdst: 0, tm_gmtoff: 0, tm_zone: core::ptr::null(),
        };
        unsafe {
            let mut parsed = zero_tm();
            let input = b"2026-12-18T14:03:15+02:30 tail\0";
            let rest = strptime(input.as_ptr().cast(), b"%FT%T%z\0".as_ptr().cast(), &mut parsed);
            assert!(!rest.is_null());
            assert_eq!(rest as usize - input.as_ptr() as usize, 25);
            assert_eq!((parsed.tm_year + 1900, parsed.tm_mon + 1, parsed.tm_mday), (2026, 12, 18));
            assert_eq!((parsed.tm_hour, parsed.tm_min, parsed.tm_sec, parsed.tm_gmtoff), (14, 3, 15, 2 * 3600 + 30 * 60));

            let mut http = zero_tm();
            let rfc = b"Fri, 08 May 2026 09:05:01 GMT\0";
            let end = strptime(rfc.as_ptr().cast(), b"%a, %d %b %Y %H:%M:%S %Z\0".as_ptr().cast(), &mut http);
            assert!(!end.is_null());
            assert_eq!(*end, 0);
            assert_eq!((http.tm_wday, http.tm_mday, http.tm_mon + 1, http.tm_year + 1900), (5, 8, 5, 2026));

            let mut ampm = zero_tm();
            assert!(!strptime(b"11:45:09 PM\0".as_ptr().cast(), b"%r\0".as_ptr().cast(), &mut ampm).is_null());
            assert_eq!((ampm.tm_hour, ampm.tm_min, ampm.tm_sec), (23, 45, 9));

            let mut bad = zero_tm();
            assert!(strptime(b"not-a-date\0".as_ptr().cast(), b"%Y-%m-%d\0".as_ptr().cast(), &mut bad).is_null());
        }
    }

    #[test]
    fn tzname_and_tzset_report_utc() {
        tzset();
        unsafe {
            let tz = &*core::ptr::addr_of!(tzname);
            let s0 = core::ffi::CStr::from_ptr(tz[0]);
            let s1 = core::ffi::CStr::from_ptr(tz[1]);
            assert_eq!(s0.to_str().unwrap(), "UTC");
            assert_eq!(s1.to_str().unwrap(), "UTC");
            assert_eq!(core::ptr::addr_of!(daylight).read(), 0);
            assert_eq!(core::ptr::addr_of!(timezone).read(), 0);
        }
    }
}
