// SPDX-License-Identifier: GPL-3.0-only
//! The desktop as the engine asks for it (ports/webkit/platform/SexOSPlatform.h): the
//! clipboard, the screen's size, and the Public Suffix List (the `psl` crate, the one
//! Kaleidoscope's cookie jar goes by).
use core::ffi::{c_char, c_int, c_void, CStr};
use sex_app::{clipboard, Window};

#[repr(C)]
pub struct SexOSPlatformHost {
    context: *mut c_void,
    clipboard_read: Option<extern "C" fn(*mut c_void, *const c_char, *mut c_char, usize) -> usize>,
    clipboard_write: Option<extern "C" fn(*mut c_void, *const c_char, *const c_char, usize)>,
    screen_width: c_int, screen_height: c_int,
    available_x: c_int, available_y: c_int, available_width: c_int, available_height: c_int,
    public_suffix: Option<extern "C" fn(*mut c_void, *const c_char) -> usize>,
}
unsafe extern "C" { fn sexos_platform_set_host(host: *const SexOSPlatformHost); }

fn kind(p: *const c_char) -> &'static [u8] { if p.is_null() { b"" } else { unsafe { CStr::from_ptr(p) }.to_bytes() } }

/// Plain text only: the desktop's clipboard carries text. Shell lets a program read it
/// right after a key or click in its window, which is when a page's paste asks.
extern "C" fn clipboard_read(context: *mut c_void, of: *const c_char, out: *mut c_char, capacity: usize) -> usize {
    if kind(of) != b"text/plain" { return 0; }
    let Ok(text) = clipboard::paste(unsafe { &mut *(context as *mut Window) }) else { return 0 };
    if !out.is_null() && capacity >= text.len() { unsafe { core::ptr::copy_nonoverlapping(text.as_ptr(), out as *mut u8, text.len()) }; }
    text.len()
}

extern "C" fn clipboard_write(context: *mut c_void, of: *const c_char, text: *const c_char, length: usize) {
    if kind(of) != b"text/plain" || text.is_null() { return; }
    let bytes = unsafe { core::slice::from_raw_parts(text as *const u8, length) };
    let _ = clipboard::copy(unsafe { &mut *(context as *mut Window) }, &String::from_utf8_lossy(bytes));
}

extern "C" fn public_suffix(_context: *mut c_void, domain: *const c_char) -> usize {
    if domain.is_null() { return 0; }
    let Ok(domain) = unsafe { CStr::from_ptr(domain) }.to_str() else { return 0 };
    psl::suffix_str(domain).map_or(0, |s| s.len())
}

/// Call before the first view. `screen` is the size pages are told the screen has.
pub fn install(window: *mut Window, screen: (usize, usize)) {
    let (w, h) = (screen.0 as c_int, screen.1 as c_int);
    let host = Box::leak(Box::new(SexOSPlatformHost {
        context: window as *mut c_void, clipboard_read: Some(clipboard_read), clipboard_write: Some(clipboard_write),
        screen_width: w, screen_height: h, available_x: 0, available_y: 0, available_width: w, available_height: h,
        public_suffix: Some(public_suffix),
    }));
    unsafe { sexos_platform_set_host(host) };
}

#[cfg(test)]
mod tests {
    #[test]
    fn suffix_lengths() {
        let ask = |d: &str| super::public_suffix(core::ptr::null_mut(), std::ffi::CString::new(d).unwrap().as_ptr());
        assert_eq!(ask("example.co.uk"), 5);
        assert_eq!(ask("name.github.io"), 9);
        assert_eq!(ask("example.com"), 3);
    }
}
